#!/usr/bin/env python3
"""Wan 2.2 14B I2V Worker.

Polls a production API for pending image-to-video jobs, runs Wan 2.2 14B I2V
on a single RTX 5090 (cuda:0) via the Wan2GP CLI, uploads the result to
Vercel Blob, and reports completion.

Why Wan2GP CLI (not ComfyUI HTTP API):
  Wan2GP is the path verified end-to-end on this rig (832x480, 81 frames,
  30 steps → ~8m 43s, ~18 GB VRAM on int8 quanto). The ComfyUI native
  workflow (UNETLoader + Lightning LoRAs) is real but its weights aren't
  always present locally, so subprocess'ing Wan2GP is the most reliable
  default. Wan2GP handles weight format autodetection, the two-phase
  high/low transformer swap, and offload policy internally.

VRAM-maximization decision (made on startup, logged verbosely):
  - If bf16 weights are present in $WAN2GP_DIR/ckpts/, run with --bf16
    → uses ~28 GB VRAM, full quality, ~2x wall time per step
  - Else (only int8 quanto on disk), run without --bf16
    → uses ~18 GB VRAM, proven path, ~16.3 s/step

Two-phase denoising: the CLI handles this internally via
guidance_phases=2 + switch_threshold=900 in the settings JSON. Phase 1
uses the high-noise transformer; phase 2 swaps to the low-noise
transformer. The worker just passes the settings; Wan2GP orchestrates.

Contract:
  POST /api/videogen/register   {type:'local', gpu:'5090', model:'wan22'}
                                 -> {workerId}
  GET  /api/videogen/pending?workerId=X&model=wan22
                                 -> {job:{id, stageData:{startImageUrl, endImageUrl?, prompt?, negativePrompt?, resolution?, videoLength?, seed?}}}
                                    | {job:null}
  POST /api/videogen/heartbeat  {workerId}    (every 15s while busy)
  PATCH /api/videogen/{id}/complete
        success: {workerId, videoUrl}
        failure: {workerId, error}
  Output blob path: wan22/output/{jobId}.mp4

Header for all requests: x-videogen-secret: $VIDEOGEN_WORKER_SECRET
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests

# ── Paths (from env, must be absolute) ─────────────────────────────────────

WAN2GP_DIR = Path(os.environ.get('WAN2GP_DIR', ''))
WAN2GP_PYTHON = Path(os.environ.get('WAN2GP_PYTHON', ''))
SETTINGS_TEMPLATE = Path(__file__).resolve().parent / 'settings' / 'wan22_i2v_template.json'

# ── Logging ────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    ts = datetime.now().strftime('%H:%M:%S')
    print(f"[{ts}] {msg}", flush=True)

# ── Quantization selection (max-VRAM decision) ─────────────────────────────

# Precision variants, ordered from highest VRAM (best quality) to lowest.
# Wan2GP picks the matching file based on the filename suffix; the worker
# just chooses the CLI flag that asks for the precision we have on disk.
#
# bf16 base   → ~28 GB VRAM, full quality
# fp16 base   → ~28 GB VRAM, full quality (alt master dtype)
# int8 quanto → ~18 GB VRAM, ~16.3 s/step at 832x480 — proven on the 5090

PRECISION_VARIANTS = [
    # (label, cli_flag, high_filename, low_filename)
    ('bf16 base',     ['--bf16'], 'wan2.2_image2video_14B_high_mbf16.safetensors',
                                  'wan2.2_image2video_14B_low_mbf16.safetensors'),
    ('fp16 base',     ['--fp16'], 'wan2.2_image2video_14B_high_mfp16.safetensors',
                                  'wan2.2_image2video_14B_low_mfp16.safetensors'),
    ('int8 quanto (bf16 master)', [], 'wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors',
                                      'wan2.2_image2video_14B_low_quanto_mbf16_int8.safetensors'),
    ('int8 quanto (fp16 master)', [], 'wan2.2_image2video_14B_high_quanto_mfp16_int8.safetensors',
                                      'wan2.2_image2video_14B_low_quanto_mfp16_int8.safetensors'),
]


def select_precision_flag() -> list[str]:
    """Probe ckpts/ for the highest-precision variant present and return
    the matching Wan2GP CLI flag. Called once at startup; the choice is
    reused for every job."""
    ckpts = WAN2GP_DIR / 'ckpts'

    log("─── Wan 2.2 14B I2V precision selection ───")
    log(f"  ckpts dir: {ckpts}")

    found: list[str] = []
    chosen: tuple[str, list[str]] | None = None
    for label, flag, high_name, low_name in PRECISION_VARIANTS:
        if (ckpts / high_name).exists() and (ckpts / low_name).exists():
            found.append(label)
            if chosen is None:
                chosen = (label, flag)

    if not found:
        raise FileNotFoundError(
            f"No Wan 2.2 14B I2V weight pair found in {ckpts}. "
            f"Need one of: {[v[0] for v in PRECISION_VARIANTS]}"
        )

    for label in found:
        marker = '←' if chosen and label == chosen[0] else ' '
        log(f"  {marker} {label}")
    log(f"  → using {chosen[0]}")
    log("───────────────────────────────────────────")
    return chosen[1]

# ── Wan2GP invocation ──────────────────────────────────────────────────────

def build_settings(
    *,
    prompt: str,
    negative_prompt: str,
    start_image: Path,
    end_image: Path | None,
    resolution: str,
    video_length: int,
    seed: int,
) -> dict:
    """Fill the template with per-job values. Template carries the fixed
    Wan 2.2 14B I2V recipe (30 steps, two-phase guidance 3.5/3.5, flow_shift=5).
    """
    settings = json.loads(SETTINGS_TEMPLATE.read_text())
    settings['prompt'] = prompt
    settings['negative_prompt'] = negative_prompt
    settings['image_start'] = str(start_image)
    if end_image is not None:
        settings['image_end'] = str(end_image)
    else:
        settings.pop('image_end', None)
    settings['resolution'] = resolution
    settings['video_length'] = video_length
    settings['seed'] = seed
    return settings


def run_wan22(settings: dict, output_dir: Path, precision_flag: list[str]) -> Path:
    """Write the settings JSON, invoke wgp.py, return the produced mp4 path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    settings_path = output_dir / 'settings.json'
    settings_path.write_text(json.dumps(settings, indent=2))

    cmd = [
        str(WAN2GP_PYTHON), 'wgp.py',
        '--process', str(settings_path),
        '--output-dir', str(output_dir),
        '--gpu', 'cuda:0',
        *precision_flag,
    ]
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0'}
    subprocess.run(cmd, cwd=str(WAN2GP_DIR), env=env, check=True)

    # Wan2GP names outputs YYYY-MM-DD-HHhMMmSSs_seed{N}_*.mp4.
    # With a job-scoped --output-dir, the newest mp4 in that dir is ours.
    mp4s = sorted(output_dir.glob('*.mp4'), key=lambda p: p.stat().st_mtime)
    if not mp4s:
        raise RuntimeError(f"Wan2GP produced no .mp4 in {output_dir}")
    return mp4s[-1]

# ── API state ──────────────────────────────────────────────────────────────

JOB_TIMEOUT = 30 * 60  # 30 min — bf16 30-step run + download + upload + headroom
MAX_DOWNLOAD_SIZE = 40 * 1024 * 1024  # 40 MB per image — generous for high-res photos

running = True
worker_id: str | None = None
_heartbeat_stop = threading.Event()


def _heartbeat_loop(manager_url: str, headers: dict) -> None:
    while not _heartbeat_stop.is_set():
        try:
            requests.post(
                f"{manager_url}/api/videogen/heartbeat",
                headers=headers,
                json={"workerId": worker_id},
                timeout=10,
            )
        except Exception:
            pass
        _heartbeat_stop.wait(15)


def start_heartbeat(manager_url: str, headers: dict) -> threading.Thread:
    _heartbeat_stop.clear()
    t = threading.Thread(target=_heartbeat_loop, args=(manager_url, headers), daemon=True)
    t.start()
    return t


def stop_heartbeat(t: threading.Thread) -> None:
    _heartbeat_stop.set()
    t.join(timeout=5)


def register(manager_url: str, headers: dict) -> str:
    global worker_id
    delay = 5
    while running:
        try:
            resp = requests.post(
                f"{manager_url}/api/videogen/register",
                headers=headers,
                json={"type": "local", "gpu": "5090", "model": "wan22"},
                timeout=10,
            )
            if resp.status_code == 200:
                worker_id = resp.json()["workerId"]
                log(f"Registered as worker {worker_id}")
                return worker_id
            log(f"Register failed: HTTP {resp.status_code} {resp.text[:120]} — retry in {delay}s")
        except Exception as e:
            log(f"Register failed: {e.__class__.__name__} — retry in {delay}s")
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise SystemExit(0)


def poll_for_job(manager_url: str, headers: dict) -> dict | None:
    try:
        resp = requests.get(
            f"{manager_url}/api/videogen/pending",
            headers=headers,
            params={"workerId": worker_id, "model": "wan22"},
            timeout=10,
        )
        if resp.status_code != 200:
            log(f"Poll error: HTTP {resp.status_code}")
            return None
        return resp.json().get('job')
    except Exception as e:
        log(f"Poll error: {e}")
        return None


def download_image(url: str, dest: Path) -> None:
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()

    content_length = resp.headers.get('content-length')
    if content_length and int(content_length) > MAX_DOWNLOAD_SIZE:
        raise ValueError(
            f"Image too large: {int(content_length) / 1024 / 1024:.0f} MB "
            f"(max {MAX_DOWNLOAD_SIZE // 1024 // 1024} MB)"
        )

    downloaded = 0
    with open(dest, 'wb') as f:
        for chunk in resp.iter_content(8192):
            downloaded += len(chunk)
            if downloaded > MAX_DOWNLOAD_SIZE:
                f.close()
                dest.unlink(missing_ok=True)
                raise ValueError("Image too large: exceeded limit during download")
            f.write(chunk)
    log(f"Downloaded {dest.name} ({downloaded / 1024:.0f} KB)")


def upload_result(file_path: Path, job_id: str, blob_token: str) -> str:
    blob_name = f"wan22/output/{job_id}.mp4"
    with open(file_path, 'rb') as f:
        resp = requests.put(
            f"https://blob.vercel-storage.com/{blob_name}",
            headers={
                "Authorization": f"Bearer {blob_token}",
                "x-content-type": "video/mp4",
                "x-cache-control-max-age": "31536000",
            },
            data=f,
            timeout=180,
        )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Blob upload failed: {resp.status_code} {resp.text[:200]}")
    url = resp.json().get("url", "")
    log(f"Uploaded result ({file_path.stat().st_size / 1024 / 1024:.1f} MB) -> {url}")
    return url


def report_completion(
    manager_url: str,
    headers: dict,
    job_id: str,
    result_url: str | None = None,
    error: str | None = None,
) -> None:
    """3-retry exponential backoff — orphaned blobs are worse than slow reports."""
    if result_url:
        body = {"workerId": worker_id, "videoUrl": result_url}
    else:
        body = {"workerId": worker_id, "error": error or "Unknown error"}

    last_err: str | Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.patch(
                f"{manager_url}/api/videogen/{job_id}/complete",
                headers=headers,
                json=body,
                timeout=15,
            )
            if resp.status_code == 200:
                return
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            log(f"report_completion attempt {attempt + 1}/3 failed: {last_err}")
        except Exception as e:
            last_err = e
            log(f"report_completion attempt {attempt + 1}/3 failed: {e}")
        if attempt < 2:
            time.sleep(2 ** attempt)
    log(f"ERROR: report_completion FAILED after 3 attempts for job {job_id}. URL: {result_url or 'N/A'}")


def process_job(
    job: dict,
    manager_url: str,
    headers: dict,
    blob_token: str,
    precision_flag: list[str],
) -> None:
    job_id = job["id"]
    stage = job.get("stageData") or {}
    start_url = stage.get("startImageUrl")
    end_url = stage.get("endImageUrl")  # optional
    prompt = stage.get("prompt", "")
    negative_prompt = stage.get(
        "negativePrompt",
        "blurry, distorted, low quality, text, watermark, jittery, shaky"
    )
    resolution = stage.get("resolution", "832x480")
    video_length = int(stage.get("videoLength", 81))
    seed = int(stage.get("seed", -1))

    if not start_url:
        report_completion(manager_url, headers, job_id, error="No startImageUrl in stageData")
        return
    if not prompt:
        report_completion(manager_url, headers, job_id, error="No prompt in stageData")
        return

    start = time.time()
    tmp_dir = Path('/tmp') / f"wan22_{job_id}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    start_img = tmp_dir / 'start.png'
    end_img: Path | None = tmp_dir / 'end.png' if end_url else None

    try:
        download_image(start_url, start_img)
        if end_url and end_img is not None:
            download_image(end_url, end_img)

        if time.time() - start > JOB_TIMEOUT:
            raise TimeoutError(f"Job exceeded {JOB_TIMEOUT // 60}min before generation")

        settings = build_settings(
            prompt=prompt,
            negative_prompt=negative_prompt,
            start_image=start_img,
            end_image=end_img,
            resolution=resolution,
            video_length=video_length,
            seed=seed,
        )

        log(f"Generating job {job_id}: {resolution}, {video_length}f, seed={seed}")
        produced = run_wan22(settings, tmp_dir / 'out', precision_flag)

        if time.time() - start > JOB_TIMEOUT:
            raise TimeoutError(f"Job exceeded {JOB_TIMEOUT // 60}min before upload")

        result_url = upload_result(produced, job_id, blob_token)
        report_completion(manager_url, headers, job_id, result_url=result_url)

        elapsed = time.time() - start
        log(f"Job {job_id} completed in {elapsed:.1f}s")

    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start
        log(f"Job {job_id} Wan2GP failed after {elapsed:.1f}s: exit {e.returncode}")
        report_completion(manager_url, headers, job_id, error=f"Wan2GP CLI exit {e.returncode}")
    except Exception as e:
        elapsed = time.time() - start
        log(f"Job {job_id} failed after {elapsed:.1f}s: {e}")
        report_completion(manager_url, headers, job_id, error=str(e))
    finally:
        try:
            for root, _dirs, files in os.walk(tmp_dir, topdown=False):
                for name in files:
                    Path(root, name).unlink(missing_ok=True)
                Path(root).rmdir()
        except OSError:
            pass


def _handle_signal(signum, _frame):
    global running
    log(f"Received signal {signum}, will exit after current job")
    running = False


def main() -> int:
    manager_url = os.environ.get('MANAGER_URL', '').rstrip('/')
    try:
        secret = os.environ['VIDEOGEN_WORKER_SECRET']
        blob_token = os.environ['BLOB_READ_WRITE_TOKEN']
    except KeyError as e:
        log(f"ERROR: missing env var {e}. Source .env.wan22-worker first.")
        return 2
    if not manager_url:
        log("ERROR: MANAGER_URL not set.")
        return 2
    poll_interval = int(os.environ.get('POLL_INTERVAL', '5'))

    headers = {
        'x-videogen-secret': secret,
        'Content-Type': 'application/json',
    }

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if not WAN2GP_DIR or not (WAN2GP_DIR / 'wgp.py').exists():
        log(f"ERROR: WAN2GP_DIR invalid or wgp.py missing: {WAN2GP_DIR}")
        return 2
    if not WAN2GP_PYTHON or not WAN2GP_PYTHON.exists():
        log(f"ERROR: WAN2GP_PYTHON missing: {WAN2GP_PYTHON}")
        return 2
    if not SETTINGS_TEMPLATE.exists():
        log(f"ERROR: settings template missing: {SETTINGS_TEMPLATE}")
        return 2

    precision_flag = select_precision_flag()

    register(manager_url, headers)

    log("Wan 2.2 14B I2V Worker starting")
    log(f"  Manager:   {manager_url}")
    log(f"  Wan2GP:    {WAN2GP_DIR}")
    log(f"  Precision: {'bf16' if precision_flag else 'int8 quanto'}")
    log(f"  GPU:       cuda:0 (RTX 5090)")
    log(f"  Poll:      every {poll_interval}s")
    log("Polling for jobs...\n")

    idle_count = 0
    while running:
        job = poll_for_job(manager_url, headers)
        if job:
            idle_count = 0
            hb = start_heartbeat(manager_url, headers)
            try:
                process_job(job, manager_url, headers, blob_token, precision_flag)
            finally:
                stop_heartbeat(hb)
        else:
            idle_count += 1
            if idle_count and idle_count % max(1, 60 // poll_interval) == 0:
                log("Idle — waiting for jobs...")
        time.sleep(poll_interval)

    log("Worker stopped.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
