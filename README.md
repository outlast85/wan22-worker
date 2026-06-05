# wan22-worker

A production worker that runs **Wan 2.2 14B Image-to-Video** on a single
RTX 5090, pulled from an HTTP job queue. Built to maximize VRAM use on
the 32 GB card and to fail cleanly when the rig isn't configured.

Author: Gal Cohen ([github.com/outlast85](https://github.com/outlast85))
License: MIT

---

## Why Wan 2.2 14B on the 5090

The 5090 ships with **32 GB of VRAM**. The Wan 2.2 14B I2V transformer
is published in several precisions, and the larger ones land at exactly
the right size to occupy most of that ceiling:

| Variant       | Approx VRAM | Quality | Speed @ 832×480, 30 steps |
| ------------- | ----------- | ------- | ------------------------- |
| bf16 base     | ~28 GB      | Full    | ~2× per step              |
| fp16 base     | ~28 GB      | Full    | ~2× per step              |
| int8 quanto   | ~18 GB      | Near-full (quantized) | ~16.3 s/step → ~8m 43s total |

The 14B size is a good fit because it leaves no obvious VRAM on the
table and still produces a 5-second clip in single-digit minutes. A 7B
class model would waste half the card; a 32B+ model would either OOM or
need aggressive offload and lose the speed advantage.

## The precision-selection decision

On startup the worker probes `$WAN2GP_DIR/ckpts/` for known weight
filenames and picks the **highest-precision variant present on disk**.
The selection is logged verbosely on first boot so it's obvious which
variant is in use and what would be picked up if you downloaded the
larger weights later. Selection order (highest VRAM first):

1. bf16 base — `wan2.2_image2video_14B_{high,low}_mbf16.safetensors`
2. fp16 base — `wan2.2_image2video_14B_{high,low}_mfp16.safetensors`
3. int8 quanto (bf16 master) — `..._quanto_mbf16_int8.safetensors`
4. int8 quanto (fp16 master) — `..._quanto_mfp16_int8.safetensors`

The CLI flag the worker passes to Wan2GP (`--bf16`, `--fp16`, or none)
is derived from the chosen variant. If none of the four pairs is on
disk, the worker exits with a clear error rather than guessing.

Once running, the precision choice is fixed for the worker's lifetime
to avoid mid-job reloads. Drop new weights into `ckpts/`, restart the
worker, and it picks the better variant automatically.

## Two-phase denoising

Wan 2.2 14B is a Mixture-of-Experts model with two transformer pairs:
**high-noise** (early denoising steps) and **low-noise** (later steps).
The settings template asks Wan2GP for two-phase guidance via:

```json
"guidance_phases": 2,
"switch_threshold": 900,
"guidance_scale": 3.5,
"guidance2_scale": 3.5,
"flow_shift": 5
```

Wan2GP handles the actual swap between the high and low transformer
internally — the worker doesn't orchestrate it. The model loader keeps
both transformers in VRAM (or paginates them under the `profile`
policy) and routes each step to the appropriate one based on the
current noise level vs. `switch_threshold`.

This is why the worker subprocess's the Wan2GP CLI rather than driving
ComfyUI directly: the high/low swap and the offload policy are already
solved in Wan2GP's `wan_handler.py`, and reimplementing them in a
ComfyUI graph means either rebuilding that orchestration with custom
nodes or accepting Lightning-distilled LoRAs as a 4-step shortcut.

## Production worker pattern

The worker is modeled on a battle-tested pattern from a sibling
upscaling worker. Each piece exists because of a specific failure mode
it prevents.

**Poll → claim → process → report**

The worker registers once with `POST /api/videogen/register`, then
loops on `GET /api/videogen/pending?workerId=X&model=wan22`. The server
hands out at most one job per worker at a time, keyed by `workerId`.
This is "claim by polling" — simpler than a long-poll or a message
queue, with the trade-off of an extra request per poll interval.

**Background heartbeat (15 s)**

While a job is in flight, a daemon thread sends
`POST /api/videogen/heartbeat` every 15 seconds. The server treats a
missed heartbeat as worker-dead and is free to reassign the job. Wan
2.2 30-step runs can take 8–15 minutes; without the heartbeat the
server would otherwise lose track of the worker mid-generation.

**3-retry exponential backoff on completion**

`PATCH /api/videogen/{id}/complete` is retried up to three times with
1s, 2s, 4s backoff. A successful upload followed by a failed completion
report would otherwise leave an orphaned blob and a job stuck in
"processing" — worse than a slow report.

**Registration retry-until-success**

`register()` retries every 5–60 s if the API is down or the endpoint
doesn't exist yet. Without this, every API outage would crash the
process and burn through systemd's restart-burst counter.

**Job timeout (30 min)**

Each job is bounded by `JOB_TIMEOUT`. The timer is checked before
generation and before upload so a runaway generation can't tie up the
worker indefinitely. The 30-min ceiling covers a worst-case bf16 run
plus download and upload with headroom.

**Per-job temp dir + always-cleanup**

Each job gets a unique `/tmp/wan22_<jobid>_<uuid>/` directory.
The `finally` block walks it bottom-up and removes everything, so a
crashed Wan2GP subprocess can't leak partial frames or settings JSONs
between runs.

## File layout

```
wan22-worker/
├── wan22-worker.py                   # the worker (single file)
├── settings/
│   └── wan22_i2v_template.json       # filled in per job, fed to Wan2GP --process
├── workflows/
│   └── wan22_14b_flf2v_api.json      # reference ComfyUI native workflow (not used by the worker)
├── systemd/
│   └── wan22-worker.service          # generic unit, fill in User/EnvironmentFile/paths
├── .env.example
├── requirements.txt
└── .gitignore
```

The ComfyUI workflow in `workflows/` is kept as a reference for the
alternative path. The worker invokes Wan2GP instead because that's the
path with the verified end-to-end run on this hardware.

## Setup

1. Install Wan2GP per its upstream instructions. Verify
   `python wgp.py --process test_i2v.json --output-dir outputs/`
   produces a video before wiring up the worker.
2. Download at least one weight pair from
   [huggingface.co/DeepBeepMeep/Wan2.2](https://huggingface.co/DeepBeepMeep/Wan2.2)
   into `$WAN2GP_DIR/ckpts/`. The int8 quanto pair is the smallest
   working option (~28 GB on disk for the pair).
3. Copy `.env.example` to `.env.wan22-worker` and fill in the values.
4. `pip install -r requirements.txt` in whatever env runs the worker
   (does **not** need to be the same env as Wan2GP — only `requests`).
5. Source the env file and run:
   ```
   set -a && . .env.wan22-worker && set +a
   python wan22-worker.py
   ```
6. For production, copy `systemd/wan22-worker.service` to
   `~/.config/systemd/user/`, edit the paths and `EnvironmentFile`
   line, then:
   ```
   systemctl --user daemon-reload
   systemctl --user enable --now wan22-worker
   journalctl --user -u wan22-worker -f
   ```

## API contract

| Method | Path                                | Purpose |
| ------ | ----------------------------------- | ------- |
| POST   | `/api/videogen/register`            | Register worker, returns `{workerId}` |
| GET    | `/api/videogen/pending?workerId=X&model=wan22` | Poll for next job |
| POST   | `/api/videogen/heartbeat`           | Background keepalive every 15 s |
| PATCH  | `/api/videogen/{jobId}/complete`    | Report success (`videoUrl`) or failure (`error`) |

All requests carry the `x-videogen-secret` header.

`stageData` shape the worker expects in a pending job:

```json
{
  "startImageUrl": "https://...",
  "endImageUrl": "https://...",
  "prompt": "Smooth dolly-in through ...",
  "negativePrompt": "blurry, ...",
  "resolution": "832x480",
  "videoLength": 81,
  "seed": -1
}
```

`endImageUrl`, `negativePrompt`, `resolution`, `videoLength`, and
`seed` are optional; defaults match the Wan2GP test config.

Output blob path: `wan22/output/{jobId}.mp4`.
