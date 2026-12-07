# MOSS-Image-Base and -SFT on Apple Silicon (100% Native TensorFold Metal, BF16)

Native Apple Silicon Metal serving and CLI recipe for **[MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)** (`85975793`) and **[MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)** (`f972bd4b`), OpenMOSS's 5B flow-matching text-to-image model, running **100% natively in Zig + Metal** (`BobClawblaw/TensorFold` branch `feat/moss-image-metal-serve` @ `fdd7cd805b`) with **zero Python/PyTorch/diffusers required** for generation or serving.

- **Full native Metal pipeline:** Qwen3.5 BF16 prompt encoder, native scheduler and torch-exact CPU noise, 42-block 5B joint BF16 transformer (M5 NAX tensor units, fused QKV GEMM, fused `gate_add_norm`, vectorized `bfloat4` `situ`), native Winograd F(2x2, 3x3) FP32 FLUX.2 VAE decoder (`0.20-0.24 s`, **10.6x faster** than torch MPS's 2.5 s decoder), and native PNG output.
- **Resident OpenAI-compatible HTTP server (`POST /v1/images/generations`):** serves `MOSS-Image-Base` or `MOSS-Image-SFT` with **3.5 s cold load**, **OpenAI SSE step progress (`stream: true`)**, **live preview PNG streaming (`preview_interval`)**, **multi-image `n: 1..4`**, **runtime per-request unmerged LoRAs (`TF_LORA_DIR`, `TF_LORA_CACHE_MIB`)**, and OOM/LoRA error isolation.
- **Bit-exact BF16 verification:** `tensorfold-native serve` and `tf-moss-image-generate` produce bit-for-bit identical PNGs to TensorFold `main` (`1c63d1eabd`) while delivering `46.93 s` 50-step 1024x1024 denoise (`103.3 TFLOPS` sustained on M5 Ultra) and `3.13 s` for a 512x512 10-step SSE stream with 2 live Winograd previews.
- **Drop-in Hermes Agent plugin support:** works directly with [hermes-moss-image](https://github.com/BobClawblaw/hermes-moss-image) (`POST /v1/images/generations` on port `8899`).

![The fox prompt at 1024x1024, seed 42: the publisher's torch pipeline (left), ours (right)](evidence/fox-1024x1024-42/side.png)

More pictures, with their prompts and seeds, are in the [Base gallery](evidence/gallery/README.md) and [SFT gallery](evidence/sft/gallery/README.md).

---

## Quick Start (Zero PyTorch Needed)

Needs an **M5 Mac** (the `moss_image` Metal kernels require M5 GPU tensor units), `git`, `hf`, [Zig 0.17.0](https://ziglang.org/download/), Python 3.11+ (stdlib only for the launcher), and ~26 GB of disk per checkpoint.

```bash
git clone https://github.com/BobClawblaw/moss-image-base-bf16-m5-ultra.git
cd moss-image-base-bf16-m5-ultra

# Download MOSS-Image-SFT (default) and/or MOSS-Image-Base at pinned revisions
hf download OpenMOSS-Team/MOSS-Image-SFT  --revision f972bd4b4b9e3852133cc5da954d87bc32cd8fb9 --local-dir ~/models/MOSS-Image-SFT
hf download OpenMOSS-Team/MOSS-Image-Base --revision 85975793d8b3d432f1b6e27f352abaa4c2a4c0d3 --local-dir ~/models/MOSS-Image-Base

# Optional: customize paths/host/port in local.toml (gitignored)
cp local.example.toml local.toml
python3 -m mac validate

# Build native tf-moss-image-generate and tensorfold-native (ReleaseFast)
python3 -m mac build

# Option A: generate one image directly from the CLI (zero Python/PyTorch)
python3 -m mac generate "A red fox sitting in fresh snow at dawn" -o fox.png

# Option B: start the resident OpenAI-compatible HTTP server (port 8899)
python3 -m mac up
python3 -m mac status
```

Switch checkpoints with `CHECKPOINT=base` or `CHECKPOINT=sft` (or `checkpoint` in `local.toml`). To generate a macOS `launchd` LaunchAgent plist under `tf_cache`:
```bash
python3 -m mac launchd --host 0.0.0.0 --port 8899
```

---

## HTTP API (`POST /v1/images/generations`)

When started via `python3 -m mac up` (or `launchd`), `tensorfold-native serve` keeps the prompt encoder, 5B transformer, and Winograd VAE decoder resident (`3.5 s` cold boot) and serves:

- `GET /health`, `GET /v1/models`, `GET /metrics`
- `POST /v1/images/generations`:
  - `model`: `"moss-image-sft"` or `"moss-image-base"`
  - `prompt`, optional `negative_prompt`
  - `size`: `"WIDTHxHEIGHT"` (multiples of 16, up to `1536` a side and `1,572,864` pixels, default `"1024x1024"`)
  - `steps`: `1..200` (default `50`), `guidance`: `>= 1.0` (default `3.0`), `seed` (default `42`), `n`: `1..4`
  - `stream: true`: emits OpenAI SSE `image_generation.progress`, `image_generation.partial_image` (with `preview_interval: N`, decoded natively in ~0.20 s and downsampled to `<= 128px` PNG), and `image_generation.completed`
  - `loras`: runtime per-request unmerged LoRA adapters (`["name"]` or `[{"name": "style", "scale": 0.8}]`) loaded from `TF_LORA_DIR` (or `<checkpoint>/loras`), bounded by `TF_LORA_CACHE_MIB` (default `4096` MiB LRU)

Example streaming request with live previews:
```bash
curl -N http://127.0.0.1:8899/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "moss-image-sft",
    "prompt": "A red fox sitting in fresh snow at dawn",
    "size": "1024x1024",
    "steps": 50,
    "seed": 42,
    "stream": true,
    "preview_interval": 10
  }'
```

---

## Measured Performance (1x Apple M5 Ultra, Engine `fdd7cd805b`)

| Workload (`MOSS-Image-SFT`, guidance `3.0`, seed `42`) | Wall Time | Breakdown / Notes |
| --- | ---: | --- |
| **Server cold load (`tensorfold-native serve`)** | **3.5 s** | Prompt encoder + 5B transformer (fused QKV) + Winograd VAE decoder resident |
| **CLI `1024x1024`, 50 steps (`tf-moss-image-generate`)** | **48.6 s** | `0.24-0.27 s` encode, `0.07-0.08 s` refine, **`46.93 s`** denoise (`0.935 s/step`, `103.3 TFLOPS`), **`0.20-0.24 s`** Winograd decode |
| **Served `1024x1024`, 50 steps (`POST /v1/images/generations`)** | **47.52 s** | Zero reload overhead; bit-exact PNG parity (`sha256 81426bce8e1e`) vs `tf-moss-image-generate` and `origin/main` |
| **Served `512x512`, 10 steps, `stream: true, preview_interval: 5`** | **3.13 s** | 10 SSE `progress` events + 2 live `<=128px` Winograd preview PNGs + final `512x512` PNG |
| **Runtime LoRA overlay (`layers.0.proj.{q,o}`, rank 4)** | **Verified** | Missing LoRA returns clean HTTP error without stopping server; `scale: 0.0` bit-exact to base; `scale: 1.0` active without mutating base weights |

### Comparison vs Previous Recipe (`bd10bd9b`, Torch Noise + Torch MPS Decoder)

| Stage (`1024x1024`, 50 steps) | Previous (`bd10bd9b` + PyTorch) | Current (`fdd7cd805b`, 100% Native Metal) |
| --- | ---: | ---: |
| Python / PyTorch / diffusers venv | Required | **None required** (optional for `check` only) |
| Noise + schedule setup | `1.9-2.3 s` (torch) | **`< 0.02 s`** (native Zig) |
| 50-step transformer denoise | `47.55-48.9 s` | **`46.93 s`** (fused QKV + `gate_add_norm` + `situ_v4`, bit-exact) |
| VAE image decode (`1024x1024`) | `2.4-2.5 s` (torch MPS) | **`0.20-0.24 s`** (**10.6x faster**, native Metal Winograd F(2x2, 3x3)) |
| Resident HTTP server + SSE previews + LoRAs | None | **Built in** (`python3 -m mac up`, port `8899`) |

---

## Settings

`recipe.toml` holds defaults; `local.toml` overrides them for one Mac, and upper-case environment variables override both (`CHECKPOINT=base STEPS=30 python3 -m mac generate "..."`).

| Setting | Default | Notes |
| --- | --- | --- |
| `checkpoint` | `sft` | `base` or `sft`; `base_dir` and `sft_dir` name their folders |
| `width`, `height` | `1024`, `1024` | Positive multiples of 16, up to `1536` a side and `1,572,864` pixels |
| `steps` | `50` | Euler steps on the scheduler's shifted grid (`shift = 5`) |
| `guidance` | `3.0` | Classifier-free guidance scale (`>= 1.0`; `1.0` skips negative pass) |
| `seed` | `42` | Starting noise drawn in float32 on CPU identically to `torch.randn` |
| `negative` | empty | Optional negative prompt |
| `host`, `port` | `127.0.0.1`, `8899` | HTTP server bind address and port (`python3 -m mac up`) |
| `lora_dir`, `lora_cache_mib` | empty, `4096` | Optional `TF_LORA_DIR` and `TF_LORA_CACHE_MIB` GPU LRU cache cap |

---

## Numerical Verification vs Publisher's Torch Pipeline

All transformer, encoder, and decoder math stays BF16/FP32 exact as published (no weight quantization). Earlier step-by-step checks against `torch 2.14.1` MPS and a full float32 reference (`python3 -m mac check --exact`) are preserved under `evidence/`:

- **Prompt encoder (Qwen3.5):** exact token IDs, `>= 0.99974` per-layer cosine vs torch BF16, `0.99983-0.99993` vs float32.
- **Transformer (50 guided steps):** `0.99963-0.99998` per-step cosine on both Base and SFT; `47.07 dB` PSNR (Base fox) and `30.25 dB` vs float32 (SFT sticky note, closer to float32 than torch BF16's `22.19 dB`).
- **Bit-exactness of `fdd7cd805b` optimizations:** fused QKV, fused `gate_add_norm`, and `bfloat4` `situ` produce the exact same PNG bytes (`sha256 81426bce8e1e5bc10f18495092cfee0ec896951012d05a790f576e51d72bc7e8`) as unoptimized `origin/main` (`1c63d1eabd`).

Optional torch comparison commands (only if you want to re-run `evidence/` comparisons):
```bash
python3 -m mac setup
python3 -m mac build --check-tool
python3 -m mac check cases/fox.txt --exact
```

## Pins

- `OpenMOSS-Team/MOSS-Image-Base`: `85975793d8b3d432f1b6e27f352abaa4c2a4c0d3`
- `OpenMOSS-Team/MOSS-Image-SFT`: `f972bd4b4b9e3852133cc5da954d87bc32cd8fb9`
- `BobClawblaw/TensorFold` (`feat/moss-image-metal-serve`, based on upstream `main` `1c63d1eabd`): `fdd7cd805bc240a4343787110c9585f98a99601f`

## License

Recipe scripts and docs are MIT (`LICENSE`). Upstream checkpoints are Apache-2.0 (`OpenMOSS-Team/MOSS-Image-Base` and `OpenMOSS-Team/MOSS-Image-SFT`). TensorFold is Apache-2.0.
