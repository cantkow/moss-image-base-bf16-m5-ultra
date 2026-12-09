# MOSS-Image-Base and -SFT on Apple Silicon (100% Native TensorFold Metal, BF16)

Native Apple Silicon Metal serving and CLI recipe for **[MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)** (`85975793`) and **[MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)** (`f972bd4b`), OpenMOSS's 5B flow-matching text-to-image model, running **100% natively in Zig + Metal** (`BobClawblaw/TensorFold` branch `feat/moss-image-metal-serve` @ `5e4b1fcffa`) with **zero Python/PyTorch/diffusers required** for generation or serving.

- **Live qualification report:** [MOSS-Image-SFT on Apple M5 Ultra (`recipe-harness`)](https://bobclawblaw.github.io/recipe-harness/target/moss-image-sft-m5/) (`6/6` image checks, byte-exact repeat, byte-exact SSE streaming + live previews, `5/5` API refusals).
- **Full native Metal pipeline:** Qwen3.5 BF16 prompt encoder (with 16-entry prompt LRU cache and on-demand offload), native scheduler and torch-exact CPU noise, 42-block 5B joint BF16 transformer (batched CFG across all 41 shared blocks, hybrid Metal 4 NAX `matmul2d` + `gemm_nax`, register-Q TG-staged `bfloat4` FlashAttention, fused `gate_add_norm`, vectorized `bfloat4` `mi_qk` and `situ`, GPU-resident latents), native Winograd F(2x2, 3x3) FP32 FLUX.2 VAE decoder (`0.22-0.25 s`, **10x faster** than torch MPS's 2.5 s decoder), and native PNG output.
- **Fast sampling and caching controls (per request or env default):** 2nd-order FlowMatch `dpmpp_2m` (`21.7-25.1 s`, **1.84x-2.18x faster** at **32.1-33.6 dB PSNR** vs 50-step Euler), TeaCache first-block residual caching (`14.4-14.7 s`, **3.14x-3.28x faster**), dynamic CFG stop (`cfg_stop`), and combined turbo mode (**`8.65 s` CLI / `8.95 s` served**, **5.16x-5.46x faster** for `1024x1024`).
- **Low-footprint resident HTTP server (`POST /v1/images/generations`):** serves `MOSS-Image-SFT` or `MOSS-Image-Base` on `0.0.0.0:8899` with **3.5 s cold load**, **on-demand text encoder offload (`15.8 GiB` resident vs `33.8 GiB` prior, `-18 GiB`)**, **automatic idle GPU unload (`idle_unload_s = 300`, dropping idle GPU footprint to `0 GiB`)**, OpenAI SSE step progress (`stream: true`), live preview PNG streaming (`preview_interval`), multi-image `n: 1..4`, and runtime per-request unmerged LoRAs (`TF_LORA_DIR`, `TF_LORA_CACHE_MIB`).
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
  - `sampler`: `"euler"` (default) or `"dpmpp_2m"` (2nd-order multistep FlowMatch sampler; reaches 50-step Euler fidelity in 28 steps)
  - `teacache`: `0.0..1.0` (default `0.0` off; `0.06-0.15` skips redundant middle transformer blocks via block-0 relative L1 caching)
  - `cfg_stop`: `0.0..1.0` (default `1.0` always CFG; `0.75` skips the unconditional branch on the final 25% of steps)
  - `stream: true`: emits OpenAI SSE `image_generation.progress`, `image_generation.partial_image` (with `preview_interval: N`, decoded natively in ~0.20 s and downsampled to `<= 128px` PNG), and `image_generation.completed`
  - `loras`: runtime per-request unmerged LoRA adapters (`["name"]` or `[{"name": "style", "scale": 0.8}]`) loaded from `TF_LORA_DIR` (or `<checkpoint>/loras`), bounded by `TF_LORA_CACHE_MIB` (default `4096` MiB LRU)

Example fast high-fidelity request (`28` steps `dpmpp_2m` + `cfg_stop: 0.75`, ~`22 s` at `32.1 dB` PSNR vs 50-step Euler):
```bash
curl -s http://127.0.0.1:8899/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "moss-image-sft",
    "prompt": "A red fox sitting in fresh snow at dawn",
    "size": "1024x1024",
    "steps": 28,
    "sampler": "dpmpp_2m",
    "cfg_stop": 0.75,
    "seed": 42
  }'
```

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

## Measured Performance (1x Apple M5 Ultra, Engine `5e4b1fcffa`)

Qualified via `recipe-harness` (`moss-image-sft-m5`, plan `images`, run `20261209-091302-images`): [Live GitHub Pages Dashboard](https://bobclawblaw.github.io/recipe-harness/target/moss-image-sft-m5/).

| Workload (`MOSS-Image-SFT`, `1024x1024`, guidance `3.0`, seed `42`) | CLI Denoise | Served Wall | Speedup vs Prior (`47.25 s`) | PSNR vs Prior Euler-50 |
| --- | ---: | ---: | ---: | ---: |
| **Exact 50-step Euler (`euler`, `teacache=0`, `cfg_stop=1.0`)** | **`43.85 s`** | **`46.18 s`** (cold encoder) | **`1.08x`** (lossless, `111.5 TFLOPS`) | **`47.14 dB`** (`0.63` mean abs) |
| **High-Fidelity Fast (`dpmpp_2m`, 28 steps)** | **`24.64 s`** | **`25.09 s`** | **`1.84x-1.92x`** | **`33.64 dB`** (`2.43` mean abs) |
| **Sweet-Spot Fast (`dpmpp_2m`, 28 steps, `cfg_stop=0.75`)** | **`21.71 s`** | **`21.99 s`** | **`2.10x-2.18x`** | **`32.13 dB`** (`4.18` mean abs) |
| **TeaCache Euler (`euler`, 50 steps, `teacache=0.15`, 34 skipped)** | **`14.40 s`** | **`14.69 s`** | **`3.14x-3.28x`** | **`22.55 dB`** |
| **Ultra-Fast Turbo (`dpmpp_2m`, 28 steps, `teacache=0.15`, `cfg_stop=0.75`)** | **`8.65 s`** | **`8.95 s`** | **`5.16x-5.46x`** | **`22.60 dB`** |
| **Served `512x512`, 10 steps, `stream: true, preview_interval: 5`** | - | **`2.37 s`** | **`1.32x`** (vs `3.13 s`) | Byte-exact (`10` SSE + `2` previews) |

### Memory Footprint & Coexistence with LLMs (256 GB M5 Ultra)

| Server Configuration | Active Resident Memory | Idle Memory (after `idle_unload_s`) | Notes |
| --- | ---: | ---: | --- |
| **Prior (`fdd7cd805b`, always-resident encoder)** | `33.76 GiB` (`42.6 GiB` GPU alloc) | `33.76 GiB` | Held GPU memory 24/7 even when idle |
| **Current (`5e4b1fcffa`, `offload_encoder=true`, `idle_unload_s=300`)** | **`15.81 GiB`** (**`-18.0 GiB` / -53%**) | **`0 GiB` GPU weights** | Encoder loads on prompt cache miss only; auto-unloads after 5 min idle and wakes in `~2.5-3.5 s` |

### Comparison Across Engine Generations

| Stage (`1024x1024`, 50 steps) | Legacy (`bd10bd9b` + PyTorch) | Prior Native (`fdd7cd805b`) | Current (`5e4b1fcffa`) |
| --- | ---: | ---: | ---: |
| Python / PyTorch / diffusers venv | Required | None required | **None required** |
| 50-step lossless Euler denoise | `47.55-48.9 s` | `46.93-47.25 s` | **`43.85 s`** (batched CFG + Metal 4 NAX + TG FlashAttention) |
| High-fidelity 1024x1024 (`32+ dB` PSNR) | `47.55 s` | `46.93 s` | **`21.71 s`** (`dpmpp_2m` 28 steps + `cfg_stop=0.75`, **2.18x**) |
| Turbo 1024x1024 (`dpmpp_2m` + TeaCache) | N/A | N/A | **`8.65 s` CLI / `8.95 s` served** (**5.46x**) |
| VAE image decode (`1024x1024`) | `2.4-2.5 s` (torch MPS) | `0.20-0.24 s` | **`0.22 s`** (native Winograd F(2x2, 3x3)) |
| Resident / Idle GPU memory | N/A | `33.8 GiB` / `33.8 GiB` | **`15.8 GiB` / `0 GiB` idle** |

---

## Settings

`recipe.toml` holds defaults; `local.toml` overrides them for one Mac, and upper-case environment variables override both (`CHECKPOINT=base SAMPLER=dpmpp_2m STEPS=28 CFG_STOP=0.75 python3 -m mac generate "..."`).

| Setting | Default | Notes |
| --- | --- | --- |
| `checkpoint` | `sft` | `base` or `sft`; `base_dir` and `sft_dir` name their folders |
| `width`, `height` | `1024`, `1024` | Positive multiples of 16, up to `1536` a side and `1,572,864` pixels |
| `steps` | `50` | Denoise steps on the scheduler's shifted grid (`shift = 5`) |
| `guidance` | `3.0` | Classifier-free guidance scale (`>= 1.0`; `1.0` skips negative pass) |
| `sampler` | `euler` | `euler` (exact 50-step default) or `dpmpp_2m` (2nd-order multistep; 28 steps recommended) |
| `teacache` | `0.0` | Relative L1 block-0 skip threshold (`0.0` off, `0.06-0.15` for 2x-3.3x faster denoise) |
| `cfg_stop` | `1.0` | Fraction of steps using CFG (`1.0` always; `0.75` skips uncond on final 25% of steps) |
| `seed` | `42` | Starting noise drawn in float32 on CPU identically to `torch.randn` |
| `negative` | empty | Optional negative prompt |
| `host`, `port` | `0.0.0.0`, `8899` | HTTP server bind address and port (`python3 -m mac up`) |
| `offload_encoder` | `true` | `TF_MOSS_OFFLOAD_ENCODER=1`: loads 16 GiB Qwen3.5 encoder only on prompt cache miss |
| `idle_unload_s` | `300` | `TF_MOSS_IDLE_UNLOAD_S`: unloads GPU weights after N idle seconds (`0` keeps resident) |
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
