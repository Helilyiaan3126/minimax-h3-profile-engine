# MiniMax H3 Profile Engine

English | [简体中文](./README.md)

A **declarative workflow compiler, validation gate, and execution workbench** for **MiniMax H3**, **Krea-2**, **MOSS Image**, and **RelayVSR** on ComfyUI (local & elastic cloud GPUs). Decouples creative Shot Specs from fragile raw ComfyUI node IDs—enforcing the **`17*k + 5` frame grid**, prompt guardrails, human-approval gates, and reproducible `*_receipt.json` provenance.

> **Status**: `v0.1.0` (Offline compiler, HTTP workbench, profile registry, and 26 unit/integration tests pass out of the box with zero GPU or private model weights required).

---

## Compiler & Approval Gate Architecture

```mermaid
flowchart LR
    S["Declarative Shot Spec<br/>(profile, prompt, refs, aspect, duration)"] --> C["src/compiler.py<br/>Schema + 17*k+5 Frame Grid + Speed-Slider Guard"]
    P["profiles/*.profile.json<br/>+ *.api.json Templates"] --> C
    C --> R["src/review_store.py<br/>Batch Queue & Approval Gate"]
    R -- "Approved Only" --> E["src/executors.py<br/>Local ComfyUI / Cloud (AutoDL / Colab)"]
    E --> O["Video Output + *_receipt.json"]
```

## Key Features

- **Declarative Profile System**: Add new ComfyUI pipelines simply by dropping a `*.profile.json` + `*.api.json` pair into `profiles/` and calling `POST /api/profiles/reload`.
- **Hard Compile-Time Guards**:
  - Automatic **`17*k + 5` frame snapping** (at 24 fps, `39` to `362` frames).
  - Rejects conflicting slow-motion phrases when `uses_speed_slider` is active.
  - Validates slot counts (`ref2va` up to 4 refs, `i2va` first/last frame, `image_edit` up to 5 refs) and asset hashes.
- **Human-in-the-Loop Batch Review**: Built-in web approval console (`http://127.0.0.1:8199`) and `h3` CLI (`compile`, `approve`, `reject`, `run`, `status`, `upscale`).
- **Cloud Pool Orchestration**: Zero-download symlink mounting for AutoDL (`src/vendor/autodl_pool.py`) and Colab tunnel bootstrap (`src/vendor/colab_pool.py`), configurable via `.env`.

## Profile Catalog (`profiles/`)

| Profile ID | Backend | Mode | Purpose |
|---|---|---|---|
| `local_cobijada_768p` | Local | `ref2va` | Fast 8-step 768p multi-reference baseline |
| `local_h3_2d_combat_768p` | Local | `ref2va` | Stylized 2D combat motion baseline |
| `local_u32_1080p` / `cloud_u32_1080p` | Local / Cloud | `ref2va` | High-resolution 1080p U32 SelfLift + optional RelayVSR 2K upscale |
| `fl2va_8step` / `fl2va_anime2d_768p` | Local | `i2va` | First/last frame interpolation (8-step & anime 2D) |
| `h3_image_t2i` / `h3_image_edit` | Local | `t2i` / `image_edit` | Native H3 still image generation & multi-ref editing |
| `krea2_*` / `moss_image_*` | Local | `t2i` / `i2i` / `styleref` | Character four-view sheets, style transfer & keyframe prep |
| `relayvsr_2k` | Local / Cloud | `upscale` | RelayVSR x2 temporal video super-resolution |

## Checking cloud results and reusing an instance

Each shot receipt records the output paths, executed graph hash and adaptation details supplied by the runner. When a 2K result is available, `video_path` points to that version first. Local inputs are checked against their compiled hashes before staging. The compiler reports links to missing nodes and records profile files that failed to load.

Adjacent AutoDL shots in a batch share one acquisition and deployment when they have no explicit instance and use the same cloud profile, GPU, session and release settings. They run in order, write individual receipts and share one cleanup step.

## Quick Start

1. **Clone & run all 26 unit/schema tests** (no GPU needed):
   ```bash
   git clone https://github.com/Helilyiaan3126/minimax-h3-profile-engine.git
   cd minimax-h3-profile-engine
   python -m unittest discover -s tests -p "test_*.py" -v
   ```
2. **List profiles & dry-run compile via CLI**:
   ```bash
   python src/cli.py profiles
   ```
3. **Start the Review Workbench UI**:
   ```bash
   python src/cli.py serve
   ```
   Then open **`http://127.0.0.1:8199`**.
4. **Customize local/cloud paths**: Copy `.env.example` to `.env` (git-ignored) and edit `engine_config.json` (template at `engine_config.example.json`) to point to your ComfyUI server, models, and private HuggingFace asset repo.

## Environment Variables (`.env.example`)

| Variable | Description |
|---|---|
| `H3_PRIVATE_ASSETS_HF_REPO` | Private HuggingFace repository for custom LoRAs / node tarballs |
| `HF_TOKEN` / `AUTODL_TOKEN` | Optional tokens for private HuggingFace downloads and AutoDL GPU orchestration |
| `H3_MODELS_DIR` / `H3_INPUT_DIR` / `H3_CUSTOM_NODES_DIR` | Override local ComfyUI directories without editing source code |

## License

[MIT](./LICENSE) © 2026 HeLilyian3126
