# AGENTS.md — `minimax-h3-profile-engine`

Guidelines for AI coding assistants working with the MiniMax H3 Profile Engine.

## Core Design Contract
- Upper-layer creative projects submit declarative Shot Specs (`profile`, `prompt`, `refs`, `aspect`, `duration_sec`, `seed`) through the `h3` CLI (`src/cli.py`) or HTTP API (`http://127.0.0.1:8199`).
- Never hand-edit raw ComfyUI node IDs in downstream projects—register or update declarative `profiles/*.profile.json` + `profiles/*.api.json` instead.
- All video frame lengths obey the `17*k + 5` grid (`min_frames=39`, `max_frames=362` at 24 fps).
- When `uses_speed_slider` is enabled on a profile, forbidden slow-motion phrases are rejected at compile time.

## Verification & Hygiene
- Run the full unit & schema test suite (22 tests):
  ```bash
  python -m unittest discover -s tests -p "test_*.py" -v
  ```
- Run repository hygiene scan before committing:
  ```bash
  python scripts/check_hygiene.py --root .
  ```
- Never commit `data/`, `logs/`, `.env`, SSH keys (`id_ed25519*`), media files, or model weights.
