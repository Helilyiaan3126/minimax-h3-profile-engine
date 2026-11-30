# Changelog

## [0.1.0] - 2026-11-30

### Added
- Initial public open-source release of **MiniMax H3 Profile Engine**.
- Declarative Shot Spec compiler (`src/compiler.py`) enforcing the `17*k+5` frame grid, aspect presets, speed-slider prompt guardrails, and dynamic `.profile.json` + `.api.json` discovery.
- Local and cloud execution orchestrators (`src/executors.py`, `src/vendor/cloud_runner.py`, `src/vendor/autodl_pool.py`, `src/vendor/colab_pool.py`) with zero hardcoded local drive paths or private HuggingFace namespaces.
- Built-in web approval console (`src/server.py`, `web/index.html`) and CLI (`src/cli.py`).
- Portable `engine_config.example.json`, `.env.example`, bilingual `README.md` / `README_CN.md`, MIT `LICENSE`, hygiene scanner, and `.github/ci.yml.example`.
