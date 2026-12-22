# Repository Guide (`AGENTS.md`)

This repository evaluates mechanistic interpretability explanations of one-layer modular-addition transformers ([Nanda et al. 2023](https://arxiv.org/abs/2301.05217)) via weights-blind LLM simulation.

## Structure

- `src/vmi/`: Core package (`config.py`, `targets.py`, `weights.py`, `explainer/`, `reference/compile.py`, `grader/`, `simulator/`, `analysis/`, `paired/`, `training.py`, `nonagent.py`, `sensitivity.py`, `publish.py`, `pipeline.py`).
- `sandbox_template/`: Frozen files copied into offline agent sandboxes (`TASK.md`, `ARCHITECTURE.md`, `forward.py`, `selftest.py`, `build_weights.py`). Do not modify frozen templates without a dated protocol version bump.
- `results/`: Machine-readable raw and derived outputs (`runs/`, `compiler/`, `baselines/`, `controls/`, `sensitivity/`, `paired/`, `december/`, `saved_report_inputs.json`). Every reported number in `README.md`, `reports/`, and `docs/` must come from a script reading `results/`.
- `reports/`: Preregistration (`preregistration.md`), paired study (`paired/`), paper (`paper/paper.md`, `paper.pdf`), experiment logs (`experiments/`), figures (`figures/`), and dated reviews (`reviews/`).
- `docs/`: Architecture/usage documentation and the GitHub Pages interactive explorer (`index.html`, `paired.js`, `data.json`, `paired.json`, `figures/`).
- `scripts/`: Sandbox runners (`run_one.sh`, `isolation_check.sh`, `make_seccomp.py`), secret scanner (`check_secrets.py`), antisymmetry audit (`paired_antisymmetry_audit.py`), and publication/replay tooling (`scripts/december/`).
- `tests/`: Automated unit and regression tests (`pytest`).

## Key Rules & Single-Command Workflows

- **Environment:** Use `uv sync --frozen` and run commands with `uv run --frozen ...` (set `$env:PYTHONUTF8='1'` on Windows).
- **Never run paid collection queues for reproduction:** `vmi queue` and `vmi.paired.run` make live API requests. Offline publication rebuilds never call APIs or execute untrusted agent scripts.
- **Single-command publication rebuild:**
  ```powershell
  $env:PYTHONUTF8='1'
  uv run --frozen python -m scripts.december.publication
  ```
  This regenerates all marked `<!-- BEGIN ... -->` blocks, inline `<!-- v:... -->` values, figures, `docs/data.json`, `docs/paired.json`, and `reports/paper.pdf` from archived inputs.
- **Verification before pushing:**
  ```powershell
  uv run --frozen pytest -q
  uv run --frozen python scripts/verify_saved_report.py
  uv run --frozen python -m scripts.december.check_release
  uv run --frozen python scripts/check_secrets.py
  ```
- **Preservation & integrity:** Never remove baseline files or inline README visuals (`scripts/december/check_release.py` enforces this). Never commit `.env`, API keys, or local paths/usernames. Keep AI-authorship statements only in `reports/paper/paper.md` (never in `README.md`, commits, or PR messages).
