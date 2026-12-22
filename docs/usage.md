# Usage

All commands run from the repository root on Windows; agent runs call into WSL automatically.

## Rebuild the published results from saved records

The locked Python environment and saved grades suffice for the statistical analysis. Paper generation additionally requires the TeX and font stack below. Two independent commands check the historical tests and the local release files.

```powershell
uv run --frozen python -m scripts.december.statistics_replay
uv run --frozen python -m scripts.december.check_release
uv run --frozen python scripts/paired_antisymmetry_audit.py
```

Run `uv sync --frozen` and then `uv run --frozen python -m scripts.december.publication` at the repository root with Pandoc, XeLaTeX, the animate package, Cambria, Cambria Math and Consolas installed. On Windows set `$env:PYTHONUTF8='1'`. This regenerates both rounds, the checked example and animation panels, summary, poster, explorer data, experiment blocks and paper from archived inputs. It does not launch agents or require an API key. Image byte hashes can depend on the font and rendering stack. The [build timestamp](https://pandoc.org/MANUAL.html#reproducible-builds) comes from the edition date. This MiKTeX setup also generates changing PDF identifiers and font subset names, so compare extracted text and rendered pages. Page rasterization excludes the interactive annotations. Use the linked GIFs to view the animations if the PDF reader cannot play them. The original paper and inputs remain available at [the audit baseline](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/tree/9400965).

Use `uv run --frozen python -m pytest` for regression tests. Tests that require local weights are conditional. For raw replay see the [numerical review](../reports/reviews/numerics-2026-12-18.md#reproduction), [grouped split](../scripts/december/grouped.py) and [precision comparison](../reports/reviews/compiler-precision-2026-12-18.md). See the [statistical reconstruction](../reports/reviews/statistics-2026-12-18.md), [transcript audit](../reports/reviews/integrity-2026-12-18.md), [source registry](../results/december/references.json) and [coverage inventory](../results/december/inventory.json). The latter two can be refreshed with `python -m scripts.december.references` and `python -m scripts.december.inventory` in the project environment. They require Git history and the reference check uses the network.

The [display archive](../results/december/display_arrays.npz) contains grid probabilities, Fourier norms and a single selected neuron's activation per panel. Regenerate it with `uv run --frozen python -m scripts.december.displays` after restoring the original weights and run folders. The selected neuron maximizes absolute Pearson correlation against the highest-variance target neuron on the full grid. This is a descriptive visualization. It is separate from the held-out prediction metric.

The [December experiment](../reports/experiments/04-paired/experiment.md) has its own ledger. The `queue` action is a paid collection tool for the registered machine. Never run it to reproduce a paper. Copies of the repository cannot coordinate outstanding requests. Use the saved grades and adjudication instead. Earlier audit documents are historical snapshots and are excluded from the new reconstruction.

## Replay from the original weights

The [restore command](../scripts/december/restore.py) downloads only required numerical inputs to a selected archive. It verifies every file against the original SHA-256 manifest and aborts on a pre-existing mismatch. Allow disk space for both the Hub cache and restored inputs. Use an empty directory on the first attempt. The [Hub pins](../scripts/december/numeric_sources.py) identify the original archives. The later matched submissions require the separate revision named below. Use a full Git checkout with the baseline commit available.

```powershell
$archive = "D:/AI/vmi-sim/independent-copy"
uv run --frozen python -m scripts.december.restore --archive $archive
uv run --frozen python -m scripts.december.numeric_regrade --archive $archive --device cuda
uv run --frozen python -m scripts.december.numeric_sources --archive $archive
uv run --frozen python -m scripts.december.numeric_summary
```

<!-- BEGIN matched-restore -->
The [closed replication archive](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/43857a830c8bb4b5ca1fae0a0dfa31941550b0b6/paired) holds separate matched submissions. For a combined restore, pass the published revision. The first command also checks the historical files already restored above. The next two programs recover every assigned session and all six deterministic controls.

```powershell
uv run --frozen python -m scripts.december.restore --archive $archive --paired-revision 43857a830c8bb4b5ca1fae0a0dfa31941550b0b6
uv run --frozen python -m scripts.december.paired_numeric --archive $archive --live-root $archive --device cuda
uv run --frozen python -m scripts.december.completion_replay --archive $archive --live-root $archive --device cuda
uv run --frozen python -m scripts.december.paired_formula --archive $archive --live-root $archive --device cuda
uv run --frozen python -m scripts.december.publication
```

The [adjudication](../results/paired/adjudication.json) binds manual dispositions, transcript screening records and usage receipts. It predates the comparisons. The public transcripts replace private paths and identifiers. Download the [redacted evidence](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/43857a830c8bb4b5ca1fae0a0dfa31941550b0b6/paired/replacements) and pass the replacements directory to `uv run --frozen python -m scripts.december.paired_conduct` to check the manual event references. Use `uv run --frozen python -m scripts.december.paired_direction --weights <replacements>` to check the operand vectors, biases and directional contrasts. The full numerical checks include a [ReLU boundary analysis](../reports/reviews/paired-numerics-2026-12-18.md). Redaction changes the event file hashes. Leave the signed evidence in place. The [statistical cross-check](../scripts/december/paired_crosscheck.py) runs during publication.
<!-- END matched-restore -->

Regrading writes a new set of numerical comparisons and provenance metadata. Use a dedicated checkout to compare them with the publication. All these replay commands are independent of Claude Code. The original builders are untrusted programs. The numerical replay reads arrays without executing the builders. The [training replay](../reports/reviews/training-protocol-2026-12-18.md) uses additional local training histories. It is separate from grading.

## One-time setup

1. Python environment: `uv sync` (Python 3.12, torch 2.14 CUDA 13.0, pinned `grokviz`).
2. Settings: copy `.env.example` to `.env` and adjust paths (defaults use `D:\AI\vmi-sim`).
3. Targets: download the pinned runs (revision in `.env.example`):
   `hf download BurnyCoder/grokking-modular-addition-runs --revision <rev> --local-dir D:/AI/vmi-sim/data/grokking-runs`.
   The paper's checkpoint is downloaded and sha256-checked on first use.
4. Local LLM: llama.cpp b12600 (Windows build with the CUDA 13 runtime) in `D:\AI\vmi-sim\llama.cpp\b12600`, the GGUF files in
   `D:\AI\vmi-sim\models` (Qwen3.6-35B-A3B UD-IQ4_XS; Qwen3.5-9B and -4B Q4_K_M for the ablation).
5. WSL (Ubuntu, bubblewrap ≥ 0.9, ripgrep; OpenCode 2.3.2 at `~/.opencode/bin` only for the OpenCode harness): run
   `scripts/setup_wsl.sh` inside WSL once (copies numpy for the sandbox and builds the seccomp filter). WSL must use
   mirrored networking so it can reach `127.0.0.1` on Windows.
6. Claude runs (main simulator): Claude Code installed in WSL (`~/.local/bin/claude`; the binary is bound read-only
   into the sandbox), and `ANTHROPIC_API_KEY` plus `ANTHROPIC_WORKSPACE_ID` in `.env`. The key is handed only to
   `simulator/anthropic_proxy.py`, which runs in WSL outside the sandbox; `uv run vmi check --claude` makes one tiny
   request (well under $0.01; the logged check cost $0.0002) to test the plumbing. Run `python scripts/check_secrets.py` before every push.

## Commands (`uv run vmi <command>`)

| Command | What it does | Writes |
|---|---|---|
| `serve [--n-cpu-moe N] [--gguf F --alias A]` | start llama-server and keep it running | `logs/llama-server_*.log` |
| `check` | isolation checks inside the sandbox | `results/isolation/` |
| `explain TARGET` | measure the target's mechanism, render E0–E4, W-*, format variants (and E-paper for T-paper) | `results/explanations/TARGET/` |
| `compile TARGET` | reference-compile every explanation and grade it | `results/compiler/TARGET/` |
| `check --claude` | one tiny Claude request through the proxy (plumbing test) | `results/claude/check_*.json` |
| `run TARGET LEVEL SEED [--stage S] [--harness H] [--model M]` | one agent run (`H` = `claudecode`, `mini` or `opencode`) | `results/runs/<run_id>.json`, run folder under `VMI_RUNS_DIR` |
| `manifests ROUND` | write the round's JSONL manifests (one per stage) | `results/manifests/` |
| `queue MANIFEST [--only-model M]` | run every condition of a manifest without a result (resumable); local-model conditions only while llama-server serves that model; `--only-model` lets a Claude queue and a local queue run side by side | `results/runs/` |
| `controls ROUND` | planted calibration, random init, wrong targets, trajectory (with W-freq/E1/E0 negative controls, post hoc) | `results/controls/` |
| `baselines TARGET [--logit-students]` | retrains, students distilled on M's output probabilities, Fourier-restricted M, weights dump; with `--logit-students` only the post-hoc logit-matched students (audit 9), added to the same file | `results/baselines/` |
| `train RUN_IDS...` | train fresh runs with the paper recipe (e.g. `new_s11` = T-new) | `VMI_DATA_DIR/trained/` |
| `regrade` | recompute secondary metrics of graded runs from saved weights (primary metrics must reproduce) | `results/runs/` |
| `diagnose` | re-run agents' build scripts with single edits (interventions) to find what made a run fail; read by the README examples | `results/diagnoses/` |
| `logitfit` | centred-logit FVU, raw and with one fitted scale, of every T0 agent run, compiler build, retrain, student and random network (post hoc, audit 9); read by `analyse` | `results/controls/logit_fvu_T0.json` |
| `clockpizza` | Zhong et al. (2023) Clock/Pizza diagnostics (distance irrelevance, gradient symmetricity) of every target and every T0 build (post hoc, audit 3); read by `analyse` | `results/controls/clock_pizza.json` |
| `analyse ROUND` | evaluate all hypotheses at the round's N, draw all figures, refill every marked table in README, reports and paper | `results/hypotheses_round*.json`, `results/report_round*.json`, `results/frequencies_round*.json`, `results/agent_behaviour.json`, `results/environment.json`, `reports/figures/`, `reports/agent-examples.md`, `docs/data.json`, `docs/figures/`, marked blocks |
| `sensitivity ROUND` | grader sensitivity (ridge, folds, fold seeds, sites, orthogonal and whitened alignment, retrains and random networks, H7 under whitening) and explainer-threshold sensitivity, no agent | `results/sensitivity/` |
| `local MANIFEST` | serve each local model in turn and run its pending conditions | `results/runs/` |
| `publish [--dry-run]` | export redacted, scanned artefacts and upload them to the Hugging Face Hub | `VMI_DATA_DIR/../hf_export/` |
| `paper` | build the paper PDF with pandoc + XeLaTeX | `reports/paper.pdf` |

Targets: `T0`, `T1`, `T2`, `dev`, `T-paper`, `T-new`, or any run id (`wd1_s3`, `wd0_s0`, `rand_s1`, ...).
Levels: `E0`–`E4`, `W-freq`, `W-alg`, `W-role`, `W-scramble`, `E-paper` (T-paper only), `E3-fmt-math`, `E3-fmt-code`.

## What one agent run does

1. `simulator/sandbox.py` creates the run folder: `work/` (TASK.md, ARCHITECTURE.md, EXPLANATION.md, forward.py,
   selftest.py, the starter build_weights.py, and neurons.csv for E4 and W-scramble), `opencode.jsonc`, `prompt.txt`, `run.json`.
2. `simulator/runner.py` calls `scripts/run_one.sh` in WSL, which copies `work/` to WSL's native disk, starts the outside
   endpoint on a unix socket — the Anthropic proxy for Claude runs (adds the key, enforces the model allowlist and the
   budget ledger) or the relay to llama-server for local runs, both logging every request and response body (headers excluded) — and runs the agent inside
   bubblewrap with no network, no /home, no Windows drives and AF_VSOCK blocked: Claude Code (`--bare`, stream-json),
   the bash-only harness (`simulator/harness.py`) or OpenCode. The agent's events stream to the terminal and
   `logs/runner.log`.
3. Afterwards `work_out/`, `logs/events.ndjson`, `logs/transcript.md`, the gzipped wire log and OpenCode's own data are
   in the run folder; `simulator/audit.py` checks `build_weights.py` for gradient-descent and optimiser patterns (it misses small searches over a constant, which audit 7 found by reading every script, and it does not see what the agent tries in scratch copies; `analysis/agent_behaviour.py` counts self-test runs and announced sweeps from the transcript); `grader/score.py` grades
   `weights.npz` against the target (failures are graded as the all-zero model).
