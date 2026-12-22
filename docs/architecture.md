# Architecture

The [historical agent task](../sandbox_template/TASK.md) suggests a stronger basis invariance and penalty for alternative algorithms than the score guarantees. Positive ridge regularization makes the prediction coordinate-dependent. The agent sees a rounded explanation and sometimes a CSV, while the [compiler](../src/vmi/reference/compile.py) receives the structured specification, chooses defaults and fits a readout across all inputs. Consequently the compiler is a reference implementation with different information and inductive biases. [Alignment derivation](../reports/reviews/alignment-sources-2026-12-18.md) · [Treatment audit](../reports/reviews/integrity-2026-12-18.md)

The [matched experiment](../reports/paired/preregistration.md) isolates its manifest, sessions, grades and reservations from the historical rounds. Each block contains two fresh sandboxes. A proxy outside the sandbox reserves funds before forwarding a request. The grader runs outside both sandboxes. Cross-validation splits the rows of the alignment fit. All task labels remain available to the builders.

```mermaid
flowchart TB
    subgraph Win[Windows host]
        T[(targets: grokking runs, paper checkpoint)] --> EX[explainer/analysis.py → ladder.py → render.py]
        EX --> SP[spec.json + EXPLANATION.md]
        SP --> RC[reference/compile.py] --> RW[(compiled weights)]
        SP --> SB[simulator/sandbox.py → run folder]
        LS[llama-server b12600, GPU + RAM experts]
        API[(api.anthropic.com)]
        GR[grader/score.py: KL_out, HS, secondary]
        T --> GR
        RW --> GR
        AN[analysis/hypotheses.py → results/hypotheses_round*.json]
        GR --> RES[(results/*.json)] --> AN
    end
    subgraph WSL[WSL2 Ubuntu]
        R1[relay.py unix-to-tcp, wire log] --- LS
        PX[anthropic_proxy.py: key, allowlist, budget ledger, wire log] --- API
        subgraph BW[bubblewrap: no network, no /home, no /mnt, AF_VSOCK blocked]
            R2[relay.py tcp-to-unix] --- R1
            R2 --- PX
            OC[agent: Claude Code + Haiku 5.5, or bash harness + Qwen] --- R2
            OC --> BWP[build_weights.py → weights.npz]
        end
    end
    SB --> OC
    BWP --> GR
```

## Modules

| Module | Role |
|---|---|
| `config.py` | settings from `.env.example` ← `.env` ← environment; architecture constants |
| `targets.py` | preregistered target registry and loaders (grokviz RunStore; paper checkpoint with sha256 + `weights_only`) |
| `weights.py` | the 11-array weight-file schema, validation, conversion to/from `GrokTransformer` (float64) |
| `explainer/analysis.py` | key frequencies, logit fit, neuron clusters, attention fits, read-off, per-neuron fits |
| `explainer/ladder.py` | which measured quantities each level reveals; seeded corruptions for W-* |
| `explainer/render.py` | explanation text (Clock/Pizza templates), neurons.csv, format variants, length statistics |
| `explainer/paper.py` | the published explanation (E-paper) with the paper's own numbers |
| `reference/compile.py` | deterministic spec → weights construction (agent-free reference point, not a ceiling) |
| `grader/` | activations on all 113² inputs; KL_out; cross-validated ridge HS; CKA, Procrustes, neuron matching, stitching |
| `simulator/` | sandbox folder, WSL runner, unix-socket relay, Anthropic proxy (key injection, model allowlist, budget ledger), bash-only agent harness, llama-server manager, static audit |
| `training.py` | grokviz trainer for fresh runs; small loop for probability distillation (KL at temperature 1), logit matching (post hoc, audit 9) and continued training |
| `nonagent.py` | random init, wrong targets, trajectory, planted calibration, baselines, logit-matched students (post hoc) |
| `sensitivity.py` | grader and explainer sensitivity without new agent runs (`vmi sensitivity`) |
| `publish.py` | redacted, scanned export of artefacts and upload to the Hugging Face Hub (`vmi publish`) |
| `manifests.py` | the agent conditions (amendment 2: 44 in round 1; 32 Claude Haiku conditions in rounds 2–3 after deviation 5) and per-round manifests |
| `analysis/` | statistical tests, hypothesis verdicts labelled with N, tables, figures, post-hoc frequency/memorisation analysis (`frequencies.py`), agent process counts from transcripts incl. own label checks (`agent_behaviour.py`), Zhong et al. Clock/Pizza diagnostics (`clock_pizza.py`), the post-hoc logit-level comparison (`logit_fit.py`, `vmi logitfit`), interventions on agents' build scripts (`diagnose.py`, `vmi diagnose`), predicted-vs-measured and highlight rows (`predictions.py`), the site data (`site.py`, `docs/data.json`, and copies of the summary card and animation in `docs/figures/`), agent transcript excerpts (`agent_examples.py`, `examples.py`), the glossary of terms (`glossary.py`), the recorded software environment (`environment.py`), and `report.py` (one command refills every marked block, including the paper's text; `vmi paper` builds the PDF) |
| `paired/` | December 2026 prospective matched Clock-vs-Pizza experiment (`design.py` prompt/manifest builder, `run.py` isolated queue and reservation-backed proxy runner, `decision.py` blinded adjudication and conduct sensitivities, `analysis.py` paired permutation and bootstrap evaluation) |
| `pipeline.py` | CLI wrapper (`uv run vmi ...`) |
| `scripts/december/` & `scripts/paired_antisymmetry_audit.py` | single-command offline publication rebuild (`scripts.december.publication`), independent verification/replay scripts, release integrity check (`scripts.december.check_release`), and exact `(a, b)` antisymmetry audit (`scripts/paired_antisymmetry_audit.py`) |

## Why these design choices

- **Linear alignment for hidden states.** Two networks can express the same residual-stream feature in different coordinates. The architecture has no LayerNorm, so an invertible change of residual basis can be absorbed by compensating changes to the weights. Completeness asks how well the replacement predicts the target’s states. Soundness asks the reverse, so extra unrelated activity in a replacement can lower its score. Unregularized regression can absorb an invertible predictor-coordinate change. The implemented ridge penalty restricts this property, and pooling squared errors weights response directions by their variance. Rotating the response preserves these sums. Rescaling every response coordinate by the same factor preserves their ratio provided that the response variance stays above the numerical floor. The sensitivity check whitens the replacement’s response only for soundness. The eigenvalue cutoff determines which directions count. Both variants predict held-out ordered rows. [Grader](../src/vmi/grader/metrics.py) · [Whitening implementation](../src/vmi/sensitivity.py) · [Kornblith et al.](https://proceedings.mlr.press/v97/kornblith19a.html).
  The residual-basis argument applies to the two residual sites. At `mlp_post` the MLP's
  symmetry is permutation and positive per-neuron scaling, so a linear map is wider than needed there, and the
  matched-neuron correlation is the group-matched secondary metric (audit 3, deviation 10).
- **Float64 grading.** The grading and self-test paths both use double precision. Ties and roundoff can still affect which class has the largest logit.
- **Spec as single source**: the explanation text and the compiler input come from the same dict, so the compiler
  builds what the explanation's parameters determine, plus fixed defaults where the explanation is silent (e.g. the
  ridge read-out, E-paper's equal split of unlisted neurons).
- **bubblewrap + unix-socket relay**: no Docker, no sudo, no firewall change; the only path out of the sandbox is the
  LLM endpoint, and every request and response body through it is logged (headers excluded).
- **Credentials outside the sandbox**: the API key is read by the pipeline and handed only to the proxy in WSL; the
  sandbox gets a placeholder key and a loopback URL, so the agent can call the model but cannot read or exfiltrate
  the key, and the budget is enforced per request before anything is forwarded.
- **Socket paths**: the endpoint socket lives at a 16-character hash of the run ID because Linux limits unix socket
  paths to 108 bytes including the terminating null, and Python refuses a path of 108 or more bytes with "AF_UNIX path too
  long" ([man 7 unix](https://man7.org/linux/man-pages/man7/unix.7.html): sun_path is 108 bytes on Linux).
