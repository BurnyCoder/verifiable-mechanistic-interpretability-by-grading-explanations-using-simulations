# Plan-completion check of the README-format work

5 December 2026

This review checks the README-format work against its approved plan, item by item. That work is [PR #32](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/pull/32) and [PR #33](https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/pull/33): the one-image summary, the per-network animation, the archived agent inputs and outputs, the README order, and the summary and animation in the paper and the explorer.

## Done as planned

- **Summary card** ([`figures.fig_summary_card`](../../src/vmi/analysis/figures.py)):
  - 2400×1350 px.
  - The modulus is read from `config.P`.
  - HS comes from `hypotheses._select`, and the claims from `predictions.highlight_rows`.
  - It is drawn by `make_all` in both modes.
- **Animation:**
  - One frame per entry of `examples.ANIMATION_PANELS` plus the target; each agent frame is the condition's seed-0 run.
  - 2.5 s per frame, looping forever (`loop=0` in matplotlib's `PillowWriter.finish`).
  - Drawn only in live mode.
- **Agent inputs and outputs:**
  - Archived with SHA-256 hashes under [results/agent_io/](../../results/agent_io/), and rendered without the run folders.
  - Verbatim text goes inside code fences, which the glossary leaves alone.
- **README:** in the planned order, with the seven opening paragraphs, every generated block, every inline value, the transcript quotes and every anchor kept.
- **Paper and explorer:** both show the summary card and the animation.

## Gaps found and fixed in this pass

| Plan item | What was missing | Fix |
|---|---|---|
| Animation: "accuracy, HS and output KL, each on its own small axis … KL on a fixed log range" | KL appeared only as a number under the 0–1 axis. | KL now has its own log axis. Its range is the same in every frame and is computed from the frames' own non-zero KL values. Each network is a dot, not a bar, because bar lengths on a log axis mislead. The target frame, whose KL is exactly 0, says "0 (identical outputs)". |
| Complete runs: grades "next to the compiler's" | Only the compiler's HS was shown. | The compiler's accuracy, output KL and HS are all shown, and a test checks them against `results/compiler/T0/*.json`. |
| Model loading: "generalise `panel_models`" | `animation_models` repeated `panel_models`' run selection and its fixed choice of retrain. | Both now share `_first_run` and `_retrain`. Before and after the change, both functions return the same names, scores and sources. |
| Verification: "run `vmi analyse 2 --saved-only` and check the diff" | The README block was filled directly, so the regeneration step never ran. As a result, `results/report_round2.json` and the audit indexes (`results/scientific-audit/claim_index.jsonl`, `file_inventory.json`) were stale. | The one command ran for rounds 1 and 2. Every figure it redraws came out byte-identical. A second run left the indexes unchanged. |
| Git: "`scripts/check_secrets.py` runs as the pre-push scan" | The scan is a manual script, not an installed hook, so it did not run before the two pushes. | It ran on all 634 tracked files and found nothing. |

## Correction to a stored post-hoc result

The post-hoc frequency analysis ([`frequencies.py`](../../src/vmi/analysis/frequencies.py)) counts a frequency as built when its W_L Fourier norm is at least 0.25 of the network's largest. This is grokviz's `key_frequencies` rule.

When W_L = W_U·W_out is all zeros, the threshold is 0, so the rule kept all 56 frequencies. Four Qwen3.5-4B replacements on T0 have an all-zero W_L: E2, E3, E4 and W-freq, each with seed 0, in the ablation stage. Their records in `results/frequencies_round1.json` and `results/frequencies_round2.json` therefore listed all 56 frequencies, with a Jaccard overlap above zero with both the target's frequencies and the published ones. The README's agent table showed one of these runs as "all 56 (no frequency stands out)".

`frequencies.built_frequencies` now returns no frequencies for an all-zero W_L, and a test checks this on a zeroed network. After regenerating both rounds:

- only the four rows changed: no built frequencies, and Jaccard 0 against both sets;
- every other row is byte-identical, including the cross-graded HS values;
- no hypothesis verdict changed, and neither did any table in the paper, the summary or the round reports;
- the README agent table now reads "none (its W_L = W_U·W_out is all zeros)";
- the animation's Qwen frame says the same instead of showing an empty panel.
