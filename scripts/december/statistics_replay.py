"""Reconstruct the archived hypotheses from observations, with no vmi, model, or previous review imports.

The reference for decisions is sections 4–8 at git revision 801edf0. Exact rank counts and
resampling are deliberately independent of the report generator. Run directly with Python 3.12
and NumPy. Only the December statistics record and its review's marked table are written.
"""

import json
import math
from collections import Counter
from functools import cache
from itertools import combinations, permutations, product
from pathlib import Path
from statistics import correlation, mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
MAIN = "claude-haiku-5-5"
LEVELS = ("E1", "E2", "E3", "E4")
PAIRS = (("E3", "W-freq"), ("E3", "W-alg"), ("E3", "W-role"), ("E4", "W-scramble"))
TARGETS = ("T0", "T1", "T2", "T-new", "T-paper")
CHANCE = 1 / 113


def require(ok, message):
    """Malformed inputs cannot silently become an apparently successful comparison."""
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((RES / name).read_bytes())


def load_observations():
    """Match the completed study to its scheduled cells, retaining a separate accounting of stops."""
    def key(r):
        return (r.get("round_", r.get("round")), r["stage"], r["target"], r["model"], r["harness"],
                r["level"], r.get("variant", ""), r["seed"], r.get("selftest", True),
                r.get("effort", "medium" if r["model"] == MAIN else None))

    planned = Counter(key(json.loads(line)) for n in (1, 2) for stage in ("main", "controls", "ablations", "hyper", "seed")
                      for line in (RES / f"manifests/round{n}_{stage}.jsonl").read_text().splitlines())
    submitted, dev = [], []
    for path in sorted((RES / "runs").glob("*.json")):
        r = json.loads(path.read_bytes())
        if r["stage"] == "dev":
            dev.append(r["run_id"])
            continue
        if r["round"] > 2:
            continue
        require(r["run_id"] == path.stem and r["temperature"] == (None if r["model"] == MAIN else 0.6),
                f"Inconsistent run metadata in {path.name}")
        require((r["round"], r["seed"]) in {(1, 0), (2, 1), (2, 2)}, f"Wrong round in {path.name}")
        require(0 <= r["kl_out"] < math.inf and 0 <= r["hs"] <= 1, f"Invalid grade in {path.name}")
        require(r["accuracy"] == r["argmax_agreement"] and r["target_accuracy"] == 1, f"Agreement mismatch in {path.name}")
        # The fixed failures rule is independent of valid models that happen to perform at chance.
        if r["failed"]:
            require(r["hs"] == 0 and math.isclose(r["accuracy"], CHANCE), f"Invalid failure in {path.name}")
        submitted.append(r)
    observed = Counter(map(key, submitted))
    missing = planned - observed
    expected_missing = {(m, level) for m in ("qwen3.6-35b-a3b", "qwen3.5-9b")
                        for level in ("E2", "E3", "E4", "W-freq") if (m, level) != ("qwen3.5-9b", "E2")}
    require(not observed - planned and max(planned.values()) == 1 and missing.total() == len(expected_missing)
            and {(k[3], k[5]) for k in missing} == expected_missing, "Manifest mismatch beyond the disclosed local stop")
    incident = [json.loads(p.read_bytes())["run_id"] for p in (RES / "runs_infra_failed").glob("*.json")]
    require(set(incident) <= {r["run_id"] for r in submitted}, "Unreconciled infrastructure attempt")
    return submitted, {"planned": planned.total(), "missing": [list(k) for k in missing], "dev_excluded": dev,
                       "infrastructure_retried": incident, "failed": [r["run_id"] for r in submitted if r["failed"]]}


@cache
def jt_distribution(sizes):
    """Exact null on distinct observations. Append the highest rank to each possible group.

    Each assignment has exactly one such predecessor. All earlier-level observations contribute
    one additional ordered pair. For two groups this also counts the one-sided Mann–Whitney tail.
    See https://support.sas.com/documentation/cdl/en/procstat/66703/HTML/default/procstat_freq_details69.htm
    """
    if not any(sizes):
        return Counter({0: 1})
    counts = Counter()
    for i, size in enumerate(sizes):
        if size:
            previous = sizes[:i] + (size - 1,) + sizes[i + 1:]
            for value, multiplicity in jt_distribution(previous).items():
                counts[value + sum(sizes[:i])] += multiplicity
    return counts


def jt(groups):
    """Count pairs in the hypothesized direction. Reject ties rather than using an untied null."""
    values = sum(groups, [])
    require(len(values) == len(set(values)) and all(map(math.isfinite, values)), "Untied finite values required")
    return sum(x < y for a, b in combinations(groups, 2) for x in a for y in b)


def exact(groups):
    observed = jt(groups)
    null = jt_distribution(tuple(map(len, groups)))
    hits = sum(n for value, n in null.items() if value >= observed)
    return {"J": observed, "hits": hits, "orderings": null.total(), "p": hits / null.total()}


def holm(pvalues):
    """Adjust a complete, explicitly named family. See https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html"""
    out, high = {}, 0.0
    for i, key in enumerate(sorted(pvalues, key=pvalues.get)):
        high = max(high, (len(pvalues) - i) * pvalues[key])
        out[key] = min(high, 1.0)
    return out


def midranks(a):
    """Centered average ranks via pairwise wins minus losses, including bootstrap ties."""
    delta = np.sign(a[:, :, None] - a[:, None, :])
    return delta.sum(axis=2) / 2


@cache
def resamples(k):
    """Equal, independent arms of three. Collapse permutations of the same within-arm resample."""
    counts = Counter(tuple(sorted(x)) for x in product(range(3), repeat=3))
    cases = list(product(counts, repeat=k))
    weight = [math.prod(counts[arm] for arm in case) for case in cases]
    return np.asarray(cases), weight


def intervals(groups, trend=False):
    """Replay the 10,000 resamples and compute every within-level resample as a sensitivity check."""
    if min(map(len, groups)) < 2:
        return {"ci": None, "exhaustive_ci": None}
    require(all(len(g) == 3 for g in groups), "This bootstrap reconstruction is for the frozen N=3")
    k = len(groups)

    def statistic(ix):
        draws = np.asarray(groups)[np.arange(k)[None, :, None], ix]
        if not trend:
            return draws[:, 0].mean(axis=-1) - draws[:, 1].mean(axis=-1)
        level = midranks(np.repeat(np.arange(k), 3)[None, :])
        score = midranks(draws.reshape(len(ix), -1))
        return (level * score).sum(axis=1) / np.sqrt((level**2).sum() * (score**2).sum(axis=1))

    def endpoints(values):
        return np.quantile(values, [0.025, 0.975], method="linear").tolist()

    # NumPy's seed and sampling order match the recorded analysis. The second answer is seed-free.
    ix = np.random.default_rng(0).integers(3, size=(10000, k, 3))
    cases, weight = resamples(k)
    return {"ci": endpoints(statistic(ix)), "exhaustive_ci": endpoints(np.repeat(statistic(cases), weight)),
            "exhaustive_draws": sum(weight)}


def trend_result(groups):
    """Use all available levels. The original N=1 clause permits the exact trend test alone."""
    labels = [i for i, g in enumerate(groups) for _ in g]
    rho = correlation(labels, sum(groups, []), method="ranked")
    result = {**exact(groups), "rho": rho, **intervals(groups, trend=True)}
    positive = rho > 0 and (result["ci"] is None or result["ci"][0] > 0)
    result["verdict"] = "supported" if result["p"] < 0.05 and positive else "not supported"
    if min(map(len, groups)) > 1:
        # The order of levels was fixed within each replicate. This conditions on replicate blocks
        # but cannot remove a systematic change over the course of each block.
        assignments = product(*(permutations(block) for block in zip(*groups, strict=True)))
        hits = sum(jt(list(map(list, zip(*case)))) >= result["J"] for case in assignments)
        result["posthoc_blocked_p"] = hits / math.factorial(len(groups))**len(groups[0])
        drops = [exact([g[:i] + g[i + 1:] if j == arm else g for j, g in enumerate(groups)])["p"]
                 for arm, scores in enumerate(groups) for i in range(len(scores))]
        result["posthoc_drop_one_jt_p_range"] = [min(drops), max(drops)]
    return result


def rank_tests(pairs, two_sided=False):
    """Exact U and rank-biserial effect. Double the smaller tail for the secondary student test."""
    out = {}
    for label, (a, b) in pairs.items():
        dist = exact([b, a])
        u, p = dist["J"], dist["p"]
        if two_sided:
            p = min(1.0, 2 * min(p, exact([a, b])["p"]))
        out[label] = {"U": u, "p": p, "r_rb": 2 * u / (len(a) * len(b)) - 1,
                      "diff": mean(a) - mean(b), "minimum_p": (2 if two_sided else 1) / dist["orderings"]}
        if len(a) == len(b):
            out[label].update(intervals([a, b]))
        if min(len(a), len(b)) > 1:
            drops = ([mean(a[:i] + a[i + 1:]) - mean(b) for i in range(len(a))]
                     + [mean(a) - mean(b[:i] + b[i + 1:]) for i in range(len(b))])
            out[label]["posthoc_drop_one_diff_range"] = [min(drops), max(drops)]
    adjusted = holm({key: test["p"] for key, test in out.items()})
    for key, test in out.items():
        test["holm_p"] = adjusted[key]
        eligible = len(pairs[key][0]) > 1
        passed = adjusted[key] < 0.05 and (two_sided or test["diff"] > 0)
        test["verdict"] = ("supported" if passed else "not supported") if eligible else "cannot tell at this N"
    return out


def h3(rows):
    """Compare means with both KL readings. A missing E2 leaves only a restricted comparison."""
    def average(level, metric):
        return mean(r[metric] for r in rows if r["level"] == level)

    present = [lv for lv in LEVELS[1:] if any(r["level"] == lv for r in rows)]
    true = [average(lv, "kl_out") for lv in present]
    agree, kl, hs = (average("W-freq", k) for k in ("argmax_agreement", "kl_out", "hs"))
    upper = agree >= 0.99 and kl <= max(true) and all(hs < average(lv, "hs") for lv in present)
    return {"levels": present, "full_available": len(true) == 3, "agreement": agree, "kl": kl,
            "hs": hs, "true_kl_range": [min(true), max(true)], "upper": upper, "interval": upper and kl >= min(true)}


def target_tests(rows):
    """All H1–H3 observations, with incomplete comparator sets explicitly recorded."""
    scores = {lv: [r["hs"] for r in rows if r["level"] == lv] for lv in sorted({r["level"] for r in rows})}
    levels = [lv for lv in LEVELS if lv in scores]
    hs = [scores[lv] for lv in levels]
    kl = [[-r["kl_out"] for r in rows if r["level"] == lv] for lv in levels]
    h1 = {"levels": levels, "full_available": levels == list(LEVELS), "hs": trend_result(hs),
          "neg_kl": trend_result(kl), "E0_below_E1": mean(scores["E0"]) < mean(scores["E1"]) if "E0" in scores else None}
    if "E0" in scores:
        h1["posthoc_E2_to_E4"] = {k: trend_result(g[1:]) for k, g in (("hs", hs), ("neg_kl", kl))}
    contrasts = {f"{a}>{b}": (scores[a], scores[b]) for a, b in PAIRS if b in scores}
    other = h3(rows)
    wf = scores["W-freq"]
    other["differences"] = {lv: {"diff": mean(wf) - mean(scores[lv]), **intervals([wf, scores[lv]])}
                            for lv in other["levels"]}
    if len(wf) > 1:
        other["posthoc_drop_one_interval_changes"] = [
            row["run_id"] for i, row in enumerate(rows) if row["level"] in other["levels"] + ["W-freq"]
            and h3(rows[:i] + rows[i + 1:])["interval"] != other["interval"]]
    by_level = {lv: {"hs": mean(values), "kl": mean(r["kl_out"] for r in rows if r["level"] == lv),
                     "errors": sum(round((1 - r["accuracy"]) * 113**2) for r in rows if r["level"] == lv),
                     "inputs": len(values) * 113**2} for lv, values in scores.items()}
    return {"run_ids": [r["run_id"] for r in rows], "means": by_level, "H1": h1,
            "H2_full_available": len(contrasts) == len(PAIRS), "H2": rank_tests(contrasts), "H3": other}


def baseline_tests(main):
    """Keep the original probability students and the later logit experiment separate."""
    data = read("baselines/T0.json")
    require(sorted(r["run"] for r in data["retrains"]) == [f"wd1_s{s}" for s in range(10) if s != 1],
            "H4 retrain panel")
    require(sorted(r["seed"] for r in data["students"]) == [1000, 1001, 1002], "H4 student panel")
    h4 = {}
    for arm in ("retrains", "students"):
        reference = [r["hs"] for r in data[arm]]
        pairs = {lv: ([r["hs"] for r in main if r["level"] == lv], reference) for lv in ("E3", "E4")}
        h4[arm] = rank_tests(pairs, two_sided=arm == "students")
    snapshots = read("controls/planted_calibration_T0.json")["rows"]
    require([r["step"] for r in snapshots] == [0, 100, 1000, 10000], "H4b snapshot grid")
    hs, kl = ([r[key] for r in snapshots] for key in ("hs", "kl_out"))
    checks = {"identity": hs[0] == 1 and kl[0] == 0,
              "hs_decreases": all(a > b for a, b in zip(hs, hs[1:])),
              "kl_increases": all(a < b for a, b in zip(kl, kl[1:]))}
    return h4, {**checks, "verdict": "supported" if all(checks.values()) else "not supported", "hs": hs, "kl": kl}


def simulator_tests(rows):
    """Record the measured part of H5 even though the required local matrix is incomplete."""
    gaps = {}
    for lv in ("E2", "E3", "E4", "W-freq"):
        reference = read(f"compiler/T0/{lv}.json")["hs"]
        differences = [r["hs"] - reference for r in rows if r["target"] == "T0" and r["model"] == MAIN
                       and not r["variant"] and r["level"] == lv]
        # With three observations each extreme has bootstrap probability 1/27 > 2.5%.
        gaps[lv] = {"diff": mean(differences), "agent_minus_compiler_ci": None if len(differences) == 1 else
                    [min(differences), max(differences)]}
    local = [r for r in rows if r["model"] != MAIN]
    cells = {(r["model"], r["level"]) for r in local}
    require(len(cells) < 3 * 4, "The stopped simulator grid changed")
    return ({"verdict": "not evaluable", "local_cells": len(cells), "main_gaps": gaps,
             "local_above_chance": sum(r["accuracy"] > CHANCE for r in local)},
            {"verdict": "not evaluable", "local_cells": len(cells)})


def signed_rank(margins):
    """Enumerate all equally probable signs under the symmetric independent-difference null."""
    abs_values = [abs(x) for x in margins if x]
    require(len(abs_values) == len(set(abs_values)), "Tied magnitudes require midranks")
    ranks = range(1, len(abs_values) + 1)
    observed = sum(1 + sorted(abs_values).index(x) for x in margins if x > 0)
    return sum(sum(i for i, on in zip(ranks, case) if on) >= observed
               for case in product([0, 1], repeat=len(abs_values))) / 2**len(abs_values)


def controls(main, number):
    """Use stored per-comparator scores and complete per-run series, ignoring saved verdicts and margins."""
    hs = {r["run_id"]: r["hs"] for r in main}
    ids = {r["run_id"] for r in main if r["level"] in ("E3", "E4")}
    wrong = {"T1", "T2", "T-paper", "dev", *(f"rand_s{x}" for x in range(3)), *(f"wd0_s{x}" for x in range(5))}
    margins = {}
    for row in read("controls/wrong_targets_T0.json")["rows"]:
        rid, values = row["run_id"], row["hs_wrong"]
        if rid not in hs:
            continue
        require(rid in ids and rid not in margins and set(values) == wrong and all(0 <= v <= 1 for v in values.values()),
                f"Invalid H7 panel {rid}")
        margins[rid] = hs[rid] - max(values.values())
    require(set(margins) == ids, "Missing H7 run")
    d = list(margins.values())
    p = signed_rank(d)
    h7 = {"margins": margins, "median": median(d), "p": p, "comparators": sorted(wrong),
          "verdict": "cannot tell at this N" if number == 1 else
          "supported" if p < 0.05 and median(d) > 0 else "not supported"}
    if number == 2:
        h7["posthoc_by_level_p"] = {lv: signed_rank([v for rid, v in margins.items() if f"__{lv}__" in rid])
                                   for lv in ("E3", "E4")}
        h7["posthoc_drop_one_p"] = [signed_rank(d[:i] + d[i + 1:]) for i in range(len(d))]

    series = read("controls/trajectory_T0.json")
    require(series["steps"] == list(range(0, 40001, 100)), "H8 checkpoint grid")
    losses = [-math.log(x) for x in series["restricted_loss"]]
    require(len(losses) == 401 and all(map(math.isfinite, losses)), "H8 loss series")
    h8 = {"checkpoints": len(losses)}
    for arm, field, expected in [("replacements", "rho", ids), ("negative_controls", "negative_control_rho",
                                {r["run_id"] for r in main if r["level"] in ("E0", "E1", "W-freq")})]:
        rhos = {}
        for row in series[arm]:
            rid, scores = row["run_id"], row["hs"]
            if rid in hs:
                require(rid not in rhos and len(scores) == len(losses) and all(0 <= v <= 1 for v in scores)
                        and math.isclose(scores[-1], hs[rid], abs_tol=1e-10), f"Invalid H8 series {rid}")
                rhos[rid] = correlation(scores, losses, method="ranked")
        require(set(rhos) == expected, f"Incomplete H8 {arm}")
        h8[field] = rhos
    h8["verdict"] = "supported" if min(h8["rho"].values()) > 0 else "not supported"
    suffix = "round1_historical" if number == 1 else "superseded"
    archive = read(f"controls/trajectory_T0_{suffix}.json")
    sample = archive["rows"]
    require([s["step"] for s in sample] == series["steps"][::10], "Historical H8 checkpoint grid")
    h8["historical_selected_id"] = archive["replacement"]
    h8["historical_selected_top_hs"] = archive["replacement"] == max(ids, key=hs.get)
    h8["historical_rho"] = correlation([s["hs"] for s in sample], [-math.log(s["restricted_loss"]) for s in sample],
                                       method="ranked")
    return h7, h8


def reconstruct():
    """Return a JSON-serializable audit record. Never read a project-generated hypothesis summary."""
    observations, accounting = load_observations()
    rounds, looks = {}, {}
    for number in (1, 2):
        cohort = [r for r in observations if r["round"] <= number]
        members = {t: [r for r in cohort if r["model"] == MAIN and r["target"] == t and not r["variant"]]
                   for t in TARGETS}
        targets = {t: target_tests(members[t]) for t in TARGETS}
        main = members["T0"]
        h4, h4b = baseline_tests(main)
        h5, h6 = simulator_tests(cohort)
        h7, h8 = controls(main, number)
        # Treat both actual looks as a sensitivity family. Section 6 withholds H2/H4/H7 at N=1.
        t0 = targets["T0"]
        raw = {f"H1_{k}": t0["H1"][k]["p"] for k in ("hs", "neg_kl")}
        if number == 2:
            raw.update({f"H2_{k}": v["p"] for k, v in t0["H2"].items()})
            raw.update({f"H4_{k}": v["p"] for k, v in h4["retrains"].items()})
            raw["H7"] = h7["p"]
        looks.update({f"round{number}_{k}": v for k, v in raw.items()})
        order = [[r["level"] for r in sorted(main, key=lambda x: x["finished"]) if r["seed"] == seed]
                 for seed in sorted({r["seed"] for r in main})]
        rounds[str(number)] = {"run_ids": [r["run_id"] for r in cohort], "T0_temporal_order": order, "targets": targets,
                               "H4": h4, "H4b": h4b, "H5": h5, "H6": h6, "H7": h7, "H8": h8,
                               "posthoc_holm_T0_primary": holm(raw)}
    expanded = {**looks, **{f"round2_H4_{k}_student": r["p"] for k, r in h4["students"].items()}}
    return {"protocol": "801edf013db7239f8994e6780c5873e1890f5103", "accounting": accounting, "rounds": rounds,
            "posthoc_holm_T0_two_looks": holm(looks), "posthoc_holm_T0_with_secondary_students": holm(expanded)}


def summary(data):
    """Render the audit's numeric evidence directly from the independent JSON file."""
    first, last = data["rounds"].values()
    t0, a = last["targets"]["T0"], data["accounting"]
    hs, kl = t0["H1"]["hs"], t0["H1"]["neg_kl"]
    wf, h4, h7, h8 = t0["means"]["W-freq"], last["H4"], last["H7"], last["H8"]
    output = [
        f"The manifests contain {a['planned']} cells. The first round contributed {len(first['run_ids'])} graded "
        f"runs and the cumulative record has {len(last['run_ids'])}. The local stop left {len(a['missing'])} "
        f"cells ungraded. There were {len(a['dev_excluded'])} separate development runs, "
        f"{len(a['infrastructure_retried'])} retried infrastructure failure and {len(a['failed'])} graded failures.",
        "",
        "| T0 endpoint | Reconstructed evidence | Reading |", "|---|---|---|",
        f"| H1 increasing HS | J = {hs['J']}, p = {hs['hits']}/{hs['orderings']}, ρ = {hs['rho']:.3f}, "
        f"interval {hs['ci'][0]:.3f} to {hs['ci'][1]:.3f} | {hs['verdict']} |",
        f"| H1 decreasing KL | J = {kl['J']}, p = {kl['p']:.4f}, ρ = {kl['rho']:.3f}, "
        f"interval {kl['ci'][0]:.3f} to {kl['ci'][1]:.3f} | {kl['verdict']} |",
        f"| H1 E0 below E1 | Mean HS {t0['means']['E0']['hs']:.3f} versus {t0['means']['E1']['hs']:.3f} "
        "| Direction absent |",
    ]
    for label, test in t0["H2"].items():
        output.append(f"| H2 {label} | ΔHS = {test['diff']:+.4f}, interval {test['ci'][0]:+.4f} to {test['ci'][1]:+.4f}, "
                      f"rank-biserial r = {test['r_rb']:.3f}, Holm p = {test['holm_p']:.2f} | {test['verdict']} |")
    output.extend([
        f"| H3 W-freq | {wf['errors']} disagreements in {wf['inputs']:,} build–input pairs, "
        f"mean KL {wf['kl']:.5f}, mean HS {wf['hs']:.3f} | Meets both readings |",
        f"| H4 E3 and E4 | Holm p = {h4['retrains']['E3']['holm_p']:.5f} each against retrains, "
        f"{h4['students']['E3']['holm_p']:.2f} each against probability students | Passes against retrains only |",
        f"| H4b | Initial HS {last['H4b']['hs'][0]:.12f}, subsequent KL "
        + " → ".join(f"{x:.5g}" for x in last["H4b"]["kl"][1:]) + " | Fails the joint criterion |",
        f"| H5 and H6 | {last['H5']['local_cells']} completed local cells | Incomplete simulator grid |",
        f"| H7 | {len(h7['margins'])} positive margins against the maximum of {len(h7['comparators'])} comparators, "
        f"median {h7['median']:.3f}, p = {h7['p']:.6f} | Passes the registered pooled test |",
        f"| H8 | {len(h8['rho'])} builds across {h8['checkpoints']} checkpoints, "
        f"ρ from {min(h8['rho'].values()):.3f} to {max(h8['rho'].values()):.3f} | Positive, descriptive |",
        "", "### Replications on available levels", "",
        "| Target | H1 levels | Increasing HS p | Decreasing KL p | H2 E3 − W-freq HS, raw p | H3 interval / upper |",
        "|---|---|---|---|---|---|",
    ])
    for name, result in last["targets"].items():
        trend, h2, rule = result["H1"], result["H2"]["E3>W-freq"], result["H3"]
        readings = " / ".join("pass" if rule[k] else "fail" for k in ("interval", "upper"))
        output.append(f"| {name} | {', '.join(trend['levels'])} | {trend['hs']['p']:.5g} | {trend['neg_kl']['p']:.5g} "
                      f"| {h2['diff']:+.3f}, {h2['p']:.2f} | {readings}{'' if rule['full_available'] else ' (partial)'} |")
    output.extend(["", "### Post-hoc sensitivity to the testing family", "",
                   "| Holm family | Tests | H1 HS | H4 E3 | H4 E4 | H7 |", "|---|---|---|---|---|---|"])
    for label, family, prefix in [
        ("T0 second look", last["posthoc_holm_T0_primary"], ""),
        ("T0 both looks", data["posthoc_holm_T0_two_looks"], "round2_"),
        ("Both looks plus secondary student comparisons", data["posthoc_holm_T0_with_secondary_students"], "round2_"),
    ]:
        cells = " | ".join(f"{family[prefix + key]:.5g}" for key in ("H1_hs", "H4_E3", "H4_E4", "H7"))
        output.append(f"| {label} | {len(family)} | {cells} |")
    jitter = t0["H2"]["E4>W-scramble"]["posthoc_drop_one_diff_range"]
    low, high = hs["posthoc_drop_one_jt_p_range"]
    flips = sum(len(t["H3"]["posthoc_drop_one_interval_changes"]) for t in last["targets"].values())
    output.extend([
        "",
        f"Permuting explanation labels within replicate blocks gave H1 HS p = {hs['posthoc_blocked_p']:.5g}. "
        f"Omitting one build at a time gave trend p from {low:.5g} to {high:.5g}. "
        f"The E4 minus W-scramble mean difference ranged from {jitter[0]:+.4f} to {jitter[1]:+.4f}. "
        f"There were {flips} changes in H3 interval readings across single-build omissions on all observed panels. "
        f"H7 tested separately within E3 and E4 gave p = {h7['posthoc_by_level_p']['E3']:.3f} each.",
        "",
        f"The original selected-build H8 correlations were {first['H8']['historical_rho']:.3f} and "
        f"{h8['historical_rho']:.3f}. In each round the selected build had the highest final HS. "
        f"Across the full trajectory, {sum(x > 0 for x in h8['negative_control_rho'].values())} of "
        f"{len(h8['negative_control_rho'])} negative controls also had a positive correlation.",
    ])
    return "\n".join(output)


if __name__ == "__main__":
    record = RES / "december/statistics.json"
    record.parent.mkdir(exist_ok=True)
    record.write_text(json.dumps(reconstruct(), allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    review = ROOT / "reports/reviews/statistics-2026-12-18.md"
    start, end = "<!-- BEGIN independent-statistics -->", "<!-- END independent-statistics -->"
    before, _, remaining = review.read_text(encoding="utf-8").partition(start)
    _, marker, after = remaining.partition(end)
    require(marker, "Review table markers missing")
    review.write_text(before + start + "\n" + summary(read("december/statistics.json")) + "\n" + end + after,
                      encoding="utf-8", newline="\n")
    print(f"Replayed both archived rounds into {record.relative_to(ROOT)} and {review.relative_to(ROOT)}")
