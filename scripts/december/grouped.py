"""Post-hoc sensitivity to holding out both orders of each unordered operand pair."""
import json
from .statistics_replay import RES, load_observations, read, require, rank_tests, target_tests


def regroup(rows):
    """Keep the original group membership, KL and task outcomes. Substitute only held-out HS."""
    records, _ = load_observations()
    primary = read("december/statistics.json")["rounds"]["2"]["targets"]["T0"]["run_ids"]
    original = {x["run_id"]:x for x in records}
    expected = {"agent": primary, "student_kl": [f"student_T0_s{i}" for i in range(1000,1003)],
                "retrain": [f"wd1_s{i}" for i in range(10) if i!=1]}
    values = {}
    for kind, keys in expected.items():
        subset = [r for r in rows if r["target"]=="T0" and r["kind"]==kind
                  and (kind!="agent" or r["name"] in primary)]
        require(sorted(r["name"] for r in subset)==sorted(keys), f"grouped {kind} panel")
        values[kind] = {r["name"]:r["unordered_hs"] for r in subset}
        require(all(0<=v<=1 for v in values[kind].values()),"invalid grouped HS")
    main = [dict(original[k],hs=values["agent"][k]) for k in primary]
    comparisons = {}
    for ref in ("retrain","student_kl"):
        pairs = {lv:([x["hs"] for x in main if x["level"]==lv],list(values[ref].values()))
                 for lv in ("E3","E4")}
        comparisons[ref] = rank_tests(pairs,two_sided=ref=="student_kl")
    return dict(target=target_tests(main), H4=comparisons,
                max_change=max(abs(original[k]["hs"]-v) for k,v in values["agent"].items()))


def summary():
    """State the evidence for the alternate split without promoting it to a new primary test."""
    x = read("december/grouped.json")
    t, b = x["target"], x["H4"]
    h = t["H1"]["hs"]
    return (f"Grouping both orders of each operand pair in one alignment fold moved individual "
            f"T0 HS scores by at most {x['max_change']:.4f} across {len(t['run_ids'])} main and control builds. "
            f"The grouped HS trend had J = {h['J']} and p = {h['p']:.4g}. "
            f"E0 still exceeded E1 ({t['means']['E0']['hs']:.3f} versus {t['means']['E1']['hs']:.3f}). "
            f"The smallest adjusted H2 p was {min(r['holm_p'] for r in t['H2'].values()):.3g}. "
            f"For E3 and E4 the largest adjusted p against retrains was "
            f"{max(r['holm_p'] for r in b['retrain'].values()):.4g} and the smallest against probability students "
            f"was {min(r['holm_p'] for r in b['student_kl'].values()):.3g}. "
            "These post-hoc checks change the alignment folds only. Agents could still use all task labels.")


if __name__=="__main__":
    result = regroup(read("december/numeric_panel.json")["rows"])
    (RES/"december/grouped.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n", newline="\n")
    print(summary())
