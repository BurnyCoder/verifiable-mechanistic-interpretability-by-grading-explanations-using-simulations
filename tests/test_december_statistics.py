"""Reproduce the two archived rounds and reject incomplete or tampered inputs without running models."""

import json
import runpy

import pytest

from vmi.analysis import hypotheses as h
from vmi.analysis import predictions
from vmi.config import REPO_ROOT


@pytest.fixture(scope="module")
def independent():
    """Run the standalone raw-data calculation without invoking its file-writing entry point."""
    audit = runpy.run_path(str(REPO_ROOT / "scripts/december/statistics_replay.py"))
    data = audit["reconstruct"]()
    recorded = json.loads((h.RES / "december/statistics.json").read_bytes())
    assert data == recorded
    return data["rounds"]


@pytest.mark.parametrize("number", [1, 2])
def test_both_rounds_match_independent_replay(independent, number):
    """Every available target and endpoint is compared before display rounding."""
    replay = independent[str(number)]
    scored = h.evaluate(number)
    H = scored["hypotheses"]
    assert len(replay["run_ids"]) == scored["n_runs"]
    assert set(replay["run_ids"]) == {r["run_id"] for r in h.load_runs(number)}
    replications = {r["target_id"]: r for r in predictions.replication_rows(number)}
    assert set(replications) == set(replay["targets"])
    for name, target in replay["targets"].items():
        published = replications[name]
        for field, jt, corr, key in [
            ("hs", "jt_hs", "spearman_hs", "hs_test"),
            ("neg_kl", "jt_neg_kl", "spearman_neg_kl", "kl_test"),
        ]:
            actual = {**H["H1"][jt], **H["H1"][corr]} if name == "T0" else published[key]
            check = target["H1"][field]
            for value in ("J", "p", "rho"):
                assert actual[value] == pytest.approx(check[value], abs=1e-12)
            if number == 2:
                assert actual["ci"] == pytest.approx(check["ci"], abs=1e-12)
            else:
                assert actual["ci"] is None
        h3 = target["H3"]
        assert published["h3_interval"] == h3["interval"]
        assert published["h3_upper"] == h3["upper"]
        assert published["h3_full_available"] == (name not in {"T-new", "T-paper"})
        for level, effect in h3["differences"].items():
            assert published["h3_hs_differences"][level]["diff"] == pytest.approx(effect["diff"])
            if number == 2:
                assert published["h3_hs_differences"][level]["ci"] == pytest.approx(effect["ci"])
        if number == 2:
            contrast = target["H2"]["E3>W-freq"]
            assert published["h2_rank_biserial"] == pytest.approx(contrast["r_rb"])
            assert published["h2_ci"] == pytest.approx(contrast["ci"])
    main = replay["targets"]["T0"]
    for contrast, check in main["H2"].items():
        assert H["H2"]["verdicts_prereg"][contrast] == check["verdict"]
        if number == 2:
            assert H["H2"]["holm_p"][contrast] == pytest.approx(check["holm_p"])
            assert H["H2"]["effects"][contrast]["ci"] == pytest.approx(check["ci"])
    assert (H["H3"]["verdict"] == "supported") == main["H3"]["interval"]
    for level in ("E3", "E4"):
        assert H["H4"]["verdicts"][level] == replay["H4"]["retrains"][level]["verdict"]
        if number == 2:
            assert H["H4"]["holm_p"][level] == pytest.approx(replay["H4"]["retrains"][level]["holm_p"])
            assert H["H4"]["students"][level]["holm_p"] == pytest.approx(replay["H4"]["students"][level]["holm_p"])
    assert H["H4b"]["verdict"] == replay["H4b"]["verdict"]
    assert all(H[k]["verdict"].startswith(replay[k]["verdict"]) for k in ("H5", "H6"))
    assert H["H7"]["wilcoxon"]["p"] == pytest.approx(replay["H7"]["p"])
    assert H["H7"]["verdict"] == replay["H7"]["verdict"]
    assert {r["run_id"]: r["rho"] for r in H["H8"]["replacements"]} == pytest.approx(replay["H8"]["rho"])
    assert H["H8"]["historical"]["rho"] == pytest.approx(replay["H8"]["historical_rho"])


@pytest.mark.parametrize("alter", ["missing", "extra", "level", "effort", "identity", "nonfinite"])
def test_manifest_integrity(alter):
    runs = h.load_runs(2)
    row = next(r for r in runs if r["stage"] == "main")
    if alter == "missing":
        runs.remove(row)
    elif alter == "extra":
        runs.append(row)
    else:
        key, value = {"level": ("level", "E0"), "effort": ("effort", "high"),
                      "identity": ("run_id", "unlisted"), "nonfinite": ("kl_out", float("nan"))}[alter]
        row[key] = value
    with pytest.raises(ValueError):
        h.validate_cohort(runs, 2)


@pytest.mark.parametrize("file,damage", [
    ("wrong_targets_T0", lambda d: d["rows"].pop()),
    ("wrong_targets_T0", lambda d: d["rows"][0]["hs_wrong"].pop("T1")),
    ("wrong_targets_T0", lambda d: d["rows"][0].update(d=1.0)),
    ("wrong_targets_T0", lambda d: d["rows"].append(d["rows"][0])),
    ("trajectory_T0", lambda d: d["steps"].reverse()),
    ("trajectory_T0", lambda d: d["replacements"].pop()),
    ("trajectory_T0", lambda d: d["replacements"][0]["hs"].__setitem__(-1, 0.1)),
    ("trajectory_T0", lambda d: d["negative_controls"][0]["hs"].__setitem__(1, float("nan"))),
    ("trajectory_T0", lambda d: d["negative_controls"][0].update(level="E3")),
    ("trajectory_T0", lambda d: d["replacements"].append(d["negative_controls"][0])),
    ("trajectory_T0_superseded", lambda d: d.update(spearman_hs_vs_neglog_restricted_loss=1.0)),
    ("planted_calibration_T0", lambda d: d["rows"].pop()),
    ("planted_calibration_T0", lambda d: d["rows"][1].update(step=1)),
])
def test_invalid_panels_cannot_generate_a_verdict(file, damage, monkeypatch):
    """Modify a single in-memory JSON read. Original observation files stay untouched."""
    path = h.RES / "controls" / (file + ".json")
    read = type(path).read_text

    def altered(p, *args, **kwargs):
        raw = read(p, *args, **kwargs)
        if p == path:
            data = json.loads(raw)
            damage(data)
            return json.dumps(data)
        return raw

    monkeypatch.setattr(type(path), "read_text", altered)
    with pytest.raises(ValueError):
        h.evaluate(2)


def test_near_perfect_is_not_perfect():
    assert predictions.agreement_text(1) == "1.000"
    assert predictions.agreement_text(1 - 2 / (3 * 113**2)) == "0.999948"


def test_exhaustive_bootstrap_and_multiplicity_are_separate_sensitivities(independent):
    """The bootstrap takes three draws in each group. Run-level resampling cannot add new builds."""
    data = independent["2"]
    t0 = data["targets"]["T0"]
    assert t0["H1"]["hs"]["exhaustive_draws"] == 3**12
    assert t0["H2"]["E3>W-freq"]["exhaustive_draws"] == 3**6
    assert data["H7"]["p"] < 0.05 <= data["posthoc_holm_T0_primary"]["H7"]
    low, high = t0["H2"]["E4>W-scramble"]["posthoc_drop_one_diff_range"]
    assert low < 0 < high
