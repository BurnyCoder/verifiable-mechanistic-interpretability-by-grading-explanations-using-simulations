"""Model-free checks on the compiler input contrast, including tampered rendered files."""

import copy
import runpy

import pytest

from vmi.config import REPO_ROOT


@pytest.fixture(scope="module")
def precision():
    return runpy.run_path(str(REPO_ROOT / "scripts/december/compiler_precision.py"))


@pytest.fixture(scope="module")
def archive(precision):
    return precision["frozen_inputs"]()


def test_parses_all_registered_inputs_without_touching_originals(precision, archive):
    assert set(archive) == {(t, l) for t in ("T0", "T1", "T2", "T-paper", "T-new") for l in ("E3", "E4")}
    for (target, level), (spec, prose, csv_text, grade) in archive.items():
        original = copy.deepcopy(spec)
        visible = precision["visible_spec"](spec, prose, csv_text)
        assert spec == original and 0 <= grade["hs"] <= 1
        assert visible["embed_freqs"] == visible["mlp_freqs"] == spec["embed_freqs"]
        assert visible["logit_amplitudes"] == {k: float(f"{x:.3g}") for k, x in spec["logit_amplitudes"].items()}
        assert "loss_all_inputs" not in visible
        for source, head in zip(spec["heads"], visible["heads"], strict=True):
            assert head == {"freq": source["freq"], "alpha": float(f"{source['alpha']:.3g}"),
                            "beta": float(f"{source['beta']:.3g}")}
        if level == "E3":
            assert visible["neuron_clusters"] == spec["neuron_clusters"]
            assert "neurons" not in visible
        else:
            assert "neuron_clusters" not in visible
            for source, row in zip(spec["neurons"], visible["neurons"], strict=True):
                assert set(row) == set(source) - {"out_amp", "out_phase", "out_fit_fve", "pre_fit_fve"}
                assert row["neuron"] == source["neuron"] and row["freq"] == source["freq"]
                for key in set(row) - {"neuron", "freq"}:
                    assert row[key] == float(f"{source[key]:.4g}")
            ignored = precision["constant_rows"](visible)
            assert ignored == ([99, 171, 199, 209, 237, 349] if target == "T1" else [])


@pytest.mark.parametrize("damage", ["missing", "duplicate", "wrong coefficient", "wrong prompt"])
def test_rejects_mixed_or_damaged_inputs(precision, archive, damage):
    spec, prose, table, _ = archive["T0", "E4"]
    if damage == "missing":
        table = ""
    elif damage == "duplicate":
        table += table.splitlines()[1] + "\n"
    elif damage == "wrong coefficient":
        prose = prose.replace("-0.181 |", "-0.18 |", 1)
    else:
        prose = archive["T1", "E4"][1]
    with pytest.raises(ValueError):
        precision["visible_spec"](spec, prose, table)


def test_ignored_values_never_pass_to_compiler(precision, archive):
    spec = copy.deepcopy(archive["T0", "E4"][0])
    expected = precision["consumed"](spec)
    del spec["neuron_clusters"], spec["loss_all_inputs"], spec["readoff"]
    spec["neurons"][0]["out_amp"] *= 1e4
    spec["heads"][0]["linear_beta0"] = -1
    assert precision["consumed"](spec) == expected
