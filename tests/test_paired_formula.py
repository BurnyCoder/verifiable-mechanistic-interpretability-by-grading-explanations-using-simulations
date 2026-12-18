"""Synthetic logit surfaces only. No submitted model or result files."""

from hashlib import sha256
import json
import math

import pytest
import torch

from scripts.december import paired_formula
from scripts.december.paired_formula import compare, equations, summarize


def test_amplitudes_use_rounded_prompt_even_for_empty_cluster(tmp_path, monkeypatch):
    monkeypatch.setattr(paired_formula, "ROOT", tmp_path)
    prompts, specs = tmp_path/"reports/paired", tmp_path/"results/explanations/T0/E3"
    prompts.mkdir(parents=True)
    specs.mkdir(parents=True)
    spec = dict(mlp_freqs=[3], logit_amplitudes={"3":1.23456789}, neuron_clusters={"3":0})
    (specs/"spec.json").write_text(json.dumps(spec))
    text = "k   A   count\n 3  1.23457  0\n\n"
    hashes = {}
    for key in ("T0-clock", "T0-pizza"):
        (prompts/f"{key}.md").write_text(text)
        hashes[key] = dict(sha256=sha256(text.encode()).hexdigest())
    (prompts/"matching.json").write_text(json.dumps(hashes))
    assert paired_formula.prompt_amplitudes("T0") == {3:1.23457}
    spec["logit_amplitudes"]["3"] = 1.23455
    (specs/"spec.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        paired_formula.prompt_amplitudes("T0")


@pytest.mark.parametrize("arm", ["clock","pizza"])
def test_equations_and_row_offsets(arm):
    p, amplitudes = 7, {1:2.5, 3:.62}
    ideal = equations(amplitudes, "cpu", p)
    for a in range(p):
        for b in range(p):
            for c in range(p):
                result = 0.
                for k, amplitude in amplitudes.items():
                    w = math.tau*k/p
                    x, y = w*a, w*b
                    factor = 1. if arm=="clock" else abs(math.cos((x-y)/2))
                    result += amplitude*factor*math.cos(x+y-w*c)
                assert ideal[arm][p*a+b,c].item() == pytest.approx(result, abs=1e-13)
    shifts = torch.arange(p*p, dtype=torch.float64)[:,None]
    score = compare(3.*ideal[arm]+shifts, ideal)
    assert score["closer"] == arm
    assert score[arm] == pytest.approx(dict(scale=3., raw_fvu=4/9, calibrated_fvu=0., cosine=1.), abs=1e-13)


def test_undefined_and_nonnegative_constraint():
    ideal = equations({1:2.}, "cpu", 5)
    zero = compare(torch.zeros_like(ideal["clock"]), ideal)
    assert zero == compare(torch.full_like(ideal["pizza"], .1), ideal)
    assert zero["closer"]=="undefined" and zero["pizza"]["raw_fvu"] is None
    inverse = compare(-ideal["clock"], ideal)
    assert inverse["closer"]=="tie"
    assert inverse["clock"] == pytest.approx(dict(scale=0., raw_fvu=4., calibrated_fvu=1., cosine=-1.))
    stats = summarize([dict(zero,failed=True),dict(inverse,failed=False)])
    assert stats["n"]==2 and stats["undefined"]==stats["failed"]==1
    assert stats["means"]["clock"]["cosine"]==pytest.approx(-1.)
