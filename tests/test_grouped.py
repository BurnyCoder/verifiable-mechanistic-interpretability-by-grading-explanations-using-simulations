"""A grouped sensitivity must cover the same primary arms and comparison panel."""
import pytest

from scripts.december.grouped import regroup
from scripts.december.statistics_replay import read


def test_rejects_lost_or_duplicated_comparators():
    panel = read("december/numeric_panel.json")["rows"]
    ref = next(x for x in panel if x["kind"] == "student_kl")
    for broken in (panel+[ref], [x for x in panel if x != ref]):
        with pytest.raises(ValueError, match="panel"):
            regroup(broken)


def test_changes_only_the_alignment_split():
    base = read("december/statistics.json")["rounds"]["2"]["targets"]["T0"]
    result = regroup(read("december/numeric_panel.json")["rows"])
    assert base["run_ids"] == result["target"]["run_ids"]
    assert base["H1"]["neg_kl"] == result["target"]["H1"]["neg_kl"]
    assert result["target"]["means"]["E1"]["hs"] < base["means"]["E1"]["hs"]
