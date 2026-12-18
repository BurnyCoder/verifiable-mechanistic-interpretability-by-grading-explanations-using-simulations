"""Check numerical reporting against designed synthetic assignments only."""
from vmi.paired.design import schedule, TARGETS
from vmi.paired.decision import outcomes
from scripts.december.paired_publication import verdict, chart_data, describe, figure


def test_decision_is_distinct_from_the_manipulation(tmp_path):
    assert verdict(dict(supported=False,delta=.035))=="inconclusive"
    assert verdict(dict(supported=False,delta=0))=="nonpositive"
    data = [dict(x, failed=False, hs=.7 if x["arm"]=="clock" else .4,kl_out=.1, accuracy=1.,
                 matched_neuron_corr=.8,centred_logit_fvu=.1,diagnostics={"distance_irrelevance":.32})
            for x in schedule()]
    outcomes_by_target = outcomes(data,dict.fromkeys(TARGETS,True))
    assert all(verdict(v)=="supported" and not v["manipulation_passed"] for v in outcomes_by_target.values())
    plot = chart_data(outcomes_by_target,data)
    assert len(plot["T1"]["pairs"])==40
    assert plot["T1"]["pairs"][0]["pizza"]["id"]=="pair001"
    assert "+0.3000" in describe(outcomes_by_target)
    assert "0.00001" in describe(outcomes_by_target)
    figure(plot,tmp_path)
    assert (tmp_path/"paired-differences.png").read_bytes().startswith(b"\x89PNG")
