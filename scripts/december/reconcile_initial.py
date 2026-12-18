"""Recover the three initial proxy settlements from Claude Code's final per-model accounting.

Run once, only on the original raw logs. Never infer zero cost from missing usage.
"""
import json
import math
from pathlib import Path

from vmi.simulator.anthropic_proxy import price
from vmi.simulator.reservations import settle


def recover(rid, ticket, path):
    logs = Path("runs/paired") / rid / f"{rid}-a1/logs"
    proxy = (logs/"proxy.log").read_text()
    events = [json.loads(line) for line in (logs/"events.ndjson").read_text(encoding="utf-8").splitlines()]
    result = events[-1]
    model = "claude-haiku-5-5"
    ids = {e["message"]["id"] for e in events if e["type"]=="assistant" and e["message"]["model"]==model}
    if not (proxy.count(" 200 -") == len(ids) == 1 and "multiple values for keyword argument 'time'" in proxy
            and result["type"] == "result" and list(result["modelUsage"]) == [model]):
        raise ValueError("ambiguous response count")
    m = result["modelUsage"][model]
    usage = dict(input_tokens=m["inputTokens"], output_tokens=m["outputTokens"],
                 cache_creation_input_tokens=m["cacheCreationInputTokens"],
                 cache_read_input_tokens=m["cacheReadInputTokens"],
                 cache_creation=dict(ephemeral_1h_input_tokens=m["cacheCreationEphemeral1hInputTokens"],
                                     ephemeral_5m_input_tokens=m["cacheCreationEphemeral5mInputTokens"]))
    cost = price(model, usage)
    if not (m["costBasis"] == "list" and m["provider"] == "firstParty"
            and math.isclose(cost, m["costUSD"]) and math.isclose(cost, result["total_cost_usd"])):
        raise ValueError("charge mismatch")
    settle(dict(run_id=rid, ledger=path), ticket,
           dict(status=200, model=model, usage=usage, cost_usd=cost, source="Claude Code result.modelUsage"))


if __name__ == "__main__":
    path = Path("results/paired/charges.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if {r["run_id"] for r in rows} != {"pair001","pair003","pair005"} or len(rows) != 3:
        raise ValueError("only valid before first reconciliation")
    for row in rows:
        recover(row["run_id"], row["ticket"], path)
