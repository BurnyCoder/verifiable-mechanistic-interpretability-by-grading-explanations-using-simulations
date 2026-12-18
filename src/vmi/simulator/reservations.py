"""Crash-safe prepayment accounting, shared across the paired study's WSL proxies.

At https://platform.claude.com/docs/en/about-claude/pricing the most expensive
Haiku 5.5 input is a 1 h long-context cache write ($1 per million). At most
2**20 inputs plus 2**17 outputs ($2.50 per million) cost under $1.38.
Reserve $1.50 for each standard, global Messages request. No server tools.
"""
import contextlib
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid

HOLD = 1_500_000  # integer microdollars, every settlement rounded up
LOCK = threading.Lock()


@contextlib.contextmanager
def _journal(path):
    """Serialize threads and separate WSL proxies on one append-only ledger."""
    with LOCK, open(path, "a+", encoding="utf-8", newline="\n") as f:
        if os.name == "posix":  # actual proxy runs on Linux under WSL
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        yield f
        f.flush()
        os.fsync(f.fileno())


def _read(lines):
    holds, payments = {}, {}
    for line in lines:
        r = json.loads(line)
        key = r["ticket"]
        if r["event"] == "reserve":
            if key in holds or key in payments:
                raise ValueError("duplicate reservation")
            holds[key] = (r["run_id"], r["amount"])
        elif r["event"] == "settle" and holds.pop(key)[0] == r["run_id"] and 0 <= r["amount"] <= HOLD:
            payments[key] = (r["run_id"], r["amount"])
        else:
            raise ValueError("invalid accounting row")
    return holds, payments


def balance(path, run=None):
    """Read-only monitor. An unconfirmed request always counts at full exposure."""
    with _journal(path) as f:
        holds, paid = _read(f)
    def total(items):
        return sum(n for rid, n in items.values() if run is None or rid == run) / 1e6
    return dict(held=total(holds), spent=total(paid), requests=len(paid), pending=len(holds))


def _event(f, cfg, key, kind, amount, **details):
    row = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), run_id=cfg["run_id"],
               ticket=key, event=kind, amount=amount, **details)
    f.write(json.dumps(row) + "\n")


def reserve(cfg):
    """Write and fsync a hold before sending even the first byte upstream."""
    with _journal(cfg["ledger"]) as f:
        held, spent = _read(f)
        rows = list(held.values()) + list(spent.values())
        for run, cap in [(None, min(10, cfg["cap_usd"])), (cfg["run_id"], min(2, cfg["run_cap_usd"]))]:
            exposure = sum(n for rid, n in rows if run is None or rid == run)
            if exposure + HOLD > math.floor(cap * 1e6):
                return None
        ticket = uuid.uuid4().hex
        _event(f, cfg, ticket, "reserve", HOLD)
    return ticket


def settle(cfg, key, row):
    """Leave uncertain charges reserved. Use cumulative final stream usage only."""
    amount = math.ceil(row["cost_usd"] * 1e6)
    if not 0 <= amount <= HOLD:
        raise ValueError("invalid charge")
    with _journal(cfg["ledger"]) as f:
        held, _ = _read(f)
        if held.get(key) != (cfg["run_id"], HOLD):
            raise ValueError("unknown or previously settled request")
        if row.get("run_id", cfg["run_id"]) != cfg["run_id"]:
            raise ValueError("payment for another session")
        # Journal supplies UTC timestamp and identity. Legacy proxy rows also carry these fields.
        details = {k: v for k, v in row.items() if k not in ("run_id", "time")}
        _event(f, cfg, key, "settle", amount, **details)
