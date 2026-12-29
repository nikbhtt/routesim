"""routesim command line."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import report
from .data import load_config, load_items
from .sim import findings, recommend, simulate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="routesim", description="Simulate LLM routing policies on paired eval results: cost saved vs quality lost.")
    ap.add_argument("evals", help="JSONL: one prompt per line with results for every model")
    ap.add_argument("--config", required=True, help="JSON with prices, baseline and policies")
    ap.add_argument("--max-drop", type=float, default=0.01, help="largest quality drop you accept, on the CI lower bound (default 0.01)")
    ap.add_argument("--md"); ap.add_argument("--json")
    ap.add_argument("--regret-csv", help="items where the recommended policy loses an answer the baseline got right")
    a = ap.parse_args(argv)
    try:
        items, errors = load_items(a.evals)
        cfg = load_config(a.config)
        sim = simulate(items, cfg)
    except (OSError, ValueError, KeyError) as e:
        print(f"routesim: {e}", file=sys.stderr)
        return 2
    for e in errors[:5]:
        print(f"routesim: skipped {e}", file=sys.stderr)
    rec = recommend(sim, a.max_drop)
    fs = findings(sim, rec, a.max_drop)
    print(report.text(sim, rec, fs))
    for path, fn in ((a.md, report.markdown), (a.json, report.to_json)):
        if path:
            Path(path).write_text(fn(sim, rec, fs), encoding="utf-8")
    if a.regret_csv:
        Path(a.regret_csv).write_text(report.regret_csv(sim, rec), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
