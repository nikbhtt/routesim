"""Load paired eval results and the pricing / policy config."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Result:
    output_tokens: int
    latency_ms: float | None
    score: float                 # 0..1 (pass/fail becomes 1/0)
    confidence: float | None = None


@dataclass
class Item:
    id: str
    feature: str
    input_tokens: int
    text: str
    results: dict                # model -> Result
    meta: dict = field(default_factory=dict)


def _score(v) -> float:
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, str):
        return 1.0 if v.strip().lower() in ("pass", "true", "yes", "correct", "1") else 0.0
    x = float(v)
    return x / 5 if x > 1 else x  # accept 1-5 rubric scores as well


def load_items(path) -> tuple[list[Item], list[str]]:
    items, errors = [], []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
            res = {}
            for m, r in (o.get("results") or {}).items():
                res[m] = Result(int(r.get("output_tokens") or 0), r.get("latency_ms"),
                                _score(r.get("score", r.get("pass", 0))), r.get("confidence"))
            if not res:
                raise ValueError("no results")
            items.append(Item(str(o.get("id", i)), str(o.get("feature") or "default"), int(o.get("input_tokens") or 0),
                              str(o.get("text") or o.get("prompt") or ""), res,
                              {k: v for k, v in o.items() if k not in ("results", "text", "prompt")}))
        except (ValueError, TypeError, AttributeError) as e:
            errors.append(f"line {i}: {e}")
    return items, errors


def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if "prices" not in cfg or "policies" not in cfg:
        raise ValueError("config needs 'prices' and 'policies'")
    return cfg
