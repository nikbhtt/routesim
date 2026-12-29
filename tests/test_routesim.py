import json
import subprocess
import sys
from pathlib import Path

import pytest

from routesim.cli import main
from routesim.data import Item, Result, _score, load_items
from routesim.sim import cost, decide, findings, paired_bootstrap, recommend, simulate

ROOT = Path(__file__).resolve().parents[1]
PRICES = {"small": {"input": 0.1, "output": 0.4}, "large": {"input": 2.0, "output": 8.0}}


def item(i, feature="faq", tin=500, s_ok=True, l_ok=True, conf=0.9, text="hello"):
    return Item(f"q{i}", feature, tin, text, {
        "small": Result(100, 300, 1.0 if s_ok else 0.0, conf),
        "large": Result(100, 900, 1.0 if l_ok else 0.0)})


def cfg(*policies, **kw):
    return {"prices": PRICES, "baseline": "large", "policies": list(policies), **kw}


def test_score_parsing_and_loader(tmp_path):
    assert _score(True) == 1.0 and _score("pass") == 1.0 and _score("no") == 0.0 and _score(4) == 0.8 and _score(0.3) == 0.3
    p = tmp_path / "e.jsonl"
    p.write_text(json.dumps({"id": 1, "feature": "x", "input_tokens": 10, "results": {"small": {"output_tokens": 5, "pass": True}}})
                 + "\n" + json.dumps({"id": 2}) + "\nnot json\n")
    items, errors = load_items(p)
    assert len(items) == 1 and len(errors) == 2


def test_cost_formula():
    it = item(0, tin=1000)
    assert cost(it, "large", PRICES) == pytest.approx((1000 * 2.0 + 100 * 8.0) / 1e6)


def test_rules_policy_conditions():
    pol = {"type": "rules", "default": "small", "rules": [
        {"model": "large", "if": {"feature_in": ["legal"]}},
        {"model": "large", "if": {"input_tokens_gt": 3000}},
        {"model": "large", "if": {"keywords_any": ["refund"]}}]}
    assert decide(item(0, "legal"), pol, PRICES).final == "large"
    assert decide(item(0, tin=5000), pol, PRICES).final == "large"
    assert decide(item(0, text="I want a Refund now"), pol, PRICES).final == "large"
    assert decide(item(0, text="refundable?"), pol, PRICES).final == "small"  # whole words only


def test_cascade_bills_both_models_when_escalating():
    pol = {"type": "cascade", "first": "small", "then": "large", "accept_confidence": 0.8}
    assert decide(item(0, conf=0.9), pol, PRICES).called == ["small"]
    d = decide(item(0, conf=0.5), pol, PRICES)
    assert d.final == "large" and d.called == ["small", "large"]
    assert decide(item(0, conf=None), pol, PRICES).final == "large"


def test_oracle_picks_cheapest_passing_model():
    o = {"type": "oracle"}
    assert decide(item(0, s_ok=True), o, PRICES).final == "small"
    assert decide(item(0, s_ok=False), o, PRICES).final == "large"


def test_simulation_adds_baseline_and_oracle_and_computes_savings():
    items = [item(i, s_ok=i % 10 != 0) for i in range(200)]
    sim = simulate(items, cfg({"name": "small", "type": "always", "model": "small"}))
    names = [r.name for r in sim["results"]]
    assert names[0] == "always large" and names[-1] == "oracle (upper bound)"
    small = sim["results"][1]
    assert small.quality == pytest.approx(0.9) and small.delta == pytest.approx(-0.1) and small.savings > 0.9
    assert small.ci[0] < -0.1 < small.ci[1] < 0


def test_bootstrap_ci_contains_true_difference():
    a = [1.0] * 90 + [0.0] * 10
    b = [1.0] * 100
    lo, hi = paired_bootstrap(a, b, 2000)
    assert lo < -0.1 < hi and hi < 0


def test_recommendation_respects_quality_floor():
    # small fails on 'legal' only; a rule sending legal to large keeps quality and saves money
    items = [item(i, "legal" if i % 5 == 0 else "faq", s_ok=i % 5 != 0) for i in range(500)]
    c = cfg({"name": "always small", "type": "always", "model": "small"},
            {"name": "legal to large", "type": "rules", "default": "small", "rules": [{"model": "large", "if": {"feature_in": ["legal"]}}]})
    sim = simulate(items, c)
    rec = recommend(sim, 0.01)
    assert rec.name == "legal to large" and rec.savings > 0.5
    fs = findings(sim, rec)
    assert any(f["code"] == "RS02" and "'faq'" in f["message"] for f in fs)
    assert any(f["code"] == "RS03" and "'legal'" in f["message"] for f in fs)


def test_uncalibrated_cascade_flagged_and_small_sample_noted():
    items = [item(i, s_ok=i % 3 != 0, conf=0.95) for i in range(90)]  # always confident, often wrong
    c = cfg({"name": "cascade", "type": "cascade", "first": "small", "then": "large", "accept_confidence": 0.8})
    sim = simulate(items, c)
    fs = findings(sim, recommend(sim))
    assert {"RS04", "RS05"} <= {f["code"] for f in fs}


def test_cli_end_to_end(tmp_path):
    ev = tmp_path / "e.jsonl"
    subprocess.run([sys.executable, str(ROOT / "examples" / "make_evals.py"), str(ev)], check=True)
    out = tmp_path / "r"
    assert main([str(ev), "--config", str(ROOT / "examples" / "config.json"), "--json", f"{out}.json", "--md", f"{out}.md",
                 "--regret-csv", f"{out}.csv"]) == 0
    d = json.loads(Path(f"{out}.json").read_text())
    assert d["recommended"] != d["baseline"]
    rec = next(p for p in d["policies"] if p["name"] == d["recommended"])
    assert rec["savings"] > 0.3 and rec["ci95"][0] >= -0.01
    codes = {f["code"] for f in d["findings"]}
    assert {"RS01", "RS02", "RS03"} <= codes
    assert Path(f"{out}.csv").read_text().startswith("id,feature")
    assert main([str(ev), "--config", str(tmp_path / "nope.json")]) == 2
