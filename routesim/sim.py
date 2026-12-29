"""Replay each routing policy over the eval items and score cost, quality and latency."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .data import Item


def cost(item: Item, model: str, prices: dict) -> float:
    p = prices[model]
    r = item.results[model]
    return (item.input_tokens * p["input"] + r.output_tokens * p["output"]) / 1e6


def _cond(item: Item, cond: dict) -> bool:
    for k, v in cond.items():
        if k == "feature_in" and item.feature not in v:
            return False
        if k == "feature_not_in" and item.feature in v:
            return False
        if k == "input_tokens_gt" and not item.input_tokens > v:
            return False
        if k == "input_tokens_lte" and not item.input_tokens <= v:
            return False
        if k == "keywords_any" and not any(re.search(rf"\b{re.escape(w)}\b", item.text, re.I) for w in v):
            return False
        if k == "meta_equals" and any(str(item.meta.get(a)) != str(b) for a, b in v.items()):
            return False
    return True


@dataclass
class Decision:
    final: str                  # model whose answer is used
    called: list                # models billed, in order


def decide(item: Item, pol: dict, prices: dict) -> Decision:
    t = pol["type"]
    if t == "always":
        return Decision(pol["model"], [pol["model"]])
    if t == "rules":
        for r in pol.get("rules", []):
            if _cond(item, r.get("if", {})):
                return Decision(r["model"], [r["model"]])
        return Decision(pol["default"], [pol["default"]])
    if t == "cascade":
        first, then = pol["first"], pol["then"]
        conf = item.results[first].confidence
        if conf is not None and conf >= pol.get("accept_confidence", 0.7):
            return Decision(first, [first])
        return Decision(then, [first, then])
    if t == "oracle":  # cheapest model that passes, else the best-scoring one; an upper bound, not a real router
        ms = sorted(prices, key=lambda m: cost(item, m, prices))
        for m in ms:
            if item.results[m].score >= pol.get("pass_at", 1.0):
                return Decision(m, [m])
        best = max(ms, key=lambda m: item.results[m].score)
        return Decision(best, [best])
    raise ValueError(f"unknown policy type {t!r}")


def pct(v, p):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return v[max(0, min(len(v) - 1, int(round(p / 100 * (len(v) - 1)))))]


@dataclass
class PolicyResult:
    name: str
    type: str
    n: int
    cost: float
    quality: float
    latency_p50: float | None
    latency_p95: float | None
    share: Counter
    escalated: int
    scores: list = field(default_factory=list)
    per_feature: dict = field(default_factory=dict)
    regret: int = 0                       # routed to a model that failed where the baseline passed
    accepted_fail: int | None = None      # cascade: accepted cheap answers that failed
    accepted: int | None = None
    delta: float | None = None            # quality minus baseline
    ci: tuple | None = None               # 95% bootstrap CI of delta
    savings: float | None = None          # vs baseline cost
    dominated: bool = False


def run_policy(items, pol, prices, baseline=None) -> PolicyResult:
    total, lats, scores, share, esc = 0.0, [], [], Counter(), 0
    feat = defaultdict(lambda: {"n": 0, "cost": 0.0, "quality": 0.0, "share": Counter()})
    regret, acc, acc_fail = 0, 0, 0
    for it in items:
        d = decide(it, pol, prices)
        c = sum(cost(it, m, prices) for m in d.called)
        lat = sum((it.results[m].latency_ms or 0) for m in d.called) if all(it.results[m].latency_ms is not None for m in d.called) else None
        s = it.results[d.final].score
        total += c
        lats.append(lat)
        scores.append(s)
        share[d.final] += 1
        esc += len(d.called) > 1
        f = feat[it.feature]
        f["n"] += 1; f["cost"] += c; f["quality"] += s; f["share"][d.final] += 1
        if baseline and d.final != baseline and s < it.results[baseline].score:
            regret += 1
        if pol["type"] == "cascade" and d.called == [pol["first"]]:
            acc += 1
            acc_fail += s < 1.0
    n = len(items)
    for f in feat.values():
        f["quality"] /= f["n"]
    r = PolicyResult(pol["name"], pol["type"], n, total, sum(scores) / n, pct(lats, 50), pct(lats, 95), share, esc,
                     scores, dict(feat), regret)
    if pol["type"] == "cascade":
        r.accepted, r.accepted_fail = acc, acc_fail
    return r


def paired_bootstrap(a: list, b: list, n: int = 2000, seed: int = 7) -> tuple:
    rnd = random.Random(seed)
    m = len(a)
    diffs = []
    for _ in range(n):
        idx = [rnd.randrange(m) for _ in range(m)]
        diffs.append(sum(a[i] - b[i] for i in idx) / m)
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def simulate(items, cfg) -> dict:
    prices = cfg["prices"]
    models = set(prices)
    items = [it for it in items if models <= set(it.results)]
    if not items:
        raise ValueError("no item has results for every priced model")
    baseline = cfg.get("baseline") or max(prices, key=lambda m: prices[m]["output"])
    pols = list(cfg["policies"])
    if not any(p["type"] == "always" and p["model"] == baseline for p in pols):
        pols.insert(0, {"name": f"always {baseline}", "type": "always", "model": baseline})
    if cfg.get("include_oracle", True):
        pols.append({"name": "oracle (upper bound)", "type": "oracle"})
    res = [run_policy(items, p, prices, baseline) for p in pols]
    for r, p in zip(res, pols):
        r._policy = p
    base = next(r for r in res if r.type == "always" and pols[res.index(r)]["model"] == baseline)
    for r in res:
        r.delta = r.quality - base.quality
        r.savings = 1 - r.cost / base.cost if base.cost else None
        if r is not base:
            r.ci = paired_bootstrap(r.scores, base.scores, cfg.get("bootstrap", 2000))
    real = [r for r in res if r.type != "oracle"]
    for r in real:
        r.dominated = any(o is not r and o.cost <= r.cost and o.quality >= r.quality and (o.cost < r.cost or o.quality > r.quality)
                          for o in real)
    return {"items": items, "baseline": base, "results": res, "prices": prices}


def recommend(sim, max_drop: float = 0.01):
    """Cheapest real policy whose quality is within max_drop of the baseline, judged on the CI lower bound."""
    ok = [r for r in sim["results"] if r.type != "oracle" and (r is sim["baseline"] or (r.ci and r.ci[0] >= -max_drop))]
    return min(ok, key=lambda r: r.cost) if ok else sim["baseline"]


def findings(sim, rec, max_drop: float = 0.01, min_feature: int = 20) -> list[dict]:
    f = []
    add = lambda c, s, m: f.append({"code": c, "severity": s, "message": m})
    base = sim["baseline"]
    if rec is not base:
        add("RS01", "info", f"recommended: '{rec.name}' costs {rec.savings:.0%} less than '{base.name}' with quality "
            f"{rec.delta:+.1%} (95% CI {rec.ci[0]:+.1%} to {rec.ci[1]:+.1%})")
    else:
        add("RS01", "info", f"no policy saves money without risking more than {max_drop:.0%} quality; keep '{base.name}'")
    # per feature: where the cheapest model is as good as the baseline
    prices = sim["prices"]
    cheap = min(prices, key=lambda m: prices[m]["output"])
    byf = defaultdict(list)
    for it in sim["items"]:
        byf[it.feature].append(it)
    base_model = next(iter(base.share))
    for feat, its in sorted(byf.items()):
        if len(its) < min_feature:
            continue
        qc = sum(it.results[cheap].score for it in its) / len(its)
        qb = sum(it.results[base_model].score for it in its) / len(its)
        if qc >= qb - max(max_drop, 0.02):
            add("RS02", "info", f"feature '{feat}': {cheap} scores {qc:.0%} vs {qb:.0%} for {base_model} over {len(its)} items; "
                f"route it to {cheap}")
        elif qb - qc >= 0.08:
            msg = f"feature '{feat}': {cheap} scores {qc:.0%} vs {qb:.0%}"
            q = lambda group, m: sum(it.results[m].score for it in group) / len(group)
            need = max(min_feature, int(0.2 * len(its)))
            best = None
            for cut in sorted({it.input_tokens for it in its})[:-1]:
                lo = [it for it in its if it.input_tokens <= cut]
                hi = [it for it in its if it.input_tokens > cut]
                if len(lo) >= need and len(hi) >= need and q(lo, cheap) >= q(lo, base_model) - 0.03 \
                        and q(hi, base_model) - q(hi, cheap) >= 0.15:
                    best = (cut, q(lo, cheap), q(hi, cheap))
            if best:
                msg += (f"; up to {best[0]:,} input tokens it holds up ({best[1]:.0%}) but above that it drops to {best[2]:.0%}, "
                        f"so route by prompt size")
            else:
                msg += f"; keep it on {base_model}"
            add("RS03", "medium", msg)
    for r in sim["results"]:
        if r.type == "cascade" and r.accepted:
            rate = r.accepted_fail / r.accepted
            if rate > 0.1:
                add("RS04", "medium", f"cascade '{r.name}': {rate:.0%} of answers accepted on confidence still failed; "
                    "the confidence signal is not calibrated enough to trust at this threshold")
    if base.n < 200:
        add("RS05", "low", f"only {base.n} eval items; quality differences under about {1 / base.n ** 0.5:.0%} are within noise")
    return f
