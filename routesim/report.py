"""Text, Markdown, JSON and CSV output."""
from __future__ import annotations

import csv
import io
import json

SEV = {"high": 3, "medium": 2, "low": 1, "info": 0}


def _per_k(r):
    return r.cost / r.n * 1000


def rows(sim):
    for r in sim["results"]:
        yield r


def text(sim, rec, findings) -> str:
    base = sim["baseline"]
    out = [f"routesim: {base.n:,} eval items, baseline '{base.name}'", "",
           f"  {'policy':<36} {'$/1k req':>9} {'saving':>7} {'quality':>8} {'vs base':>8} {'95% CI':>17} {'p95 ms':>7}  mix"]
    for r in sim["results"]:
        ci = f"{r.ci[0]:+.1%}..{r.ci[1]:+.1%}" if r.ci else "-"
        mix = ", ".join(f"{m} {c / r.n:.0%}" for m, c in r.share.most_common())
        flag = " <- recommended" if r is rec else " (dominated)" if r.dominated else ""
        out.append(f"  {r.name[:36]:<36} {_per_k(r):>9.2f} {r.savings:>7.0%} {r.quality:>8.1%} {r.delta:>+8.1%} {ci:>17} "
                   f"{(r.latency_p95 or 0):>7,.0f}  {mix}{flag}")
    out += ["", "Findings:"]
    for f in sorted(findings, key=lambda f: -SEV[f["severity"]]):
        out.append(f"  [{f['severity']:<6}] {f['code']} {f['message']}")
    return "\n".join(out) + "\n"


def as_dict(sim, rec, findings):
    return {"baseline": sim["baseline"].name, "recommended": rec.name, "items": sim["baseline"].n,
            "policies": [{"name": r.name, "type": r.type, "cost_total": round(r.cost, 6), "cost_per_1k": round(_per_k(r), 4),
                          "savings": r.savings, "quality": r.quality, "delta": r.delta, "ci95": r.ci,
                          "latency_p50": r.latency_p50, "latency_p95": r.latency_p95, "mix": dict(r.share),
                          "escalated": r.escalated, "regret": r.regret, "dominated": r.dominated,
                          "cascade_accepted": r.accepted, "cascade_accepted_failed": r.accepted_fail,
                          "per_feature": {k: {"n": v["n"], "cost": round(v["cost"], 6), "quality": v["quality"], "mix": dict(v["share"])}
                                          for k, v in r.per_feature.items()}} for r in sim["results"]],
            "findings": findings}


def to_json(sim, rec, findings):
    return json.dumps(as_dict(sim, rec, findings), indent=2)


def markdown(sim, rec, findings):
    out = ["# Model routing simulation", "", f"{sim['baseline'].n:,} eval items; baseline **{sim['baseline'].name}**; "
           f"recommended **{rec.name}**.", "",
           "| Policy | $ per 1k requests | Saving | Quality | vs baseline (95% CI) | p95 latency | Mix |", "|---|---:|---:|---:|---|---:|---|"]
    for r in sim["results"]:
        ci = f"{r.delta:+.1%} ({r.ci[0]:+.1%} to {r.ci[1]:+.1%})" if r.ci else "-"
        mix = ", ".join(f"{m} {c / r.n:.0%}" for m, c in r.share.most_common())
        out.append(f"| {r.name}{' (recommended)' if r is rec else ''} | {_per_k(r):.2f} | {r.savings:.0%} | {r.quality:.1%} | {ci} | "
                   f"{(r.latency_p95 or 0):,.0f} ms | {mix} |")
    out += ["", "## Findings", ""] + [f"- **{f['code']}**: {f['message']}" for f in sorted(findings, key=lambda f: -SEV[f["severity"]])]
    return "\n".join(out) + "\n"


def regret_csv(sim, rec):
    """Items where the recommended policy used a model that failed and the baseline passed: review these by hand."""
    from .sim import decide
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "feature", "routed_to", "score", "baseline_score", "text"])
    pol = rec.__dict__.get("_policy")
    base_model = next(iter(sim["baseline"].share))
    for it in sim["items"]:
        d = decide(it, pol, sim["prices"]) if pol else None
        if d and d.final != base_model and it.results[d.final].score < it.results[base_model].score:
            w.writerow([it.id, it.feature, d.final, it.results[d.final].score, it.results[base_model].score, it.text[:200]])
    return buf.getvalue()
