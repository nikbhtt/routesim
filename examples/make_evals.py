"""Write synthetic paired eval results for a support assistant answered by a small and a large model.

Each line has the prompt, its feature, token counts and, per model, output tokens, latency, a pass/fail
judgement and (for the small model) a self-reported confidence.

Usage: python examples/make_evals.py OUT.jsonl
"""
import json
import random
import sys

FEATURES = {  # share, small pass rate, large pass rate, example text
    "faq": (0.35, 0.96, 0.97, "What are your opening hours on public holidays?"),
    "order_status": (0.25, 0.98, 0.98, "Where is my order and when will it arrive?"),
    "refunds": (0.15, 0.70, 0.93, "I want a refund for a damaged item, I already returned it last week."),
    "legal": (0.05, 0.55, 0.90, "Can I cancel my contract early, and what does the termination clause say?"),
    "summarize": (0.20, None, 0.95, "Summarise this customer conversation for the agent handing over."),
}


def main(out):
    rnd = random.Random(21)
    names = list(FEATURES)
    weights = [FEATURES[n][0] for n in names]
    rows = []
    for i in range(1200):
        f = rnd.choices(names, weights)[0]
        _, ps, pl, text = FEATURES[f]
        tin = rnd.randint(300, 1500) if f != "summarize" else rnd.choice([800, 1500, 2500, 4000, 7000])
        if f == "summarize":
            ps = 0.95 if tin <= 3000 else 0.62  # the small model loses track on long conversations
        small_ok = rnd.random() < ps
        large_ok = rnd.random() < pl
        conf = min(0.99, max(0.05, rnd.gauss(0.86 if small_ok else 0.6, 0.12)))
        so, lo = rnd.randint(60, 260), rnd.randint(80, 320)
        rows.append({"id": f"q{i:04d}", "feature": f, "input_tokens": tin, "text": text,
                     "results": {"small": {"output_tokens": so, "latency_ms": round(300 + so * 9 + tin * 0.05), "pass": small_ok,
                                           "confidence": round(conf, 3)},
                                 "large": {"output_tokens": lo, "latency_ms": round(700 + lo * 22 + tin * 0.12), "pass": large_ok}}})
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "examples/evals.jsonl")
