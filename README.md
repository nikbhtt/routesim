# routesim

[![CI](https://github.com/nikbhtt/routesim/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/routesim/actions/workflows/ci.yml)

Decide how to route LLM traffic between a cheap model and a strong one, using your own eval results, before you build the router.

"Send easy questions to the small model" sounds like an easy 60% saving. In practice, nobody knows which questions are easy, whether a confidence-based cascade actually catches the bad answers, or whether the saving costs two points of quality. If you already have an eval set answered by both models with a pass/fail or score per answer, routesim replays candidate routing policies over it. It tells you what each policy would cost, what quality it would keep, how sure you can be about the difference, and which policy to pick.

## Policies it can simulate

- `always`: every request to one model.
- `rules`: send to a model when a condition matches (`feature_in`, `feature_not_in`, `input_tokens_gt`, `input_tokens_lte`, `keywords_any` as whole words, `meta_equals`), otherwise use the default.
- `cascade`: call the cheap model first, keep its answer if its confidence is at least `accept_confidence`, otherwise call the strong model. You pay for both calls on an escalation, and latency adds up.
- `oracle`: the cheapest model that passes for each item. It's added automatically as an upper bound on what any router could achieve, not as something you can build.

For each policy it reports:
- cost per 1,000 requests and the saving against the baseline;
- quality, and the change from the baseline with a 95% paired-bootstrap confidence interval;
- p95 latency and the model mix;
- whether another policy dominates it, meaning it's cheaper and at least as good.

The **recommendation** is the cheapest policy whose confidence interval stays within `--max-drop` (default 1 point) of the baseline. A lucky sample alone can't win.

| Code | Finding |
|---|---|
| RS01 | the recommended policy, with saving and quality CI |
| RS02 | features where the cheap model is as good as the strong one |
| RS03 | features where it isn't, including when it's only long prompts that fail (route by size) |
| RS04 | a cascade whose accepted answers still fail more than 10% of the time (confidence not calibrated) |
| RS05 | eval set too small to separate small quality differences |

## Usage

```bash
pip install "git+https://github.com/nikbhtt/routesim"
routesim evals.jsonl --config routing.json --md routing.md --json routing.json.out --regret-csv lost_answers.csv
```

`evals.jsonl` holds one prompt per line, with results for every model:

```json
{"id": "q1", "feature": "refunds", "input_tokens": 640, "text": "I want a refund...",
 "results": {"small": {"output_tokens": 120, "latency_ms": 1400, "pass": false, "confidence": 0.58},
             "large": {"output_tokens": 180, "latency_ms": 4700, "pass": true}}}
```

`pass` can be a boolean, `score` a 0-1 value or a 1-5 rubric. The config holds `prices` (USD per 1M input and output tokens for each model), the `baseline` model and the `policies` list; see `examples/config.json`. The prices in the example are placeholders, so use your provider's current price sheet. `--regret-csv` lists every item where the recommended policy gives an answer that fails where the baseline's passed, for a human to read before you switch.

## Sample run

`examples/make_evals.py` writes 1,200 synthetic support prompts answered by a `small` and a `large` model:
- FAQ and order-status questions are easy for both;
- refunds and contract questions need the large model;
- conversation summaries are fine on the small model until they pass about 3,000 tokens.

```text
$ python examples/make_evals.py evals.jsonl
$ routesim evals.jsonl --config examples/config.json
routesim: 1,200 eval items, baseline 'always large'

  policy                                $/1k req  saving  quality  vs base            95% CI  p95 ms  mix
  always large                              6.89      0%    95.9%    +0.0%                 -   7,612  large 100% (dominated)
  always small                              0.29     96%    88.2%    -7.7%      -9.8%..-5.6%   2,629  small 100%
  rules: refunds, legal, long -> large      2.63     62%    95.6%    -0.3%      -1.5%..+0.8%   6,910  small 74%, large 26% (dominated)
  cascade small->large @0.75                2.34     66%    97.4%    +1.5%      +0.4%..+2.6%   8,800  small 73%, large 27% <- recommended
  cascade small->large @0.90                4.90     29%    97.3%    +1.4%      +0.8%..+2.1%   9,368  large 66%, small 34% (dominated)
  oracle (upper bound)                      1.22     82%    99.1%    +3.2%      +2.2%..+4.2%   5,740  small 89%, large 11%

Findings:
  [medium] RS03 feature 'legal': small scores 54% vs 95%; keep it on large
  [medium] RS03 feature 'refunds': small scores 72% vs 92%; keep it on large
  [medium] RS03 feature 'summarize': small scores 80% vs 93%; up to 2,500 input tokens it holds up (96%) but above that it drops to 55%, so route by prompt size
  [info  ] RS01 recommended: 'cascade small->large @0.75' costs 66% less than 'always large' with quality +1.5% (95% CI +0.4% to +2.6%)
  [info  ] RS02 feature 'faq': small scores 96% vs 97% for large over 446 items; route it to small
  [info  ] RS02 feature 'order_status': small scores 98% vs 98% for large over 305 items; route it to small
```

Reading it:
- The 0.75 cascade cuts cost by about two thirds, and its quality interval sits above the baseline's (the small model is sometimes right where the large one isn't), so it's the recommendation.
- The hand-written rules policy is beaten on both cost and quality.
- The 0.90 cascade escalates so often that it saves little.
- RS03 shows where a size-based rule would help: summaries over about 2,500 tokens.
- Latency is the trade-off. Escalated requests pay for two calls, which is why the cascade's p95 is the highest.

## Limits

- The simulation is only as good as the eval set. It has to look like production traffic, and the pass/fail labels have to be trustworthy.
- Token counts and latency come from the logged eval runs. Caching, batching and retries aren't modelled.
- Confidence for cascades has to come from somewhere real: a self-rating, a logprob-based score or a verifier. routesim checks whether it works (RS04) but doesn't produce it.

## Development

```bash
pip install -e ".[dev]"
pytest -q   # 10 tests
```

MIT licence.
