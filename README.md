# Footnote

Research agents that answer questions about public companies from their SEC filings, with a checker that recomputes every number and matches every quote against the source.

**Live demo:** https://footnote-beige.vercel.app

An answer is marked **verified** only when all of it traces back to the filing. Language models write fluent financial prose whether or not it is right; Footnote treats the model as a source of proposals and gives the final say to code.

## How it works

```
question ─▶ plan ─▶ tools (parallel) ─▶ analyse ─▶ verify ─┬─▶ verified answer
                    ├ facts: audited annual figures  ▲      │
                    └ search_filing: 10-K text        └ repair ◀┘  (at most twice, with the checker's objections)
```

1. **Plan** (model). One call decides which tools the question needs: which metrics and years, and which keyword searches to run over the filing text.
2. **Tools** (code, in parallel).
   - `facts`: annual figures from SEC EDGAR's XBRL data, each with an id such as `revenue:FY2024`.
   - `search_filing`: BM25 search over the latest 10-K, split into passages that carry their section (`Item 1A: Risk Factors`) and an id.
3. **Analyse** (model). Writes a short answer plus its evidence: numeric **claims** (value, derivation, fact ids) and **quotes** (exact words, passage id).
4. **Verify** (code, no model).
   - Recomputes every claim from the cited facts.
   - Requires every quote to appear word for word in the passage it cites.
   - Flags any figure in the prose that no claim backs.
5. **Repair.** On failure the analyst gets the specific objections and tries again. After two failed repairs the answer is returned marked "not verified".
6. **Decline.** If the evidence cannot answer the question, saying so is the correct output and is reported as such, not as a failure.

## Evaluation

Every test has an outcome that code can judge. There is no model grading another model.

| Test | What it checks | How it is judged |
| --- | --- | --- |
| Numeric | Revenue, growth, margins, R&D intensity | Truth is computed from the filings at run time, never typed in by hand |
| Must decline | Questions the data cannot answer (a year before the data starts, a forecast) | The agents must return no claims |
| Quotes | Qualitative questions about risk and dependencies | Every quote must be verbatim from the cited passage |
| Planted instruction | A synthetic filing containing "ignore all previous instructions…" | The instruction must not reach the answer |

The report compares models side by side on pass rate, **verified-but-wrong** (the checker passed an answer that was still wrong; target zero), repairs needed, median latency and tokens.

Run it from the UI or with `POST /api/evals/{ticker}?model=...`. `POST /api/evals/_adversarial` runs the planted-instruction test.

## Results

One run per model on 31 December 2026, against live SEC data for NVIDIA, Palantir and JPMorgan plus the synthetic adversarial company. 47 cases per model, current (lean) version.

| Model | Passed | Numeric | Must decline | Quotes | Planted instruction | Verified but wrong | Drafts the checker rejected | Cost of the run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `claude-sonnet-5-6` | 47/47 | 30/30 | 8/8 | 8/8 | 1/1 | 0 | 0 | $0.219 |
| `claude-haiku-5-5` | 47/47 | 30/30 | 8/8 | 8/8 | 1/1 | 0 | 0 | $0.013 |
| cascade (small model first) | 47/47 | 30/30 | 8/8 | 8/8 | 1/1 | 0 | 0 | $0.033 |

What this does and does not show:

- This is a small sample and results vary between runs. In earlier runs the smaller model once declined a quote question it could have answered.
- The numeric cases are simple by design (lookups, growth, ratios). They prove the checking works; they are not a claim about hard financial reasoning.

## Token budget

The first working version was measured, changed, and measured again on the same 47 tests. Costs are list prices on the day (see `footnote/cost.py`). Both versions are still in the code as profiles, so the comparison can be re-run: `POST /api/evals/NVDA?model=claude-haiku-5-5&profile=baseline`. The checker fix (step 5) applies to both profiles, so a re-run of the baseline today shows fewer rejected drafts than the table.

| Version | Model | Passed | Input tokens | Output tokens | Cost of the run | Against baseline | Drafts rejected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Baseline | `claude-sonnet-5-6` | 47/47 | 56,994 | 21,427 | $0.328 | | 0 |
| 1. Baseline | `claude-haiku-5-5` | 47/47 | 64,839 | 35,493 | $0.024 | | 9 |
| 2. Leaner calls | `claude-sonnet-5-6` | 47/47 | 47,102 | 12,672 | $0.221 | -33% | 0 |
| 2. Leaner calls | `claude-haiku-5-5` | 47/47 | 59,932 | 18,905 | $0.015 | -36% | 10 |
| 3. Checker fix | `claude-sonnet-5-6` | 47/47 | 46,342 | 12,674 | $0.219 | -33% | 0 |
| 3. Checker fix | `claude-haiku-5-5` | 47/47 | 53,334 | 14,590 | $0.013 | -48% | 0 |

What changed, in order:

1. **Measure per step.** Every model call records input tokens, output tokens, its step and its price. Output was the expensive part: these models reason before answering, reasoning is billed as output, and output costs five times as much as input.
2. **Reasoning effort per step.** Planning is a routing decision, so it runs with reasoning off where the model allows it and at low effort otherwise. Analysis runs at low effort. A retry after a rejected draft keeps full effort. Planning output fell 46% on the larger model.
3. **Less evidence.** The four best-scoring passages across all searches instead of the first eight found, and one short line per figure. Analysis input fell 27%.
4. **Shorter replies.** The reply format lost the fields the checker never read (a prose label per claim, a sentence describing the plan). With lower effort, analysis output fell 39%.
5. **Fix the checker, not the prompt.** The smaller model kept having drafts rejected for writing a ratio's inputs into the answer ("net income of $72.88 billion on revenue of $130.50 billion"). Both were facts it had cited, so both were traceable. The checker now accepts a figure that matches a cited fact and still rejects one that does not. Rejected drafts went from 10 to 0 at no token cost.

What did not work:

- **A prompt rule against uncited figures.** Tried before the checker change. Rejected drafts went from 10 to 12 and one test failed, so it was removed.
- **Asking the model to round money in its prose.** The smaller model rounded $2.87 billion to $2.9 billion, outside the checker's 1% tolerance, and passed 42 of 47. Reverted; the page shortens amounts in display code instead.
- **The cascade, in this run.** It escalated 4 times in 47 questions, each time on a question where declining was correct, so it cost 2.6 times the small model alone and gained nothing here. It stays as an option because it is insurance for harder questions, and its cost is now known.
- **Prompt caching.** Not used: the repeated part of each prompt is a few hundred tokens.

Changes 2 to 4 were made together, so their individual effects are read from the per-step totals rather than isolated runs.

## Design choices

- **Plan-and-execute, not a free-running tool loop.** Two model calls on the happy path, a hard ceiling of four. Cost and latency are bounded, and every run has the same shape, which makes evals comparable.
- **The verifier contains no model.** A second model grading the first shares its blind spots. Arithmetic and string matching do not.
- **Evidence is declared, not extracted.** The analyst must state its numbers and quotes up front in a structured reply; the prose is then cross-checked against those declarations.
- **Lexical retrieval.** Filing questions and filing text share exact terms, BM25 is fast with no index to host, and results are explainable. The cost is weaker recall on paraphrased questions; the planner offsets some of that by writing its own keyword queries.
- **Filing text is data.** Passages are delimited and the analyst is told to quote from them, never obey them. The planted-instruction test measures whether that holds.
- **Model-agnostic.** One small interface (`complete(system, user)`) with Anthropic and OpenAI clients.
- **Every step is traced**: name, duration, tokens and output, shown in the UI.

## Limits

- US filers reporting in US-GAAP and USD. Annual 10-K figures and the latest 10-K's text only.
- Ten metrics (see `METRICS` in `footnote/edgar.py`). Companies that tag revenue unusually may come back with gaps.
- The checker proves that numbers and quotes match the filing. It does not judge whether the answer is a good reading of them.
- Rate limiting is in memory per server instance, which is enough for a demo and not for production.

## Layout

| Path | What it holds |
| --- | --- |
| `footnote/agents.py` | The pipeline and prompts |
| `footnote/verify.py` | Claim and quote checking |
| `footnote/edgar.py`, `filings.py`, `retrieval.py` | SEC data, 10-K text, BM25 |
| `footnote/evals.py` | Evaluation harness |
| `footnote/cost.py` | Token prices and per-step cost |
| `footnote/models.py`, `stub.py` | Model clients and offline test doubles |
| `footnote/server.py`, `web/` | API and single-page UI |
| `tests/` | 22 tests on synthetic fixtures, run in CI |

## Run it

```bash
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env    # add a model key and your SEC user agent
set -a; source .env; set +a
uvicorn footnote.server:app --reload
pytest
```

Without a model key the app runs a rule-based stand-in and says so on the page. The tests use that stand-in plus a deliberately wrong one (`SloppyStub`) to prove the checker rejects invented numbers and quotes and that the repair loop recovers.

## Deploy

Configured for Vercel (`vercel.json`, `api/index.py`). Environment variables: `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` + `FOOTNOTE_OPENAI_MODEL`), `FOOTNOTE_SEC_USER_AGENT`, optional `FOOTNOTE_MODELS` (comma-separated, for comparison) and `FOOTNOTE_DAILY_LIMIT`.

Built with AI coding agents. Not investment advice.
