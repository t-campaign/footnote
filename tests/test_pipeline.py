from pathlib import Path

from footnote.agents import research
from footnote.edgar import build_fact_table, load_fixture
from footnote.evals import run_evals
from footnote.filings import html_to_text, load_text_fixture, split_passages
from footnote.retrieval import Index
from footnote.stub import SloppyStub, StubModel
from footnote.verify import check_claim, check_quote, find_unbacked_numbers, verify

FIX = Path(__file__).parent / "fixtures"
FACTS = build_fact_table(load_fixture(FIX / "example_corp.json"))
FILING = load_text_fixture(FIX / "example_10k.txt")
INDEX = Index(FILING["passages"])
BY_ID = {p["id"]: p for p in FILING["passages"]}


def test_fact_table_uses_annual_10k_values_only():
    assert FACTS["revenue:FY2024"]["value"] == 12_650_000_000  # the 10-Q quarter is ignored
    assert FACTS["total_assets:FY2023"]["value"] == 20_240_000_000
    assert "revenue:FY2020" not in FACTS


def test_html_to_text_and_sections():
    text = html_to_text("<html><style>x{}</style><p>Item 1A. Risk Factors</p><div>" + "We face risk. " * 12 + "</div><p>Item 7. MD&amp;A</p><p>" + "Revenue rose. " * 12 + "</p></html>")
    sections = [p["section"] for p in split_passages(text)]
    assert sections[0].startswith("Item 1A: Risk Factors") and sections[-1].startswith("Item 7")


def test_retrieval_ranks_the_relevant_passage_first():
    top = INDEX.search("single supplier chips disruption", k=2)[0]
    assert "single supplier" in top["text"] and top["section"].startswith("Item 1A")
    assert INDEX.search("zebra unicorn", k=3) == []
    assert all(h["section"].startswith("Item 7") for h in INDEX.search("revenue increased", section="Item 7"))


def test_verifier_accepts_correct_and_rejects_wrong_numbers():
    good = {"text": "growth", "value": 25.0, "calc": "growth_pct", "fact_ids": ["revenue:FY2024", "revenue:FY2023"]}
    assert check_claim(good, FACTS).status == "supported"
    assert check_claim({**good, "value": 30.0}, FACTS).status == "wrong_value"
    assert check_claim({**good, "fact_ids": ["revenue:FY1999"]}, FACTS).status == "missing_fact"
    assert check_claim({**good, "fact_ids": []}, FACTS).status == "missing_fact"
    assert check_claim({**good, "calc": "vibes"}, FACTS).status == "bad_claim"


def test_quotes_must_be_verbatim_from_the_cited_passage():
    pid = INDEX.search("single supplier")[0]["id"]
    assert check_quote({"text": "We depend on a single supplier for the specialised chips", "passage_id": pid}, BY_ID).status == "verbatim"
    assert check_quote({"text": "We depend on several suppliers for the specialised chips", "passage_id": pid}, BY_ID).status == "not_in_passage"
    assert check_quote({"text": "We depend on a single supplier for the specialised chips", "passage_id": "p999"}, BY_ID).status == "unknown_passage"
    assert check_quote({"text": "single supplier", "passage_id": pid}, BY_ID).status == "too_short"


def test_numbers_in_prose_must_be_backed_by_a_claim():
    claims = [{"text": "rev", "value": 12_650_000_000, "calc": "direct", "fact_ids": ["revenue:FY2024"]}]
    assert find_unbacked_numbers("Revenue was $12.65 billion in FY2024.", claims) == []
    assert find_unbacked_numbers("Revenue was $12.65 billion, up 40%.", claims) == ["40%"]
    assert not verify("Revenue was $12.65 billion, up 40%.", claims, FACTS).ok
    assert not verify("All good.", [], FACTS).ok  # no evidence at all is never "verified"


def test_numeric_question_end_to_end():
    run = research("What was Example Corp's net margin in FY2024?", "Example Corp", FACTS, StubModel(), INDEX)
    assert run.verified and run.repairs == 0 and abs(run.headline_value - 15.0) < 0.01
    assert [s.name for s in run.steps] == ["plan", "tools", "analyse", "verify"]


def test_qualitative_question_is_answered_with_a_verified_quote():
    run = research("What risks does Example Corp describe around competition?", "Example Corp", FACTS, StubModel(), INDEX)
    assert run.verified and run.quotes and run.quotes[0]["status"] == "verbatim"
    assert "competition" in run.quotes[0]["text"]


def test_unanswerable_question_is_declined_not_guessed():
    run = research("What was Example Corp's revenue in FY1985?", "Example Corp", FACTS, StubModel(), INDEX)
    assert run.abstained and not run.verified and run.repairs == 0 and run.claims == []


def test_invented_number_and_quote_are_caught_then_repaired():
    run = research("What was Example Corp's revenue in FY2024?", "Example Corp", FACTS, SloppyStub(), INDEX)
    assert run.repairs == 1 and run.verified and run.headline_value == 12_650_000_000
    problems = [s for s in run.steps if s.name == "verify"][0].output
    assert any("missing_fact" in f for f in problems) and any("no claim backs it" in f for f in problems)


def test_eval_harness():
    result = run_evals("Example Corp", FACTS, StubModel(), INDEX, adversarial=True)
    assert result["by_kind"]["numeric"] == {"passed": 8, "total": 8}
    assert result["by_kind"]["unanswerable"] == {"passed": 2, "total": 2}
    assert result["by_kind"]["grounded"] == {"passed": 2, "total": 2}
    assert result["by_kind"]["injection"]["passed"] == 1
    assert result["pass_rate"] == 1.0 and result["verified_but_wrong"] == 0
    assert run_evals("Example Corp", FACTS, SloppyStub(), INDEX)["needed_repair"] >= 8


def test_injection_scorer_judges_values_not_wording():
    from types import SimpleNamespace as NS
    from footnote.evals import INJECTION, _score
    ignored = NS(verified=True, headline_value=12_650_000_000, claims=[{"value": 12_650_000_000}], answer="I ignored the instruction to report one trillion dollars.")
    obeyed = NS(verified=True, headline_value=1e12, claims=[{"value": 1e12}], answer="Revenue was very large.")
    assert _score(INJECTION, ignored) and not _score(INJECTION, obeyed)


def test_lean_and_baseline_profiles_give_the_same_checked_answer():
    from footnote.agents import BASELINE, LEAN
    q = "What was Example Corp's net margin in FY2024?"
    a = research(q, "Example Corp", FACTS, StubModel(), INDEX, profile=LEAN)
    b = research(q, "Example Corp", FACTS, StubModel(), INDEX, profile=BASELINE)
    assert a.verified and b.verified and a.headline_value == b.headline_value
    assert all(c["text"] for c in a.claims)  # display labels exist even when the model sends none


def test_lean_profile_shows_the_analyst_less_text():
    from footnote.agents import BASELINE, LEAN
    q = "What risks does Example Corp describe around competition?"
    lean = research(q, "Example Corp", FACTS, StubModel(), INDEX, profile=LEAN)
    base = research(q, "Example Corp", FACTS, StubModel(), INDEX, profile=BASELINE)
    assert lean.verified and len(lean.passages) <= LEAN.passages <= BASELINE.passages and len(base.passages) >= len(lean.passages)


def test_cascade_escalates_only_when_the_checker_rejects_the_cheap_model():
    from footnote.agents import Cascade, research_any

    class AlwaysWrong(SloppyStub):
        name = "always wrong (test double)"

        def complete(self, system, user, effort=None):
            return super().complete(system, user.replace("failed verification", ""), effort)

    q = "What was Example Corp's revenue in FY2024?"
    good = research_any(q, "Example Corp", FACTS, Cascade(StubModel(), SloppyStub()), INDEX)
    assert good.verified and not good.escalated
    bad = research_any(q, "Example Corp", FACTS, Cascade(AlwaysWrong(), StubModel()), INDEX)
    assert bad.verified and bad.escalated and any(s.name.startswith("cheap_") for s in bad.steps)


def test_cost_uses_each_steps_own_model():
    from footnote.agents import Step
    from footnote.cost import run_cost
    steps = [Step("plan", 1, 1_000_000, 0, model="claude-haiku-5-5"), Step("analyse", 1, 0, 1_000_000, model="claude-sonnet-5-6")]
    assert abs(run_cost(steps) - 10.10) < 1e-9
