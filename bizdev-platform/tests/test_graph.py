from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agents import FakeBackend
from app.graph import build_graph


def make(threshold=60):
    updates: list[tuple[int, dict]] = []
    graph = build_graph(
        FakeBackend(), InMemorySaver(), lambda i, **f: updates.append((i, f)), threshold
    )
    return graph, updates


CFG = {"configurable": {"thread_id": "t1"}}


def test_good_lead_pauses_for_human_review():
    graph, _ = make()
    out = graph.invoke({"lead_id": 1, "company_name": "Acme"}, CFG)
    assert "__interrupt__" in out
    assert out["draft"]["subject"] == "An idea for Acme"
    assert graph.get_state(CFG).next == ("human_review",)


def test_bad_fit_is_disqualified_without_drafting():
    graph, updates = make()
    out = graph.invoke({"lead_id": 1, "company_name": "Acme", "notes": "bad fit"}, CFG)
    assert out["status"] == "disqualified"
    assert "draft" not in out
    assert graph.get_state(CFG).next == ()


def test_threshold_controls_routing():
    graph, _ = make(threshold=90)  # fake scores good leads at 80
    out = graph.invoke({"lead_id": 1, "company_name": "Acme"}, CFG)
    assert out["status"] == "disqualified"


def test_resume_with_edits_approves_edited_draft():
    graph, updates = make()
    graph.invoke({"lead_id": 1, "company_name": "Acme"}, CFG)
    out = graph.invoke(Command(resume={"approved": True, "body": "Edited"}), CFG)
    assert out["status"] == "approved"
    assert out["draft"] == {"subject": "An idea for Acme", "body": "Edited"}
    assert updates[-1][1]["status"] == "approved"


def test_resume_with_rejection():
    graph, _ = make()
    graph.invoke({"lead_id": 1, "company_name": "Acme"}, CFG)
    out = graph.invoke(Command(resume={"approved": False, "feedback": "too pushy"}), CFG)
    assert out["status"] == "rejected"
