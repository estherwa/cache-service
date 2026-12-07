def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_full_flow_create_then_approve(client):
    r = client.post("/leads", json={"company_name": "Acme", "website": "https://acme.test"})
    assert r.status_code == 201
    lead = r.json()
    assert lead["status"] == "pending_approval"
    assert lead["research"]["industry"] == "Software"
    assert lead["qualification"]["score"] == 80
    assert lead["draft"]["subject"] == "An idea for Acme"

    r = client.post(f"/leads/{lead['id']}/approval", json={"approved": True, "subject": "Hi"})
    assert r.status_code == 200
    assert r.json()["status"] == "approved"
    assert r.json()["draft"]["subject"] == "Hi"


def test_reject_stores_feedback(client):
    lead = client.post("/leads", json={"company_name": "Acme"}).json()
    r = client.post(
        f"/leads/{lead['id']}/approval", json={"approved": False, "feedback": "too long"}
    )
    assert r.json()["status"] == "rejected"
    assert r.json()["review_feedback"] == "too long"


def test_disqualified_lead_cannot_be_approved(client):
    lead = client.post("/leads", json={"company_name": "Acme", "notes": "bad fit"}).json()
    assert lead["status"] == "disqualified"
    assert lead["draft"] is None
    r = client.post(f"/leads/{lead['id']}/approval", json={"approved": True})
    assert r.status_code == 409


def test_list_filter_and_stats(client):
    client.post("/leads", json={"company_name": "A"})
    client.post("/leads", json={"company_name": "B", "notes": "bad fit"})
    assert len(client.get("/leads").json()) == 2
    pending = client.get("/leads", params={"status": "pending_approval"}).json()
    assert [lead["company_name"] for lead in pending] == ["A"]
    stats = client.get("/stats").json()
    assert stats["total"] == 2 and stats["disqualified"] == 1


def test_unknown_lead_404(client):
    assert client.get("/leads/999").status_code == 404


def test_agent_failure_marks_lead_failed():
    from fastapi.testclient import TestClient

    from app.agents import FakeBackend
    from app.config import Settings
    from app.main import create_app

    class Broken(FakeBackend):
        def research(self, lead):
            raise RuntimeError("model down")

    app = create_app(Settings(database_url="sqlite://", llm_backend="fake"), Broken())
    with TestClient(app) as c:
        lead = c.post("/leads", json={"company_name": "Acme"}).json()
    assert lead["status"] == "failed"
    assert "model down" in lead["error"]
