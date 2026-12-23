from fastapi.testclient import TestClient

from gaprag import api


def test_health_ok():
    client = TestClient(api.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_endpoint(pipeline):
    api._pipeline = pipeline  # inject the offline test pipeline
    try:
        client = TestClient(api.app)
        resp = client.post("/chat", json={"query": "What is chunk overlap?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"]
        assert data["route"] in {"retrieve", "direct"}
        assert "trace" in data and data["trace"]["total_tokens"] >= 0
        assert data["session_id"]
    finally:
        api._pipeline = None


def test_chat_stream_emits_node_events_then_done(pipeline):
    api._pipeline = pipeline
    try:
        client = TestClient(api.app)
        resp = client.post("/chat/stream", json={"query": "What is FAISS?", "session_id": "s9"})
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = [line[7:] for line in resp.text.splitlines() if line.startswith("event: ")]
        assert events == ["input_guard", "route", "retrieve", "generate", "output_guard", "done"]
        assert pipeline.conversations.history("s9")  # the turn was remembered
    finally:
        api._pipeline = None
