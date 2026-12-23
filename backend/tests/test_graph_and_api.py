from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.agent.graph import build_graph


def test_graph_general_enquiry_routes_to_knowledge():
    graph = build_graph()
    result = graph.invoke({
        "session_id": "graph-test-general",
        "message": "Is there somewhere to swim?",
        "language": "en",
    })
    assert result["current_intent"] == "faq"
    assert result["retrieved_knowledge"]
    assert result["final_response"]


def test_graph_availability_collects_missing_details():
    graph = build_graph()
    result = graph.invoke({
        "session_id": "graph-test-availability",
        "message": "I want to check room availability",
        "language": "en",
    })
    assert result["current_intent"] == "availability"
    assert "check_in" in result["missing_information"]


def test_graph_greeting_does_not_retrieve_hotel_knowledge():
    graph = build_graph()
    result = graph.invoke({
        "session_id": "graph-test-greeting",
        "message": "Hello",
        "language": "en",
    })
    assert result["current_intent"] == "greeting"
    assert result.get("retrieved_knowledge", []) == []


def test_health_and_conversation_api():
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200

        start = client.post("/api/conversations/start", json={"language": "en"})
        assert start.status_code == 200
        session_id = start.json()["session_id"]

        reply = client.post("/api/conversations/message", json={
            "session_id": session_id,
            "message": "Do you have a swimming pool?",
            "language": "en",
        })
        assert reply.status_code == 200
        assert reply.json()["response"]
