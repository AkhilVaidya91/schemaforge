from fastapi.testclient import TestClient

from schemaforge.api import create_app
from schemaforge.core import ExtractResult


class StubSF:
    def __init__(self):
        self.calls = []

    def extract(self, document, schema, strategy="fieldwise", prompt=None, constrained=True):
        self.calls.append((document, strategy, prompt.k, prompt.mode))
        return ExtractResult(data={"a": "x"}, text='{"a":"x"}', parsed=True, compliant=True, fully_valid=True, errors=[],
                             post_errors=[], metrics={"total_time": 0.1}, fields=[], grounding_rate=1.0)


def test_api_routes():
    sf = StubSF()
    client = TestClient(create_app(sf=sf))
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/extract", json={"document": "a: x", "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
                                      "strategy": "single", "k": 0, "cards": False})
    assert r.status_code == 200 and r.json()["data"] == {"a": "x"} and r.json()["compliant"]
    assert sf.calls == [("a: x", "single", 0, "none")]
    show = client.post("/prompts/show", json={"schema": {"type": "object", "properties": {"due_date": {"type": "string"}}}}).json()
    assert show[0]["type"] == "date" and show[0]["source"].startswith("name")
