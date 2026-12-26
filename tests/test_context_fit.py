import json
from src import generate as G
from src.utils import load_config

class Response:
    def __init__(self, data):
        self.data = json.dumps(data).encode()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def read(self):
        return self.data

class FakeOpener:
    def open(self, request, timeout=None):
        url = request.full_url
        if url.endswith("/props"):
            return Response({"default_generation_settings": {"n_ctx": 4096}})
        payload = json.loads(request.data.decode())
        if url.endswith("/apply-template"):
            return Response({"prompt": payload["messages"][-1]["content"]})
        if url.endswith("/tokenize"):
            count = payload["content"].count("[S")
            return Response({"tokens": list(range(3100 + 250 * count))})
        raise AssertionError(url)

def test_context_fit_trims_without_mutating_original(monkeypatch):
    import urllib.request
    monkeypatch.setattr(
        urllib.request, "build_opener",
        lambda *args, **kwargs: FakeOpener()
    )
    cfg = load_config("config/config.win.topn.yaml")
    evidence = [
        {
            "id": f"S{i}", "chunk_id": f"c{i}", "paper_id": "p",
            "title": f"Paper {i}", "year": 2025, "section": "Results",
            "page": i, "text": f"Evidence passage {i}."
        }
        for i in (1, 2)
    ]
    fitted, _ = G.fit_evidence_context(
        cfg, "Test question?", evidence, "system_claims_v2.txt"
    )
    assert [x["id"] for x in fitted] == ["S1"]
    assert [x["id"] for x in evidence] == ["S1", "S2"]
