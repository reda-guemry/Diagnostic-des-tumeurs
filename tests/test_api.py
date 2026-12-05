from diagnostic_des_tumeurs import api
from diagnostic_des_tumeurs.config.paths import Paths


def test_root_endpoint_metadata():
    payload = api.root()

    assert payload["service"] == "brain-tumour-inference"
    assert payload["docs"] == "/docs"


def test_health_is_liveness_only():
    assert api.health() == {"status": "ok"}


def test_ready_is_degraded_without_models(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_paths", lambda: Paths.from_root(tmp_path))

    response = api.ready()

    assert response.status_code == 503
    assert b"degraded" in response.body
