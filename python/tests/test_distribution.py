from importlib import metadata

import huggingface_hub

from detars_pii import Detector, MODEL_REPO, MODEL_REVISION


def test_default_loader_uses_pinned_public_bundle(monkeypatch, tmp_path):
    calls = []
    loaded = []

    def snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        kwargs["local_dir"].mkdir(parents=True)
        for name in kwargs["allow_patterns"]:
            (kwargs["local_dir"] / name).touch()

    def open_local(self, model_dir, *, threads):
        loaded.append((model_dir, threads))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(Detector, "__init__", open_local)
    Detector.from_pretrained(cache_dir=tmp_path, threads=2)
    Detector.from_pretrained(cache_dir=tmp_path, threads=2)
    Detector.from_pretrained(cache_dir=tmp_path, threads=2, local_files_only=True)

    assert MODEL_REVISION == "26496c8f4547bf168d0b37d8ce23503168092f99"
    local = tmp_path / "detars-pii" / MODEL_REVISION
    (repo, options), = calls
    assert repo == MODEL_REPO
    assert options["revision"] == MODEL_REVISION
    assert options["local_dir"] == local
    assert options["token"] is False
    assert options["allow_patterns"].count("config.json") == 1
    assert {"manifest.json", "encoder.onnx", "encoder.onnx.data", "heads.npz"}.issubset(options["allow_patterns"])
    assert loaded == [(local, 2)] * 3
    project_urls = metadata.metadata("detars-pii").get_all("Project-URL")
    assert f"Model, https://huggingface.co/{MODEL_REPO}" in project_urls


def test_legacy_imports_reexport_canonical_apis():
    from detars_pii import mcp, presidio
    from detars_pii_integrations import mcp_server, presidio as legacy_presidio

    assert mcp_server.create_server is mcp.create_server
    assert mcp_server.main is mcp.main
    assert legacy_presidio.DeTarsRecognizer is presidio.DeTarsRecognizer
    assert legacy_presidio.ENTITY_TYPES is presidio.ENTITY_TYPES
