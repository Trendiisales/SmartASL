"""DINOv2 code must load from the copy baked into the image, not GitHub (403 rate limit broke cold starts)."""
import importlib.util
from pathlib import Path

import torch

# Load by path: putting shubert-demo on sys.path would shadow app modules (it has its own app.py).
_SRC = Path(__file__).resolve().parents[1] / "shubert-demo" / "dinov2_features.py"
_spec = importlib.util.spec_from_file_location("dinov2_features_under_test", _SRC)
dinov2_features = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dinov2_features)


def test_uses_baked_local_copy(tmp_path, monkeypatch):
    repo = tmp_path / "facebookresearch_dinov2_main"
    repo.mkdir()
    (repo / "hubconf.py").write_text("")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    assert dinov2_features.dinov2_hub_args() == (str(repo), "local")


def test_falls_back_to_github_without_local_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    assert dinov2_features.dinov2_hub_args() == ("facebookresearch/dinov2:main", "github")


def test_dockerfile_bakes_hub_copy_where_loader_looks():
    docker = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text()
    assert "TORCH_HOME=/app/.torch" in docker
    assert f"/app/.torch/hub/{dinov2_features.DINOV2_HUB_NAME}" in docker
