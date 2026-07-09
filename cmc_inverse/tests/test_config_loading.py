from __future__ import annotations

from importlib import resources
from pathlib import Path

import pytest

from cmc_inverse.utils.config import load_config


def test_load_config_resolves_packaged_config_from_non_repo_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    cfg = load_config("cmc_inverse/configs/small_synthetic.yaml")

    assert cfg["simulation"]["n_regions"] == 8
    assert cfg["model"]["graph_block_type"] == "relational"


def test_load_config_resolves_packaged_config_basename_from_non_repo_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    cfg = load_config("small_synthetic.yaml")

    assert cfg["simulation"]["n_regions"] == 8
    assert cfg["training"]["seed"] == 0


def test_all_packaged_yaml_configs_load_by_basename_from_non_repo_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config_names = sorted(
        item.name
        for item in resources.files("cmc_inverse.configs").iterdir()
        if item.name.endswith((".yaml", ".yml"))
    )

    assert "small_synthetic.yaml" in config_names
    assert "default.yaml" in config_names

    for config_name in config_names:
        cfg = load_config(config_name)
        assert "simulation" in cfg, config_name
        assert "model" in cfg, config_name
