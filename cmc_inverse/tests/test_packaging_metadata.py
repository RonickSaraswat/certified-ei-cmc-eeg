from __future__ import annotations

import importlib
import tomllib
from pathlib import Path


def test_pyproject_exposes_current_b3_operational_scripts() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    expected = {
        "cmc-run-b3-laplace-map-contrasts": (
            "cmc_inverse.scripts.run_b3_laplace_map_contrasts:main"
        ),
        "cmc-audit-b3-runs": "cmc_inverse.scripts.audit_b3_runs:main",
        "cmc-preflight-b3-tight-retry": (
            "cmc_inverse.scripts.preflight_b3_tight_retry:main"
        ),
        "cmc-audit-b3-tight-retry": "cmc_inverse.scripts.audit_b3_tight_retry:main",
        "cmc-compare-b3-certificate": "cmc_inverse.scripts.compare_b3_certificate:main",
        "cmc-check-claim-boundaries": (
            "cmc_inverse.scripts.check_claim_boundaries:main"
        ),
    }

    for name, target in expected.items():
        assert scripts.get(name) == target
        module_name, function_name = target.split(":")
        module = importlib.import_module(module_name)
        assert callable(getattr(module, function_name))


def test_pyproject_packages_yaml_configs() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["tool"]["setuptools"]["package-data"]["cmc_inverse.configs"] == [
        "*.yaml"
    ]
