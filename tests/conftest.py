"""Shared pytest fixtures for openapi_to_xai tests."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def petstore_spec_path() -> Path:
    """Return path to the sample OpenAPI 3.0 Petstore YAML spec."""
    return FIXTURES_DIR / "petstore_openapi30.yaml"


@pytest.fixture
def github_spec_path() -> Path:
    """Return path to the sample OpenAPI 3.1 GitHub JSON spec."""
    return FIXTURES_DIR / "github_openapi31.json"
