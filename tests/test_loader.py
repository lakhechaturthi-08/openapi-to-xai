"""Unit tests for OpenAPI 3.0/3.1 YAML and JSON spec loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from openapi_to_xai import SpecError, load_spec, load_spec_file, load_spec_text


def test_load_petstore_yaml_and_sanitize_types(petstore_spec_path: Path) -> None:
    spec = load_spec_file(petstore_spec_path)
    assert spec["openapi"] == "3.0.3"
    assert spec["info"]["title"] == "Swagger Petstore - OpenAPI 3.0"
    # YAML unquoted date example (2025-01-15) and integer response key (200) must be JSON-safe strings.
    birth_example = spec["components"]["schemas"]["NewPet"]["properties"]["birthDate"]["example"]
    assert birth_example == "2025-01-15"
    assert "200" in spec["paths"]["/pets"]["get"]["responses"]


def test_load_github_json_spec(github_spec_path: Path) -> None:
    spec = load_spec(github_spec_path)
    assert spec["openapi"] == "3.1.0"
    assert "/repos/{owner}/{repo}" in spec["paths"]


def test_load_spec_from_inline_yaml_and_dict() -> None:
    yaml_text = """
openapi: "3.0.1"
info:
  title: Inline API
  version: "1.0"
paths:
  /ping:
    get:
      responses:
        200:
          description: ok
"""
    spec_from_str = load_spec(yaml_text)
    assert spec_from_str["openapi"] == "3.0.1"

    spec_from_dict = load_spec(spec_from_str)
    assert spec_from_dict["paths"]["/ping"]["get"]["responses"]["200"]["description"] == "ok"


def test_reject_swagger_2_and_invalid_specs(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="Swagger 2.0 is not supported"):
        load_spec_text('{"swagger": "2.0", "paths": {}}', format_hint="json")

    with pytest.raises(SpecError, match="Unsupported or missing OpenAPI version"):
        load_spec({"openapi": "2.0.0", "paths": {}})

    with pytest.raises(SpecError, match="must define a 'paths' object"):
        load_spec({"openapi": "3.0.0", "info": {"title": "No paths"}})

    missing_file = tmp_path / "does_not_exist.yaml"
    with pytest.raises(SpecError, match="not found"):
        load_spec(missing_file)

    with pytest.raises(SpecError, match="empty"):
        load_spec_text("   \n  ")
