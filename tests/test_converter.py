"""Unit tests for endpoint conversion and filtering on Petstore & GitHub specs."""

from __future__ import annotations

from pathlib import Path

import pytest

from openapi_to_xai import ConvertOptions, SpecError, convert_spec, convert_spec_file


def test_convert_full_petstore_yaml(petstore_spec_path: Path) -> None:
    result = convert_spec_file(petstore_spec_path)
    assert result.openapi_version == "3.0.3"
    assert result.spec_title == "Swagger Petstore - OpenAPI 3.0"
    assert result.base_url == "https://petstore3.swagger.io/api/v3"
    assert result.validation is not None
    assert result.validation.valid is True

    names = [t["function"]["name"] for t in result.tools]
    assert names == [
        "listPets",
        "createPet",
        "showPetById",
        "deletePet",
        "findPetsByStatus",
        "placeOrder",
    ]

    # Operation-level parameter overrides path-item parameter in showPetById (integer vs string).
    show_pet = next(t for t in result.tools if t["function"]["name"] == "showPetById")
    assert show_pet["function"]["parameters"]["properties"]["petId"]["type"] == "integer"

    # Optional query params on listPets are nullable & required; header X-Trace-Id excluded by default.
    list_pets = next(t for t in result.tools if t["function"]["name"] == "listPets")
    list_props = list_pets["function"]["parameters"]["properties"]
    assert set(list_props.keys()) == {"limit", "tag"}
    assert list_props["limit"]["type"] == ["integer", "null"]
    assert list_props["tag"]["type"] == ["string", "null"]

    # RequestBody in createPet is flattened and enum/nullable/oneOf normalized cleanly.
    create_pet = next(t for t in result.tools if t["function"]["name"] == "createPet")
    create_props = create_pet["function"]["parameters"]["properties"]
    assert "name" in create_props
    assert create_props["name"]["type"] == "string"
    assert "anyOf" in create_props["status"] or create_props["status"]["enum"] == [
        "available",
        "pending",
        "sold",
    ]
    assert create_props["birthDate"]["type"] == ["string", "null"]
    assert "anyOf" in create_props["adoptionOption"]


def test_convert_full_github_openapi31_json(github_spec_path: Path) -> None:
    result = convert_spec_file(github_spec_path)
    assert result.openapi_version == "3.1.0"
    assert result.base_url == "https://api.github.com"
    assert result.validation is not None
    assert result.validation.valid is True

    names = [t["function"]["name"] for t in result.tools]
    assert names == [
        "repos_get",
        "repos_update",
        "issues_list-for-repo",
        "issues_create",
        "issues_create-comment",
        "repos_list-for-org",
    ]

    # Long description on repos_get is truncated to <= 1024 chars.
    repos_get = next(t for t in result.tools if t["function"]["name"] == "repos_get")
    assert len(repos_get["function"]["description"]) <= 1024
    assert repos_get["function"]["description"].endswith("...")

    # Recursive CommentNode in issues_create-comment uses $defs safely.
    comment_tool = next(
        t for t in result.tools if t["function"]["name"] == "issues_create-comment"
    )
    comment_params = comment_tool["function"]["parameters"]
    assert "$defs" in comment_params
    assert "CommentNode" in comment_params["$defs"]
    assert set(comment_params["properties"].keys()) == {
        "owner",
        "repo",
        "issue_number",
        "body",
        "replies",
    }


def test_filter_by_method_and_path_prefix(
    petstore_spec_path: Path,
    github_spec_path: Path,
) -> None:
    pet_gets = convert_spec(
        petstore_spec_path,
        ConvertOptions(methods=("get",), path_prefixes=("/pets",), exclude_deprecated=True),
    )
    assert [t["function"]["name"] for t in pet_gets.tools] == ["listPets", "showPetById"]

    gh_issues_posts = convert_spec(
        github_spec_path,
        ConvertOptions(methods=("POST",), path_prefixes=("repos/{owner}/{repo}/issues",)),
    )
    assert [t["function"]["name"] for t in gh_issues_posts.tools] == [
        "issues_create",
        "issues_create-comment",
    ]


def test_include_headers_nest_body_and_name_deduplication(petstore_spec_path: Path) -> None:
    res = convert_spec(
        petstore_spec_path,
        ConvertOptions(include_headers=True, flatten_body=False, operation_ids=("listPets", "createPet")),
    )
    list_pets, create_pet = res.tools
    assert "X-Trace-Id" in list_pets["function"]["parameters"]["properties"]
    assert set(create_pet["function"]["parameters"]["properties"].keys()) == {"body"}

    # Invalid HTTP method filter raises clear error.
    with pytest.raises(SpecError, match="Unsupported HTTP method"):
        convert_spec(petstore_spec_path, ConvertOptions(methods=("CONNECT",)))

    # Collision & >64-char operationId sanitization.
    dup_spec = {
        "openapi": "3.0.0",
        "info": {"title": "Dup", "version": "1.0"},
        "paths": {
            "/a": {"get": {"operationId": "x" * 70}},
            "/b": {"get": {"operationId": "x" * 70}},
        },
    }
    dup_res = convert_spec(dup_spec)
    dup_names = [t["function"]["name"] for t in dup_res.tools]
    assert len(dup_names[0]) == 64
    assert len(dup_names[1]) == 64
    assert dup_names[0] != dup_names[1]
