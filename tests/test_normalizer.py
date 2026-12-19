"""Unit tests for strict schema normalization and keyword stripping."""

from __future__ import annotations

from typing import Any

from openapi_to_xai import ConvertOptions, convert_spec


def _collect_keys(node: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(node, dict):
        for k, v in node.items():
            keys.add(k)
            keys.update(_collect_keys(v))
    elif isinstance(node, list):
        for item in node:
            keys.update(_collect_keys(item))
    return keys


def test_strips_unsupported_keywords_and_preserves_optional_hints() -> None:
    spec = {
        "openapi": "3.0.3",
        "info": {"title": "Test", "version": "1.0"},
        "paths": {
            "/users": {
                "post": {
                    "operationId": "createUser",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["email"],
                                    "properties": {
                                        "email": {
                                            "type": "string",
                                            "format": "email",
                                            "minLength": 5,
                                            "maxLength": 120,
                                            "pattern": "^.+@.+$",
                                            "title": "Email Address",
                                            "example": "a@b.com",
                                            "x-pii": True,
                                        },
                                        "age": {
                                            "type": "integer",
                                            "minimum": 0,
                                            "maximum": 150,
                                            "default": 18,
                                        },
                                    },
                                }
                            }
                        },
                    },
                }
            }
        },
    }

    res = convert_spec(spec)
    params = res.tools[0]["function"]["parameters"]
    keys = _collect_keys(params)
    for forbidden in (
        "format",
        "minLength",
        "maxLength",
        "pattern",
        "title",
        "example",
        "x-pii",
        "minimum",
        "maximum",
        "default",
    ):
        assert forbidden not in keys
        assert forbidden in res.stripped_keywords

    assert params["additionalProperties"] is False
    assert set(params["required"]) == {"email", "age"}
    assert params["properties"]["email"]["type"] == "string"
    assert params["properties"]["age"]["type"] == ["integer", "null"]

    res_hints = convert_spec(spec, ConvertOptions(preserve_hints=True))
    email_desc = res_hints.tools[0]["function"]["parameters"]["properties"]["email"]["description"]
    assert "format: email" in email_desc
    assert "minLength: 5" in email_desc


def test_allof_inheritance_and_required_override() -> None:
    spec = {
        "openapi": "3.0.0",
        "info": {"title": "AllOf", "version": "1.0"},
        "paths": {
            "/items": {
                "post": {
                    "operationId": "createItem",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "allOf": [
                                        {"$ref": "#/components/schemas/BaseItem"},
                                        {
                                            "type": "object",
                                            "required": ["sku"],
                                            "properties": {
                                                "price": {"type": "number", "minimum": 0}
                                            },
                                        },
                                    ]
                                }
                            }
                        },
                    },
                }
            }
        },
        "components": {
            "schemas": {
                "BaseItem": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "sku": {"type": "string"},
                    },
                }
            }
        },
    }

    res = convert_spec(spec)
    props = res.tools[0]["function"]["parameters"]["properties"]
    assert "allOf" in res.stripped_keywords
    # Both name and sku were required across the merged allOf branches -> non-nullable strings.
    assert props["name"]["type"] == "string"
    assert props["sku"]["type"] == "string"
    # price was optional in branch 2 -> nullable.
    assert props["price"]["type"] == ["number", "null"]


def test_oneof_const_prefix_items_boolean_schemas_and_cycles() -> None:
    spec = {
        "openapi": "3.1.0",
        "info": {"title": "Draft 2020-12 Features", "version": "1.0"},
        "paths": {
            "/nodes": {
                "post": {
                    "operationId": "createNode",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["kind", "tree"],
                                    "properties": {
                                        "kind": {"const": "branch"},
                                        "selector": {
                                            "oneOf": [
                                                {"type": "string"},
                                                {"type": "integer"},
                                                {"type": "null"},
                                            ]
                                        },
                                        "coords": {
                                            "type": "array",
                                            "prefixItems": [
                                                {"type": "number"},
                                                {"type": "number"},
                                            ],
                                        },
                                        "extra": {
                                            "type": "object",
                                            "additionalProperties": True,
                                        },
                                        "tree": {"$ref": "#/components/schemas/TreeNode"},
                                    },
                                }
                            }
                        },
                    },
                }
            }
        },
        "components": {
            "schemas": {
                "TreeNode": {
                    "type": "object",
                    "required": ["label"],
                    "properties": {
                        "label": {"type": "string"},
                        "child": {
                            "anyOf": [
                                {"$ref": "#/components/schemas/TreeNode"},
                                {"type": "null"},
                            ]
                        },
                    },
                }
            }
        },
    }

    res = convert_spec(spec)
    params = res.tools[0]["function"]["parameters"]
    props = params["properties"]

    # const -> enum
    assert props["kind"] == {"type": "string", "enum": ["branch"]}

    # oneOf -> anyOf with null preserved once
    assert "anyOf" in props["selector"]
    assert {"type": "null"} in props["selector"]["anyOf"]

    # prefixItems -> items
    assert props["coords"]["type"] == ["array", "null"]
    assert "anyOf" in props["coords"]["items"]

    # freeform additionalProperties: true -> false
    extra_obj = next(b for b in props["extra"]["anyOf"] if b.get("type") == "object")
    assert extra_obj["additionalProperties"] is False
    assert extra_obj["properties"] == {}
    assert extra_obj["required"] == []

    # recursive $ref hoisted cleanly into $defs
    assert props["tree"] == {"$ref": "#/$defs/TreeNode"}
    assert "TreeNode" in params["$defs"]
    assert params["$defs"]["TreeNode"]["additionalProperties"] is False


def test_mutually_recursive_schemas_resolve_cleanly() -> None:
    spec = {
        "openapi": "3.0.3",
        "info": {"title": "Mutual", "version": "1.0"},
        "paths": {
            "/threads": {
                "post": {
                    "operationId": "createThread",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["root"],
                                    "properties": {
                                        "root": {"$ref": "#/components/schemas/Author"},
                                    },
                                }
                            }
                        },
                    },
                }
            }
        },
        "components": {
            "schemas": {
                "Author": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "latest_post": {"$ref": "#/components/schemas/Post"},
                    },
                },
                "Post": {
                    "type": "object",
                    "required": ["title"],
                    "properties": {
                        "title": {"type": "string"},
                        "author": {"$ref": "#/components/schemas/Author"},
                    },
                },
            }
        },
    }

    res = convert_spec(spec)
    params = res.tools[0]["function"]["parameters"]
    assert params["properties"]["root"] == {"$ref": "#/$defs/Author"}
    assert "Author" in params["$defs"]
    author_def = params["$defs"]["Author"]
    assert (
        author_def["properties"]["latest_post"]["anyOf"][0]["properties"]["author"]["anyOf"][0]
        == {"$ref": "#/$defs/Author"}
    )
