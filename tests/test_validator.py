"""Unit tests for strict OpenAI/xAI tool-calling validation rules."""

from __future__ import annotations

import copy

from openapi_to_xai import validate_tool, validate_tools


def _valid_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "options": {
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "unit": {"type": "string", "enum": ["c", "f"]},
                                },
                                "required": ["unit"],
                                "additionalProperties": False,
                            },
                            {"type": "null"},
                        ]
                    },
                },
                "required": ["city", "options"],
                "additionalProperties": False,
            },
        },
    }


def test_valid_strict_tool_passes() -> None:
    res = validate_tools([_valid_tool()])
    assert res.valid is True
    assert res.errors == []


def test_detects_missing_strict_additional_properties_and_required() -> None:
    tool = _valid_tool()
    tool["function"]["strict"] = False
    del tool["function"]["parameters"]["additionalProperties"]
    tool["function"]["parameters"]["required"] = ["city"]
    tool["function"]["parameters"]["properties"]["options"]["anyOf"][0]["additionalProperties"] = True

    res = validate_tool(tool)
    assert res.valid is False
    messages = "\n".join(e.message for e in res.errors)
    assert "strict" in messages
    assert "additionalProperties" in messages
    assert "options" in messages


def test_detects_unsupported_keywords_and_bad_names() -> None:
    tool = _valid_tool()
    tool["function"]["name"] = "repos/get"
    tool["function"]["description"] = "a" * 1025
    tool["function"]["parameters"]["properties"]["city"]["format"] = "hostname"
    tool["function"]["parameters"]["properties"]["city"]["minLength"] = 2

    res = validate_tool(tool)
    assert res.valid is False
    paths = {e.path for e in res.errors}
    assert "function.name" in paths
    assert "function.description" in paths
    assert "function.parameters.properties.city.format" in paths
    assert "function.parameters.properties.city.minLength" in paths


def test_detects_depth_limit_duplicates_and_tool_count_warning() -> None:
    # Build 6 nested object levels inside parameters (exceeds xAI max_depth=5).
    deep_obj: dict = {
        "type": "object",
        "properties": {"leaf": {"type": "string"}},
        "required": ["leaf"],
        "additionalProperties": False,
    }
    for level in range(6):
        deep_obj = {
            "type": "object",
            "properties": {f"level_{level}": deep_obj},
            "required": [f"level_{level}"],
            "additionalProperties": False,
        }

    deep_tool = {
        "type": "function",
        "function": {
            "name": "too_deep",
            "description": "Deeply nested payload",
            "strict": True,
            "parameters": deep_obj,
        },
    }
    res = validate_tool(deep_tool, max_depth=5)
    assert res.valid is False
    assert any("nesting depth" in e.message for e in res.errors)

    # Duplicate names + >20 tools warning
    tools = []
    for i in range(21):
        t = copy.deepcopy(_valid_tool())
        t["function"]["name"] = f"tool_{i}"
        tools.append(t)
    tools[1]["function"]["name"] = "tool_0"

    coll_res = validate_tools(tools)
    assert coll_res.valid is False
    assert any("Duplicate tool function name" in e.message for e in coll_res.errors)
    assert any("at most 20 tools" in w.message for w in coll_res.warnings)


def test_detects_depth_limit_across_defs_refs() -> None:
    defs = {
        f"Level{i}": {
            "type": "object",
            "properties": {
                "next": {"$ref": f"#/$defs/Level{i + 1}"}
                if i < 6
                else {"type": "string"}
            },
            "required": ["next"],
            "additionalProperties": False,
        }
        for i in range(1, 7)
    }
    tool = {
        "type": "function",
        "function": {
            "name": "deep_ref_chain",
            "description": "Tests nesting depth across $defs references.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"start": {"$ref": "#/$defs/Level1"}},
                "required": ["start"],
                "additionalProperties": False,
                "$defs": defs,
            },
        },
    }
    res = validate_tool(tool, max_depth=5)
    assert res.valid is False
    assert any("nesting depth" in e.message for e in res.errors)
