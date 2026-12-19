"""Generate a ready-to-run Python example script for xAI's OpenAI-compatible API."""

from __future__ import annotations

import pprint
from typing import Any

from .models import (
    DEFAULT_XAI_MODEL,
    XAI_BASE_URL,
    ConversionResult,
    EndpointToolMetadata,
)


def _format_python_literal(value: Any) -> str:
    """Format a Python data structure cleanly as valid Python source code."""
    return pprint.pformat(value, indent=2, width=100, sort_dicts=False)


def _default_prompt(tools: list[dict[str, Any]], spec_title: str | None) -> str:
    """Choose a helpful default prompt referencing the first few generated tools."""
    names = [
        t["function"]["name"]
        for t in tools[:3]
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    ]
    api_label = spec_title or "this API"
    if not names:
        return f"Explain what tools are available for {api_label}."
    if len(names) == 1:
        return f"Help me interact with {api_label} using the `{names[0]}` tool with sensible sample parameters."
    joined = ", ".join(f"`{n}`" for n in names)
    return f"Help me interact with {api_label}. Choose an appropriate tool from {joined} and prepare a sample call."


def generate_example_script(
    result: ConversionResult | list[dict[str, Any]],
    *,
    metadata: list[EndpointToolMetadata] | None = None,
    model: str = DEFAULT_XAI_MODEL,
    base_url: str = XAI_BASE_URL,
    prompt: str | None = None,
) -> str:
    """Generate a standalone, runnable Python script targeting xAI using XAI_API_KEY."""
    if isinstance(result, ConversionResult):
        tools = result.tools
        meta_list = result.metadata if metadata is None else metadata
        spec_title = result.spec_title
    else:
        tools = result
        meta_list = metadata or []
        spec_title = None

    endpoints_map = {m.tool_name: m.to_dict() for m in meta_list}
    tools_literal = _format_python_literal(tools)
    endpoints_literal = _format_python_literal(endpoints_map)
    chosen_prompt = prompt or _default_prompt(tools, spec_title)
    header_title = spec_title or "OpenAPI Spec"

    return f'''#!/usr/bin/env python3
"""Ready-to-run xAI function-calling example generated from {header_title!r}.

Prerequisites:
    pip install openai
    export XAI_API_KEY="your-xai-api-key"   # PowerShell: $env:XAI_API_KEY = "your-xai-api-key"

Usage:
    python example_xai_tools.py
    python example_xai_tools.py --dry-run
    python example_xai_tools.py --prompt "List available pets with limit 5"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

XAI_BASE_URL = {base_url!r}
DEFAULT_MODEL = os.environ.get("XAI_MODEL", {model!r})
DEFAULT_PROMPT = {chosen_prompt!r}

TOOLS: list[dict[str, Any]] = {tools_literal}

TOOL_ENDPOINTS: dict[str, dict[str, Any]] = {endpoints_literal}


def dispatch_tool_call(tool_name: str, arguments: dict[str, Any]) -> str:
    """Handle a tool call requested by Grok.

    Replace this stub with real HTTP execution (e.g., via httpx or requests)
    using `TOOL_ENDPOINTS[tool_name]` for method, path template, and parameter mapping.
    """
    endpoint = TOOL_ENDPOINTS.get(tool_name, {{}})
    result = {{
        "status": "simulated",
        "tool": tool_name,
        "http_method": endpoint.get("method"),
        "http_path": endpoint.get("path"),
        "base_url": endpoint.get("base_url"),
        "arguments": arguments,
    }}
    return json.dumps(result)


def run_chat(
    *,
    prompt: str,
    model: str = DEFAULT_MODEL,
    dry_run: bool = False,
    max_turns: int = 5,
) -> dict[str, Any]:
    """Send a strict tool-calling chat completion request to xAI."""
    messages: list[dict[str, Any]] = [
        {{
            "role": "system",
            "content": "You are a helpful API assistant. Use the provided strict tools when appropriate.",
        }},
        {{"role": "user", "content": prompt}},
    ]

    if dry_run:
        payload = {{
            "base_url": XAI_BASE_URL,
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
        }}
        print(json.dumps(payload, indent=2))
        return payload

    api_key = os.environ.get("XAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "XAI_API_KEY environment variable is not set. "
            "Export XAI_API_KEY before running without --dry-run."
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The 'openai' package is required to call xAI's API. Install it with: pip install openai"
        ) from exc

    client = OpenAI(api_key=api_key, base_url=XAI_BASE_URL)

    for _ in range(max_turns):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        message = response.choices[0].message

        if not getattr(message, "tool_calls", None):
            print(message.content or "")
            return {{"content": message.content, "messages": messages}}

        assistant_msg: dict[str, Any] = {{
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {{
                    "id": tc.id,
                    "type": "function",
                    "function": {{
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }},
                }}
                for tc in message.tool_calls
            ],
        }}
        messages.append(assistant_msg)

        for tc in message.tool_calls:
            parsed_args = json.loads(tc.function.arguments)
            print(f"[tool_call] {{tc.function.name}}({{json.dumps(parsed_args)}})")
            tool_output = dispatch_tool_call(tc.function.name, parsed_args)
            messages.append(
                {{
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }}
            )

    print("Reached max tool-calling turns without a final text response.")
    return {{"messages": messages}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run strict OpenAI-compatible tool calling against xAI's API."
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="User prompt sent to Grok.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"xAI model name (default: {{DEFAULT_MODEL}}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the request payload without calling xAI's API.",
    )
    args = parser.parse_args(argv)

    try:
        run_chat(prompt=args.prompt, model=args.model, dry_run=args.dry_run)
    except RuntimeError as exc:
        print(f"Error: {{exc}}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
