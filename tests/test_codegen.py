"""Unit tests for generating and executing the ready-to-run xAI Python script."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from openapi_to_xai import ConvertOptions, convert_spec, generate_example_script


def test_generated_script_compiles_and_dry_runs(
    petstore_spec_path: Path,
    tmp_path: Path,
) -> None:
    res = convert_spec(
        petstore_spec_path,
        ConvertOptions(methods=("GET",), path_prefixes=("/pets",), exclude_deprecated=True),
    )
    script_src = generate_example_script(res, model="grok-4.7")

    # Must compile cleanly as valid Python and reference XAI_API_KEY + https://api.x.ai/v1.
    compile(script_src, "<generated_xai_example>", "exec")
    assert "XAI_API_KEY" in script_src
    assert "https://api.x.ai/v1" in script_src

    script_file = tmp_path / "example_petstore.py"
    script_file.write_text(script_src, encoding="utf-8")

    # Dry run works without an XAI_API_KEY.
    clean_env = {k: v for k, v in os.environ.items() if k != "XAI_API_KEY"}
    proc = subprocess.run(
        [sys.executable, str(script_file), "--dry-run"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["base_url"] == "https://api.x.ai/v1"
    assert payload["model"] == "grok-4.7"
    assert len(payload["tools"]) == 2

    # Running without --dry-run and without XAI_API_KEY exits cleanly with clear error.
    proc_no_key = subprocess.run(
        [sys.executable, str(script_file)],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_no_key.returncode == 1
    assert "XAI_API_KEY" in proc_no_key.stderr


def test_generated_script_mocked_openai_tool_loop(
    github_spec_path: Path,
    tmp_path: Path,
) -> None:
    res = convert_spec(github_spec_path, ConvertOptions(operation_ids=("repos/get",)))
    script_src = generate_example_script(res)
    namespace: dict = {}
    exec(compile(script_src, "<generated>", "exec"), namespace)

    tool_call_msg = SimpleNamespace(
        content="",
        tool_calls=[
            SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="repos_get",
                    arguments='{"owner": "xai-org", "repo": "grok-1"}',
                ),
            )
        ],
    )
    final_msg = SimpleNamespace(content="Done inspecting repository.", tool_calls=None)

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=tool_call_msg)]),
        SimpleNamespace(choices=[SimpleNamespace(message=final_msg)]),
    ]

    with (
        patch.dict(os.environ, {"XAI_API_KEY": "test-key"}),
        patch("openai.OpenAI", return_value=mock_client) as mock_openai_cls,
    ):
        output = namespace["run_chat"](prompt="Get xai-org/grok-1")

    mock_openai_cls.assert_called_once_with(
        api_key="test-key",
        base_url="https://api.x.ai/v1",
    )
    assert output["content"] == "Done inspecting repository."
    assert mock_client.chat.completions.create.call_count == 2
