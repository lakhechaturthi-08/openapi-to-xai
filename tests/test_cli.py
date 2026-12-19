"""End-to-end CLI tests for openapi-to-xai."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from openapi_to_xai.cli import main


def test_cli_filters_outputs_and_validates(
    petstore_spec_path: Path,
    tmp_path: Path,
) -> None:
    tools_out = tmp_path / "petstore_tools.json"
    meta_out = tmp_path / "petstore_meta.json"
    script_out = tmp_path / "run_petstore.py"

    rc = main(
        [
            str(petstore_spec_path),
            "-m",
            "GET",
            "-m",
            "POST",
            "-p",
            "/pets",
            "--exclude-deprecated",
            "-o",
            str(tools_out),
            "--metadata-output",
            str(meta_out),
            "--example-script",
            str(script_out),
            "--verbose",
        ]
    )
    assert rc == 0
    tools = json.loads(tools_out.read_text(encoding="utf-8"))
    assert [t["function"]["name"] for t in tools] == [
        "listPets",
        "createPet",
        "showPetById",
    ]

    meta = json.loads(meta_out.read_text(encoding="utf-8"))
    assert len(meta) == 3
    assert meta[0]["method"] == "GET"
    assert meta[0]["path"] == "/pets"

    assert script_out.exists()
    assert "XAI_API_KEY" in script_out.read_text(encoding="utf-8")

    # Validate the generated JSON file directly using --validate-tools.
    assert main(["--validate-tools", str(tools_out)]) == 0


def test_cli_validate_tools_detects_invalid_file(tmp_path: Path) -> None:
    bad_tools = tmp_path / "bad_tools.json"
    bad_tools.write_text(
        json.dumps([{"type": "function", "function": {"name": "bad", "parameters": {}}}]),
        encoding="utf-8",
    )
    assert main(["--validate-tools", str(bad_tools)]) == 1


def test_cli_module_subprocess_github_spec(github_spec_path: Path, tmp_path: Path) -> None:
    out_file = tmp_path / "gh_tools.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "openapi_to_xai",
            str(github_spec_path),
            "--method",
            "get,post",
            "--path-prefix",
            "/repos/{owner}/{repo}/issues",
            "-o",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    tools = json.loads(out_file.read_text(encoding="utf-8"))
    assert [t["function"]["name"] for t in tools] == [
        "issues_list-for-repo",
        "issues_create",
        "issues_create-comment",
    ]


def test_cli_validate_only_mode(github_spec_path: Path, capsys) -> None:
    rc = main([str(github_spec_path), "--validate-only"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Strict tool validation: PASSED" in captured.err
