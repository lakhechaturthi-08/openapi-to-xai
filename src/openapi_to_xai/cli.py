"""Command-line interface for openapi-to-xai."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .codegen import generate_example_script
from .converter import convert_spec
from .loader import load_spec_text
from .models import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_XAI_MODEL,
    MAX_DESCRIPTION_LENGTH,
    ConvertOptions,
    OpenAPIToXAIError,
    StrictValidationError,
    ValidationResult,
)
from .validator import validate_tools


def _split_csv_args(values: list[str] | None) -> tuple[str, ...]:
    """Flatten repeatable and comma-separated CLI flag values."""
    if not values:
        return ()
    result: list[str] = []
    for item in values:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                result.append(cleaned)
    return tuple(result)


def build_parser() -> argparse.ArgumentParser:
    """Build the ArgumentParser for openapi-to-xai."""
    parser = argparse.ArgumentParser(
        prog="openapi-to-xai",
        description=(
            "Convert OpenAPI 3.0/3.1 specs (YAML or JSON) into strict "
            "OpenAI-compatible function-calling tool schemas ready for xAI's API (https://api.x.ai/v1)."
        ),
    )

    parser.add_argument(
        "spec",
        nargs="?",
        help="Path to an OpenAPI 3.0/3.1 YAML or JSON file, or '-' to read from stdin.",
    )
    parser.add_argument(
        "-m",
        "--method",
        action="append",
        dest="methods",
        metavar="METHOD",
        help="Filter by HTTP method (repeatable or comma-separated, e.g. -m GET -m POST).",
    )
    parser.add_argument(
        "-p",
        "--path-prefix",
        action="append",
        dest="path_prefixes",
        metavar="PREFIX",
        help="Filter endpoints whose path starts with PREFIX (repeatable, e.g. -p /pets).",
    )
    parser.add_argument(
        "-t",
        "--tag",
        action="append",
        dest="tags",
        metavar="TAG",
        help="Filter endpoints by OpenAPI tag (repeatable).",
    )
    parser.add_argument(
        "--operation-id",
        action="append",
        dest="operation_ids",
        metavar="ID",
        help="Filter endpoints by exact OpenAPI operationId (repeatable).",
    )
    parser.add_argument(
        "--exclude-deprecated",
        action="store_true",
        help="Skip endpoints marked deprecated: true.",
    )
    parser.add_argument(
        "--include-headers",
        action="store_true",
        help="Include non-auth header parameters in generated tool schemas.",
    )
    parser.add_argument(
        "--include-cookies",
        action="store_true",
        help="Include cookie parameters in generated tool schemas.",
    )
    parser.add_argument(
        "--nest-body",
        action="store_true",
        help="Wrap requestBody under a 'body' parameter instead of flattening object properties.",
    )
    parser.add_argument(
        "--preserve-hints",
        action="store_true",
        help="Append stripped JSON Schema hints (e.g. format, default, min/max) to parameter descriptions.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_DEPTH,
        help=f"Strict schema nesting depth limit (default: {DEFAULT_MAX_DEPTH}; pass 0 to disable).",
    )
    parser.add_argument(
        "--max-description-length",
        type=int,
        default=MAX_DESCRIPTION_LENGTH,
        help=f"Max tool description length (default: {MAX_DESCRIPTION_LENGTH} for xAI).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of endpoint tools to emit.",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Write converted JSON tool schemas to FILE (defaults to stdout when --example-script is not used).",
    )
    parser.add_argument(
        "--metadata-output",
        metavar="FILE",
        help="Optional path to write endpoint-to-HTTP mapping metadata JSON.",
    )
    parser.add_argument(
        "--example-script",
        metavar="FILE",
        help="Write a ready-to-run Python example script using XAI_API_KEY and https://api.x.ai/v1.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_XAI_MODEL,
        help=f"Default xAI model used in the generated example script (default: {DEFAULT_XAI_MODEL}).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Custom default prompt embedded in the generated example script.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation level (default: 2).",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip strict tool-calling validation after conversion.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Convert and validate strictly without emitting JSON tool output.",
    )
    parser.add_argument(
        "--validate-tools",
        metavar="FILE",
        help="Validate an existing JSON file of tool schemas against strict tool-calling rules and exit.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print conversion summary, stripped keywords, and warnings to stderr.",
    )
    return parser


def _print_validation_report(validation: ValidationResult, *, stream) -> None:
    """Print validation errors and warnings cleanly."""
    for err in validation.errors:
        print(f"ERROR [{err.tool_name}] {err.path}: {err.message}", file=stream)
    for warn in validation.warnings:
        print(f"WARNING [{warn.tool_name}] {warn.path}: {warn.message}", file=stream)


def _handle_validate_tools_file(
    tools_path: str,
    *,
    max_depth: int | None,
    max_description_length: int,
) -> int:
    """Validate an existing JSON tool schema file."""
    path = Path(tools_path)
    if not path.exists():
        print(f"Error: Tools JSON file not found: {path}", file=sys.stderr)
        return 1
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error reading tools JSON '{path}': {exc}", file=sys.stderr)
        return 1

    validation = validate_tools(
        payload,
        max_depth=max_depth,
        max_description_length=max_description_length,
    )
    _print_validation_report(validation, stream=sys.stderr)
    if validation.valid:
        print(
            f"Validation passed: {len(payload)} tool(s) conform to strict tool-calling rules.",
            file=sys.stderr,
        )
        return 0
    print(
        f"Validation failed with {len(validation.errors)} error(s).",
        file=sys.stderr,
    )
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the openapi-to-xai CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    max_depth = None if args.max_depth <= 0 else args.max_depth

    if args.validate_tools:
        return _handle_validate_tools_file(
            args.validate_tools,
            max_depth=max_depth,
            max_description_length=args.max_description_length,
        )

    if not args.spec:
        parser.error("the following arguments are required: spec (or pass --validate-tools FILE)")

    options = ConvertOptions(
        methods=_split_csv_args(args.methods),
        path_prefixes=tuple(args.path_prefixes or ()),
        tags=_split_csv_args(args.tags),
        operation_ids=_split_csv_args(args.operation_ids),
        exclude_deprecated=args.exclude_deprecated,
        include_headers=args.include_headers,
        include_cookies=args.include_cookies,
        flatten_body=not args.nest_body,
        max_description_length=args.max_description_length,
        max_depth=max_depth,
        limit=args.limit,
        preserve_hints=args.preserve_hints,
        validate=not args.no_validate,
    )

    try:
        if args.spec == "-":
            raw_spec = load_spec_text(sys.stdin.read())
            result = convert_spec(raw_spec, options=options)
        else:
            result = convert_spec(Path(args.spec), options=options)
    except StrictValidationError as exc:
        print(f"Strict validation failed with {len(exc.issues)} error(s):", file=sys.stderr)
        for issue in exc.issues:
            print(
                f"  ERROR [{issue.tool_name}] {issue.path}: {issue.message}",
                file=sys.stderr,
            )
        return 1
    except OpenAPIToXAIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.verbose or args.validate_only:
        print(
            f"Converted {len(result.tools)} tool(s) from OpenAPI {result.openapi_version} "
            f"({result.spec_title or 'untitled'}).",
            file=sys.stderr,
        )
        if result.stripped_keywords:
            stripped_summary = ", ".join(
                f"{k}={v}" for k, v in sorted(result.stripped_keywords.items())
            )
            print(f"Stripped unsupported keywords: {stripped_summary}", file=sys.stderr)
        for warning in result.warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
        if result.validation and result.validation.valid:
            print("Strict tool validation: PASSED", file=sys.stderr)

    if args.validate_only:
        return 0

    tools_json = json.dumps(result.tools, indent=args.indent)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(tools_json + "\n", encoding="utf-8")
        if args.verbose:
            print(f"Wrote tool schemas to {out_path}", file=sys.stderr)
    elif not args.example_script:
        print(tools_json)

    if args.metadata_output:
        meta_path = Path(args.metadata_output)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_payload = [m.to_dict() for m in result.metadata]
        meta_path.write_text(json.dumps(meta_payload, indent=args.indent) + "\n", encoding="utf-8")
        if args.verbose:
            print(f"Wrote endpoint metadata to {meta_path}", file=sys.stderr)

    if args.example_script:
        script_path = Path(args.example_script)
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_content = generate_example_script(
            result,
            model=args.model,
            prompt=args.prompt,
        )
        script_path.write_text(script_content, encoding="utf-8")
        if args.verbose:
            print(f"Wrote example script to {script_path}", file=sys.stderr)

    return 0
