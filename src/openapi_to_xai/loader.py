"""OpenAPI 3.0 / 3.1 YAML and JSON specification loader."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import yaml

from .models import SpecError


def _sanitize_yaml_value(value: Any) -> Any:
    """Recursively coerce YAML-native non-JSON types into JSON-serializable primitives."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            if isinstance(k, bool):
                key = "true" if k else "false"
            elif isinstance(k, (datetime.date, datetime.datetime, datetime.time)):
                key = k.isoformat()
            else:
                key = str(k) if not isinstance(k, str) else k
            sanitized[key] = _sanitize_yaml_value(v)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_yaml_value(item) for item in value]
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    return value


def validate_openapi_document(spec: Any) -> dict[str, Any]:
    """Validate that a parsed object is a supported OpenAPI 3.0/3.1 document."""
    if not isinstance(spec, dict):
        raise SpecError("OpenAPI specification root must be a JSON/YAML object.")

    if "swagger" in spec and "openapi" not in spec:
        raise SpecError(
            f"Swagger {spec.get('swagger')} is not supported; please provide an OpenAPI 3.0 or 3.1 specification."
        )

    version = spec.get("openapi")
    if not isinstance(version, str) or not (
        version.startswith("3.0") or version.startswith("3.1")
    ):
        raise SpecError(
            f"Unsupported or missing OpenAPI version {version!r}; expected '3.0.x' or '3.1.x'."
        )

    paths = spec.get("paths")
    if paths is None:
        if version.startswith("3.1") and isinstance(spec.get("webhooks"), dict):
            spec = dict(spec)
            spec["paths"] = {}
        else:
            raise SpecError("OpenAPI specification must define a 'paths' object.")
    elif not isinstance(paths, dict):
        raise SpecError("OpenAPI 'paths' field must be an object.")

    return spec


def load_spec_text(text: str, *, format_hint: str | None = None) -> dict[str, Any]:
    """Parse an OpenAPI 3.0/3.1 spec from a YAML or JSON string."""
    stripped = text.lstrip()
    if not stripped:
        raise SpecError("OpenAPI specification input is empty.")

    parsed: Any = None
    json_error: Exception | None = None

    if format_hint == "json" or stripped.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            json_error = exc
            if format_hint == "json":
                raise SpecError(f"Invalid JSON specification: {exc}") from exc

    if parsed is None:
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            if json_error is not None:
                raise SpecError(
                    f"Failed to parse specification as JSON ({json_error}) or YAML ({exc})."
                ) from exc
            raise SpecError(f"Invalid YAML specification: {exc}") from exc

    normalized = _sanitize_yaml_value(parsed)
    return validate_openapi_document(normalized)


def load_spec_file(path: str | Path) -> dict[str, Any]:
    """Load and validate an OpenAPI 3.0/3.1 spec from a YAML or JSON file."""
    file_path = Path(path)
    if not file_path.exists():
        raise SpecError(f"OpenAPI spec file not found: {file_path}")
    if not file_path.is_file():
        raise SpecError(f"OpenAPI spec path is not a file: {file_path}")

    try:
        content = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpecError(f"Failed to read spec file '{file_path}': {exc}") from exc

    suffix = file_path.suffix.lower()
    format_hint = "json" if suffix == ".json" else None
    return load_spec_text(content, format_hint=format_hint)


def load_spec(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load an OpenAPI 3.0/3.1 spec from a file path, YAML/JSON string, or dictionary."""
    if isinstance(source, dict):
        return validate_openapi_document(_sanitize_yaml_value(source))
    if isinstance(source, Path):
        return load_spec_file(source)
    if isinstance(source, str):
        if "\n" not in source and not source.lstrip().startswith("{"):
            candidate = Path(source)
            if candidate.exists():
                return load_spec_file(candidate)
            if candidate.suffix.lower() in {".yaml", ".yml", ".json"}:
                raise SpecError(f"OpenAPI spec file not found: {candidate}")
        return load_spec_text(source)
    raise SpecError(
        f"Unsupported spec source type: {type(source).__name__}. Expected path, string, or dict."
    )
