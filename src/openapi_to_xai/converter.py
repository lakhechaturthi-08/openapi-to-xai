"""Convert OpenAPI 3.0/3.1 endpoints into strict OpenAI/xAI function-calling tool schemas."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from .loader import load_spec
from .models import (
    HTTP_METHODS,
    MAX_DESCRIPTION_LENGTH,
    MAX_FUNCTION_NAME_LENGTH,
    ConversionResult,
    ConvertOptions,
    EndpointToolMetadata,
    SpecError,
    StrictValidationError,
)
from .normalizer import SchemaNormalizer, make_nullable
from .resolver import RefResolver
from .validator import validate_tools

_INVALID_TOOL_NAME_CHARS = re.compile(r"[^a-zA-Z0-9_-]+")
_MULTI_UNDERSCORE = re.compile(r"_+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_DEFAULT_SKIPPED_HEADERS = frozenset({"authorization", "content-type", "accept"})


def _normalize_path_prefix(prefix: str) -> str:
    """Normalize a path prefix filter so leading slash matches OpenAPI paths."""
    stripped = prefix.strip()
    if not stripped:
        return "/"
    return stripped if stripped.startswith("/") else f"/{stripped}"


def _sanitize_tool_name(raw_name: str, used_names: set[str]) -> str:
    """Sanitize and deduplicate a function name into ^[a-zA-Z0-9_-]{1,64}$."""
    cleaned = _INVALID_TOOL_NAME_CHARS.sub("_", raw_name)
    cleaned = _MULTI_UNDERSCORE.sub("_", cleaned).strip("_")
    if not cleaned:
        cleaned = "tool"

    base = cleaned[:MAX_FUNCTION_NAME_LENGTH]
    candidate = base
    counter = 2
    while candidate in used_names:
        suffix = f"_{counter}"
        max_base_len = MAX_FUNCTION_NAME_LENGTH - len(suffix)
        candidate = f"{base[:max_base_len]}{suffix}"
        counter += 1

    used_names.add(candidate)
    return candidate


def _fallback_operation_name(method: str, path: str) -> str:
    """Build a descriptive fallback tool name when operationId is absent."""
    slug = path.strip("/").replace("{", "").replace("}", "")
    return f"{method.lower()}_{slug}" if slug else method.lower()


def _compose_description(
    operation: dict[str, Any],
    method: str,
    path: str,
    max_length: int,
) -> str:
    """Combine OpenAPI summary and description and enforce max length."""
    summary = operation.get("summary")
    description = operation.get("description")
    summary_str = summary.strip() if isinstance(summary, str) else ""
    desc_str = description.strip() if isinstance(description, str) else ""

    if summary_str and desc_str:
        if desc_str.lower().startswith(summary_str.lower()):
            combined = desc_str
        else:
            combined = f"{summary_str}\n\n{desc_str}"
    elif summary_str:
        combined = summary_str
    elif desc_str:
        combined = desc_str
    else:
        combined = f"{method.upper()} {path}"

    combined = _MULTI_NEWLINE.sub("\n\n", combined).strip()
    if len(combined) > max_length:
        if max_length <= 3:
            return combined[:max_length]
        return f"{combined[: max_length - 3].rstrip()}..."
    return combined


def _extract_base_url(spec: dict[str, Any]) -> str | None:
    """Resolve the first OpenAPI server URL with default variable substitutions."""
    servers = spec.get("servers")
    if not isinstance(servers, list) or not servers:
        return None
    first = servers[0]
    if not isinstance(first, dict) or not isinstance(first.get("url"), str):
        return None

    url = first["url"]
    variables = first.get("variables")
    if isinstance(variables, dict):
        for var_name, var_spec in variables.items():
            if isinstance(var_spec, dict) and "default" in var_spec:
                url = url.replace(f"{{{var_name}}}", str(var_spec["default"]))
    return url


def _pick_request_body_media(
    content: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Select the preferred media type and media object from requestBody.content."""
    if not content:
        return None
    if "application/json" in content and isinstance(content["application/json"], dict):
        return "application/json", content["application/json"]

    for media_type, media_obj in content.items():
        if (
            isinstance(media_type, str)
            and ("json" in media_type.lower())
            and isinstance(media_obj, dict)
        ):
            return media_type, media_obj

    for preferred in ("application/x-www-form-urlencoded", "multipart/form-data"):
        if preferred in content and isinstance(content[preferred], dict):
            return preferred, content[preferred]

    for media_type, media_obj in content.items():
        if isinstance(media_obj, dict):
            return str(media_type), media_obj
    return None


def _merge_parameters(
    resolver: RefResolver,
    path_params_raw: Any,
    op_params_raw: Any,
) -> list[dict[str, Any]]:
    """Merge path-item and operation parameters (operation overrides same name+in)."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for source_list in (path_params_raw, op_params_raw):
        if not isinstance(source_list, list):
            continue
        for item in source_list:
            resolved, _ = resolver.dereference(item)
            if not isinstance(resolved, dict):
                continue
            name = resolved.get("name")
            location = resolved.get("in")
            if isinstance(name, str) and isinstance(location, str):
                merged[(name, location)] = resolved
    return list(merged.values())


def _extract_param_schema(
    param: dict[str, Any],
    resolver: RefResolver,
    normalizer: SchemaNormalizer,
) -> dict[str, Any]:
    """Normalize an OpenAPI Parameter object into a strict property schema."""
    raw_schema = param.get("schema")
    if raw_schema is None and isinstance(param.get("content"), dict):
        picked = _pick_request_body_media(param["content"])
        if picked is not None:
            raw_schema = picked[1].get("schema")

    if raw_schema is None:
        raw_schema = {"type": "string"}

    normalized = normalizer.normalize(raw_schema)
    param_desc = param.get("description")
    if (
        isinstance(param_desc, str)
        and param_desc.strip()
        and set(normalized.keys()) != {"$ref"}
        and "description" not in normalized
    ):
        normalized["description"] = param_desc.strip()

    is_required = param.get("in") == "path" or bool(param.get("required"))
    if not is_required:
        normalized = make_nullable(normalized)
    return normalized


def _unique_property_key(
    desired: str,
    location: str,
    existing: dict[str, Any],
) -> str:
    """Resolve parameter/body property name collisions deterministically."""
    if desired not in existing:
        return desired
    candidate = f"{desired}_{location}"
    if candidate not in existing:
        return candidate
    counter = 2
    while f"{candidate}_{counter}" in existing:
        counter += 1
    return f"{candidate}_{counter}"


def _convert_endpoint(
    *,
    method: str,
    path: str,
    path_item: dict[str, Any],
    operation: dict[str, Any],
    resolver: RefResolver,
    normalizer: SchemaNormalizer,
    options: ConvertOptions,
    used_names: set[str],
    base_url: str | None,
) -> tuple[dict[str, Any], EndpointToolMetadata]:
    """Convert a single OpenAPI operation into one strict tool schema + metadata."""
    normalizer.reset_tool_defs()

    op_id = operation.get("operationId")
    raw_name = (
        op_id
        if isinstance(op_id, str) and op_id.strip()
        else _fallback_operation_name(method, path)
    )
    tool_name = _sanitize_tool_name(raw_name, used_names)
    description = _compose_description(
        operation,
        method,
        path,
        options.max_description_length or MAX_DESCRIPTION_LENGTH,
    )

    properties: dict[str, Any] = {}
    path_param_names: list[str] = []
    query_param_names: list[str] = []
    header_param_names: list[str] = []
    cookie_param_names: list[str] = []

    merged_params = _merge_parameters(
        resolver, path_item.get("parameters"), operation.get("parameters")
    )

    for param in merged_params:
        location = param["in"]
        orig_name = param["name"]

        if location == "header":
            if not options.include_headers or orig_name.lower() in _DEFAULT_SKIPPED_HEADERS:
                continue
        elif location == "cookie":
            if not options.include_cookies:
                continue
        elif location not in {"path", "query"}:
            continue

        prop_key = _unique_property_key(orig_name, location, properties)
        properties[prop_key] = _extract_param_schema(param, resolver, normalizer)

        if location == "path":
            path_param_names.append(prop_key)
        elif location == "query":
            query_param_names.append(prop_key)
        elif location == "header":
            header_param_names.append(prop_key)
        elif location == "cookie":
            cookie_param_names.append(prop_key)

    body_mode: str | None = None
    body_wrapper_key: str | None = None
    body_properties: list[str] = []
    body_media_type: str | None = None

    raw_request_body = operation.get("requestBody")
    if raw_request_body is not None:
        resolved_rb, _ = resolver.dereference(raw_request_body)
        if isinstance(resolved_rb, dict) and isinstance(resolved_rb.get("content"), dict):
            picked = _pick_request_body_media(resolved_rb["content"])
            if picked is not None:
                body_media_type, media_obj = picked
                body_schema_raw = media_obj.get("schema", {"type": "object"})
                body_required = bool(resolved_rb.get("required", False))
                normalized_body = normalizer.normalize(body_schema_raw)
                rb_desc = (
                    resolved_rb["description"].strip()
                    if isinstance(resolved_rb.get("description"), str)
                    and resolved_rb["description"].strip()
                    else None
                )

                defs = normalizer.defs
                # Resolve root $ref for flattening if the request body itself was cyclic.
                flatten_target = normalized_body
                if (
                    set(normalized_body.keys()) == {"$ref"}
                    and normalized_body["$ref"].startswith("#/$defs/")
                ):
                    def_key = normalized_body["$ref"][len("#/$defs/") :]
                    if def_key in defs:
                        flatten_target = defs[def_key]

                can_flatten = (
                    options.flatten_body
                    and isinstance(flatten_target, dict)
                    and flatten_target.get("type") == "object"
                    and isinstance(flatten_target.get("properties"), dict)
                    and bool(flatten_target["properties"])
                    and not any(k in properties for k in flatten_target["properties"])
                )

                if can_flatten:
                    body_mode = "flattened"
                    for prop_name, prop_schema in flatten_target["properties"].items():
                        prop_copy = copy.deepcopy(prop_schema)
                        if not body_required:
                            prop_copy = make_nullable(prop_copy)
                        properties[prop_name] = prop_copy
                        body_properties.append(prop_name)
                else:
                    body_mode = "wrapped"
                    wrapper_key = _unique_property_key("body", "body", properties)
                    if wrapper_key != "body" and "payload" not in properties:
                        wrapper_key = "payload"
                    body_wrapper_key = wrapper_key
                    wrapped_schema = copy.deepcopy(normalized_body)
                    if (
                        rb_desc
                        and set(wrapped_schema.keys()) != {"$ref"}
                        and "description" not in wrapped_schema
                    ):
                        wrapped_schema["description"] = rb_desc
                    if not body_required:
                        wrapped_schema = make_nullable(wrapped_schema)
                    properties[wrapper_key] = wrapped_schema

    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False,
    }
    collected_defs = normalizer.defs
    if collected_defs:
        parameters_schema["$defs"] = collected_defs

    tool = {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": description,
            "strict": True,
            "parameters": parameters_schema,
        },
    }

    tags_raw = operation.get("tags")
    tags = [str(t) for t in tags_raw] if isinstance(tags_raw, list) else []
    summary = operation.get("summary")

    metadata = EndpointToolMetadata(
        tool_name=tool_name,
        method=method.upper(),
        path=path,
        operation_id=op_id if isinstance(op_id, str) else None,
        summary=summary.strip() if isinstance(summary, str) else None,
        tags=tags,
        base_url=base_url,
        path_params=path_param_names,
        query_params=query_param_names,
        header_params=header_param_names,
        cookie_params=cookie_param_names,
        body_mode=body_mode,
        body_wrapper_key=body_wrapper_key,
        body_properties=body_properties,
        body_media_type=body_media_type,
    )
    return tool, metadata


def convert_spec(
    source: str | Path | dict[str, Any],
    options: ConvertOptions | None = None,
) -> ConversionResult:
    """Load an OpenAPI 3.0/3.1 spec and convert selected endpoints to strict xAI tools."""
    opts = options or ConvertOptions()
    spec = load_spec(source)
    resolver = RefResolver(spec)
    normalizer = SchemaNormalizer(resolver, preserve_hints=opts.preserve_hints)

    allowed_methods = {
        m.strip().lower() for m in opts.methods if m and m.strip()
    }
    if allowed_methods:
        invalid_methods = allowed_methods - set(HTTP_METHODS)
        if invalid_methods:
            raise SpecError(
                f"Unsupported HTTP method filter(s): {', '.join(sorted(invalid_methods))}"
            )

    normalized_prefixes = tuple(
        _normalize_path_prefix(p) for p in opts.path_prefixes if p and p.strip()
    )
    tag_filter = {t.strip() for t in opts.tags if t and t.strip()}
    op_id_filter = {op.strip() for op in opts.operation_ids if op and op.strip()}

    base_url = _extract_base_url(spec)
    tools: list[dict[str, Any]] = []
    metadata_list: list[EndpointToolMetadata] = []
    used_names: set[str] = set()

    paths = spec.get("paths", {})
    reached_limit = False

    for path_str, raw_path_item in paths.items():
        if reached_limit:
            break
        if normalized_prefixes and not any(
            path_str.startswith(prefix) for prefix in normalized_prefixes
        ):
            continue

        path_item, _ = resolver.dereference(raw_path_item)
        if not isinstance(path_item, dict):
            continue

        for method in HTTP_METHODS:
            if allowed_methods and method not in allowed_methods:
                continue
            raw_operation = path_item.get(method)
            if not isinstance(raw_operation, dict):
                continue

            if opts.exclude_deprecated and raw_operation.get("deprecated") is True:
                continue

            if tag_filter:
                op_tags = raw_operation.get("tags")
                op_tag_set = set(op_tags) if isinstance(op_tags, list) else set()
                if not (op_tag_set & tag_filter):
                    continue

            if op_id_filter:
                op_id = raw_operation.get("operationId")
                if op_id not in op_id_filter:
                    continue

            tool, metadata = _convert_endpoint(
                method=method,
                path=path_str,
                path_item=path_item,
                operation=raw_operation,
                resolver=resolver,
                normalizer=normalizer,
                options=opts,
                used_names=used_names,
                base_url=base_url,
            )
            tools.append(tool)
            metadata_list.append(metadata)

            if opts.limit is not None and len(tools) >= opts.limit:
                reached_limit = True
                break

    validation_result = None
    if opts.validate:
        validation_result = validate_tools(
            tools,
            max_depth=opts.max_depth,
            max_description_length=opts.max_description_length,
        )
        if not validation_result.valid:
            raise StrictValidationError(validation_result.errors)

    info = spec.get("info") if isinstance(spec.get("info"), dict) else {}
    all_warnings = list(normalizer.warnings)
    if validation_result:
        all_warnings.extend(
            f"[{w.tool_name}] {w.path}: {w.message}" for w in validation_result.warnings
        )

    return ConversionResult(
        tools=tools,
        metadata=metadata_list,
        stripped_keywords=dict(normalizer.stripped_keywords),
        warnings=all_warnings,
        validation=validation_result,
        spec_title=info.get("title") if isinstance(info.get("title"), str) else None,
        spec_version=info.get("version") if isinstance(info.get("version"), str) else None,
        openapi_version=spec.get("openapi"),
        base_url=base_url,
    )


def convert_spec_file(
    path: str | Path,
    options: ConvertOptions | None = None,
) -> ConversionResult:
    """Load an OpenAPI YAML or JSON file from disk and convert selected endpoints."""
    return convert_spec(Path(path), options=options)
