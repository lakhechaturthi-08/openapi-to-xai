"""Strict OpenAI/xAI tool-calling schema validator."""

from __future__ import annotations

from typing import Any

from .models import (
    ALLOWED_SCHEMA_TYPES,
    DEFAULT_MAX_DEPTH,
    FUNCTION_NAME_PATTERN,
    MAX_DESCRIPTION_LENGTH,
    RECOMMENDED_MAX_TOOLS,
    SUPPORTED_SCHEMA_KEYWORDS,
    ValidationIssue,
    ValidationResult,
)

_ALLOWED_TOOL_TOP_KEYS = frozenset({"type", "function"})
_ALLOWED_FUNCTION_KEYS = frozenset({"name", "description", "parameters", "strict"})


def _validate_schema_node(
    node: Any,
    *,
    tool_name: str,
    path: str,
    defs: dict[str, Any],
    errors: list[ValidationIssue],
    warnings: list[ValidationIssue],
    depth: int,
    max_depth: int | None,
    active_def_refs: frozenset[str],
    is_root: bool = False,
) -> None:
    """Recursively validate a JSON Schema node against strict tool-calling rules."""
    if not isinstance(node, dict):
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path=path,
                message=f"Schema node must be an object, got {type(node).__name__}.",
            )
        )
        return

    if max_depth is not None and depth > max_depth:
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path=path,
                message=(
                    f"Schema nesting depth {depth} exceeds strict limit of {max_depth} levels."
                ),
            )
        )

    # Check allowed keywords.
    for key in node:
        if key not in SUPPORTED_SCHEMA_KEYWORDS:
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.{key}",
                    message=f"Unsupported strict JSON Schema keyword {key!r}.",
                )
            )
        elif key == "$defs" and not is_root:
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.$defs",
                    message="'$defs' is only permitted at the root 'parameters' schema.",
                )
            )

    if "$ref" in node:
        if set(node.keys()) != {"$ref"}:
            extra = sorted(k for k in node if k != "$ref")
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=path,
                    message=(
                        f"'$ref' must not have sibling keywords in strict mode (found: {extra})."
                    ),
                )
            )
        ref_val = node.get("$ref")
        if not isinstance(ref_val, str) or not ref_val.startswith("#/$defs/"):
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.$ref",
                    message=f"'$ref' must be a local '#/$defs/<name>' pointer, got {ref_val!r}.",
                )
            )
            return
        def_name = ref_val[len("#/$defs/") :]
        if def_name not in defs:
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.$ref",
                    message=f"Unresolved '$ref' target {ref_val!r} missing from '$defs'.",
                )
            )
            return
        if max_depth is not None and def_name not in active_def_refs:
            # Verify nesting depth through non-cyclic $ref targets without duplicating structural errors.
            ref_errors: list[ValidationIssue] = []
            _validate_schema_node(
                defs[def_name],
                tool_name=tool_name,
                path=f"{path}->$defs.{def_name}",
                defs=defs,
                errors=ref_errors,
                warnings=[],
                depth=depth,
                max_depth=max_depth,
                active_def_refs=active_def_refs | {def_name},
                is_root=False,
            )
            errors.extend(
                issue for issue in ref_errors if "nesting depth" in issue.message
            )
        return

    if "description" in node and not isinstance(node["description"], str):
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path=f"{path}.description",
                message="'description' must be a string.",
            )
        )

    has_type = "type" in node
    has_any_of = "anyOf" in node
    if not has_type and not has_any_of:
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path=path,
                message="Schema node must define 'type', 'anyOf', or '$ref'.",
            )
        )
        return

    node_types: list[str] = []
    if has_type:
        raw_type = node["type"]
        if isinstance(raw_type, str):
            if raw_type not in ALLOWED_SCHEMA_TYPES:
                errors.append(
                    ValidationIssue(
                        tool_name=tool_name,
                        path=f"{path}.type",
                        message=f"Invalid JSON Schema type {raw_type!r}.",
                    )
                )
            else:
                node_types = [raw_type]
        elif isinstance(raw_type, list) and raw_type:
            seen_types: set[str] = set()
            for idx, item in enumerate(raw_type):
                if not isinstance(item, str) or item not in ALLOWED_SCHEMA_TYPES:
                    errors.append(
                        ValidationIssue(
                            tool_name=tool_name,
                            path=f"{path}.type[{idx}]",
                            message=f"Invalid JSON Schema type {item!r} in type array.",
                        )
                    )
                elif item in seen_types:
                    errors.append(
                        ValidationIssue(
                            tool_name=tool_name,
                            path=f"{path}.type[{idx}]",
                            message=f"Duplicate type {item!r} in type array.",
                        )
                    )
                else:
                    seen_types.add(item)
                    node_types.append(item)
        else:
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.type",
                    message="'type' must be a valid JSON Schema type string or non-empty list.",
                )
            )

    if is_root and node.get("type") != "object":
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path=f"{path}.type",
                message="Root 'parameters' schema must have type 'object'.",
            )
        )

    if "enum" in node:
        enum_vals = node["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.enum",
                    message="'enum' must be a non-empty list.",
                )
            )

    if has_any_of:
        branches = node["anyOf"]
        if not isinstance(branches, list) or not branches:
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.anyOf",
                    message="'anyOf' must be a non-empty list of schema objects.",
                )
            )
        else:
            for idx, branch in enumerate(branches):
                _validate_schema_node(
                    branch,
                    tool_name=tool_name,
                    path=f"{path}.anyOf[{idx}]",
                    defs=defs,
                    errors=errors,
                    warnings=warnings,
                    depth=depth,
                    max_depth=max_depth,
                    active_def_refs=active_def_refs,
                    is_root=False,
                )

    if "object" in node_types:
        if node.get("additionalProperties") is not False:
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.additionalProperties",
                    message="Every object schema in strict mode must set 'additionalProperties': false.",
                )
            )

        props = node.get("properties")
        if not isinstance(props, dict):
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.properties",
                    message="Every object schema in strict mode must define a 'properties' object.",
                )
            )
            props = {}

        req = node.get("required")
        if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.required",
                    message="Every object schema in strict mode must define 'required' as a list of strings.",
                )
            )
        else:
            if len(req) != len(set(req)):
                errors.append(
                    ValidationIssue(
                        tool_name=tool_name,
                        path=f"{path}.required",
                        message="'required' must not contain duplicate property names.",
                    )
                )
            prop_keys = set(props.keys())
            req_keys = set(req)
            missing_from_required = sorted(prop_keys - req_keys)
            extra_in_required = sorted(req_keys - prop_keys)
            if missing_from_required:
                errors.append(
                    ValidationIssue(
                        tool_name=tool_name,
                        path=f"{path}.required",
                        message=(
                            "Strict mode requires all properties to appear in 'required'; "
                            f"missing: {missing_from_required}."
                        ),
                    )
                )
            if extra_in_required:
                errors.append(
                    ValidationIssue(
                        tool_name=tool_name,
                        path=f"{path}.required",
                        message=(
                            f"'required' contains keys absent from 'properties': {extra_in_required}."
                        ),
                    )
                )

        for prop_name, prop_schema in props.items():
            child_depth = (
                depth + 1 if _is_container_node(prop_schema, defs=defs) else depth
            )
            _validate_schema_node(
                prop_schema,
                tool_name=tool_name,
                path=f"{path}.properties.{prop_name}",
                defs=defs,
                errors=errors,
                warnings=warnings,
                depth=child_depth,
                max_depth=max_depth,
                active_def_refs=active_def_refs,
                is_root=False,
            )

    if "array" in node_types:
        if "items" not in node or not isinstance(node["items"], dict):
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path=f"{path}.items",
                    message="Every array schema in strict mode must define an 'items' schema object.",
                )
            )
        else:
            item_schema = node["items"]
            child_depth = (
                depth + 1 if _is_container_node(item_schema, defs=defs) else depth
            )
            _validate_schema_node(
                item_schema,
                tool_name=tool_name,
                path=f"{path}.items",
                defs=defs,
                errors=errors,
                warnings=warnings,
                depth=child_depth,
                max_depth=max_depth,
                active_def_refs=active_def_refs,
                is_root=False,
            )


def _is_container_node(
    node: Any,
    *,
    defs: dict[str, Any] | None = None,
    seen: frozenset[str] = frozenset(),
) -> bool:
    """Return True if a schema node is an object, array, or union/$ref resolving to one."""
    if not isinstance(node, dict):
        return False
    ref_val = node.get("$ref")
    if isinstance(ref_val, str) and ref_val.startswith("#/$defs/") and defs is not None:
        def_name = ref_val[len("#/$defs/") :]
        if def_name in seen:
            return True
        if def_name in defs:
            return _is_container_node(defs[def_name], defs=defs, seen=seen | {def_name})
    node_type = node.get("type")
    if isinstance(node_type, str) and node_type in {"object", "array"}:
        return True
    if isinstance(node_type, list) and any(
        isinstance(t, str) and t in {"object", "array"} for t in node_type
    ):
        return True
    if isinstance(node.get("anyOf"), list):
        return any(
            _is_container_node(branch, defs=defs, seen=seen) for branch in node["anyOf"]
        )
    return False


def validate_tool(
    tool: Any,
    *,
    max_depth: int | None = DEFAULT_MAX_DEPTH,
    max_description_length: int = MAX_DESCRIPTION_LENGTH,
) -> ValidationResult:
    """Validate a single OpenAI-compatible strict function tool schema."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    if not isinstance(tool, dict):
        errors.append(
            ValidationIssue(
                tool_name="<unknown>",
                path="$",
                message=f"Tool entry must be an object, got {type(tool).__name__}.",
            )
        )
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    fn = tool.get("function")
    tool_name = (
        fn.get("name")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str)
        else "<unnamed>"
    )

    if tool.get("type") != "function":
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="type",
                message=f"Tool 'type' must be 'function', got {tool.get('type')!r}.",
            )
        )

    extra_top = sorted(set(tool.keys()) - _ALLOWED_TOOL_TOP_KEYS)
    if extra_top:
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="$",
                message=f"Unexpected top-level tool keys: {extra_top}.",
            )
        )

    if not isinstance(fn, dict):
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="function",
                message="Tool must define a 'function' object.",
            )
        )
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    extra_fn = sorted(set(fn.keys()) - _ALLOWED_FUNCTION_KEYS)
    if extra_fn:
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="function",
                message=f"Unexpected keys in 'function': {extra_fn}.",
            )
        )

    name = fn.get("name")
    if not isinstance(name, str) or not FUNCTION_NAME_PATTERN.match(name):
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="function.name",
                message=(
                    f"Function name {name!r} must match ^[a-zA-Z0-9_-]{{1,64}}$."
                ),
            )
        )

    if fn.get("strict") is not True:
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="function.strict",
                message="Strict mode requires 'function.strict' to be true.",
            )
        )

    desc = fn.get("description")
    if desc is None or (isinstance(desc, str) and not desc.strip()):
        warnings.append(
            ValidationIssue(
                tool_name=tool_name,
                path="function.description",
                message="Function description is empty; adding a description improves tool selection.",
                severity="warning",
            )
        )
    elif not isinstance(desc, str):
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="function.description",
                message="'function.description' must be a string.",
            )
        )
    elif len(desc) > max_description_length:
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="function.description",
                message=(
                    f"Description length {len(desc)} exceeds xAI limit of {max_description_length} characters."
                ),
            )
        )

    parameters = fn.get("parameters")
    if not isinstance(parameters, dict):
        errors.append(
            ValidationIssue(
                tool_name=tool_name,
                path="function.parameters",
                message="'function.parameters' must be a JSON Schema object.",
            )
        )
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    defs_raw = parameters.get("$defs")
    defs: dict[str, Any] = {}
    if defs_raw is not None:
        if not isinstance(defs_raw, dict):
            errors.append(
                ValidationIssue(
                    tool_name=tool_name,
                    path="function.parameters.$defs",
                    message="'$defs' must be an object mapping definition names to schemas.",
                )
            )
        else:
            defs = defs_raw

    _validate_schema_node(
        parameters,
        tool_name=tool_name,
        path="function.parameters",
        defs=defs,
        errors=errors,
        warnings=warnings,
        depth=0,
        max_depth=max_depth,
        active_def_refs=frozenset(),
        is_root=True,
    )

    for def_name, def_schema in defs.items():
        _validate_schema_node(
            def_schema,
            tool_name=tool_name,
            path=f"function.parameters.$defs.{def_name}",
            defs=defs,
            errors=errors,
            warnings=warnings,
            depth=1,
            max_depth=max_depth,
            active_def_refs=frozenset({def_name}),
            is_root=False,
        )

    return ValidationResult(valid=not errors, errors=errors, warnings=warnings)


def validate_tools(
    tools: list[dict[str, Any]],
    *,
    max_depth: int | None = DEFAULT_MAX_DEPTH,
    max_description_length: int = MAX_DESCRIPTION_LENGTH,
) -> ValidationResult:
    """Validate a list of strict tool schemas including cross-tool uniqueness and xAI limits."""
    if not isinstance(tools, list):
        return ValidationResult(
            valid=False,
            errors=[
                ValidationIssue(
                    tool_name="<list>",
                    path="$",
                    message=f"Tools payload must be a list, got {type(tools).__name__}.",
                )
            ],
        )

    all_errors: list[ValidationIssue] = []
    all_warnings: list[ValidationIssue] = []
    seen_names: set[str] = set()

    for idx, tool in enumerate(tools):
        res = validate_tool(
            tool,
            max_depth=max_depth,
            max_description_length=max_description_length,
        )
        all_errors.extend(res.errors)
        all_warnings.extend(res.warnings)

        if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
            name = tool["function"].get("name")
            if isinstance(name, str):
                if name in seen_names:
                    all_errors.append(
                        ValidationIssue(
                            tool_name=name,
                            path=f"$[{idx}].function.name",
                            message=f"Duplicate tool function name {name!r}.",
                        )
                    )
                seen_names.add(name)

    if len(tools) > RECOMMENDED_MAX_TOOLS:
        all_warnings.append(
            ValidationIssue(
                tool_name="<collection>",
                path="$",
                message=(
                    f"Generated {len(tools)} tools; xAI chat completions recommends at most "
                    f"{RECOMMENDED_MAX_TOOLS} tools per request (use --limit or filters to narrow)."
                ),
                severity="warning",
            )
        )

    return ValidationResult(
        valid=not all_errors,
        errors=all_errors,
        warnings=all_warnings,
    )
