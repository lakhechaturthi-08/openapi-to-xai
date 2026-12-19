"""Normalize OpenAPI 3.0/3.1 schemas into strict OpenAI/xAI-compatible JSON Schemas."""

from __future__ import annotations

import copy
import re
from collections import Counter
from typing import Any

from .models import (
    ALLOWED_SCHEMA_TYPES,
    SUPPORTED_SCHEMA_KEYWORDS,
    UNSUPPORTED_SCHEMA_KEYWORDS,
    SpecError,
)
from .resolver import RefResolver

_SAFE_DEF_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_HINT_KEYWORDS = (
    "format",
    "pattern",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minItems",
    "maxItems",
    "uniqueItems",
    "default",
)


def _infer_json_type(value: Any) -> str:
    """Infer JSON Schema primitive type name from a Python literal value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _is_null_schema(schema: Any) -> bool:
    """Return True if schema explicitly represents null."""
    return isinstance(schema, dict) and schema.get("type") == "null"


def _is_already_nullable(schema: dict[str, Any]) -> bool:
    """Return True if schema already allows null."""
    schema_type = schema.get("type")
    if schema_type == "null":
        return True
    if isinstance(schema_type, list) and "null" in schema_type:
        return True
    any_of = schema.get("anyOf")
    if isinstance(any_of, list):
        return any(
            isinstance(branch, dict) and _is_already_nullable(branch)
            for branch in any_of
        )
    return False


def make_nullable(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a strict-compatible nullable version of the given normalized schema."""
    if _is_already_nullable(schema):
        return schema

    # Never attach sibling keywords onto $ref in strict mode.
    if set(schema.keys()) == {"$ref"}:
        return {"anyOf": [copy.deepcopy(schema), {"type": "null"}]}

    if isinstance(schema.get("anyOf"), list):
        result = copy.deepcopy(schema)
        result["anyOf"].append({"type": "null"})
        return result

    schema_type = schema.get("type")
    has_enum = "enum" in schema

    # Objects, enums, and untyped schemas are safest as anyOf[..., null].
    if has_enum or schema_type == "object" or not isinstance(schema_type, str):
        inner = copy.deepcopy(schema)
        desc = inner.pop("description", None)
        wrapped: dict[str, Any] = {"anyOf": [inner, {"type": "null"}]}
        if isinstance(desc, str) and desc:
            wrapped["description"] = desc
        return wrapped

    result = copy.deepcopy(schema)
    result["type"] = [schema_type, "null"]
    return result


def _merge_raw_dicts(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Merge two raw OpenAPI schema dicts for allOf composition."""
    merged = copy.deepcopy(base)
    for key, val in overlay.items():
        if key == "properties" and isinstance(val, dict):
            existing_props = merged.get("properties")
            if isinstance(existing_props, dict):
                combined_props = copy.deepcopy(existing_props)
                for prop_name, prop_schema in val.items():
                    if (
                        prop_name in combined_props
                        and isinstance(combined_props[prop_name], dict)
                        and isinstance(prop_schema, dict)
                    ):
                        combined_props[prop_name] = _merge_raw_dicts(
                            combined_props[prop_name], prop_schema
                        )
                    else:
                        combined_props[prop_name] = copy.deepcopy(prop_schema)
                merged["properties"] = combined_props
            else:
                merged["properties"] = copy.deepcopy(val)
        elif key == "required" and isinstance(val, list):
            existing_req = merged.get("required")
            combined_req = list(existing_req) if isinstance(existing_req, list) else []
            for item in val:
                if item not in combined_req:
                    combined_req.append(item)
            merged["required"] = combined_req
        elif key == "description" and isinstance(val, str):
            existing_desc = merged.get("description")
            if isinstance(existing_desc, str) and existing_desc and existing_desc != val:
                merged["description"] = val
            else:
                merged["description"] = val
        elif key == "allOf":
            continue
        else:
            merged[key] = copy.deepcopy(val)
    return merged


class SchemaNormalizer:
    """Normalizes OpenAPI 3.0/3.1 schemas into strict OpenAI/xAI tool parameter schemas."""

    def __init__(
        self,
        resolver: RefResolver,
        *,
        preserve_hints: bool = False,
    ) -> None:
        self.resolver = resolver
        self.preserve_hints = preserve_hints
        self.stripped_keywords: Counter[str] = Counter()
        self.warnings: list[str] = []
        self._defs: dict[str, dict[str, Any]] = {}
        self._ref_to_def_name: dict[str, str] = {}
        self._cyclic_refs: set[str] = set()

    @property
    def defs(self) -> dict[str, dict[str, Any]]:
        """Return recursive schema definitions collected for parameters.$defs."""
        return copy.deepcopy(self._defs)

    def reset_tool_defs(self) -> None:
        """Reset per-tool $defs tracking before converting the next endpoint."""
        self._defs = {}
        self._ref_to_def_name = {}
        self._cyclic_refs = set()

    def _allocate_def_name(self, ref: str) -> str:
        """Create a unique, valid $defs key for a recursive $ref pointer."""
        if ref in self._ref_to_def_name:
            return self._ref_to_def_name[ref]

        tail = ref.rsplit("/", 1)[-1] or "Schema"
        base = _SAFE_DEF_NAME_RE.sub("_", tail).strip("_") or "Schema"
        candidate = base
        counter = 2
        while candidate in self._ref_to_def_name.values():
            candidate = f"{base}_{counter}"
            counter += 1
        self._ref_to_def_name[ref] = candidate
        return candidate

    def _record_stripped(self, keyword: str) -> None:
        self.stripped_keywords[keyword] += 1

    def _extract_hints(self, schema: dict[str, Any]) -> str | None:
        """Format stripped constraint hints for optional inclusion in description."""
        if not self.preserve_hints:
            return None
        parts: list[str] = []
        for kw in _HINT_KEYWORDS:
            if kw in schema:
                parts.append(f"{kw}: {schema[kw]}")
        return f"[{', '.join(parts)}]" if parts else None

    def _expand_all_of(
        self,
        schema: dict[str, Any],
        active_refs: tuple[str, ...],
    ) -> dict[str, Any]:
        """Flatten allOf branches into a merged raw schema before strict normalization."""
        self._record_stripped("allOf")
        branches = schema.get("allOf")
        if not isinstance(branches, list):
            cleaned = {k: v for k, v in schema.items() if k != "allOf"}
            return cleaned

        siblings = {k: copy.deepcopy(v) for k, v in schema.items() if k != "allOf"}
        accumulated: dict[str, Any] = {}

        for branch in branches:
            if not isinstance(branch, dict):
                continue
            resolved_branch, followed = self.resolver.resolve_schema_ref_chain(branch)
            cycle_hit = next((r for r in followed if r in active_refs), None)
            if cycle_hit is not None:
                self.warnings.append(
                    f"Cyclic $ref {cycle_hit!r} inside allOf was skipped to prevent infinite recursion."
                )
                continue
            if "allOf" in resolved_branch:
                resolved_branch = self._expand_all_of(
                    resolved_branch, active_refs + tuple(followed)
                )
            accumulated = _merge_raw_dicts(accumulated, resolved_branch)

        return _merge_raw_dicts(accumulated, siblings)

    def _normalize_boolean_schema(self, value: bool) -> dict[str, Any]:
        """Convert OpenAPI 3.1 boolean schema into strict-compatible schema."""
        if value:
            self.warnings.append(
                "OpenAPI 3.1 boolean schema 'true' converted to primitive union."
            )
            return {
                "anyOf": [
                    {"type": "string"},
                    {"type": "number"},
                    {"type": "integer"},
                    {"type": "boolean"},
                    {"type": "null"},
                ]
            }
        self.warnings.append(
            "OpenAPI 3.1 boolean schema 'false' converted to 'null'."
        )
        return {"type": "null"}

    def normalize(
        self,
        raw_schema: Any,
        *,
        active_refs: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Normalize any OpenAPI 3.0/3.1 schema node into strict JSON Schema."""
        if isinstance(raw_schema, bool):
            return self._normalize_boolean_schema(raw_schema)
        if not isinstance(raw_schema, dict):
            self.warnings.append(
                f"Expected schema object, got {type(raw_schema).__name__}; defaulting to string."
            )
            return {"type": "string"}

        # Check $ref chain first so cycles can be hoisted cleanly into $defs.
        schema, followed_refs = self.resolver.resolve_schema_ref_chain(raw_schema)
        if "_boolean_schema" in schema:
            return self._normalize_boolean_schema(bool(schema["_boolean_schema"]))

        cycle_ref = next((r for r in followed_refs if r in active_refs), None)
        if cycle_ref is not None:
            self._cyclic_refs.add(cycle_ref)
            def_name = self._allocate_def_name(cycle_ref)
            return {"$ref": f"#/$defs/{def_name}"}

        next_active = active_refs + tuple(followed_refs)

        # Expand allOf before normalizing object required/additionalProperties.
        if "allOf" in schema:
            schema = self._expand_all_of(schema, next_active)

        hint_suffix = self._extract_hints(schema)
        nullable_flag = bool(schema.get("nullable"))
        if "nullable" in schema:
            self._record_stripped("nullable")

        # Count & separate unsupported keywords (including vendor x-* extensions).
        for key in list(schema.keys()):
            if key in SUPPORTED_SCHEMA_KEYWORDS:
                continue
            if key in {"oneOf", "const", "prefixItems", "nullable"}:
                continue
            if key in UNSUPPORTED_SCHEMA_KEYWORDS or key.startswith("x-"):
                self._record_stripped(key)
            else:
                # Unknown non-strict JSON Schema keyword: strip to guarantee strict compliance.
                self._record_stripped(key)

        description: str | None = (
            schema["description"].strip()
            if isinstance(schema.get("description"), str) and schema["description"].strip()
            else None
        )
        if hint_suffix:
            description = f"{description} {hint_suffix}" if description else hint_suffix

        result: dict[str, Any] = {}

        # Handle const -> enum conversion (OpenAPI 3.1 / Draft 2020-12).
        if "const" in schema:
            self._record_stripped("const")
            const_val = schema["const"]
            result["type"] = _infer_json_type(const_val)
            result["enum"] = [const_val]
            if description:
                result["description"] = description
            normalized = make_nullable(result) if nullable_flag else result
            return self._maybe_hoist_cyclic(followed_refs, normalized)

        # Handle oneOf -> anyOf and existing anyOf.
        if "oneOf" in schema or "anyOf" in schema:
            if "oneOf" in schema:
                self._record_stripped("oneOf")
                raw_branches = schema.get("oneOf")
            else:
                raw_branches = schema.get("anyOf")

            branches: list[dict[str, Any]] = []
            if isinstance(raw_branches, list):
                for branch in raw_branches:
                    norm_branch = self.normalize(branch, active_refs=next_active)
                    # Flatten nested anyOf branches cleanly when possible.
                    if (
                        isinstance(norm_branch.get("anyOf"), list)
                        and set(norm_branch.keys()) == {"anyOf"}
                    ):
                        branches.extend(norm_branch["anyOf"])
                    else:
                        branches.append(norm_branch)

            # Deduplicate repeated {"type": "null"} branches.
            deduped: list[dict[str, Any]] = []
            seen_null = False
            for branch in branches:
                if _is_null_schema(branch):
                    if seen_null:
                        continue
                    seen_null = True
                deduped.append(branch)

            if not deduped:
                deduped = [{"type": "string"}]

            if len(deduped) == 1:
                result = deduped[0]
                if description and set(result.keys()) != {"$ref"} and "description" not in result:
                    result["description"] = description
            else:
                result = {"anyOf": deduped}
                if description:
                    result["description"] = description

            normalized = make_nullable(result) if nullable_flag else result
            return self._maybe_hoist_cyclic(followed_refs, normalized)

        # Determine schema type (inferring if omitted).
        raw_type = schema.get("type")
        if raw_type is None:
            if "properties" in schema:
                raw_type = "object"
            elif "items" in schema or "prefixItems" in schema:
                raw_type = "array"
            elif isinstance(schema.get("enum"), list) and schema["enum"]:
                raw_type = _infer_json_type(schema["enum"][0])

        # Handle OpenAPI 3.1 type array (e.g. ["string", "null"] or ["string", "integer"]).
        if isinstance(raw_type, list):
            valid_types = [
                t for t in raw_type if isinstance(t, str) and t in ALLOWED_SCHEMA_TYPES
            ]
            has_null = "null" in valid_types
            non_null = [t for t in valid_types if t != "null"]
            if not non_null:
                result["type"] = "null"
                if description:
                    result["description"] = description
                return self._maybe_hoist_cyclic(followed_refs, result)
            if len(non_null) == 1:
                single_schema = dict(schema)
                single_schema["type"] = non_null[0]
                normalized_single = self._normalize_typed_body(
                    single_schema, non_null[0], description, next_active
                )
                if has_null or nullable_flag:
                    normalized_single = make_nullable(normalized_single)
                return self._maybe_hoist_cyclic(followed_refs, normalized_single)

            # Multiple non-null types -> anyOf of individual typed schemas.
            union_branches = []
            for t in non_null:
                sub = dict(schema)
                sub["type"] = t
                union_branches.append(self._normalize_typed_body(sub, t, None, next_active))
            if has_null or nullable_flag:
                union_branches.append({"type": "null"})
            union_result: dict[str, Any] = {"anyOf": union_branches}
            if description:
                union_result["description"] = description
            return self._maybe_hoist_cyclic(followed_refs, union_result)

        if not isinstance(raw_type, str) or raw_type not in ALLOWED_SCHEMA_TYPES:
            # Empty {} schema or unknown type -> strict primitive union.
            self.warnings.append(
                "Untyped or empty schema converted to strict primitive union."
            )
            result = {
                "anyOf": [
                    {"type": "string"},
                    {"type": "number"},
                    {"type": "integer"},
                    {"type": "boolean"},
                    {"type": "null"},
                ]
            }
            if description:
                result["description"] = description
            return self._maybe_hoist_cyclic(followed_refs, result)

        result = self._normalize_typed_body(schema, raw_type, description, next_active)
        if nullable_flag:
            result = make_nullable(result)
        return self._maybe_hoist_cyclic(followed_refs, result)

    def _normalize_typed_body(
        self,
        schema: dict[str, Any],
        schema_type: str,
        description: str | None,
        active_refs: tuple[str, ...],
    ) -> dict[str, Any]:
        """Normalize a schema whose primary JSON type is a single known type string."""
        result: dict[str, Any] = {"type": schema_type}
        if description:
            result["description"] = description

        if "enum" in schema:
            enum_values = schema["enum"]
            if isinstance(enum_values, list) and enum_values:
                # Filter out None if present; nullability will be handled cleanly via anyOf.
                non_null_enum = [v for v in enum_values if v is not None]
                had_null_in_enum = len(non_null_enum) != len(enum_values)
                if non_null_enum:
                    result["enum"] = copy.deepcopy(non_null_enum)
                    if had_null_in_enum:
                        return make_nullable(result)
                else:
                    return {"type": "null", **({"description": description} if description else {})}

        if schema_type == "object":
            raw_addl = schema.get("additionalProperties")
            if raw_addl is True or isinstance(raw_addl, dict):
                self.warnings.append(
                    "Object 'additionalProperties' forced to false for strict tool-calling compliance."
                )

            raw_props = schema.get("properties")
            if not isinstance(raw_props, dict):
                raw_props = {}

            raw_required = schema.get("required")
            required_set = (
                {r for r in raw_required if isinstance(r, str)}
                if isinstance(raw_required, list)
                else set()
            )
            missing_req_keys = required_set - set(raw_props.keys())
            if missing_req_keys:
                self.warnings.append(
                    f"Removed undefined required keys {sorted(missing_req_keys)} from object schema."
                )

            normalized_props: dict[str, Any] = {}
            for prop_name, prop_schema in raw_props.items():
                norm_prop = self.normalize(prop_schema, active_refs=active_refs)
                if prop_name not in required_set:
                    norm_prop = make_nullable(norm_prop)
                normalized_props[prop_name] = norm_prop

            result["properties"] = normalized_props
            result["required"] = list(normalized_props.keys())
            result["additionalProperties"] = False

        elif schema_type == "array":
            if "prefixItems" in schema:
                self._record_stripped("prefixItems")

            if "items" in schema:
                items_raw = schema["items"]
                if items_raw is False:
                    self.warnings.append(
                        "Array schema had 'items: false'; converted items to 'null'."
                    )
                    result["items"] = {"type": "null"}
                else:
                    result["items"] = self.normalize(items_raw, active_refs=active_refs)
            elif isinstance(schema.get("prefixItems"), list) and schema["prefixItems"]:
                prefix_branches = [
                    self.normalize(item, active_refs=active_refs)
                    for item in schema["prefixItems"]
                ]
                result["items"] = (
                    prefix_branches[0]
                    if len(prefix_branches) == 1
                    else {"anyOf": prefix_branches}
                )
            else:
                self.warnings.append(
                    "Array schema missing 'items'; defaulted items to 'string' for strict mode."
                )
                result["items"] = {"type": "string"}

        return result

    def _maybe_hoist_cyclic(
        self,
        followed_refs: list[str],
        normalized: dict[str, Any],
    ) -> dict[str, Any]:
        """If any followed $ref was hit recursively, store its schema in $defs and return $ref."""
        cyclic_hits = [r for r in followed_refs if r in self._cyclic_refs]
        if not cyclic_hits:
            return normalized

        primary_ref = cyclic_hits[0]
        def_name = self._allocate_def_name(primary_ref)
        self._defs[def_name] = normalized
        return {"$ref": f"#/$defs/{def_name}"}
