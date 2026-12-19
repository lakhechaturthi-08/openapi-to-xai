"""Internal JSON Pointer ($ref) resolver for OpenAPI 3.0/3.1 specifications."""

from __future__ import annotations

import copy
from typing import Any
from urllib.parse import unquote

from .models import SpecError


def decode_json_pointer(pointer: str) -> list[str]:
    """Decode an RFC 6901 JSON Pointer fragment (e.g. '#/components/schemas/Pet') into tokens."""
    if not pointer.startswith("#"):
        raise SpecError(
            f"External $ref is not supported ({pointer!r}); bundle references into the spec first."
        )
    if pointer == "#":
        return []
    if not pointer.startswith("#/"):
        raise SpecError(f"Invalid JSON Pointer $ref: {pointer!r}")

    raw_tokens = pointer[2:].split("/")
    return [unquote(token).replace("~1", "/").replace("~0", "~") for token in raw_tokens]


def resolve_pointer(root: dict[str, Any], pointer: str) -> Any:
    """Resolve an internal JSON Pointer against the root OpenAPI document."""
    tokens = decode_json_pointer(pointer)
    current: Any = root
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise SpecError(f"Unresolvable $ref pointer {pointer!r}: missing key {token!r}.")
            current = current[token]
        elif isinstance(current, list):
            try:
                index = int(token)
            except ValueError as exc:
                raise SpecError(
                    f"Unresolvable $ref pointer {pointer!r}: expected list index, got {token!r}."
                ) from exc
            if index < 0 or index >= len(current):
                raise SpecError(
                    f"Unresolvable $ref pointer {pointer!r}: index {index} out of range."
                )
            current = current[index]
        else:
            raise SpecError(
                f"Unresolvable $ref pointer {pointer!r}: cannot traverse into {type(current).__name__}."
            )
    return current


class RefResolver:
    """Resolves internal OpenAPI $ref objects with chained ref and OpenAPI 3.1 sibling support."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    def dereference(self, obj: Any) -> tuple[Any, str | None]:
        """Follow chained $ref pointers on non-schema objects (parameters, requestBodies, path items).

        Returns (resolved_object_copy, last_ref_pointer).
        """
        visited: list[str] = []
        current = obj
        last_ref: str | None = None

        while isinstance(current, dict) and isinstance(current.get("$ref"), str):
            ref = current["$ref"]
            if ref in visited:
                cycle = " -> ".join([*visited, ref])
                raise SpecError(f"Cyclic $ref detected outside schema: {cycle}")
            visited.append(ref)
            last_ref = ref

            target = copy.deepcopy(resolve_pointer(self.spec, ref))
            if not isinstance(target, dict):
                return target, last_ref

            siblings = {k: copy.deepcopy(v) for k, v in current.items() if k != "$ref"}
            if siblings:
                # OpenAPI 3.1 allows sibling overrides like description/summary alongside $ref.
                merged = dict(target)
                merged.update(siblings)
                current = merged
            else:
                current = target

        return copy.deepcopy(current), last_ref

    def resolve_schema_ref_chain(self, schema: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Resolve a schema's $ref chain without recursing into child properties.

        Returns (merged_schema_dict, list_of_followed_ref_pointers).
        """
        followed: list[str] = []
        current: Any = copy.deepcopy(schema)

        while isinstance(current, dict) and isinstance(current.get("$ref"), str):
            ref = current["$ref"]
            if ref in followed:
                cycle = " -> ".join([*followed, ref])
                raise SpecError(f"Direct self-referential $ref cycle: {cycle}")
            followed.append(ref)

            target = resolve_pointer(self.spec, ref)
            if isinstance(target, bool):
                # OpenAPI 3.1 boolean schema target
                current = {"_boolean_schema": target}
                break
            if not isinstance(target, dict):
                raise SpecError(f"Expected schema object at {ref!r}, got {type(target).__name__}.")

            merged = copy.deepcopy(target)
            for k, v in current.items():
                if k != "$ref":
                    merged[k] = copy.deepcopy(v)
            current = merged

        if not isinstance(current, dict):
            raise SpecError(f"Resolved schema is not an object: {type(current).__name__}")

        return current, followed
