"""Core data models, constants, and exceptions for openapi_to_xai."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

HTTP_METHODS: tuple[str, ...] = (
    "get",
    "put",
    "post",
    "delete",
    "options",
    "head",
    "patch",
    "trace",
)

ALLOWED_SCHEMA_TYPES: frozenset[str] = frozenset(
    {"string", "number", "integer", "boolean", "array", "object", "null"}
)

SUPPORTED_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "anyOf",
        "description",
        "$ref",
        "$defs",
    }
)

UNSUPPORTED_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {
        # String constraints
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "contentEncoding",
        "contentMediaType",
        "contentSchema",
        # Number / integer constraints
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        # Array constraints
        "minItems",
        "maxItems",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        "unevaluatedItems",
        "prefixItems",
        # Object constraints
        "minProperties",
        "maxProperties",
        "patternProperties",
        "unevaluatedProperties",
        "propertyNames",
        "dependencies",
        "dependentRequired",
        "dependentSchemas",
        # Composition & conditional logic disallowed in strict mode
        "allOf",
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        # OpenAPI / JSON Schema annotations unsupported in strict mode
        "nullable",
        "discriminator",
        "readOnly",
        "writeOnly",
        "xml",
        "externalDocs",
        "example",
        "examples",
        "deprecated",
        "default",
        "title",
        "const",
        "$schema",
        "$id",
        "$anchor",
        "$comment",
        "$vocabulary",
        "$dynamicRef",
        "$dynamicAnchor",
        "definitions",
    }
)

FUNCTION_NAME_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
MAX_FUNCTION_NAME_LENGTH: int = 64
MAX_DESCRIPTION_LENGTH: int = 1024
DEFAULT_MAX_DEPTH: int = 5
RECOMMENDED_MAX_TOOLS: int = 20

XAI_BASE_URL: str = "https://api.x.ai/v1"
DEFAULT_XAI_MODEL: str = "grok-4.7"


class OpenAPIToXAIError(Exception):
    """Base exception for openapi_to_xai."""


class SpecError(OpenAPIToXAIError):
    """Raised when an OpenAPI specification is invalid or cannot be resolved."""


class StrictValidationError(OpenAPIToXAIError):
    """Raised when generated tool schemas fail strict tool-calling validation."""

    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = issues
        summary = "; ".join(
            f"[{issue.tool_name}] {issue.path}: {issue.message}"
            for issue in issues[:5]
        )
        if len(issues) > 5:
            summary += f" (and {len(issues) - 5} more)"
        super().__init__(f"Strict tool validation failed: {summary}")


@dataclass(frozen=True)
class ConvertOptions:
    """Configuration options controlling OpenAPI-to-xAI tool conversion."""

    methods: tuple[str, ...] = ()
    path_prefixes: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    operation_ids: tuple[str, ...] = ()
    exclude_deprecated: bool = False
    include_headers: bool = False
    include_cookies: bool = False
    flatten_body: bool = True
    max_description_length: int = MAX_DESCRIPTION_LENGTH
    max_depth: int | None = DEFAULT_MAX_DEPTH
    limit: int | None = None
    preserve_hints: bool = False
    validate: bool = True


@dataclass
class EndpointToolMetadata:
    """Mapping metadata linking a generated tool name back to its OpenAPI endpoint."""

    tool_name: str
    method: str
    path: str
    operation_id: str | None = None
    summary: str | None = None
    tags: list[str] = field(default_factory=list)
    base_url: str | None = None
    path_params: list[str] = field(default_factory=list)
    query_params: list[str] = field(default_factory=list)
    header_params: list[str] = field(default_factory=list)
    cookie_params: list[str] = field(default_factory=list)
    body_mode: str | None = None
    body_wrapper_key: str | None = None
    body_properties: list[str] = field(default_factory=list)
    body_media_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-safe dictionary."""
        return {
            "tool_name": self.tool_name,
            "method": self.method,
            "path": self.path,
            "operation_id": self.operation_id,
            "summary": self.summary,
            "tags": self.tags,
            "base_url": self.base_url,
            "path_params": self.path_params,
            "query_params": self.query_params,
            "header_params": self.header_params,
            "cookie_params": self.cookie_params,
            "body_mode": self.body_mode,
            "body_wrapper_key": self.body_wrapper_key,
            "body_properties": self.body_properties,
            "body_media_type": self.body_media_type,
        }


@dataclass(frozen=True)
class ValidationIssue:
    """Single strict validation error or warning for a tool schema."""

    tool_name: str
    path: str
    message: str
    severity: str = "error"

    def to_dict(self) -> dict[str, str]:
        """Serialize the validation issue to a JSON-safe dictionary."""
        return {
            "tool_name": self.tool_name,
            "path": self.path,
            "message": self.message,
            "severity": self.severity,
        }


@dataclass
class ValidationResult:
    """Aggregated strict validation outcome."""

    valid: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)


@dataclass
class ConversionResult:
    """Complete result returned by converting an OpenAPI specification."""

    tools: list[dict[str, Any]]
    metadata: list[EndpointToolMetadata]
    stripped_keywords: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    validation: ValidationResult | None = None
    spec_title: str | None = None
    spec_version: str | None = None
    openapi_version: str | None = None
    base_url: str | None = None
