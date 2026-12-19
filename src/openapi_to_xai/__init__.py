"""Convert OpenAPI 3.0/3.1 specs into strict OpenAI-compatible tools for xAI."""

from __future__ import annotations

from .codegen import generate_example_script
from .converter import convert_spec, convert_spec_file
from .loader import load_spec, load_spec_file, load_spec_text
from .models import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_XAI_MODEL,
    HTTP_METHODS,
    SUPPORTED_SCHEMA_KEYWORDS,
    UNSUPPORTED_SCHEMA_KEYWORDS,
    XAI_BASE_URL,
    ConversionResult,
    ConvertOptions,
    EndpointToolMetadata,
    OpenAPIToXAIError,
    SpecError,
    StrictValidationError,
    ValidationIssue,
    ValidationResult,
)
from .validator import validate_tool, validate_tools

__all__ = [
    "ConversionResult",
    "ConvertOptions",
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_XAI_MODEL",
    "EndpointToolMetadata",
    "HTTP_METHODS",
    "OpenAPIToXAIError",
    "SUPPORTED_SCHEMA_KEYWORDS",
    "SpecError",
    "StrictValidationError",
    "UNSUPPORTED_SCHEMA_KEYWORDS",
    "ValidationIssue",
    "ValidationResult",
    "XAI_BASE_URL",
    "convert_spec",
    "convert_spec_file",
    "generate_example_script",
    "load_spec",
    "load_spec_file",
    "load_spec_text",
    "validate_tool",
    "validate_tools",
]
