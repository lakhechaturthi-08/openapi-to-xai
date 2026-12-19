# openapi-to-xai

Convert any **OpenAPI 3.0 / 3.1** specification (YAML or JSON) into **strict OpenAI-compatible function-calling tool schemas** ready for **xAI's API (`https://api.x.ai/v1`)**.

## Features

- **OpenAPI 3.0 & 3.1 Support (YAML or JSON):** Parses YAML and JSON specs, normalizes YAML-native types (dates, numeric status keys), resolves internal `$ref` pointers (including chained refs, OpenAPI 3.1 `$ref` sibling keywords, and recursive `$defs` cycles).
- **Endpoint Filtering:** Filter by HTTP method (`-m / --method`), path prefix (`-p / --path-prefix`), tag (`-t / --tag`), `operationId`, `--exclude-deprecated`, or `--limit`.
- **Automatic Strict Schema Normalization:**
  - Strips unsupported JSON Schema / OpenAPI keywords (`format`, `pattern`, `minLength`, `maxLength`, `minimum`, `maximum`, `default`, `title`, `example`, `examples`, `readOnly`, `writeOnly`, `xml`, `discriminator`, `if`/`then`/`else`, `$schema`, `x-*`, etc.).
  - Enforces `"strict": true`, `"type": "object"` at the parameter root, `"additionalProperties": false` on every object, and exhaustive `"required"` arrays.
  - Converts optional and `nullable: true` / `type: ["...", "null"]` fields into strict-compliant nullable schemas (`["type", "null"]` or `anyOf` with `null`).
  - Flattens `allOf` inheritance, converts `oneOf` to `anyOf`, converts `const` to `enum`, and handles OpenAPI 3.1 `prefixItems` and boolean schemas.
- **Built-in Strict Validator:** Validates tool names (`^[a-zA-Z0-9_-]{1,64}$`), description length (<= 1024 chars), nesting depth (default <= 5 levels for xAI), strict object rules, and absence of unsupported keywords.
- **Ready-to-Run xAI Example Script:** Generates a self-contained Python script configured for `https://api.x.ai/v1` using `XAI_API_KEY` and `openai.OpenAI`.

## Installation

```bash
pip install -e .
# With OpenAI SDK and pytest for development/running generated scripts:
pip install -e ".[dev]"
```

## CLI Usage

```bash
# Convert selected Petstore endpoints to strict xAI tools and generate a Python example script
openapi-to-xai tests/fixtures/petstore_openapi30.yaml \
  --method GET --method POST \
  --path-prefix /pets \
  --exclude-deprecated \
  -o petstore_tools.json \
  --example-script run_petstore_xai.py \
  --verbose

# Dry-run the generated example script (no API call), then run live with XAI_API_KEY
python run_petstore_xai.py --dry-run
export XAI_API_KEY="your-xai-api-key"
python run_petstore_xai.py --prompt "Show pet 42"

# Convert GitHub OpenAPI 3.1 endpoints filtered by path prefix and validate strictly
openapi-to-xai tests/fixtures/github_openapi31.json \
  -m GET -m POST \
  -p /repos/{owner}/{repo}/issues \
  --validate-only

# Validate an existing JSON tools file against strict tool-calling rules
openapi-to-xai --validate-tools petstore_tools.json
```

## Python Package API

```python
from openapi_to_xai import (
    ConvertOptions,
    convert_spec,
    generate_example_script,
    validate_tools,
)

result = convert_spec(
    "tests/fixtures/petstore_openapi30.yaml",
    ConvertOptions(
        methods=("GET", "POST"),
        path_prefixes=("/pets",),
        exclude_deprecated=True,
    ),
)

validation = validate_tools(result.tools)
assert validation.valid

example_py = generate_example_script(result, model="grok-4.7")
```

## Running Tests

```bash
pytest
```
