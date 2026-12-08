"""Serve explicit local DeTars PII tools over MCP stdio only."""

from __future__ import annotations

import argparse
import json
import logging
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from typing import Any

import anyio
from detars_pii import Detector
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError


_DETECT = "detect_pii"
_REDACT = "redact_pii"
_SPAN_FIELDS = ("start", "end", "label", "category", "score")
_INPUT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string", "description": "Text to process locally."}},
    "required": ["text"],
    "additionalProperties": False,
}
_SPAN_SCHEMA = {
    "type": "object",
    "properties": {
        "start": {"type": "integer"},
        "end": {"type": "integer"},
        "label": {"type": "string"},
        "category": {"type": "string"},
        "score": {"type": "number"},
    },
    "required": list(_SPAN_FIELDS),
    "additionalProperties": False,
}


def _output_schema(field: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"model_version": {"type": "string"}, field: schema},
        "required": ["model_version", field],
        "additionalProperties": False,
    }


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=message)], is_error=True)


def create_server(*, detector: Detector | None = None, model_dir: str | Path | None = None) -> Server:
    """Construct a stdio server; load the model on the first valid tool call."""
    if detector is not None and model_dir is not None:
        raise ValueError("Pass either detector or model_dir, not both.")

    lock = Lock()
    tools = [
        types.Tool(
            name=_DETECT,
            description="Find likely PII; return labels, categories, scores and end-exclusive Python Unicode offsets, not source text.",
            input_schema=_INPUT_SCHEMA,
            output_schema=_output_schema("spans", {"type": "array", "items": _SPAN_SCHEMA}),
            annotations=types.ToolAnnotations(read_only_hint=True),
        ),
        types.Tool(
            name=_REDACT,
            description="Mask detected PII by category. Undetected sensitive text may still be present in the result.",
            input_schema=_INPUT_SCHEMA,
            output_schema=_output_schema("redacted_text", {"type": "string"}),
            annotations=types.ToolAnnotations(read_only_hint=True),
        ),
    ]

    async def list_tools(_context, _params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    def process(name: str, text: str) -> dict[str, Any]:
        nonlocal detector
        with lock:
            if detector is None:
                detector = Detector.from_pretrained(model_dir=model_dir)
            result: dict[str, Any] = {"model_version": detector.model_version}
            if name == _DETECT:
                # Do not forward any incidental fields from the underlying detector.
                result["spans"] = [{key: hit[key] for key in _SPAN_FIELDS} for hit in detector.detect(text)]
            else:
                result["redacted_text"] = detector.redact(text)
        return result

    async def call_tool(_context, params: types.CallToolRequestParams) -> types.CallToolResult:
        if params.name not in (_DETECT, _REDACT):
            raise MCPError(code=types.INVALID_PARAMS, message="Unknown tool.")
        arguments = params.arguments
        if arguments is None or arguments.keys() != {"text"} or not isinstance(arguments["text"], str):
            return _error("Expected one argument named text, of type string.")
        try:
            result = await anyio.to_thread.run_sync(process, params.name, arguments["text"])
            # Text fallback for clients that do not render structured tool results.
            rendered = json.dumps(result, allow_nan=False)
        except Exception:
            # Exceptions may include source text. Do not echo or log them.
            return _error("Local detector failed. Check the model installation and try again.")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=rendered)], structured_content=result,
        )

    server = Server(
        "detars-pii",
        version=version("detars-pii"),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
    server.middleware.clear()  # Do not enable the SDK's default telemetry middleware.
    return server


async def _serve(server: Server) -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned model bundle.")
    args = parser.parse_args()
    # Only affect this standalone CLI process. Protocol output owns stdout.
    logging.disable(logging.CRITICAL)
    anyio.run(_serve, create_server(model_dir=args.model_dir))


if __name__ == "__main__":
    main()
