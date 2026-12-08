"""Compatibility shim for the original MCP integration import and module CLI."""

from detars_pii.mcp import create_server, main

__all__ = ["create_server", "main"]

if __name__ == "__main__":
    main()
