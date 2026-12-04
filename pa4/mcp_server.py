"""The tools as an MCP server, and the client-side conversions (A2). YOURS, except the __main__ block.

MCP (Model Context Protocol) is how agents discover and call tools that live in another process. Here the
server wraps the same functions as tools.py, and mcp_bridge.MCPToolBox connects your agent to it:

    server = build_mcp_server(task_dir)          # yours
    tools = MCPToolBox(server)                   # provided; uses mcp_tools_to_openai + call_result_to_text
    run_agent(task_dir, llm_fn, tools=tools)     # the agent cannot tell the difference

`python -m pa4.mcp_server TASK_DIR` serves one task over stdio, so any MCP client can use your tools. (The Section B
team calls the tools in-process and does not need MCP.)
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from mcp import types
from mcp.server.fastmcp import FastMCP

from . import tools as T


def build_mcp_server(task_dir) -> FastMCP:
    """Return a FastMCP server named "pa4-tools" exposing the six tools of tools.py for task_dir.

    Each MCP tool has the same name, the same parameter names, types and defaults (minus task_dir) and the
    same description as its entry in tools.TOOL_SPECS, and calls the tools.py function. A ToolError must
    reach the client as an MCP tool error (CallToolResult.isError is True), not as a normal result.
    """
    server = FastMCP("pa4-tools")

    # Each wrapper's parameter names, types and defaults become the MCP input schema, so they mirror tools.py.
    # A ToolError raised inside is not caught: FastMCP turns it into a result with isError set.
    @server.tool(name = "list_files", description = _description("list_files"))
    def list_files() -> str:
        return T.list_files(task_dir)

    @server.tool(name = "view_file", description = _description("view_file"))
    def view_file(path: str, start: int = 1, window: int = T.VIEW_DEFAULT) -> str:
        return T.view_file(task_dir, path, start, window)

    @server.tool(name = "search_code", description = _description("search_code"))
    def search_code(pattern: str, max_hits: int = 30) -> str:
        return T.search_code(task_dir, pattern, max_hits)

    @server.tool(name = "edit_file", description = _description("edit_file"))
    def edit_file(path: str, old_str: str, new_str: str) -> str:
        return T.edit_file(task_dir, path, old_str, new_str)

    @server.tool(name = "edit_lines", description = _description("edit_lines"))
    def edit_lines(path: str, start: int, end: int, new_text: str) -> str:
        return T.edit_lines(task_dir, path, start, end, new_text)

    @server.tool(name = "run_tests", description = _description("run_tests"))
    def run_tests() -> str:
        return T.run_tests(task_dir)

    return server


def _description(name: str) -> str:
    """The description of a tool, taken from tools.TOOL_SPECS so both interfaces stay identical."""
    for spec in T.TOOL_SPECS:
        if spec["function"]["name"] == name:
            return spec["function"]["description"]
    raise KeyError(f"no spec for tool {name}")


def mcp_tools_to_openai(mcp_tools: list[types.Tool]) -> list[dict]:
    """Convert the result of an MCP tools/list into OpenAI function specs.

    One spec per tool, in order: {"type": "function", "function": {"name": tool.name, "description":
    tool.description or "", "parameters": tool.inputSchema}}. Copy the schema; do not mutate the input.
    """
    specs = []
    for tool in mcp_tools:
        specs.append({"type": "function", "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": copy.deepcopy(tool.inputSchema)}}) # A deep copy, so editing a spec never edits the input.
    return specs


def call_result_to_text(result: types.CallToolResult) -> str:
    """Turn an MCP CallToolResult into the string the model sees.

    Join the .text of every TextContent item with "\\n"; any other content item becomes
    f"[{item.type} content omitted]". If result.isError is true, prefix the whole thing with "ERROR: " so the
    agent loop treats it like any other tool error.
    """
    parts = []
    for item in result.content:
        if isinstance(item, types.TextContent):
            parts.append(item.text)
        else:
            parts.append(f"[{item.type} content omitted]")
    text = "\n".join(parts)
    if result.isError:
        text = "ERROR: " + text
    return text


if __name__ == "__main__":  # PROVIDED: serve one task over stdio, for any MCP client
    build_mcp_server(sys.argv[1]).run()
