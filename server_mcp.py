"""MCP server exposing the same curated-corpus retrieval tools as the chat agent.

Run:  python server_mcp.py

Tools and descriptions come from `retrieval` (docstrings become the MCP tool
descriptions), so the HTTP agent and MCP clients cannot drift apart.
"""

from mcp.server import FastMCP

from retrieval import (
    find_book,
    find_category,
    get_chunk,
    get_isnad,
    get_quran,
    search,
)

mcp = FastMCP("El Imam")

for tool in (search, get_quran, get_chunk, get_isnad, find_book, find_category):
    mcp.add_tool(tool)

if __name__ == "__main__":
    mcp.run()
