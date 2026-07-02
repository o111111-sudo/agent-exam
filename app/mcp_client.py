import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient


SERVER_PATH = Path(__file__).resolve().parent.parent / "mcp_servers" / "legal_tools_server.py"


def get_mcp_client():
    return MultiServerMCPClient(
        {
            "legal_tools": {
                "command": sys.executable,
                "args": [str(SERVER_PATH)],
                "transport": "stdio",
            }
        }
    )


async def load_mcp_tools():
    return await get_mcp_client().get_tools()
