"""Start the installed server and check the MCP handshake without loading a model."""
import asyncio
import sys
import tempfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    with tempfile.TemporaryDirectory() as tmp:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-I", "-m", "engram.mcp_server", "--swe"],
            cwd=tmp,
            env={"ENGRAM_DATA_PATH": tmp, "HF_HUB_OFFLINE": "1"},
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            names = {tool.name for tool in (await session.list_tools()).tools}
            if not {"engram_recall", "engram_remember"} <= names:
                raise RuntimeError("Missing MCP memory tools")
            print(f"Verified {len(names)} tools")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=90))
