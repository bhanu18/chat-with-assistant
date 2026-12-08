"""Gateway transport selection for host and container workers."""

import unittest
from unittest.mock import AsyncMock, patch

from tools.firecrawl import _fetch_firecrawl_tools


class FirecrawlTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_gateway_does_not_launch_docker(self):
        with (
            patch.dict("os.environ", {"FIRECRAWL_MCP_URL": "http://gateway:8811/mcp"}),
            patch("langchain_mcp_adapters.client.MultiServerMCPClient") as client,
        ):
            client.return_value.get_tools = AsyncMock(return_value=[])
            await _fetch_firecrawl_tools()
        connection = client.call_args.args[0]["firecrawl"]
        self.assertEqual(connection, {"transport": "http", "url": "http://gateway:8811/mcp"})

    async def test_host_keeps_stdio_gateway(self):
        with (
            patch.dict("os.environ", {"FIRECRAWL_MCP_URL": ""}),
            patch("langchain_mcp_adapters.client.MultiServerMCPClient") as client,
        ):
            client.return_value.get_tools = AsyncMock(return_value=[])
            await _fetch_firecrawl_tools()
        connection = client.call_args.args[0]["firecrawl"]
        self.assertEqual(connection["transport"], "stdio")
        self.assertEqual(connection["command"], "docker")
