"""Connect a client to the server in memory: list tools, call them, read a resource.
Run: python test_mcp_client.py"""
import asyncio

from mcp import Client

from orders_mcp_server import mcp as server


async def main() -> None:
    async with Client(server) as client:            # in-memory transport, for tests
        tools = await client.list_tools()
        for t in tools.tools:
            print("tool:", t.name, "| inputs:", list(t.input_schema["properties"]))
        ok = await client.call_tool("get_order", {"order_id": "a100"})
        print("get_order(a100) ->", ok.structured_content)
        bad = await client.call_tool("get_order", {"order_id": "Z9"})
        print("get_order(Z9)   -> is_error:", bad.is_error, "|", bad.content[0].text)
        policy = await client.read_resource("policy://refunds")
        print("resource        ->", policy.contents[0].text)


asyncio.run(main())
