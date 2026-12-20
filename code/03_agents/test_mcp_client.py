"""Connect a client to the server in memory: list tools, call them, read a resource.
Run: python test_mcp_client.py (prints), or pytest test_mcp_client.py (checks)."""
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


def test_orders_server() -> None:
    async def check() -> None:
        async with Client(server) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            assert names == ["get_order", "request_refund"]
            ok = await client.call_tool("get_order", {"order_id": "a100"})
            assert not ok.is_error and ok.structured_content["order_id"] == "A100"
            bad = await client.call_tool("get_order", {"order_id": "Z9"})
            assert bad.is_error and "Order ids look like A100" in bad.content[0].text   # ToolError text reaches the client
            policy = await client.read_resource("policy://refunds")
            assert "30 days" in policy.contents[0].text
    asyncio.run(check())


if __name__ == "__main__":
    asyncio.run(main())
