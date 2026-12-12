"""A small MCP server: an order-lookup tool, a refund tool and a policy resource.

Run over stdio for a desktop client:  python orders_mcp_server.py
Inspect it in the browser:            uv run mcp dev orders_mcp_server.py
Needs: pip install "mcp>=2"   (mcp 1.x called the class FastMCP: from mcp.server.fastmcp import FastMCP)
"""
from pydantic import BaseModel

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("orders")

ORDERS = {
    "A100": {"status": "shipped", "total": 49.99, "eta": "2026-12-15"},
    "A101": {"status": "processing", "total": 120.00, "eta": "2026-12-18"},
}


class Order(BaseModel):
    order_id: str
    status: str
    total: float
    eta: str


class RefundTicket(BaseModel):
    ticket: str
    status: str


@mcp.tool()
def get_order(order_id: str) -> Order:
    """Look up an order by its id, for example A100. Returns status, total and ETA."""
    order = ORDERS.get(order_id.upper())
    if order is None:
        # ToolError = an expected failure: its message reaches the model as is_error=True.
        # Any other exception is treated as a crash and the client sees only a generic message.
        raise ToolError(f"No order {order_id}. Order ids look like A100.")
    return Order(order_id=order_id.upper(), **order)


@mcp.tool()
def request_refund(order_id: str, reason: str) -> RefundTicket:
    """Open a refund request for a shipped order. Does not move money; a person approves it."""
    order = ORDERS.get(order_id.upper())
    if order is None or order["status"] != "shipped":
        raise ToolError("Only shipped orders can be refunded.")
    return RefundTicket(ticket=f"RF-{order_id.upper()}", status="pending_approval")


@mcp.resource("policy://refunds")
def refund_policy() -> str:
    """The refund policy, which the client can read and add to the model's context."""
    return "Refunds within 30 days for unused items. Digital goods are not refundable."


if __name__ == "__main__":
    mcp.run()   # stdio transport by default
