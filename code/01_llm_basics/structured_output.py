from typing import Literal
from anthropic import Anthropic
from pydantic import BaseModel, Field

client = Anthropic()  # reads ANTHROPIC_API_KEY

class Ticket(BaseModel):
    category: Literal["billing", "bug", "feature_request", "other"]
    priority: Literal["low", "medium", "high"]
    summary: str = Field(description="One sentence")
    customer_email: str | None

email = "Hi, I was charged twice for my March invoice. Please fix this today. - priya@example.com"

count = client.messages.count_tokens(
    model="claude-sonnet-5-5",
    messages=[{"role": "user", "content": email}],
)
print("input tokens:", count.input_tokens)

resp = client.messages.parse(
    model="claude-sonnet-5-5",
    max_tokens=512,
    system="You triage customer support emails.",
    messages=[{"role": "user", "content": f"Triage this email:\n\n{email}"}],
    output_format=Ticket,
)
if resp.stop_reason != "end_turn":   # max_tokens or refusal can end output that breaks the schema
    raise RuntimeError(f"Incomplete output: {resp.stop_reason}")
ticket: Ticket = resp.parsed_output
print(ticket.model_dump())
print("usage:", resp.usage.input_tokens, "in /", resp.usage.output_tokens, "out")
