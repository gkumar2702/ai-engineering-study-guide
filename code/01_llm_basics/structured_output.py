from typing import Literal
from anthropic import Anthropic
from pydantic import BaseModel, Field, ValidationError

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

try:
    resp = client.messages.parse(
        model="claude-sonnet-5-5",
        max_tokens=2048,      # covers the model's thinking as well as the JSON
        system="You triage customer support emails.",
        messages=[{"role": "user", "content": f"Triage this email:\n\n{email}"}],
        output_format=Ticket,
    )
except ValidationError as e:         # parse() raises this for cut-off JSON or a refusal in plain text
    raise RuntimeError("Reply does not match the schema: cut off or refused") from e
if resp.stop_reason != "end_turn":   # the JSON parsed, but the reply still ended early
    raise RuntimeError(f"Incomplete output: {resp.stop_reason}")
ticket: Ticket = resp.parsed_output
print(ticket.model_dump())
print("usage:", resp.usage.input_tokens, "in /", resp.usage.output_tokens, "out")
