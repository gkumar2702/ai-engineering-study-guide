"""Find JSON schemas that make a model answer before it reasons.

A model writes JSON fields one after another, so a field can only use what was written before it.
If "answer" comes before "reasoning", the reasoning can't help the answer.
"""

ANSWER = {"answer", "verdict", "label", "score", "decision", "category", "result"}
REASON = {"reasoning", "reason", "rationale", "explanation", "critique", "analysis", "evidence"}


def find_problems(schema: dict, path: str = "$") -> list[str]:
    """Return one message for each object whose answer field comes before its reasoning field."""
    problems = []
    names = list(schema.get("properties", {}))
    answers = [n for n in names if n.lower() in ANSWER]
    reasons = [n for n in names if n.lower() in REASON]
    if answers and reasons and names.index(answers[0]) < names.index(reasons[0]):
        problems.append(f"{path}: '{answers[0]}' is written before '{reasons[0]}'")
    optional = [n for n in answers + reasons if n not in schema.get("required", [])]
    if answers and reasons and optional:
        problems.append(f"{path}: make {optional} required: optional fields can move or be left out")
    for name, child in schema.get("properties", {}).items():
        problems += find_problems(child, f"{path}.{name}")
    if isinstance(schema.get("items"), dict):
        problems += find_problems(schema["items"], f"{path}[]")
    for name, child in schema.get("$defs", {}).items():
        problems += find_problems(child, f"$defs.{name}")
    return problems


def obj(required=None, **properties) -> dict:
    return {"type": "object", "properties": properties, "additionalProperties": False,
            "required": list(properties) if required is None else required}


TEXT = {"type": "string"}
VERDICT = {"type": "string", "enum": ["PASS", "FAIL"]}

SCHEMAS = {
    "answer first": obj(verdict=VERDICT, critique=TEXT),
    "reasoning first": obj(critique=TEXT, verdict=VERDICT),
    "optional reasoning": obj(required=["verdict"], critique=TEXT, verdict=VERDICT),
    "nested in a list": obj(claims={"type": "array", "items": obj(label=VERDICT, evidence=TEXT)}),
    "extraction only": obj(invoice_id=TEXT, total={"type": "number"}),
}

if __name__ == "__main__":
    for name, schema in SCHEMAS.items():
        print(f"{name:20s}", "; ".join(find_problems(schema)) or "ok")
