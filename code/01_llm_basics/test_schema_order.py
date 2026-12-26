from schema_order import SCHEMAS, TEXT, VERDICT, find_problems, obj


def test_answer_first_is_reported_and_reasoning_first_is_not():
    assert "'verdict' is written before 'critique'" in find_problems(SCHEMAS["answer first"])[0]
    assert find_problems(SCHEMAS["reasoning first"]) == []


def test_optional_reasoning_is_reported():
    assert "['critique'] required" in find_problems(SCHEMAS["optional reasoning"])[0]


def test_nested_objects_are_checked():
    assert find_problems(SCHEMAS["nested in a list"])[0].startswith("$.claims[]")
    assert find_problems({"$defs": {"Claim": obj(Answer=VERDICT, Reason=TEXT)}})[0].startswith("$defs.Claim")


def test_schema_without_reasoning_is_left_alone():
    assert find_problems(SCHEMAS["extraction only"]) == []
