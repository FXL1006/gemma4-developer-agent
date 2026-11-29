"""Original exact-edit fixtures and a restricted, local repair evaluator.

The held-out split uses four defect families that do not occur in training.
Model-facing prompts contain no expected outputs or held-out test cases.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Fixture:
    fixture_id: str
    split: str
    family: str
    issue: str
    source: str
    function: str
    cases: tuple[tuple[tuple[Any, ...], Any], ...]
    old_string: str
    new_string: str

    @property
    def reference(self) -> str:
        if self.source.count(self.old_string) != 1:
            raise ValueError(f"{self.fixture_id}: edit anchor must occur once")
        return self.source.replace(self.old_string, self.new_string, 1)


def _fixture(fixture_id, split, family, issue, source, function, cases, old, new):
    return Fixture(fixture_id, split, family, issue, source, function, tuple(cases), old, new)


FIXTURES = (
    _fixture(
        "train_ordered_unique", "train", "stable-deduplication",
        "Return unique values in their first-seen order.",
        "def unique_in_order(values):\n    return list(set(values))\n",
        "unique_in_order",
        [(((2, 1, 2, 1),), [2, 1]), ((("b", "a", "b"),), ["b", "a"])],
        "    return list(set(values))\n",
        "    result = []\n    for value in values:\n        if value not in result:\n            result.append(value)\n    return result\n",
    ),
    _fixture(
        "train_empty_mean", "train", "empty-input-contract",
        "Return None for an empty sequence; otherwise return its arithmetic mean.",
        "def mean_or_none(values):\n    return sum(values) / len(values)\n",
        "mean_or_none",
        [(((2, 4, 6),), 4), (((),), None)],
        "    return sum(values) / len(values)\n",
        "    if not values:\n        return None\n    return sum(values) / len(values)\n",
    ),
    _fixture(
        "train_category_counts", "train", "counter-initialization",
        "Count each category, starting each category at one occurrence.",
        "def category_counts(items):\n    counts = {}\n    for item in items:\n        counts[item] = counts.get(item, 1) + 1\n    return counts\n",
        "category_counts",
        [((("red", "red", "blue"),), {"red": 2, "blue": 1})],
        "counts[item] = counts.get(item, 1) + 1",
        "counts[item] = counts.get(item, 0) + 1",
    ),
    _fixture(
        "train_chunk_tail", "train", "partial-batch-retention",
        "Split items into batches of the requested size and retain a final partial batch.",
        "def batches(items, size):\n    result = []\n    for start in range(0, len(items) - len(items) % size, size):\n        result.append(items[start:start + size])\n    return result\n",
        "batches",
        [(((1, 2, 3, 4, 5), 2), [(1, 2), (3, 4), (5,)])],
        "range(0, len(items) - len(items) % size, size)",
        "range(0, len(items), size)",
    ),
    _fixture(
        "train_clamp", "train", "bound-ordering",
        "Clamp a value to the inclusive interval from lower to upper.",
        "def clamp(value, lower, upper):\n    return min(max(value, upper), lower)\n",
        "clamp",
        [((4, 2, 8), 4), ((-3, 2, 8), 2), ((12, 2, 8), 8)],
        "return min(max(value, upper), lower)",
        "return min(max(value, lower), upper)",
    ),
    _fixture(
        "train_page_offset", "train", "one-based-pagination",
        "Use one-based page numbers and return at most per_page items.",
        "def page_items(items, page, per_page):\n    start = page * per_page\n    return items[start:start + per_page]\n",
        "page_items",
        [((('a', 'b', 'c', 'd'), 1, 2), ("a", "b")),
         ((('a', 'b', 'c', 'd'), 2, 2), ("c", "d"))],
        "start = page * per_page",
        "start = (page - 1) * per_page",
    ),
    _fixture(
        "train_stable_sort", "train", "stable-equal-key-order",
        "Sort rows by their first field and preserve input order when first fields tie.",
        "def sort_rows(rows):\n    return sorted(rows, key=lambda row: (row[0], row[1]))\n",
        "sort_rows",
        [((((2, "a"), (1, "z"), (1, "b")),), [(1, "z"), (1, "b"), (2, "a")])],
        "key=lambda row: (row[0], row[1])",
        "key=lambda row: row[0]",
    ),
    _fixture(
        "train_default", "train", "explicit-default-value",
        "Return the first item, or the supplied default when the sequence is empty.",
        "def first_or_default(values, default):\n    if values:\n        return values[0]\n    return None\n",
        "first_or_default",
        [(((7, 8), -1), 7), (((), -1), -1)],
        "return None",
        "return default",
    ),
    _fixture(
        "held_falsey_mapping", "held_out", "falsey-present-value",
        "Return a mapping's value when the key exists, including values such as 0; use the default only when absent.",
        "def value_or_default(mapping, key, default):\n    return mapping.get(key) or default\n",
        "value_or_default",
        [(({"limit": 0}, "limit", 9), 0), (({}, "limit", 9), 9)],
        "return mapping.get(key) or default",
        "return mapping[key] if key in mapping else default",
    ),
    _fixture(
        "held_prefix_length", "held_out", "inclusive-slice-boundary",
        "Return no more than count leading characters.",
        "def prefix(text, count):\n    return text[:count + 1]\n",
        "prefix",
        [(("planet", 3), "pla"), (("planet", 0), "")],
        "text[:count + 1]",
        "text[:count]",
    ),
    _fixture(
        "held_zero_tail", "held_out", "zero-count-slice",
        "Return the last count items; a count of zero must return an empty list.",
        "def tail(items, count):\n    return items[-count:]\n",
        "tail",
        [(((1, 2, 3), 2), (2, 3)), (((1, 2, 3), 0), [])],
        "return items[-count:]",
        "return items[-count:] if count else []",
    ),
    _fixture(
        "held_even_median", "held_out", "even-cardinality-statistic",
        "Return the median: the middle value for odd length and the mean of the two middle values for even length.",
        "def median(values):\n    ordered = sorted(values)\n    return ordered[len(ordered) // 2]\n",
        "median",
        [(((3, 1, 2),), 2), (((1, 2, 8, 9),), 5)],
        "    return ordered[len(ordered) // 2]\n",
        "    middle = len(ordered) // 2\n    if len(ordered) % 2:\n        return ordered[middle]\n    return (ordered[middle - 1] + ordered[middle]) / 2\n",
    ),
)


TOOL_SCHEMA = [{
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Replace one exact, unique source substring in the designated fixture file.",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["filepath", "old_string", "new_string"],
            "additionalProperties": False,
        },
    },
}]


def fixtures_for(split: str) -> tuple[Fixture, ...]:
    if split not in {"train", "held_out"}:
        raise ValueError("split must be 'train' or 'held_out'")
    return tuple(item for item in FIXTURES if item.split == split)


def prompt_text(fixture: Fixture) -> str:
    return (
        f"{fixture.issue}\n\n"
        f"Relevant source (`module.py`):\n```python\n{fixture.source}```\n\n"
        "Make the smallest correct source edit. Return one edit_file tool call; "
        "do not run commands or change tests."
    )


def _ids(tokenizer, messages, *, add_generation_prompt: bool) -> list[int]:
    result = tokenizer.apply_chat_template(
        messages,
        tools=TOOL_SCHEMA,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if hasattr(result, "tolist"):
        result = result.tolist()
    if result and isinstance(result[0], list):
        result = result[0]
    return list(result)


def render_prompt(tokenizer, fixture: Fixture) -> list[int]:
    """Render the user turn and native assistant tool-call generation prefix."""
    messages = [{"role": "user", "content": prompt_text(fixture)}]
    return _ids(tokenizer, messages, add_generation_prompt=True)


def render_training_example(tokenizer, fixture: Fixture) -> dict[str, list[int]]:
    """Render native tool-call supervision with prompt tokens masked from loss."""
    messages = [{"role": "user", "content": prompt_text(fixture)}]
    arguments = {
        "filepath": "module.py",
        "old_string": fixture.old_string,
        "new_string": fixture.new_string,
    }
    complete = messages + [{
        "role": "assistant",
        "tool_calls": [{
            "type": "function",
            "function": {"name": "edit_file", "arguments": arguments},
        }],
    }]
    prefix_ids = _ids(tokenizer, messages, add_generation_prompt=True)
    full_ids = _ids(tokenizer, complete, add_generation_prompt=False)
    shared = 0
    while shared < min(len(prefix_ids), len(full_ids)) and prefix_ids[shared] == full_ids[shared]:
        shared += 1
    target_ids = full_ids[shared:]
    if not target_ids:
        raise ValueError("tokenizer produced an empty tool-call target")
    input_ids = prefix_ids + target_ids
    labels = [-100] * len(prefix_ids) + target_ids
    if not any(token != -100 for token in labels):
        raise ValueError("tokenizer produced an empty tool-call target")
    return {"input_ids": input_ids, "labels": labels}


_NATIVE_CALL = re.compile(
    r"<start_function_call>\s*edit_file\s*\((.*?)\)\s*<end_function_call>",
    re.DOTALL,
)
_COMPETITION_CALL = re.compile(
    r"<\|tool_call>call:edit_file\{(.*?)\}<tool_call\|>",
    re.DOTALL,
)
_STRING_DELIMITER = '<|"|>'


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        expression = ast.parse(f"f({raw})", mode="eval").body
        if not isinstance(expression, ast.Call) or expression.args:
            raise ValueError("tool arguments must be named literals")
        parsed = {kw.arg: ast.literal_eval(kw.value) for kw in expression.keywords}
    if not isinstance(parsed, dict) or any(not isinstance(k, str) for k in parsed):
        raise ValueError("tool arguments must be a JSON object")
    return parsed


def parse_tool_call(completion: str | dict[str, Any]) -> dict[str, Any]:
    """Parse Gemma function-call spans and the competition's tool-call format."""
    if isinstance(completion, dict):
        if completion.get("name") == "edit_file" and isinstance(completion.get("arguments"), dict):
            return completion["arguments"]
        calls = completion.get("tool_calls")
        if isinstance(calls, list) and len(calls) == 1:
            function = calls[0].get("function", {})
            if function.get("name") == "edit_file":
                arguments = function.get("arguments")
                return _parse_arguments(arguments) if isinstance(arguments, str) else arguments
        raise ValueError("expected exactly one edit_file tool call")
    native_matches = list(_NATIVE_CALL.finditer(completion))
    competition_matches = list(_COMPETITION_CALL.finditer(completion))
    if len(native_matches) + len(competition_matches) != 1:
        raise ValueError("expected exactly one native edit_file call")
    if native_matches:
        return _parse_arguments(native_matches[0].group(1))

    body = competition_matches[0].group(1)
    arguments: dict[str, str] = {}
    offset = 0
    while offset < len(body):
        key_end = body.find(f":{_STRING_DELIMITER}", offset)
        if key_end < 0:
            raise ValueError("malformed competition tool-call argument")
        key = body[offset:key_end]
        value_start = key_end + len(_STRING_DELIMITER) + 1
        value_end = body.find(_STRING_DELIMITER, value_start)
        if not key or value_end < 0 or key in arguments:
            raise ValueError("malformed competition tool-call argument")
        arguments[key] = body[value_start:value_end]
        offset = value_end + len(_STRING_DELIMITER)
        if offset == len(body):
            break
        if body[offset] != ",":
            raise ValueError("malformed competition tool-call argument")
        offset += 1
    return arguments


_SAFE_BUILTINS = {
    "abs": abs,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "set": set,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
}
_ALLOWED_AST = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AugAssign, ast.If, ast.For, ast.Expr, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Subscript, ast.Slice,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
    ast.keyword, ast.Lambda, ast.Attribute, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
)


def _check_source(source: str, function: str) -> None:
    if len(source) > 10_000:
        raise ValueError("candidate source exceeds the size limit")
    tree = ast.parse(source, mode="exec")
    if len(list(ast.walk(tree))) > 300:
        raise ValueError("candidate source exceeds the syntax limit")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("fixture source must contain one function")
    if tree.body[0].name != function:
        raise ValueError("candidate changed the fixture function name")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST):
            raise ValueError(f"candidate uses disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Call):
            safe_builtin = isinstance(node.func, ast.Name) and node.func.id in _SAFE_BUILTINS
            safe_method = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"append", "get"}
                and isinstance(node.func.value, ast.Name)
            )
            if not (safe_builtin or safe_method):
                raise ValueError("candidate calls a function outside the restricted evaluator")
        if isinstance(node, ast.Attribute) and node.attr not in {"append", "get"}:
            raise ValueError("candidate uses a disallowed attribute")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("dunder names are disallowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value.bit_length() > 64:
            raise ValueError("integer literal exceeds the size limit")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            scalar_nodes = (ast.Name, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Call)
            if not isinstance(node.left, scalar_nodes) or not isinstance(node.right, scalar_nodes):
                raise ValueError("multiplication is limited to named scalar inputs")


def _run_tests(source: str, fixture: Fixture) -> bool:
    try:
        _check_source(source, fixture.function)
    except (ValueError, SyntaxError):
        return False
    harness = (
        "import json\n"
        "source = " + repr(source) + "\n"
        "name = " + repr(fixture.function) + "\n"
        "cases = " + repr(fixture.cases) + "\n"
        "def limited_range(*args):\n"
        "    values = range(*args)\n"
        "    if len(values) > 10000: raise ValueError('range limit exceeded')\n"
        "    return values\n"
        "safe = {" + ", ".join(f"{name!r}: {name}" for name in _SAFE_BUILTINS) + "}\n"
        "safe['range'] = limited_range\n"
        "scope = {'__builtins__': safe}\n"
        "exec(compile(source, '<fixture>', 'exec'), scope)\n"
        "fn = scope[name]\n"
        "for args, expected in cases:\n"
        "    result = fn(*args)\n"
        "    if result != expected:\n"
        "        raise AssertionError((args, result, expected))\n"
    )
    # Run only the fixture's validated syntax in an isolated interpreter, with no
    # imports, filesystem builtins, or inherited Python startup configuration.
    with tempfile.TemporaryDirectory(prefix="repair-fixture-") as temp_dir:
        script = Path(temp_dir) / "check.py"
        script.write_text(harness)
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=temp_dir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
    return completed.returncode == 0


def apply_completion(fixture: Fixture, completion: str | dict[str, Any]) -> str:
    arguments = parse_tool_call(completion)
    if set(arguments) != {"filepath", "old_string", "new_string"}:
        raise ValueError("edit_file accepts exactly filepath, old_string, and new_string")
    if arguments["filepath"] != "module.py":
        raise ValueError("edit_file is restricted to module.py")
    old, new = arguments["old_string"], arguments["new_string"]
    if not isinstance(old, str) or not old or not isinstance(new, str):
        raise ValueError("edit anchor must be nonempty and replacement must be text")
    if fixture.source.count(old) != 1:
        raise ValueError("edit anchor must match exactly once in the original source")
    return fixture.source.replace(old, new, 1)


def evaluate_completion(fixture: Fixture, completion: str | dict[str, Any]) -> dict[str, Any]:
    try:
        candidate = apply_completion(fixture, completion)
        passed = _run_tests(candidate, fixture)
    except (ValueError, SyntaxError, TypeError, KeyError, json.JSONDecodeError):
        passed = False
    return {"fixture_id": fixture.fixture_id, "passed": passed}


def self_test() -> None:
    assert len(fixtures_for("train")) == 8
    assert len(fixtures_for("held_out")) == 4
    train_families = {item.family for item in fixtures_for("train")}
    held_families = {item.family for item in fixtures_for("held_out")}
    assert train_families.isdisjoint(held_families)

    class StubTokenizer:
        def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
            assert tools == TOOL_SCHEMA and tokenize
            if add_generation_prompt:
                assert len(messages) == 1 and messages[0]["role"] == "user"
                return [101, 102]
            call = messages[-1]["tool_calls"][0]["function"]
            assert call["name"] == "edit_file" and isinstance(call["arguments"], dict)
            return [101, 102, 103]

    tokenizer = StubTokenizer()
    assert render_prompt(tokenizer, fixtures_for("train")[0]) == [101, 102]
    rendered = render_training_example(tokenizer, fixtures_for("train")[0])
    assert rendered == {"input_ids": [101, 102, 103], "labels": [-100, -100, 103]}

    class DivergingStubTokenizer(StubTokenizer):
        def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
            assert tools == TOOL_SCHEMA and tokenize
            return [1, 2, 8, 9] if add_generation_prompt else [1, 2, 3, 4, 5]

    diverging = render_training_example(DivergingStubTokenizer(), fixtures_for("train")[0])
    assert diverging == {"input_ids": [1, 2, 8, 9, 3, 4, 5], "labels": [-100] * 4 + [3, 4, 5]}

    for fixture in FIXTURES:
        assert not _run_tests(fixture.source, fixture), fixture.fixture_id
        assert _run_tests(fixture.reference, fixture)
        reference = {
            "tool_calls": [{
                "function": {
                    "name": "edit_file",
                    "arguments": {
                        "filepath": "module.py",
                        "old_string": fixture.old_string,
                        "new_string": fixture.new_string,
                    },
                },
            }],
        }
        assert evaluate_completion(fixture, reference)["passed"]
        native = (
            "<start_function_call>edit_file(" + json.dumps(reference["tool_calls"][0]["function"]["arguments"])
            + ")<end_function_call>"
        )
        assert parse_tool_call(native) == reference["tool_calls"][0]["function"]["arguments"]
        competition_format = (
            "<|tool_call>call:edit_file{filepath:<|\"|>module.py<|\"|>,"
            "old_string:<|\"|>old<|\"|>,new_string:<|\"|>new<|\"|>}<tool_call|>"
        )
        assert parse_tool_call(competition_format) == {
            "filepath": "module.py",
            "old_string": "old",
            "new_string": "new",
        }
        competition_reference = (
            "<|tool_call>call:edit_file{filepath:<|\"|>module.py<|\"|>,"
            "old_string:<|\"|>" + fixture.old_string + "<|\"|>,"
            "new_string:<|\"|>" + fixture.new_string + "<|\"|>}<tool_call|>"
        )
        assert evaluate_completion(fixture, competition_reference)["passed"]
    assert not evaluate_completion(
        fixtures_for("held_out")[0],
        "<start_function_call>run_command({})<end_function_call>",
    )["passed"]


if __name__ == "__main__":
    self_test()
    print(f"OK: {len(fixtures_for('train'))} train and {len(fixtures_for('held_out'))} held-out fixtures; red/green and tool parsing passed")
