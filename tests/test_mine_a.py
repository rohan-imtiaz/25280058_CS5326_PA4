"""My own offline tests for Section A (A1 to A4). Run:  python -m pytest tests/test_mine_a.py -q

Each test scripts the model with ScriptedLLM and checks one rule from a docstring.
"""
import json
from pathlib import Path

import pytest

import submission_adapter as S
from pa4.context import COMPACT_PREFIX, count_tokens
from pa4.llm import ScriptedLLM, reply
from pa4.tasks import fresh_copy, is_solved
from pa4.tools import LocalToolBox

FIXTURES = Path(__file__).parent / "fixtures"
FIX_OLD = "    if n % 2 == 0:\n        return s[mid]"
FIX_NEW = "    if n % 2 == 0:\n        return (s[mid - 1] + s[mid]) / 2"
FIX = reply(tool_calls = [("edit_file", {"path": "src/stats.py", "old_str": FIX_OLD, "new_str": FIX_NEW})])
TEST = reply(tool_calls = [("run_tests", {})])


@pytest.fixture
def task(tmp_path):
    return fresh_copy(FIXTURES, "median", tmp_path / "median")


def tool_messages(record):
    return [message for message in record["messages"] if message["role"] == "tool"]


# A1: parse_tool_calls ----------------------------------------------------------------------------------------
def test_parse_empty_and_missing_id_and_non_object():
    message = {"tool_calls": [{"id": "", "name": "run_tests", "arguments": "  "},
                              {"name": "view_file", "arguments": "[1, 2]"}]}
    calls = S.parse_tool_calls(message)
    assert calls[0] == {"id": "call_0", "name": "run_tests", "args": {}, "error": None}
    assert calls[1]["id"] == "call_1" and calls[1]["args"] is None
    assert calls[1]["error"].startswith("arguments must be a JSON object")
    assert S.parse_tool_calls({}) == [] and S.parse_tool_calls(None) == []


# A1: the loop ------------------------------------------------------------------------------------------------
def test_broken_json_then_valid_call(task):
    llm = ScriptedLLM([reply(tool_calls = [("edit_file", "{oops")]), FIX, TEST, reply("Fixed.")])
    record = S.run_agent(task, llm)
    assert record["solved"] and record["stop"] == "final_answer"
    assert record["malformed_calls"] == 1 and record["tool_errors"] == 1 and record["tool_calls"] == 3
    assert tool_messages(record)[0]["content"].startswith("ERROR: arguments were not valid JSON")
    assert record["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{oops" # Raw string kept.


def test_unknown_tool_is_answered(task):
    llm = ScriptedLLM([reply(tool_calls = [("delete_everything", {})]), FIX, TEST, reply("Fixed.")])
    record = S.run_agent(task, llm)
    first = tool_messages(record)[0]["content"]
    assert first.startswith("ERROR: unknown tool 'delete_everything'. Available tools: ")
    assert "view_file" in first and record["tool_errors"] == 1 and record["malformed_calls"] == 0


def test_every_call_gets_one_result_in_order(task):
    llm = ScriptedLLM([reply(tool_calls = [("list_files", {}), ("nope", {}), ("run_tests", "x")]), reply("Done.")])
    record = S.run_agent(task, llm, verify = False)
    assistant = record["messages"][2]
    ids = [call["id"] for call in assistant["tool_calls"]]
    assert [message["tool_call_id"] for message in tool_messages(record)] == ids


class RaisingToolBox(LocalToolBox):
    def call(self, name, args):
        if name == "view_file":
            raise RuntimeError("disk on fire")
        return super().call(name, args)


def test_tool_that_raises_does_not_crash(task):
    llm = ScriptedLLM([reply(tool_calls = [("view_file", {"path": "src/stats.py"})]), reply("Done.")])
    record = S.run_agent(task, llm, tools = RaisingToolBox(task), verify = False)
    assert tool_messages(record)[0]["content"] == "ERROR: RuntimeError: disk on fire"
    assert record["tool_errors"] == 1 and record["stop"] == "final_answer"


def test_model_that_never_stops(task):
    llm = ScriptedLLM([reply(tool_calls = [("list_files", {})])])
    record = S.run_agent(task, llm, max_steps = 5)
    assert record["stop"] == "max_steps" and record["steps"] == 5 and record["tool_calls"] == 5


def test_token_budget_checked_before_call(task):
    llm = ScriptedLLM([reply(tool_calls = [("list_files", {})], prompt_tokens = 100, completion_tokens = 50)])
    record = S.run_agent(task, llm, max_tokens = 300)
    assert record["stop"] == "token_budget" and record["steps"] == 2 # 150 then 300 >= 300.
    assert record["prompt_tokens"] == 200 and record["completion_tokens"] == 100


def test_llm_error_stops(task):
    def broken_llm(messages, tools):
        raise TimeoutError("server gone")
    record = S.run_agent(task, broken_llm)
    assert record["stop"] == "llm_error" and record["steps"] == 0


def test_user_extra_and_record_is_json(task):
    llm = ScriptedLLM([reply("Done.")])
    record = S.run_agent(task, llm, verify = False)
    json.dumps(record)
    assert record["messages"][1]["content"].startswith("Fix this issue.\n\n# Bug")
    assert record["task"] == "median"


# A4: the gate ------------------------------------------------------------------------------------------------
def test_edit_after_green_run_is_nudged(task):
    harmless = reply(tool_calls = [("edit_file", {"path": "src/stats.py", "old_str": "    mid = n // 2",
                                                  "new_str": "    mid = n // 2  # middle"})])
    llm = ScriptedLLM([FIX, TEST, harmless, reply("Done."), TEST, reply("Done.")])
    record = S.run_agent(task, llm)
    assert record["nudges"] == 1 and record["stop"] == "final_answer" and record["solved"]


def test_cut_off_reply_gets_other_nudge(task):
    llm = ScriptedLLM([reply("Let me think", finish_reason = "length"), reply("Done.")])
    record = S.run_agent(task, llm, max_nudges = 2)
    user_messages = [message["content"] for message in record["messages"] if message["role"] == "user"]
    assert "cut off" in user_messages[1] and "not finished" in user_messages[2]
    assert record["stop"] == "stopped_after_nudges"


def test_no_verify_stops_at_once(task):
    record = S.run_agent(task, ScriptedLLM([reply("Fixed!")]), verify = False)
    assert record["stop"] == "final_answer" and record["nudges"] == 0 and not record["solved"]


# A3: tools ---------------------------------------------------------------------------------------------------
def test_view_file_clamps_and_empty(task):
    out = S.view_file(task, "src/stats.py", start = 100, window = 1000)
    assert out.splitlines()[0] == "src/stats.py (lines 8-8 of 8)"
    assert S.view_file(task, "src/__init__.py") == "src/__init__.py (empty file)"
    with pytest.raises(Exception):
        S.view_file(task, "src")
    with pytest.raises(Exception):
        S.view_file(task, "tests/test_stats.py")


def test_search_code(task):
    out = S.search_code(task, "s[mid]", max_hits = 1)
    assert out.splitlines() == ["src/stats.py:7: return s[mid]", "[... 1 more matches]"]
    assert S.search_code(task, "zebra") == "no matches for 'zebra'"
    assert "test_stats" not in S.search_code(task, "median")
    with pytest.raises(Exception):
        S.search_code(task, "")


def test_edit_file_rules(task):
    before = (task / "src/stats.py").read_text()
    with pytest.raises(Exception, match = "found 2 matches"):
        S.edit_file(task, "src/stats.py", "return s[mid]", "return 0")
    with pytest.raises(Exception, match = "found 0 matches"):
        S.edit_file(task, "src/stats.py", "", "x")
    with pytest.raises(Exception, match = r"edit reverted: syntax error.*line 3"):
        S.edit_file(task, "src/stats.py", "    s = sorted(xs)", "    s = sorted(xs")
    assert (task / "src/stats.py").read_text() == before


def test_edit_lines_rules(task):
    assert S.edit_lines(task, "src/stats.py", 7, 7, FIX_NEW.splitlines()[1]) == \
        "OK: replaced lines 7-7 of src/stats.py (1 new lines)"
    assert is_solved(task)
    assert S.edit_lines(task, "src/stats.py", 1, 0, "# top") == "OK: replaced lines 1-0 of src/stats.py (1 new lines)"
    assert (task / "src/stats.py").read_text().startswith("# top\ndef median")
    assert S.edit_lines(task, "src/stats.py", 1, 1, "") == "OK: replaced lines 1-1 of src/stats.py (0 new lines)"
    assert S.edit_lines(task, "src/stats.py", 9, 8, "# end").endswith("(1 new lines)")
    with pytest.raises(Exception):
        S.edit_lines(task, "src/stats.py", 3, 1, "x")
    with pytest.raises(Exception, match = "edit reverted: syntax error"):
        S.edit_lines(task, "src/stats.py", 2, 2, "    (((")


def test_specs_required_fields():
    specs = {spec["function"]["name"]: spec["function"]["parameters"] for spec in S.tool_specs()}
    assert specs["view_file"]["required"] == ["path"]
    assert specs["search_code"]["required"] == ["pattern"]
    assert specs["edit_file"]["required"] == ["path", "old_str", "new_str"]
    assert specs["edit_lines"]["required"] == ["path", "start", "end", "new_text"]


# A3: context -------------------------------------------------------------------------------------------------
def test_truncate_short_text_unchanged():
    assert S.truncate_output("abc", max_chars = 3) == "abc"


def make_conversation(rounds):
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for index in range(rounds):
        name = "run_tests" if index % 2 else "view_file"
        messages.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": f"c{index}", "type": "function",
                                         "function": {"name": name, "arguments": "{}"}}]})
        content = "passed: 1, failed: 3, errors: 0\nE boom" if name == "run_tests" else "x" * 400
        messages.append({"role": "tool", "tool_call_id": f"c{index}", "content": content})
    return messages


def test_compact_history_keeps_valid_tail():
    messages = make_conversation(10)
    original = json.dumps(messages)
    result = S.compact_history(messages, 300)
    assert json.dumps(messages) == original # Input not mutated.
    assert result[0]["content"] == "sys" and result[1]["content"] == "task"
    note = result[2]
    assert note["role"] == "user" and note["content"].startswith(COMPACT_PREFIX)
    assert result[3]["role"] != "tool" and count_tokens(result) <= 300
    assert "messages removed" in note["content"] and "view_file x" in note["content"]
    assert "last test result: passed: 1, failed: 3, errors: 0" in note["content"]


def test_compact_history_under_budget_and_impossible():
    messages = make_conversation(2)
    same = S.compact_history(messages, 10_000)
    assert same == messages and same is not messages
    tiny = S.compact_history(messages, 1)
    assert tiny[len(tiny) - 1] == messages[len(messages) - 1] # The last message is always kept.
    assert tiny[3]["role"] == "assistant" # Latest allowed start: the last assistant message.


# A2: MCP -----------------------------------------------------------------------------------------------------
def test_mcp_schemas_errors_and_solve(task):
    from pa4.mcp_bridge import MCPToolBox

    with MCPToolBox(S.build_mcp_server(task)) as tool_box:
        specs = {spec["function"]["name"]: spec["function"] for spec in tool_box.specs}
        assert sorted(specs["edit_lines"]["parameters"]["required"]) == ["end", "new_text", "path", "start"]
        assert specs["view_file"]["parameters"]["required"] == ["path"]
        local = {spec["function"]["name"]: spec["function"]["description"] for spec in S.tool_specs()}
        assert all(specs[name]["description"] == local[name] for name in local)
        error_text = tool_box.call("edit_file", {"path": "src/stats.py", "old_str": "zzz", "new_str": "y"})
        assert error_text.startswith("ERROR: ") and "found 0 matches" in error_text
        record = S.run_agent(task, ScriptedLLM([FIX, TEST, reply("Fixed.")]), tools = tool_box)
        assert record["solved"] and record["stop"] == "final_answer"


# B2: eval ----------------------------------------------------------------------------------------------------
def test_pass_metrics():
    assert S.pass_at_k(3, 0, 1) == 0 and S.pass_at_k(3, 3, 3) == 1
    assert S.pass_at_k(3, 1, 3) == 1 # n - c < k.
    assert S.pass_at_k(3, 1, 1) == pytest.approx(1 / 3)
    assert S.pass_hat_k(3, 2, 3) == 0 and S.pass_hat_k(3, 3, 3) == 1
    for bad in ((3, 4, 1), (3, 1, 0), (3, 1, 4), (3, -1, 1)):
        with pytest.raises(ValueError):
            S.pass_at_k(*bad)
        with pytest.raises(ValueError):
            S.pass_hat_k(*bad)


def test_matched_budget_solo(tmp_path):
    never = ScriptedLLM([reply(tool_calls = [("list_files", {})], prompt_tokens = 100, completion_tokens = 0)])
    result = S.matched_budget_solo(FIXTURES, "median", never, 450, tmp_path, max_steps = 2)
    assert result["attempts"] == 3 and not result["solved"] # 200 + 200 + 100 (budget left 50 -> one call).
    assert result["prompt_tokens"] == 500 and all("messages" not in r for r in result["records"])
    solver = ScriptedLLM([FIX, TEST, reply("Fixed.")])
    result = S.matched_budget_solo(FIXTURES, "median", solver, 10_000, tmp_path / "b")
    assert result["solved"] and result["attempts"] == 1
