"""Context engineering (A3). YOURS, except count_tokens.

An agent's context grows with every tool result. Two defences:
- truncate_output: keep any single tool result from flooding the context;
- compact_history: when the whole conversation gets too long, replace the middle with a short note.

The hidden tests check the exact rules in the docstrings.
"""
from __future__ import annotations

COMPACT_PREFIX = "[Earlier conversation compacted:"


def count_tokens(messages: list[dict]) -> int:
    """PROVIDED. Rough token count: 4 per message, plus 1 per 4 characters of content and of tool-call names
    and arguments. Deterministic and tokenizer-free; good enough for budgeting."""
    total = 0
    for m in messages:
        total += 4
        if isinstance(m.get("content"), str):
            total += len(m["content"]) // 4
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            total += len(fn.get("name", "")) // 4 + len(fn.get("arguments") or "") // 4
    return total


def truncate_output(text: str, max_chars: int = 4000) -> str:
    """Shorten a tool result for the model.

    If len(text) <= max_chars, return it unchanged. Otherwise keep the first max_chars // 2 and the last
    max_chars // 2 characters, joined by the marker f"\\n[... {k} characters omitted ...]\\n", where k is the
    number of characters dropped. (Head and tail both matter: errors are often at the end.)
    """
    if len(text) <= max_chars:
        return text
    half_length = max_chars // 2
    omitted_count = len(text) - 2 * half_length
    head_text = text[:half_length]
    tail_text = text[len(text) - half_length:] # Not text[-half_length:], which returns the whole text when half_length is 0.
    return head_text + f"\n[... {omitted_count} characters omitted ...]\n" + tail_text


def compact_history(messages: list[dict], max_tokens: int, count_fn=count_tokens) -> list[dict]:
    """Shrink a conversation to fit max_tokens (as measured by count_fn). Never mutates the input.

    - If count_fn(messages) <= max_tokens, return a new list with the same messages.
    - Otherwise the result is: head + [note] + tail.
      * head: the leading system message(s) plus the first user message (the task). Always kept.
      * tail: the shortest-to-drop suffix of the remaining messages, i.e. start the tail as EARLY as possible
        such that the whole result fits in max_tokens, under one constraint: the tail must not start with a
        'tool' message (a tool result without the assistant message that asked for it is rejected by the
        API). If no start fits, use the latest allowed start, so the last message is always kept.
      * note: one {"role": "user"} message replacing everything dropped. Its content starts with
        COMPACT_PREFIX, says how many messages were removed (f"{k} messages removed"), and lists the tools
        called in them with counts (f"tools used: view_file x3, run_tests x1"). If a run_tests result was
        dropped, it also includes the first line of the latest one (f"last test result: {line}").
    """
    if count_fn(messages) <= max_tokens:
        return list(messages)

    # The head is the leading system message(s) plus the first user message (the task).
    head_end = 0
    while head_end < len(messages) and messages[head_end].get("role") == "system":
        head_end = head_end + 1
    if head_end < len(messages) and messages[head_end].get("role") == "user":
        head_end = head_end + 1
    head = list(messages[:head_end])
    rest = list(messages[head_end:])

    # A tail may not start with a tool result: the API rejects a result without the call that asked for it.
    allowed_starts = []
    for index in range(len(rest)):
        if rest[index].get("role") != "tool":
            allowed_starts.append(index)
    if not allowed_starts:
        return head + rest

    for tail_start in allowed_starts:
        candidate = head + [_compaction_note(rest[:tail_start])] + rest[tail_start:]
        if count_fn(candidate) <= max_tokens:
            return candidate

    latest_start = allowed_starts[len(allowed_starts) - 1] # Nothing fits, so keep as little as allowed.
    return head + [_compaction_note(rest[:latest_start])] + rest[latest_start:]


def _compaction_note(dropped: list[dict]) -> dict:
    """The single user message that replaces the dropped messages."""
    tool_counts = {}
    tool_names_by_id = {}
    for message in dropped:
        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function", {})
            name = function.get("name", "")
            tool_counts[name] = tool_counts.get(name, 0) + 1
            tool_names_by_id[tool_call.get("id")] = name

    last_test_line = None
    for message in dropped:
        if message.get("role") != "tool":
            continue
        content = str(message.get("content") or "")
        is_test_result = tool_names_by_id.get(message.get("tool_call_id")) == "run_tests"
        if is_test_result or content.startswith("passed:"):
            last_test_line = content.splitlines()[0] if content else "" # Later results overwrite earlier ones.

    if tool_counts:
        tool_text = ", ".join(f"{name} x{count}" for name, count in tool_counts.items())
    else:
        tool_text = "none"
    note = f"{COMPACT_PREFIX} {len(dropped)} messages removed; tools used: {tool_text}"
    if last_test_line is not None:
        note = note + f"; last test result: {last_test_line}"
    note = note + "]"
    return {"role": "user", "content": note}
