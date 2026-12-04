"""The agent's tools (A2, A3). Partly PROVIDED, partly YOURS.

Every tool is a plain function whose first argument is the task directory; the rest are what the model
supplies. Tools return a string for the model. On bad input they raise `ToolError` with a message written
for the model (the tool box turns it into "ERROR: <message>"), so the model can correct itself.

The precise behaviour of each TODO is in its docstring; the hidden tests check exactly that.
"""
from __future__ import annotations

import py_compile
from pathlib import Path

from .tasks import ToolError, resolve_path, run_test_suite, visible_files

VIEW_DEFAULT = 60   # default window of view_file
VIEW_MAX = 200      # largest window view_file will show


# ---------------------------------------------------------------------------------------------------------
# PROVIDED tools
# ---------------------------------------------------------------------------------------------------------
def list_files(task_dir) -> str:
    """Every file the agent may see, one repo-relative path per line."""
    return "\n".join(visible_files(task_dir))


def run_tests(task_dir) -> str:
    """Run the hidden test suite: 'passed: P, failed: F, errors: E' plus short failure lines."""
    return run_test_suite(task_dir).summary()


# ---------------------------------------------------------------------------------------------------------
# YOUR tools (A3: designed for an LLM, not for a human)
# ---------------------------------------------------------------------------------------------------------
def _read_text(task_dir, path) -> tuple[Path, str]:
    p = resolve_path(task_dir, path)
    if not p.is_file():
        raise ToolError(f"no such file: {path}")
    return p, p.read_text(encoding="utf-8")


def view_file(task_dir, path: str, start: int = 1, window: int = VIEW_DEFAULT) -> str:
    """Show a window of a file with line numbers.

    Output: a header line '{path} (lines {a}-{b} of {n})', then one line per file line formatted
    f"{i:>4} | {text}". `start` is clamped into [1, n] and `window` into [1, VIEW_MAX]. An empty file gives
    exactly '{path} (empty file)'. A missing path or a directory raises ToolError('no such file: {path}').
    """
    file_path, text = _read_text(task_dir, path)
    lines = text.splitlines()
    line_count = len(lines)
    if line_count == 0:
        return f"{path} (empty file)"
    start = max(1, min(int(start), line_count))
    window = max(1, min(int(window), VIEW_MAX))
    end = min(line_count, start + window - 1)
    output_lines = [f"{path} (lines {start}-{end} of {line_count})"]
    for line_number in range(start, end + 1):
        output_lines.append(f"{line_number:>4} | {lines[line_number - 1]}")
    return "\n".join(output_lines)


def search_code(task_dir, pattern: str, max_hits: int = 30) -> str:
    """Find lines containing `pattern` (plain substring, case-sensitive) in the visible files.

    One hit per line, 'path:line: text', with text stripped and cut to 200 characters, ordered by path then
    line number. At most max_hits hit lines; if there are more, add a final line '[... N more matches]'.
    No hits gives exactly f"no matches for {pattern!r}". An empty pattern raises ToolError. Files that are
    not valid UTF-8 are skipped.
    """
    if not isinstance(pattern, str) or pattern == "":
        raise ToolError("pattern must be a non-empty string")
    hits = []
    for relative_path in sorted(visible_files(task_dir)): # Sorted as strings, so hits come in path order.
        file_path = Path(task_dir) / relative_path
        try:
            text = file_path.read_text(encoding = "utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line_number, line in enumerate(text.splitlines(), start = 1):
            if pattern in line:
                hits.append(f"{relative_path}:{line_number}: {line.strip()[:200]}")
    if not hits:
        return f"no matches for {pattern!r}"
    if len(hits) > max_hits:
        extra_count = len(hits) - max_hits
        hits = hits[:max_hits] + [f"[... {extra_count} more matches]"]
    return "\n".join(hits)


def edit_file(task_dir, path: str, old_str: str, new_str: str) -> str:
    """Replace the single occurrence of old_str in a file with new_str.

    old_str must occur exactly once; otherwise raise ToolError(f"old_str must match exactly once, found {k}
    matches") and leave the file alone (an empty old_str counts as 0 matches). For a .py file, if the result
    does not compile, restore the original and raise ToolError whose message starts with
    'edit reverted: syntax error' and contains f"line {n}", n being the line of the error (for example
    'edit reverted: syntax error at line 5: invalid syntax'). On success return f"OK: edited {path}".
    A missing file raises ToolError('no such file: {path}').
    """
    file_path, original_text = _read_text(task_dir, path)
    match_count = _count_occurrences(original_text, old_str)
    if match_count != 1:
        raise ToolError(f"old_str must match exactly once, found {match_count} matches")
    new_file_text = original_text.replace(old_str, new_str, 1)
    _write_checked(file_path, new_file_text, original_text)
    return f"OK: edited {path}"


def edit_lines(task_dir, path: str, start: int, end: int, new_text: str) -> str:
    """Replace lines start..end (1-based, inclusive) with new_text.

    new_text may hold any number of lines; '' deletes the range. end == start - 1 inserts before line
    `start` without removing anything. Valid ranges: 1 <= start <= n + 1 and start - 1 <= end <= n
    (n = number of lines); anything else raises ToolError and leaves the file alone. A trailing newline is
    added to new_text if it lacks one (unless it is ''). Same syntax check and revert as edit_file. On
    success return f"OK: replaced lines {start}-{end} of {path} ({k} new lines)", k = lines in new_text.
    """
    file_path, original_text = _read_text(task_dir, path)
    lines = original_text.splitlines(keepends = True)
    line_count = len(lines)
    start = int(start)
    end = int(end)
    if not (1 <= start <= line_count + 1 and start - 1 <= end <= line_count):
        raise ToolError(f"invalid line range {start}-{end}: the file has {line_count} lines, so use "
                        f"1 <= start <= {line_count + 1} and start - 1 <= end <= {line_count}")
    if new_text != "" and not new_text.endswith("\n"):
        new_text = new_text + "\n"
    # Appending after a last line that has no newline would glue the two lines together.
    if start > line_count and lines and not lines[line_count - 1].endswith("\n"):
        lines[line_count - 1] = lines[line_count - 1] + "\n"
    new_lines = new_text.splitlines(keepends = True)
    new_file_text = "".join(lines[:start - 1] + new_lines + lines[end:])
    _write_checked(file_path, new_file_text, original_text)
    return f"OK: replaced lines {start}-{end} of {path} ({len(new_lines)} new lines)"


def _count_occurrences(text: str, snippet: str) -> int:
    """Count every occurrence of snippet in text, overlapping ones included. An empty snippet counts as 0."""
    if not snippet:
        return 0
    count = 0
    position = text.find(snippet)
    while position != -1:
        count = count + 1
        position = text.find(snippet, position + 1)
    return count


def _write_checked(file_path: Path, new_file_text: str, original_text: str) -> None:
    """Write new_file_text; for a .py file that no longer compiles, restore original_text and raise ToolError."""
    file_path.write_text(new_file_text, encoding = "utf-8")
    if file_path.suffix != ".py":
        return
    try:
        compile(new_file_text, str(file_path), "exec") # compile() checks syntax without writing a .pyc file.
    except SyntaxError as error:
        file_path.write_text(original_text, encoding = "utf-8")
        raise ToolError(f"edit reverted: syntax error at line {error.lineno}: {error.msg}")
    except ValueError as error:
        file_path.write_text(original_text, encoding = "utf-8")
        raise ToolError(f"edit reverted: syntax error at line 1: {error}")


# ---------------------------------------------------------------------------------------------------------
# Tool specs (OpenAI function-calling format). Two are PROVIDED; the other four are YOURS (A3).
# ---------------------------------------------------------------------------------------------------------
def _spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


LIST_FILES_SPEC = _spec("list_files", "List every file in the repository you can see (tests are hidden).", {}, [])
RUN_TESTS_SPEC = _spec("run_tests", "Run the hidden test suite. Returns pass/fail counts and short failure "
                       "lines. Run it after every change.", {}, [])

VIEW_FILE_SPEC = _spec(
    "view_file",
    "Show part of a file with line numbers, at most 200 lines per call. Use it instead of guessing what the code "
    "says. The numbers are for reference and for edit_lines; never copy them into an edit.",
    {"path": {"type": "string", "description": "Repository-relative path, for example 'src/app.py'."},
     "start": {"type": "integer", "description": "First line to show (1-based). Default 1."},
     "window": {"type": "integer", "description": "How many lines to show. Default 60, max 200."}},
    ["path"])
SEARCH_CODE_SPEC = _spec(
    "search_code",
    "Find every line that contains an exact, case-sensitive piece of text in the files you can see. Returns "
    "'path:line: text' per hit. Use it to locate a function, a name or an error message before viewing a file.",
    {"pattern": {"type": "string", "description": "Plain text to look for (not a regular expression)."},
     "max_hits": {"type": "integer", "description": "Most hit lines to return. Default 30."}},
    ["pattern"])
EDIT_FILE_SPEC = _spec(
    "edit_file",
    "Replace one exact snippet of a file with new text. old_str must appear exactly once in the file: copy it "
    "character for character, with its indentation and without line numbers, and include a neighbouring line if "
    "it is not unique. Best for small changes. A Python edit that breaks the syntax is undone and the error line is "
    "reported.",
    {"path": {"type": "string", "description": "Repository-relative path of the file to edit."},
     "old_str": {"type": "string", "description": "The exact text to replace; must occur exactly once."},
     "new_str": {"type": "string", "description": "The text to put in its place."}},
    ["path", "old_str", "new_str"])
EDIT_LINES_SPEC = _spec(
    "edit_lines",
    "Replace lines start..end (1-based, inclusive, as numbered by view_file) with new_text. Write complete lines "
    "with their indentation and without line numbers. new_text '' deletes the lines; end = start - 1 inserts "
    "before line start without removing anything. Line numbers shift after an edit, so view the file again before "
    "the next edit_lines. A Python edit that breaks the syntax is undone and the error line is reported.",
    {"path": {"type": "string", "description": "Repository-relative path of the file to edit."},
     "start": {"type": "integer", "description": "First line to replace (1-based)."},
     "end": {"type": "integer", "description": "Last line to replace (inclusive)."},
     "new_text": {"type": "string", "description": "The new lines that replace lines start..end."}},
    ["path", "start", "end", "new_text"])

TOOL_SPECS = [
    LIST_FILES_SPEC,
    VIEW_FILE_SPEC,
    SEARCH_CODE_SPEC,
    EDIT_FILE_SPEC,
    EDIT_LINES_SPEC,
    RUN_TESTS_SPEC,
]

TOOL_FUNCTIONS = {"list_files": list_files, "view_file": view_file, "search_code": search_code,
                  "edit_file": edit_file, "edit_lines": edit_lines, "run_tests": run_tests}


# ---------------------------------------------------------------------------------------------------------
# PROVIDED: naive tools for the A3 interface ablation (what a human-style API looks like to an LLM)
# ---------------------------------------------------------------------------------------------------------
def read_file(task_dir, path: str) -> str:
    """Return the whole file, no line numbers."""
    return _read_text(task_dir, path)[1]


def write_file(task_dir, path: str, content: str) -> str:
    """Overwrite an existing file completely. No syntax check. It never creates files: a new file such as a
    conftest.py could change how the hidden tests run."""
    p = resolve_path(task_dir, path)
    if not p.is_file():
        raise ToolError(f"no such file: {path}")
    p.write_text(content, encoding="utf-8")
    return f"OK: wrote {path}"


NAIVE_SPECS = [
    LIST_FILES_SPEC,
    _spec("read_file", "Read a whole file.", {"path": {"type": "string"}}, ["path"]),
    _spec("write_file", "Overwrite an existing file with new content.", {"path": {"type": "string"},
                                                               "content": {"type": "string"}}, ["path", "content"]),
    RUN_TESTS_SPEC,
]
NAIVE_FUNCTIONS = {"list_files": list_files, "read_file": read_file, "write_file": write_file,
                   "run_tests": run_tests}


# ---------------------------------------------------------------------------------------------------------
# PROVIDED: a tool box binds tools to one task directory
# ---------------------------------------------------------------------------------------------------------
class LocalToolBox:
    """Tools for one task, called in-process. `specs` go to the model; `call` runs one tool.

    call() returns the tool's string, or "ERROR: <message>" for a ToolError or bad arguments. Any other
    exception propagates: your agent loop must catch it (A1).
    """

    def __init__(self, task_dir, specs: list | None = None, functions: dict | None = None):
        self.task_dir = Path(task_dir)
        self.specs = TOOL_SPECS if specs is None else specs
        self.functions = TOOL_FUNCTIONS if functions is None else functions

    @property
    def names(self) -> list[str]:
        return [s["function"]["name"] for s in self.specs]

    def call(self, name: str, args: dict) -> str:
        fn = self.functions[name]
        try:
            return fn(self.task_dir, **args)
        except ToolError as e:
            return f"ERROR: {e}"
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"


def naive_toolbox(task_dir) -> LocalToolBox:
    return LocalToolBox(task_dir, NAIVE_SPECS, NAIVE_FUNCTIONS)
