"""
Filesystem and command tools executed by the ROCm LLM Chat agent loop.

Every tool returns plain text, the way a terminal would show it, so the model can
read the result back directly. File tools are confined to a root directory and
the command tool is only reachable when the caller opted into it.
"""

import fnmatch
import json
import os
import shlex
import shutil
import subprocess
from typing import Optional


MAX_RESULT_CHARS = 8000
COMMAND_TIMEOUT = 120
LIST_LIMIT = 500
SEARCH_LIMIT = 200
READ_LINES = 400


TOOL_SPECS = {
    "read_file": {
        "description": "Read a text file as lines. Returns at most `limit` lines starting at `offset` (1-based).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path, absolute or relative to the working root."},
                "offset": {"type": "integer", "description": "First line to read, 1-based. Default 1."},
                "limit": {"type": "integer", "description": f"Lines to read. Default {READ_LINES}."},
            },
            "required": ["path"],
        },
    },
    "list_dir": {
        "description": "List one directory level. Directories end with '/', files show their size.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path. Default '.' (the working root)."},
            },
        },
    },
    "search_files": {
        "description": f"Find files by glob pattern on the file name, recursively. Returns up to {SEARCH_LIMIT} paths.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob matched against the file name, e.g. '*.json'."},
                "path": {"type": "string", "description": "Directory to search under. Default '.' (the working root)."},
            },
            "required": ["pattern"],
        },
    },
    "write_file": {
        "description": "Write text to a file, replacing it entirely. Creates parent directories.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path, absolute or relative to the working root."},
                "content": {"type": "string", "description": "Full file contents."},
            },
            "required": ["path", "content"],
        },
    },
    "run_command": {
        "description": (
            "Run a shell command in a persistent bash session and return stdout, stderr and the "
            f"exit code. The working directory and exported variables carry over between calls of "
            f"this run; the session starts in the working root. Times out after {COMMAND_TIMEOUT}s."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command line."},
            },
            "required": ["command"],
        },
    },
}


TOOLSETS = {
    "none": [],
    "read": ["read_file", "list_dir", "search_files"],
    "read_command": ["read_file", "list_dir", "search_files", "run_command"],
    "read_write": ["read_file", "list_dir", "search_files", "write_file"],
    "full": ["read_file", "list_dir", "search_files", "write_file", "run_command"],
}


def tool_payload(names: list[str]) -> list[dict]:
    """OpenAI `tools` array for the enabled tool names."""
    return [{"type": "function", "function": {"name": name, **TOOL_SPECS[name]}} for name in names]


def resolve_path(path: str, root: str) -> str:
    """Absolute path for `path`, rejecting anything outside `root`."""
    root = os.path.realpath(root)
    candidate = path if os.path.isabs(path) else os.path.join(root, path)
    target = os.path.realpath(candidate)
    if target != root and not target.startswith(root + os.sep):
        raise ValueError(f"'{path}' resolves outside the allowed root '{root}'")
    return target


def _clip(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + f"\n... [{len(text) - MAX_RESULT_CHARS} more chars truncated]"


def _read_file(path: str, offset: int = 1, limit: int = READ_LINES, *, root: str) -> str:
    target = resolve_path(path, root)
    if not os.path.isfile(target):
        return f"error: not a file: {target}"
    with open(target, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()
    start = max(1, int(offset))
    count = max(1, int(limit))
    chunk = lines[start - 1:start - 1 + count]
    if not chunk:
        return f"{target}: {len(lines)} lines total, nothing at offset {start}"
    header = f"{target} lines {start}-{start + len(chunk) - 1} of {len(lines)}"
    numbered = "\n".join(f"{start + i}:{line.rstrip(chr(10))}" for i, line in enumerate(chunk))
    return _clip(f"{header}\n{numbered}")


def _list_dir(path: str = ".", *, root: str) -> str:
    target = resolve_path(path, root)
    if not os.path.isdir(target):
        return f"error: not a directory: {target}"
    entries = sorted(os.listdir(target))
    lines = []
    for name in entries[:LIST_LIMIT]:
        full = os.path.join(target, name)
        if os.path.isdir(full):
            lines.append(f"{name}/")
        else:
            lines.append(f"{name} {os.path.getsize(full)}B")
    if len(entries) > LIST_LIMIT:
        lines.append(f"... [{len(entries) - LIST_LIMIT} more entries]")
    return _clip(f"{target}: {len(entries)} entries\n" + "\n".join(lines))


def _search_files(pattern: str, path: str = ".", *, root: str) -> str:
    start = resolve_path(path, root)
    if not os.path.isdir(start):
        return f"error: not a directory: {start}"
    matches = []
    for dirpath, dirnames, filenames in os.walk(start):
        dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "node_modules", ".venv")]
        for name in filenames:
            if fnmatch.fnmatch(name, pattern):
                matches.append(os.path.relpath(os.path.join(dirpath, name), start))
                if len(matches) >= SEARCH_LIMIT:
                    return _clip("\n".join(matches) + f"\n... [capped at {SEARCH_LIMIT}]")
    if not matches:
        return f"no files matching '{pattern}' under {start}"
    return _clip("\n".join(matches))


def _write_file(path: str, content: str, *, root: str) -> str:
    target = resolve_path(path, root)
    if os.path.isdir(target):
        return f"error: is a directory: {target}"
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(content)
    return f"wrote {len(content)} chars to {target}"


class ShellSession:
    """Working directory and exported variables carried across run_command calls."""

    def __init__(self, cwd: str):
        self.cwd = cwd
        self.env: Optional[dict[str, str]] = None


_STATE_MARK = "__ROCM_LLM_STATE__"
_STATE_SCRIPT = (
    "\n} 2>&1\n"
    "__rc=$?\n"
    f"printf '\\n{_STATE_MARK}%s\\ncwd=%s\\n' \"$__rc\" \"$(pwd)\"\n"
    "export -p\n"
)


def _run_command(command: str, *, session: ShellSession) -> str:
    # The command runs in a brace group so its stderr joins stdout before the state
    # block, and cd/export in it still affect the persistent session.
    completed = subprocess.run("{\n" + command + _STATE_SCRIPT, shell=True, cwd=session.cwd,
                               env=session.env, capture_output=True, text=True,
                               timeout=COMMAND_TIMEOUT, executable=shutil.which("bash"))
    out = (completed.stdout or "") + (completed.stderr or "")
    head, found, state = out.rpartition(_STATE_MARK)
    if not found:
        return _clip(f"exit {completed.returncode}\n{out.strip() or '[no output]'}")
    session.cwd, session.env, exit_code = _parse_state(state)
    return _clip(f"exit {exit_code}\n{head.strip() or '[no output]'}")


def _parse_state(state: str) -> tuple[str, dict[str, str], int]:
    """Split the sentinel block into cwd, exported environment and exit code."""
    lines = state.splitlines()
    exit_code = int(lines[0]) if lines and lines[0].lstrip("-").isdigit() else 0
    cwd = ""
    env: dict[str, str] = {}
    for line in lines[1:]:
        if line.startswith("cwd="):
            cwd = line[4:].strip()
        elif line.startswith("declare -x "):
            name, _, value = line[len("declare -x "):].partition("=")
            env[name] = shlex.split(value)[0] if value else ""
    return cwd or ".", env, exit_code


_TOOLS = {
    "read_file": _read_file,
    "list_dir": _list_dir,
    "search_files": _search_files,
    "write_file": _write_file,
    "run_command": _run_command,
}


def run_tool(name: str, arguments, root: str, enabled: list[str],
             session: Optional[ShellSession] = None) -> str:
    """Execute one tool call and return its text result, errors included."""
    if name not in enabled:
        return f"error: tool '{name}' is not enabled on this node"
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        return f"error: invalid JSON arguments for {name}: {e}"
    if name == "run_command":
        context = {"session": session or ShellSession(root)}
    else:
        context = {"root": root}
    try:
        return _TOOLS[name](**context, **args)
    except TypeError as e:
        return f"error: bad arguments for {name}: {e}"
    except subprocess.TimeoutExpired:
        return f"error: {name} timed out after {COMMAND_TIMEOUT}s"
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"
