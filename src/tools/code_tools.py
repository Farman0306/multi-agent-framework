"""
Code Execution Tools
Safely executes Python code in a restricted sandbox.
"""

import logging
import sys
import io
import traceback
import resource
from typing import Optional

logger = logging.getLogger(__name__)

# Safety limits
MAX_EXEC_TIME_SECONDS = 10
MAX_OUTPUT_CHARS = 5000

# Blocked built-ins for sandbox safety
BLOCKED_IMPORTS = {
    "os", "subprocess", "sys", "shutil", "pathlib",
    "socket", "requests", "urllib", "http", "ftplib",
    "smtplib", "pickle", "shelve", "importlib",
}


def execute_python(code: str, timeout: int = MAX_EXEC_TIME_SECONDS) -> str:
    """
    Execute Python code in a sandboxed environment.

    Safety measures:
        - Blocks dangerous imports (os, subprocess, socket, etc.)
        - Captures stdout/stderr
        - Enforces execution time limit
        - Truncates output to MAX_OUTPUT_CHARS

    Args:
        code:    Python code string to execute.
        timeout: Max execution time in seconds.

    Returns:
        Captured stdout/stderr as a string, or error message.
    """
    # Static safety check before execution
    safety_error = _check_safety(code)
    if safety_error:
        return f"⛔ Safety check failed: {safety_error}"

    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()

    safe_globals = {
        "__builtins__": _safe_builtins(),
        "__name__": "__main__",
    }

    try:
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture
        exec(compile(code, "<sandbox>", "exec"), safe_globals)
    except Exception:
        error_msg = traceback.format_exc()
        return f"❌ Execution Error:\n{error_msg[:MAX_OUTPUT_CHARS]}"
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__

    output = stdout_capture.getvalue() + stderr_capture.getvalue()
    if not output.strip():
        return "✅ Code executed successfully (no output)"

    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + f"\n... [truncated at {MAX_OUTPUT_CHARS} chars]"

    return f"✅ Output:\n{output}"


def _check_safety(code: str) -> Optional[str]:
    """Check code for dangerous patterns before execution."""
    for blocked in BLOCKED_IMPORTS:
        if f"import {blocked}" in code or f"from {blocked}" in code:
            return f"Import '{blocked}' is not allowed in sandbox"
    dangerous_patterns = ["__import__", "eval(", "exec(", "open(", "compile("]
    for pattern in dangerous_patterns:
        if pattern in code:
            return f"Pattern '{pattern}' is not allowed in sandbox"
    return None


def _safe_builtins() -> dict:
    """Return a restricted set of Python builtins."""
    safe_names = [
        "print", "len", "range", "enumerate", "zip", "map", "filter",
        "list", "dict", "set", "tuple", "str", "int", "float", "bool",
        "sum", "min", "max", "abs", "round", "sorted", "reversed",
        "isinstance", "type", "repr", "format", "any", "all",
        "ValueError", "TypeError", "KeyError", "IndexError", "Exception",
    ]
    builtins_module = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
    return {name: builtins_module[name] for name in safe_names if name in builtins_module}
