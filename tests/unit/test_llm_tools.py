"""
Unit tests for the file and shell tools executed by the ROCm LLM Chat agent loop.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, "/home/nino/ComfyUI/custom_nodes/rocm-ninodes")

from rocm_nodes.core.llm_tools import (
    ShellSession,
    TOOLSETS,
    resolve_path,
    run_tool,
    tool_payload,
)

ALL = TOOLSETS["full"]


def call(name, arguments, root, enabled=ALL, session=None):
    return run_tool(name, json.dumps(arguments), root, enabled, session)


class TestContainment:
    def test_relative_path_resolves_under_root(self, tmp_path):
        assert resolve_path("sub/f.txt", str(tmp_path)) == str(tmp_path / "sub/f.txt")

    def test_parent_escape_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="outside the allowed root"):
            resolve_path("../outside.txt", str(tmp_path))

    def test_absolute_path_outside_root_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="outside the allowed root"):
            resolve_path("/etc/passwd", str(tmp_path))

    def test_symlink_escape_is_rejected(self, tmp_path):
        link = tmp_path / "link"
        link.symlink_to("/etc")
        with pytest.raises(ValueError, match="outside the allowed root"):
            resolve_path("link/passwd", str(tmp_path))

    def test_root_itself_is_allowed(self, tmp_path):
        assert resolve_path(".", str(tmp_path)) == os.path.realpath(str(tmp_path))


class TestFileTools:
    def test_read_file_numbers_lines_and_pages(self, tmp_path):
        (tmp_path / "f.txt").write_text("a\nb\nc\n")
        assert "2:b" in call("read_file", {"path": "f.txt", "offset": 2}, str(tmp_path))
        assert "3 lines total" in call("read_file", {"path": "f.txt", "offset": 9}, str(tmp_path))

    def test_read_file_on_directory_is_an_error(self, tmp_path):
        assert "error" in call("read_file", {"path": "."}, str(tmp_path))

    def test_list_dir_marks_directories(self, tmp_path):
        (tmp_path / "d").mkdir()
        (tmp_path / "f.txt").write_text("x")
        out = call("list_dir", {}, str(tmp_path))
        assert "d/" in out and "f.txt" in out

    def test_search_files_matches_recursively(self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.json").write_text("{}")
        assert "sub/a.json" in call("search_files", {"pattern": "*.json"}, str(tmp_path))
        assert "no files matching" in call("search_files", {"pattern": "*.xyz"}, str(tmp_path))

    def test_write_file_creates_parents(self, tmp_path):
        out = call("write_file", {"path": "a/b/c.txt", "content": "hello"}, str(tmp_path))
        assert "wrote 5 chars" in out
        assert (tmp_path / "a/b/c.txt").read_text() == "hello"

    def test_write_file_cannot_escape(self, tmp_path):
        assert "error" in call("write_file", {"path": "../x.txt", "content": "x"}, str(tmp_path))
        assert not (tmp_path.parent / "x.txt").exists()


class TestRunCommand:
    def test_exit_code_and_output(self, tmp_path):
        assert call("run_command", {"command": "echo hi"}, str(tmp_path)).startswith("exit 0\nhi")
        assert call("run_command", {"command": "exit 7"}, str(tmp_path)).startswith("exit 7")

    def test_stderr_is_returned(self, tmp_path):
        assert "boom" in call("run_command", {"command": "echo boom >&2"}, str(tmp_path))

    def test_working_directory_persists(self, tmp_path):
        (tmp_path / "sub").mkdir()
        session = ShellSession(str(tmp_path))
        call("run_command", {"command": "cd sub"}, str(tmp_path), session=session)
        assert str(tmp_path / "sub") in call("run_command", {"command": "pwd"},
                                             str(tmp_path), session=session)

    def test_exported_variable_persists(self, tmp_path):
        session = ShellSession(str(tmp_path))
        call("run_command", {"command": "export ROCM_TEST=42"}, str(tmp_path), session=session)
        assert "42" in call("run_command", {"command": "echo $ROCM_TEST"},
                            str(tmp_path), session=session)

    def test_long_output_is_truncated(self, tmp_path):
        out = call("run_command", {"command": "seq 1 4000"}, str(tmp_path))
        assert "more chars truncated" in out

    def test_timeout_is_reported(self, tmp_path, monkeypatch):
        import rocm_nodes.core.llm_tools as tools
        monkeypatch.setattr(tools, "COMMAND_TIMEOUT", 1)
        assert "timed out" in call("run_command", {"command": "sleep 30"}, str(tmp_path))


class TestDispatch:
    def test_disabled_tool_is_refused(self, tmp_path):
        out = call("run_command", {"command": "id"}, str(tmp_path), enabled=TOOLSETS["read"])
        assert "is not enabled" in out

    def test_invalid_json_arguments(self, tmp_path):
        assert "invalid JSON" in run_tool("list_dir", "{", str(tmp_path), ALL)

    def test_unknown_argument_is_reported(self, tmp_path):
        assert "bad arguments" in call("list_dir", {"nope": 1}, str(tmp_path))

    def test_unknown_tool_is_reported(self, tmp_path):
        assert "is not enabled" in run_tool("nope", {}, str(tmp_path), ALL)

    def test_payload_shape(self):
        payload = tool_payload(TOOLSETS["read"])
        assert [p["function"]["name"] for p in payload] == ["read_file", "list_dir",
                                                            "search_files"]
        assert payload[0]["type"] == "function"
        assert "path" in payload[0]["function"]["parameters"]["properties"]
