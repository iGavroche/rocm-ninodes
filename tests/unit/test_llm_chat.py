"""
Unit tests for the ROCm LLM Chat node (OpenAI-compatible backend chat).
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

sys.path.insert(0, "/home/nino/ComfyUI/custom_nodes/rocm-ninodes")

from rocm_nodes.core.llm_chat import (
    ROCmLLMChat,
    build_messages,
    chat_endpoint,
    request_chat_completion,
)


RESPONSE_BODY = {
    "id": "chatcmpl-1",
    "model": "halogen-qwen3.8-flash-next",
    "choices": [{
        "index": 0,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "Hello there",
                    "reasoning_content": "user greeted me"},
    }],
}


class Handler(BaseHTTPRequestHandler):
    """Echo the request payload back inside a canned chat completion."""

    requests = []
    status = 200
    raw_body = None

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        Handler.requests.append({
            "path": self.path,
            "payload": json.loads(body),
            "authorization": self.headers.get("Authorization"),
        })
        if Handler.raw_body is not None:
            payload = Handler.raw_body
        elif Handler.status != 200:
            payload = json.dumps({"error": {"message": "bad request", "type": "invalid_request_error"}})
        else:
            payload = json.dumps(RESPONSE_BODY)
        data = payload.encode()
        self.send_response(Handler.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


@pytest.fixture(autouse=True)
def reset_handler():
    Handler.requests = []
    Handler.status = 200
    Handler.raw_body = None
    yield


class TestEndpoint:
    def test_base_url_gets_chat_path(self):
        assert chat_endpoint("http://h:8731/v1") == "http://h:8731/v1/chat/completions"

    def test_bare_host_gets_v1(self):
        assert chat_endpoint("http://h:8731") == "http://h:8731/v1/chat/completions"

    def test_full_endpoint_is_kept(self):
        assert chat_endpoint("http://h:8731/v1/chat/completions") == "http://h:8731/v1/chat/completions"

    def test_missing_scheme_and_trailing_slash(self):
        assert chat_endpoint("h:8731/") == "http://h:8731/v1/chat/completions"

    def test_empty_falls_back_to_default(self, monkeypatch):
        monkeypatch.delenv("ROCM_LLM_SERVER", raising=False)
        assert chat_endpoint("") == "http://127.0.0.1:8731/v1/chat/completions"

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("ROCM_LLM_SERVER", "http://gpu-box:1234/v1")
        assert chat_endpoint("") == "http://gpu-box:1234/v1/chat/completions"


class TestMessages:
    def test_user_only(self):
        assert build_messages("hi") == [{"role": "user", "content": "hi"}]

    def test_system_is_prepended(self):
        assert build_messages("hi", "be terse") == [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
        ]

    def test_history_order_and_copy(self):
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        out = build_messages("c", history=history)
        assert [m["role"] for m in out] == ["user", "assistant", "user"]
        assert out[-1]["content"] == "c"
        assert out[0] is not history[0]

    def test_existing_system_is_not_duplicated(self):
        history = [{"role": "system", "content": "original"},
                   {"role": "user", "content": "a"}]
        out = build_messages("b", "ignored", history)
        assert [m for m in out if m["role"] == "system"] == [
            {"role": "system", "content": "original"}]


class TestRequest:
    def test_success(self, server):
        data = request_chat_completion(chat_endpoint(server), {"messages": []})
        assert data["choices"][0]["message"]["content"] == "Hello there"

    def test_bearer_token(self, server):
        request_chat_completion(chat_endpoint(server), {"messages": []}, api_key="sekret")
        assert Handler.requests[0]["authorization"] == "Bearer sekret"

    def test_no_auth_header_by_default(self, server):
        request_chat_completion(chat_endpoint(server), {"messages": []})
        assert Handler.requests[0]["authorization"] is None

    def test_http_error_reports_body(self, server):
        Handler.status = 400
        with pytest.raises(ValueError, match="HTTP 400"):
            request_chat_completion(chat_endpoint(server), {"messages": []})

    def test_unreachable_host_mentions_backend_resolution(self):
        with pytest.raises(ValueError, match="resolved by the ComfyUI backend"):
            request_chat_completion("http://127.0.0.1:1/v1/chat/completions", {"messages": []},
                                    timeout=2)

    def test_non_json_body(self, server):
        Handler.raw_body = "not json"
        with pytest.raises(ValueError, match="non-JSON"):
            request_chat_completion(chat_endpoint(server), {"messages": []})


class TestNodeSchema:
    def test_registration_shape(self):
        assert ROCmLLMChat.RETURN_TYPES == ("STRING", "STRING", "CHAT_HISTORY")
        assert ROCmLLMChat.RETURN_NAMES == ("response", "thinking", "chat_history")
        assert ROCmLLMChat.FUNCTION == "chat"
        assert ROCmLLMChat.CATEGORY == "ROCm Ninodes/Generative AI"

    def test_inputs(self):
        inp = ROCmLLMChat.INPUT_TYPES()
        assert set(inp["required"]) == {"server", "prompt"}
        assert {"chat_history", "system_prompt", "model", "max_tokens", "temperature",
                "top_p", "seed", "api_key", "timeout"} <= set(inp["optional"])


class TestChat:
    def test_single_turn(self, server):
        response, thinking, history = ROCmLLMChat().chat(server, "hello")
        assert response == "Hello there"
        assert thinking == "user greeted me"
        assert history == [{"role": "user", "content": "hello"},
                           {"role": "assistant", "content": "Hello there"}]

    def test_payload_defaults(self, server):
        ROCmLLMChat().chat(server, "hello")
        payload = Handler.requests[0]["payload"]
        assert payload["max_tokens"] == 2048
        assert payload["temperature"] == 0.7
        assert payload["top_p"] == 0.95
        assert payload["stream"] is False
        assert "model" not in payload
        assert "_timeout" not in payload

    def test_explicit_model_is_sent(self, server):
        ROCmLLMChat().chat(server, "hello", model="decider-0.8b")
        assert Handler.requests[0]["payload"]["model"] == "decider-0.8b"

    def test_multi_turn_chain(self, server):
        _, _, history = ROCmLLMChat().chat(server, "first", system_prompt="be brief")
        _, _, history2 = ROCmLLMChat().chat(server, "second", chat_history=history)
        assert Handler.requests[1]["payload"]["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "Hello there"},
            {"role": "user", "content": "second"},
        ]
        assert len(history2) == 5

    def test_empty_choices_raise(self, server):
        Handler.raw_body = json.dumps({"choices": []})
        with pytest.raises(ValueError, match="no choices"):
            ROCmLLMChat().chat(server, "hello")

    def test_reasoning_only_answer_is_not_an_error(self, server):
        Handler.raw_body = json.dumps({"model": "m", "choices": [{
            "finish_reason": "length",
            "message": {"role": "assistant", "content": "", "reasoning_content": "thinking"}}]})
        response, thinking, history = ROCmLLMChat().chat(server, "hello")
        assert response == ""
        assert thinking == "thinking"
        assert history[-1] == {"role": "assistant", "content": ""}
