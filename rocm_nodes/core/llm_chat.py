"""
Chat node for a local OpenAI-compatible LLM server (Halogen, llama.cpp, vLLM, Ollama).

The HTTP call is made by the ComfyUI backend process, so the server address is
resolved on the machine that runs ComfyUI, never in the browser: a remote UI user
typing 127.0.0.1 reaches the ComfyUI host, not their own laptop.
"""

import json
import os
import urllib.error
import urllib.request
from typing import Any, Optional


# Halogen flash-server default; override per machine with ROCM_LLM_SERVER.
DEFAULT_SERVER = "http://127.0.0.1:8731/v1"


def default_server() -> str:
    """Server base URL from the backend environment, else the Halogen default."""
    return os.environ.get("ROCM_LLM_SERVER", DEFAULT_SERVER).strip() or DEFAULT_SERVER


def chat_endpoint(server: str) -> str:
    """Normalize a backend-side base URL into its /chat/completions endpoint."""
    url = (server or "").strip() or default_server()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def build_messages(prompt: str, system_prompt: str = "",
                   history: Optional[list[dict[str, str]]] = None) -> list[dict[str, str]]:
    """Previous history + system prompt (only if absent) + the new user turn."""
    messages = [dict(message) for message in history] if history else []
    if system_prompt and not any(m.get("role") == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def request_chat_completion(endpoint: str, payload: dict[str, Any], api_key: str = "",
                            timeout: float = 300.0) -> dict[str, Any]:
    """POST the chat payload and return the decoded JSON response."""
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace").strip()[:400]
        raise ValueError(f"LLM server {endpoint} returned HTTP {e.code}: {detail or e.reason}")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise ValueError(
            f"Cannot reach the LLM server at {endpoint} ({e}). This address is resolved by the "
            "ComfyUI backend, not the browser: use the host name or LAN address of the machine "
            "running the LLM, or set ROCM_LLM_SERVER."
        )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError(f"LLM server {endpoint} returned non-JSON: {raw[:300]!r}")


class ROCmLLMChat:
    """Send a prompt to a local chat-completions server and return the answer."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "server": ("STRING", {
                    "default": default_server(),
                    "tooltip": "Backend-side base URL of the OpenAI-compatible server "
                               "(.../v1). Resolved by the ComfyUI backend, not the browser, "
                               "so use the LLM host's address when they are different machines.",
                }),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "User message sent to the model.",
                }),
            },
            "optional": {
                "chat_history": ("CHAT_HISTORY", {
                    "tooltip": "Previous turns from another ROCm LLM Chat node. Enables "
                               "multi-turn conversations by chaining nodes.",
                }),
                "system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "System message. Ignored when the history already carries one.",
                }),
                "model": ("STRING", {
                    "default": "",
                    "tooltip": "Model name as advertised by the server (GET /v1/models). "
                               "Empty = the server's default model.",
                }),
                "max_tokens": ("INT", {
                    "default": 2048, "min": 1, "max": 131072,
                    "tooltip": "Maximum tokens to generate, reasoning included.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01,
                }),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                                 "tooltip": "Re-run with a new seed to get a fresh answer "
                                            "for an unchanged prompt."}),
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Sent as 'Authorization: Bearer <key>'. Empty for local servers "
                               "without auth; falls back to the ROCM_LLM_API_KEY env var.",
                }),
                "timeout": ("FLOAT", {
                    "default": 300.0, "min": 1.0, "max": 3600.0, "step": 1.0,
                    "tooltip": "Seconds to wait for the response, including prompt processing.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "CHAT_HISTORY")
    RETURN_NAMES = ("response", "thinking", "chat_history")
    FUNCTION = "chat"
    CATEGORY = "ROCm Ninodes/Generative AI"
    DESCRIPTION = (
        "Chat with a local OpenAI-compatible LLM server (Halogen, llama.cpp, vLLM, Ollama). "
        "The request is sent from the ComfyUI backend, so the server address is the backend's "
        "view of the network. Outputs the answer, the model's reasoning text when the server "
        "provides it, and the conversation history for multi-turn chaining."
    )

    def chat(self, server: str, prompt: str, chat_history: Optional[list[dict[str, str]]] = None,
             system_prompt: str = "", model: str = "", max_tokens: int = 2048,
             temperature: float = 0.7, top_p: float = 0.95, seed: int = 0,
             api_key: str = "", timeout: float = 300.0) -> tuple[str, str, list[dict[str, str]]]:
        endpoint = chat_endpoint(server)
        messages = build_messages(prompt, system_prompt, chat_history)
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stream": False,
        }
        if model:
            payload["model"] = model
        api_key = api_key or os.environ.get("ROCM_LLM_API_KEY", "")
        data = request_chat_completion(endpoint, payload, api_key, timeout)
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"LLM server {endpoint} returned no choices: {str(data)[:300]}")
        message = choices[0].get("message") or {}
        response = (message.get("content") or "").strip()
        thinking = (message.get("reasoning_content") or "").strip()

        served = data.get("model") or ""
        if model and served and served != model:
            print(f"[ROCm LLM Chat] requested model '{model}', server answered as "
                  f"'{served}' - check the name against GET /v1/models.")
        if not response and thinking:
            print(f"[ROCm LLM Chat] empty answer, all output went to reasoning "
                  f"(finish_reason={choices[0].get('finish_reason')}); raise max_tokens.")

        history = messages + [{"role": "assistant", "content": response}]
        return (response, thinking, history)
