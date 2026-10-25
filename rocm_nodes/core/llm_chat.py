"""
Chat node for a local OpenAI-compatible LLM server (Halogen, llama.cpp, vLLM, Ollama).

The HTTP call is made by the ComfyUI backend process, so the server address is
resolved on the machine that runs ComfyUI, never in the browser: a remote UI user
typing 127.0.0.1 reaches the ComfyUI host, not their own laptop.
"""

import json
import os
import platform
import urllib.error
import urllib.request
from typing import Any, Optional

from .llm_tools import TOOLSETS, ShellSession, run_tool, tool_payload


def default_root() -> str:
    """Working root for tools: the ComfyUI install directory, else the process cwd."""
    try:
        import folder_paths
        return folder_paths.base_path
    except ImportError:
        return os.getcwd()


def resolve_root(path: str) -> str:
    """Absolute working root; empty input means the ComfyUI directory."""
    return os.path.realpath(os.path.expanduser((path or "").strip() or default_root()))


AGENT_SYSTEM_PROMPT = """You are a technical assistant running inside a ComfyUI workflow, with tools.

Environment: {system}. Your working root is {root}: relative paths resolve there and absolute paths outside it are rejected. Available tools: {tools}.

Rules:
- Answer from tool results. NEVER invent file contents, command output, or paths you did not observe.
- Read before you claim. If a tool call errors, adapt (list_dir, search_files) instead of guessing a path.
- Make the narrowest call that answers the question, and put independent reads in the same step.
- Never report an action you did not perform, and never report a result you did not verify.
- Be terse: answer first, no preamble or restatement. Code in one runnable block, no narration unless asked.
- Ambiguous request: take the most plausible reading, name it in one line, continue.
- Stop as soon as the question is answered; do not explore past it.
{shell}
"""


def agent_system_prompt(root: str, tools: list[str]) -> str:
    """System prompt describing the real root and the tools actually enabled."""
    system = f"{platform.system()} {platform.release()} ({platform.machine()})"
    shell = ""
    if "run_command" in tools:
        shell = ("- run_command is a persistent shell: cd and export carry over between calls, so "
                 "run one command per call and check its exit code before continuing.")
    return AGENT_SYSTEM_PROMPT.format(system=system, root=root,
                                      tools=", ".join(tools), shell=shell)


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
                "tools": (list(TOOLSETS), {
                    "default": "none",
                    "tooltip": "Toolset the node executes for the model. 'full' adds shell "
                               "commands run on the ComfyUI host; only enable it for prompts "
                               "you control.",
                }),
                "path_root": ("STRING", {
                    "default": "",
                    "tooltip": "Working root for file tools and commands. Empty = the ComfyUI "
                               "directory. Paths outside it are rejected; use '/' for full "
                               "filesystem access.",
                }),
                "max_tool_steps": ("INT", {
                    "default": 8, "min": 1, "max": 64,
                    "tooltip": "How many model turns may use tools before the node must answer.",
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
        "provides it, and the conversation history for multi-turn chaining. With a toolset "
        "enabled the node also runs the model's file and shell tool calls on the ComfyUI host."
    )

    def chat(self, server: str, prompt: str, chat_history: Optional[list[dict[str, str]]] = None,
             system_prompt: str = "", model: str = "", max_tokens: int = 2048,
             temperature: float = 0.7, top_p: float = 0.95, seed: int = 0,
             api_key: str = "", timeout: float = 300.0, tools: str = "none",
             path_root: str = "", max_tool_steps: int = 8
             ) -> tuple[str, str, list[dict[str, Any]]]:
        endpoint = chat_endpoint(server)
        enabled = TOOLSETS[tools]
        root = resolve_root(path_root)
        if enabled and not system_prompt.strip():
            system_prompt = agent_system_prompt(root, enabled)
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
        if enabled:
            payload["tools"] = tool_payload(enabled)
        api_key = api_key or os.environ.get("ROCM_LLM_API_KEY", "")

        steps = max_tool_steps if enabled else 1
        session = ShellSession(root)
        thinking: list[str] = []
        response = ""
        for step in range(steps):
            data = request_chat_completion(endpoint, payload, api_key, timeout)
            choices = data.get("choices") or []
            if not choices:
                raise ValueError(f"LLM server {endpoint} returned no choices: {str(data)[:300]}")
            served = data.get("model") or ""
            if step == 0 and model and served and served != model:
                print(f"[ROCm LLM Chat] requested model '{model}', server answered as "
                      f"'{served}' - check the name against GET /v1/models.")
            message = choices[0].get("message") or {}
            reasoning = (message.get("reasoning_content") or "").strip()
            if reasoning:
                thinking.append(reasoning)
            calls = message.get("tool_calls") or []
            response = (message.get("content") or "").strip()
            if not calls:
                break
            if step == steps - 1:
                print(f"[ROCm LLM Chat] the model asked for tools but no step was left "
                      f"(max_tool_steps={steps}); raise it.")
                break
            messages.append({"role": "assistant", "content": message.get("content") or "",
                             "tool_calls": calls})
            for call in calls:
                function = call.get("function") or {}
                name = function.get("name") or ""
                result = run_tool(name, function.get("arguments", ""), root, enabled, session)
                print(f"[ROCm LLM Chat] {name} -> {len(result)} chars")
                messages.append({"role": "tool", "tool_call_id": call.get("id") or "",
                                 "content": result})
            payload["messages"] = messages

        if not response and thinking:
            print("[ROCm LLM Chat] empty answer, all output went to reasoning; raise max_tokens.")
        history = messages + [{"role": "assistant", "content": response}]
        return (response, "\n\n".join(thinking), history)
