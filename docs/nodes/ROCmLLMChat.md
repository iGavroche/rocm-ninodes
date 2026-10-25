# ROCmLLMChat

Display name: `ROCm LLM Chat` · Category: `ROCm Ninodes/Generative AI` · Introduced: 2.3.30

Source: `rocm_nodes/core/llm_chat.py`

## What it does

Sends a prompt to a local OpenAI-compatible chat-completions server (Halogen flash-server, llama.cpp server, vLLM, Ollama's `/v1`) over plain HTTP `POST <server>/chat/completions` and returns the answer. No model is loaded in ComfyUI and no extra dependency is used — stdlib `urllib` only.

The request is issued by the **ComfyUI backend process**, so the `server` address is resolved on the machine running ComfyUI, never in the browser. When the UI is remote, `127.0.0.1` in the field means the ComfyUI host, not the user's laptop: put the LLM host's LAN name/address there (or leave the default when the LLM runs on the ComfyUI host).

## Inputs

| Name | Type | Default | Range / options | Notes |
|---|---|---|---|---|
| `server` | STRING | `http://127.0.0.1:8731/v1` | — | Base URL of the server. `http://` is added when missing; a bare host or `.../v1` is normalized to `.../v1/chat/completions`; a full `/chat/completions` URL is used as-is. Default comes from the `ROCM_LLM_SERVER` env var when set. |
| `prompt` | STRING (multiline) | `""` | — | The user message. |
| `chat_history` | CHAT_HISTORY | — | optional | Previous turns, wired from another `ROCmLLMChat` node's `chat_history` output. |
| `system_prompt` | STRING (multiline) | `""` | — | Added as a `system` message only if the history has none. |
| `model` | STRING | `""` | — | Server model name (`GET /v1/models`). Empty = the server's default model. |
| `max_tokens` | INT | `2048` | 1 … 131072 | Generation cap, reasoning tokens included. |
| `temperature` | FLOAT | `0.7` | 0.0 … 2.0, step 0.01 | |
| `top_p` | FLOAT | `0.95` | 0.0 … 1.0, step 0.01 | |
| `seed` | INT | `0` | 0 … 0xFFFFFFFFFFFFFFFF | Change it to get a new answer for an unchanged prompt (ComfyUI caches identical inputs). |
| `api_key` | STRING | `""` | — | Sent as `Authorization: Bearer <key>`; falls back to `ROCM_LLM_API_KEY`. |
| `timeout` | FLOAT | `300.0` | 1.0 … 3600.0 | Seconds to wait for the response, prompt processing included. |

`FUNCTION = chat`. `RETURN_TYPES = ("STRING", "STRING", "CHAT_HISTORY")`, `RETURN_NAMES = ("response", "thinking", "chat_history")`.

## Outputs

| Name | Type | Notes |
|---|---|---|
| `response` | STRING | `choices[0].message.content`, stripped. Feed into `CLIPTextEncode`, a text node, or the next chat node. |
| `thinking` | STRING | `choices[0].message.reasoning_content` when the server emits reasoning, else empty. |
| `chat_history` | CHAT_HISTORY | The messages actually sent, plus this reply. Chain it into another node's `chat_history` for multi-turn. |

## Multi-turn

There is no loop in a ComfyUI graph, so a conversation is a chain of nodes: each node takes the previous node's `chat_history` and emits a longer one.

```
ROCmLLMChat (prompt "…") -> chat_history -> ROCmLLMChat (prompt "…") -> chat_history -> …
```

## gfx1151 / deployment notes

- No GPU work in ComfyUI: inference happens in the LLM server process. On a shared machine that means the LLM and the diffusion model contend for the same memory bus — expect slower sampling while a long chat generation runs.
- Halogen's Flash model puts its reasoning in `reasoning_content`. If `response` comes back empty and `thinking` is full, the generation budget went entirely to reasoning: the node logs a hint, raise `max_tokens`.
- If `model` is set and the server answers under a different name (e.g. an unknown name silently served by the default model), the node logs the mismatch.
- Errors are raised as node failures with the endpoint in the message: HTTP status + server error body, unreachable host (with the backend-resolution reminder), non-JSON response, or an empty `choices`.

## Typical wiring

```
ROCmLLMChat -> response -> String Literal / CLIPTextEncode -> positive conditioning
ROCmLLMChat -> thinking -> (ShowText / SaveText) for reasoning inspection
```

## Troubleshooting

- `Connection refused` / `Cannot reach the LLM server`: the address is resolved by the backend. Check the LLM is up on that host/port, that it binds a reachable interface (not only the container loopback), and that the field holds the backend-side address.
- IPv6 resets behind podman/docker port forwarding: use `127.0.0.1` instead of `localhost`.
- Timeouts on a cold server: model load happens on the first request; raise `timeout`.
- Auth-protected server: set `api_key` (or `ROCM_LLM_API_KEY`) — it is sent as a bearer token.
