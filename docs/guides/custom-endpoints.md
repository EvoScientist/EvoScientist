# Custom OpenAI- & Anthropic-Compatible Endpoints

Run EvoScientist on your own endpoint: vLLM, LM Studio, LiteLLM, or a company gateway. Pick the provider by the API your server speaks:

| Provider | Base URL | Requests go to |
|---|---|---|
| `custom-openai` | **With** `/v1`, e.g. `http://localhost:8000/v1` (vLLM) or `http://localhost:1234/v1` (LM Studio) | `{base URL}/chat/completions` |
| `custom-anthropic` | **Without** `/v1`, e.g. `https://example.com` | `{base URL}/v1/messages` |

If your server speaks both, use `custom-openai`, or `custom-anthropic` if the model ID starts with `claude-`: it adds Claude's prompt caching. You can set one endpoint of each kind; multiple named endpoints are tracked in [#282](https://github.com/EvoScientist/EvoScientist/issues/282).

*(For Ollama, use the built-in `ollama` provider instead: set `provider`, `model`, and `ollama_base_url`, e.g. `http://localhost:11434`.)*

## Quick Setup

**OpenAI-compatible:**

```bash
EvoSci config set provider custom-openai
EvoSci config set custom_openai_base_url https://example.com/v1
EvoSci config set custom_openai_api_key YOUR_API_KEY
EvoSci config set model YOUR_MODEL_ID
```

**Anthropic-compatible:**

```bash
EvoSci config set provider custom-anthropic
EvoSci config set custom_anthropic_base_url https://example.com
EvoSci config set custom_anthropic_api_key YOUR_API_KEY
EvoSci config set model YOUR_MODEL_ID
```

Most servers list their model IDs at `{base URL}/models` (`{base URL}/v1/models` for `custom-anthropic`). If your server needs no key, leave out the `api_key` line, or set it to `not-needed` if you saved a key for another server before. `EvoSci onboard` and the Settings page of the WebUI and desktop app ask for the same values.

The background server keeps the settings it started with, so run `EvoSci server stop` next; your next session starts it again. If `EvoSci deploy` runs it, restart that command; if the desktop app does, use **Restart now** on the app's Settings page. Restart `EvoSci serve` too if it is running. Then send a test message: `EvoSci -p "Say hello"`.

An auxiliary model and fallbacks you set earlier stay as they are, so check `auxiliary_model`, `auxiliary_provider`, and `model_fallbacks` too.

> **Precedence gotcha:** Exported environment variables always beat `config.yaml`, so an old one in your shell profile silently overrides `EvoSci config set`. Examples: `CUSTOM_OPENAI_BASE_URL`, `CUSTOM_OPENAI_API_KEY`, `CUSTOM_ANTHROPIC_BASE_URL`, `CUSTOM_ANTHROPIC_API_KEY`, `EVOSCIENTIST_USE_RESPONSES_API`, `EVOSCIENTIST_REASONING_EFFORT`.

## What Your Server Needs

- **Streaming and tool calls:** EvoScientist needs both. On vLLM, start the server with `--enable-auto-tool-choice` and a `--tool-call-parser` ([vLLM docs](https://docs.vllm.ai/en/latest/features/tool_calling/#automatic-function-calling)).
- **Room for a long prompt:** EvoScientist's instructions and tools alone take about 20,000 tokens, so load the model with a context window well above that. EvoScientist doesn't read the window from your server: it summarizes a long conversation at about 170,000 tokens, or for models it knows, at 85% of their usual window or earlier. If your server's window is smaller, a long conversation can fail before that; start a new one then (`/new` in the terminal).

## Model IDs

- **Sent as written:** EvoScientist sends your `model` exactly as you set it, even if another provider has a model with the same name.
- **Listed for `custom-openai`:** EvoScientist's model pickers, also in the WebUI and in [editors](acp.md), offer the IDs your server lists. If they can't read the list, they offer built-in names that your server may not have.
- **Not listed for `custom-anthropic`:** The pickers offer built-in Claude names instead. Set any other ID with `EvoSci config set model YOUR_MODEL_ID`, with `/model YOUR_MODEL_ID custom-anthropic` in a session, with **Type a model name...** in `EvoSci onboard`, or on the Settings page, which lists your server's IDs after **Test key**.
- **Switching in a session:** Name the provider, e.g. `/model YOUR_MODEL_ID custom-openai`. Without it, `/model` may move you to another provider that has a model with that name, and the terminal answers `Unknown model` for an ID EvoScientist doesn't know. In the terminal, add `--save` to make it the default.

## API Keys

Both providers send the key as `Authorization: Bearer`. Without one, EvoScientist sends the placeholder `not-needed` and prints a warning. It **never** falls back to `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, so your vendor keys don't reach another server.

`EvoSci onboard` doesn't tell you when a key is wrong. **Test key** on the Settings page does: it reads your server's model list and shows `Invalid API key` if the server answers `401` or `403`. A server that lists its models to anyone passes with any key.

## Troubleshooting

After changing a setting, restart the background server as in [Quick Setup](#quick-setup).

| Symptom | Fix |
|---|---|
| `Error code: 401` | The server refused your key. Set the right `custom_openai_api_key` or `custom_anthropic_api_key`. |
| `Error code: 404` | Check the base URL against the table at the top, then the model ID. |
| `Error code: 404` with a newer OpenAI model, e.g. `gpt-6-sol` | `custom-openai` calls these at `{base URL}/responses`. If your gateway has only `/chat/completions`, run `EvoSci config set use_responses_api false`. |
| `Error code: 400` that names `reasoning_effort` | Your server doesn't take that setting or its value. Run `EvoSci config set reasoning_effort ""` (in Windows PowerShell 5.1: `'""'`), or clear it in `config.yaml`. |
| `Model input still does not fit after recovery`, or an error about the context length | The model's context window is too small. Load the model with a larger one: the context length setting in LM Studio, `--max-model-len` on vLLM. If a long conversation caused it, you can also start a new one (`/new` in the terminal). |
| `CUSTOM_OPENAI_BASE_URL` or `CUSTOM_ANTHROPIC_BASE_URL environment variable is required` | No base URL is set. Set it with `EvoSci config set` as in Quick Setup; you don't have to export the variable. |
| `Connection error`, then retries | EvoScientist can't reach the base URL. Check the address and that the server is running. For a company certificate, see [Networks That Inspect TLS](install.md#networks-that-inspect-tls). |
| Replies stop at 4,096 tokens on `custom-anthropic` | EvoScientist sets that limit for most IDs that don't start with `claude-`. If your server speaks both APIs, use `custom-openai`, which sets none. |

`use_responses_api` and `reasoning_effort` are shared with your other providers.
