# DeepSeek V4.1 Flash 1214 on TP3 with a remote 5090 drafter

This page describes the standalone Python diagnostic server for TP3 DeepSeek-V4.1-Flash-1214 with a remote RTX 5090 drafter.

On workstation, use `http://127.0.0.1:8033/v1` and model `deepseek-v4.1-flash-1214`. A client requiring a key can use `local`. This is a loopback-only text API with no bearer-key enforcement. workstation forwards the listener to spark-0 through SSH. The separate draft socket carries BF16 feedback and proposed tokens over the private LAN without encryption. Use trusted, non-sensitive inputs.

The model runs all 40 text layers on the three GB10s with the original checkpoint, CSF and local NVMe Engram tables. The RTX 5090 on rtx5090-host runs the three DSpark draft layers and the Markov head. Python coordinates the captured Hyperflare recipe graphs. This is a local diagnostic outside native Helios serving.

| Setting | Value |
|---|---|
| Combined input and output | 1,048,576 tokens including the chat template |
| Requests in progress | 1, with HTTP 429 for a second simultaneous request |
| Default output budget | 2,048 tokens or the remaining space, whichever is smaller |
| Sampling | Temperature 1.0 by default, 0 for greedy, top_p 1 |
| Reasoning | Disabled by default. Pass `chat_template_kwargs.enable_thinking=true` to generate thinking text in the content stream. |
| Routes | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` |

The server accepts plain text, streaming, stop strings and a single completion. Set a long timeout for large prompts. Each request prefills its own history. There is no prefix caching or tool calling. The client must send prior turns. The target uses the recipe's native history selector. The bounded 2,048-position diagnostic tie-break is disabled. Repeated sampled answers can vary. The 5090 uses fresh proposals with up to seven guesses on one path. The target finishes the last seven context positions without a draft when necessary.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8033/v1", api_key="local", timeout=1800, max_retries=0)
stream = client.chat.completions.create(
    model="deepseek-v4.1-flash-1214",
    messages=[{"role": "user", "content": "Explain how speculative decoding works."}],
    max_tokens=1024,
    temperature=1.0,
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Control from workstation

Run these commands from `dspark/ring03/tp3`. The start command uses the staged lab directories and expects the three Spark GPUs to be idle. It can take several minutes. Stopping ends any active generation at a chunk or verification boundary, closes the worker connection and removes the owned SSH forward. There is no automatic restart after a reboot.

| Command | Effect |
|---|---|
| `.\api.ps1 status` | Show progress and the last request's counters. |
| `.\api.ps1 tunnel` | Restore the local SSH forward while the model stays loaded. |
| `.\api.ps1 stop` | Shut down the lab and free the GPUs. |
| `.\api.ps1 start` | Start the workers and local forward. |

## Measured scope

The configured pool contains 8,192 pages per Spark at 128 tokens per page, or 933,232,640 bytes of compressed pages per rank. A [102,433-token request](long-4096.json) recovered the three planted facts near the beginning, middle and end. Time to first token was 53.55 seconds. The full million-token limit has not been exercised end to end. A separate [256-token streamed code request](smoke.json) at temperature 1.0 used 51 remote exchanges and measured 72.88 decode tokens/s. This rate describes one request. Multi-turn chat, max-token enforcement, cancellation, stop text, raw completion and admission checks passed. The supervisor's status path was checked while the model stayed loaded. A complete stop and restart cycle remains untested.

[Source hashes](sources.json) · [Process memory samples](memory.json) · [Request handling](../lab_http.py) · [TP3 generation](../api_trial.py)
