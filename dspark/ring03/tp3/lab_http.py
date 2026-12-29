"""Loopback text completions for the single-request TP3 experiment."""

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import queue
import secrets
import threading
import time
from urllib.parse import urlsplit

from hf_requests import API_CONTEXT

MODEL = "deepseek-v4.1-flash-1214"
PORT = 8033
BODY_LIMIT = 32 * 1024 * 1024


class RequestError(ValueError):
    def __init__(self, message, code="invalid_request_error"):
        super().__init__(message)
        self.code = code


def fail(message):
    raise RequestError(message)


def template(root):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = fail
    return env.from_string((root / "chat_template.jinja").read_text(encoding="utf-8"))


def render(body, chat, tmpl):
    if not chat:
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            fail("Provide a nonempty text prompt.")
        return prompt, False
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 8192:
        fail("Provide a nonempty messages array with at most 8192 entries.")
    turns = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in (
            "developer",
            "system",
            "user",
            "assistant",
        ):
            fail("Only system, developer, user and assistant messages are supported.")
        if msg.get("tool_calls") or msg.get("function_call"):
            fail("This endpoint accepts text only.")
        value = msg.get("content")
        if isinstance(value, list):
            if any(
                not isinstance(p, dict)
                or p.get("type") != "text"
                or not isinstance(p.get("text"), str)
                for p in value
            ):
                fail("Message parts must be text.")
            value = "".join(p["text"] for p in value)
        if not isinstance(value, str):
            fail("Each message needs text content.")
        turns.append(
            dict(
                role="system" if msg["role"] == "developer" else msg["role"],
                content=value,
            )
        )
    if turns[-1]["role"] != "user":
        fail("End the conversation with a user message.")
    opts = body.get("chat_template_kwargs") or {}
    if not isinstance(opts, dict):
        fail("chat_template_kwargs must be an object.")
    thinking = opts.get("enable_thinking", body.get("enable_thinking", False))
    if type(thinking) is not bool:
        fail("enable_thinking must be true or false.")
    return tmpl.render(
        messages=turns,
        add_generation_prompt=True,
        thinking_mode="thinking" if thinking else "chat",
    ), thinking


def validate(body, input_count):
    if body.get("model", MODEL) != MODEL:
        raise RequestError(f"Use model {MODEL}.", "model_not_found")
    if not 0 < input_count < API_CONTEXT:
        raise RequestError(
            f"The rendered prompt has {input_count} tokens. Leave at least one output token within {API_CONTEXT}.",
            "context_length_exceeded",
        )
    requested = [
        body[k]
        for k in ("max_tokens", "max_completion_tokens")
        if body.get(k) is not None
    ]
    if len(requested) > 1:
        fail("Choose either max_tokens or max_completion_tokens.")
    limit = requested[0] if requested else min(2048, API_CONTEXT - input_count)
    if type(limit) is not int or limit < 1:
        fail("Output token budget must be a positive integer.")
    if input_count + limit > API_CONTEXT:
        raise RequestError(
            f"Requested {input_count} input and {limit} output tokens. The combined limit is {API_CONTEXT}.",
            "context_length_exceeded",
        )
    temp = body.get("temperature", 1.0)
    if temp is None:
        temp = 1.0
    if type(temp) not in (int, float) or not 0 <= temp <= 2 or not math.isfinite(temp):
        fail("Temperature must be between 0 and 2.")
    seed = body.get("seed")
    if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < 1 << 63):
        fail("Use a signed 64-bit integer seed.")
    seed = (
        0
        if not temp
        else secrets.randbelow(65535) + 1
        if seed is None
        else (seed - 1) % 65535 + 1
    )
    if any(
        body.get(k) not in (None, default)
        for k, default in dict(
            n=1, top_p=1, frequency_penalty=0, presence_penalty=0, best_of=1
        ).items()
    ):
        fail("This lab requires n=1, top_p=1 and zero penalties.")
    if any(
        body.get(k)
        for k in (
            "tools",
            "functions",
            "logprobs",
            "logit_bias",
            "suffix",
            "echo",
            "top_logprobs",
            "reasoning_effort",
        )
    ) or body.get("response_format") not in (None, {"type": "text"}):
        fail(
            "Only plain text generation is supported. Use chat_template_kwargs.enable_thinking for reasoning."
        )
    if type(body.get("stream", False)) is not bool or not isinstance(
        body.get("stream_options") or {}, dict
    ):
        fail("Invalid streaming options.")
    stops = body.get("stop")
    if isinstance(stops, str):
        stops = [stops]
    if stops is None:
        stops = []
    if (
        not isinstance(stops, list)
        or len(stops) > 4
        or any(not isinstance(s, str) or not 1 <= len(s) <= 1024 for s in stops)
    ):
        fail("Use up to four nonempty stop strings.")
    return limit, seed, float(temp), stops


class TextBuffer:
    def __init__(self, stops):
        self.stops = stops
        self.pending = ""

    def add(self, delta, final=False):
        text = self.pending + delta
        self.pending = ""
        index = min((text.find(s) for s in self.stops if s in text), default=-1)
        if index >= 0:
            return text[:index], True
        if not final:
            keep = max(
                (
                    n
                    for s in self.stops
                    for n in range(1, min(len(s), len(text) + 1))
                    if text.endswith(s[:n])
                ),
                default=0,
            )
            if keep:
                self.pending = text[-keep:]
                text = text[:-keep]
        return text, False


@dataclass
class Job:
    ids: list
    limit: int
    seed: int
    temp: float
    stops: list
    thinking: bool
    output: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)


class Service:
    def __init__(self, tokenizer, root):
        self.tokenizer = tokenizer
        self.template = template(root)
        self.pending = queue.Queue(maxsize=1)
        self.gate = threading.Lock()
        self.state = {
            "status": "ready",
            "model": MODEL,
            "max_context": API_CONTEXT,
            "max_concurrency": 1,
            "target": "TP3 GB10",
            "draft": "RTX 5090",
            "completed": 0,
        }
        self.created = int(time.time())

    def start(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
        self.server.service = self
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def encode(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "TP3Lab"
    timeout = 90

    def log_message(self, *args):
        pass

    def reply(self, data, status=200):
        payload = encode(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def error(self, msg, status=400, code="invalid_request_error"):
        self.reply(
            dict(error=dict(message=msg, type=code, code=code, param=None)), status
        )

    def do_GET(self):
        service = self.server.service
        path = urlsplit(self.path).path.rstrip("/")
        model = dict(
            id=MODEL,
            object="model",
            created=service.created,
            owned_by="local",
            max_model_len=API_CONTEXT,
        )
        if path in ("/health", "/v1/health"):
            self.reply(dict(service.state, busy=service.gate.locked()))
        elif path == "/v1/models":
            self.reply(dict(object="list", data=[model]))
        elif path == "/v1/models/" + MODEL:
            self.reply(model)
        else:
            self.error("Use /v1/models or /v1/chat/completions.", 404)

    def do_POST(self):
        path = urlsplit(self.path).path.rstrip("/")
        chat = path == "/v1/chat/completions"
        if not chat and path != "/v1/completions":
            return self.error("Use /v1/chat/completions or /v1/completions.", 404)
        if self.headers.get_content_type() != "application/json" or self.headers.get(
            "Transfer-Encoding"
        ):
            return self.error("Send JSON with a Content-Length header.", 415)
        service = self.server.service
        if not service.gate.acquire(False):
            return self.error(
                "One request is already running.", 429, "rate_limit_exceeded"
            )
        submitted = False
        try:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= BODY_LIMIT:
                    return self.error("Expected a JSON body of at most 32 MiB.", 413)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    fail("Expected an object.")
                text, thinking = render(body, chat, service.template)
                ids = service.tokenizer.encode(text, add_special_tokens=False).ids
                if any(t >= 129280 for t in ids):
                    fail("Prompt contains unsupported tokens.")
                job = Job(ids, *validate(body, len(ids)), thinking)
            except RequestError as e:
                return self.error(
                    str(e), 404 if e.code == "model_not_found" else 400, e.code
                )
            except (ValueError, TypeError, OverflowError, RecursionError):
                return self.error("Invalid JSON or text input.")
            service.pending.put_nowait(job)
            submitted = True
            try:
                self.generate(job, body, chat)
            finally:
                job.cancelled.set()
        except (ConnectionError, TimeoutError):
            pass
        finally:
            if not submitted:
                service.gate.release()

    def generate(self, job, body, chat):
        stream = body.get("stream", False)
        common = dict(
            id=("chatcmpl-" if chat else "cmpl-") + secrets.token_hex(12),
            object=("chat.completion.chunk" if stream else "chat.completion")
            if chat
            else "text_completion",
            created=int(time.time()),
            model=MODEL,
        )

        def event(data):
            self.wfile.write(b"data: " + encode(data) + b"\n\n")
            self.wfile.flush()

        def chunk(text=None, role=False, finish=None):
            choice = dict(index=0, finish_reason=finish)
            if chat:
                choice["delta"] = (
                    {"role": "assistant", "content": ""}
                    if role
                    else {}
                    if finish
                    else {"content": text}
                )
            else:
                choice["text"] = text or ""
            event(dict(common, choices=[choice]))

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            if chat:
                chunk(role=True)
        text = []
        while True:
            try:
                part = job.output.get(timeout=5)
            except queue.Empty:
                if stream:
                    self.wfile.write(b": working\n\n")
                    self.wfile.flush()
                continue
            if isinstance(part, dict):
                break
            if stream:
                chunk(part)
            else:
                text.append(part)
        if "error" in part:
            if stream:
                event(
                    {"error": {"message": "Generation failed.", "type": "server_error"}}
                )
                self.wfile.write(b"data: [DONE]\n\n")
                return
            return self.error("Generation failed.", 500, "server_error")
        usage = dict(
            prompt_tokens=len(job.ids),
            completion_tokens=part["tokens"],
            total_tokens=len(job.ids) + part["tokens"],
        )
        if stream:
            chunk(finish=part["finish"])
            if (body.get("stream_options") or {}).get("include_usage"):
                event(dict(common, choices=[], usage=usage))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            choice = dict(index=0, finish_reason=part["finish"])
            if chat:
                choice["message"] = dict(role="assistant", content="".join(text))
            else:
                choice["text"] = "".join(text)
            self.reply(dict(common, choices=[choice], usage=usage))
