# -*- coding: utf-8 -*-
"""LLM backend adapters for SOPHIA Core.

SOPHIA can talk to three kinds of LLM endpoint:

  ollama  - native Ollama API (/api/generate, /api/tags)
  openai  - any OpenAI-compatible server (vLLM, llama.cpp server, LM Studio,
            LocalAI, TabbyAPI, hosted APIs) via /v1/chat/completions and
            /v1/models
  broker  - a GPU broker that fronts several backends on one GPU. Requests go
            to <broker_url>/<service>/..., the API flavor follows the chosen
            service (Ollama native or OpenAI), broker hold headers are sent so
            the broker queues the request during a model swap instead of
            failing it, and 503/429 + Retry-After is retried until the
            configured timeout runs out.

Context slot: the GPU broker serves at most two requests at once across all
products, and the local model's KV cache is split between those two slots.
Every request is checked against one slot (llm_context_tokens, default
151552) before it is sent: the prompt estimate plus the output cap
(llm_max_output_tokens, default 8192, sent as max_tokens / num_predict) must
fit, otherwise the call fails with a clear LLMError instead of being rejected
by the server or crowding the other slot.

Every backend returns the same result shape to SOPHIA modules: a dict whose
"response" key holds the answer text with any model reasoning removed, so the
modules never need to know which backend is in use.

This file has no Home Assistant imports so it can be tested on its own.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import aiohttp

_LOGGER = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------

BACKEND_OLLAMA = "ollama"
BACKEND_OPENAI = "openai"
BACKEND_BROKER = "broker"
BACKENDS = [BACKEND_OLLAMA, BACKEND_OPENAI, BACKEND_BROKER]

API_OLLAMA = "ollama"
API_OPENAI = "openai"

CONF_LLM_BACKEND = "llm_backend"
CONF_LLM_URL = "llm_url"
CONF_LLM_MODEL = "llm_model"
CONF_LLM_API_KEY = "llm_api_key"
CONF_BROKER_SERVICE = "broker_service"
CONF_LLM_TIMEOUT = "llm_timeout"
CONF_DISABLE_THINKING = "disable_thinking"
CONF_LLM_CONTEXT_TOKENS = "llm_context_tokens"
CONF_LLM_MAX_OUTPUT_TOKENS = "llm_max_output_tokens"

# Keys used by sophia_core <= 1.5.x. Still read so existing installs keep
# working without a config entry migration (and a rollback stays possible).
LEGACY_CONF_URL = "ollama_url"
LEGACY_CONF_MODEL = "ollama_model"

DEFAULT_URLS = {
    BACKEND_OLLAMA: "http://localhost:11434",
    BACKEND_OPENAI: "http://localhost:8000",
    BACKEND_BROKER: "http://localhost:8700",
}
DEFAULT_MODEL = "mistral:latest"
DEFAULT_LLM_TIMEOUT = 300
MIN_LLM_TIMEOUT = 30
MAX_LLM_TIMEOUT = 1800
BROKER_MAX_HOLD_SECONDS = 600
DEFAULT_RETRY_AFTER = 5
PROBE_TIMEOUT = 8
# One of the broker's two context slots (vLLM max_model_len).
DEFAULT_CONTEXT_TOKENS = 151552
DEFAULT_MAX_OUTPUT_TOKENS = 8192
MIN_CONTEXT_TOKENS = 2048
# Conservative estimate: overcounts tokens for English, JSON and code.
CHARS_PER_TOKEN = 3
REQUEST_OVERHEAD_TOKENS = 512

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


class LLMError(Exception):
    """Raised when the backend cannot produce a response."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

def normalize_url(url: str, backend: str) -> str:
    """Trim whitespace and trailing slashes; drop a pasted /v1 for openai."""
    url = (url or "").strip().rstrip("/")
    if backend == BACKEND_OPENAI and url.lower().endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url


def split_broker_url(url: str) -> Tuple[str, str]:
    """Split a pasted broker URL into (base, service).

    "http://host:8700/vllm-qwen38" -> ("http://host:8700", "vllm-qwen38")
    "http://host:8700"             -> ("http://host:8700", "")
    """
    url = (url or "").strip().rstrip("/")
    parts = urlsplit(url)
    path = parts.path.strip("/")
    if not path:
        return url, ""
    first = path.split("/")[0]
    base = urlunsplit((parts.scheme, parts.netloc, "", "", "")).rstrip("/")
    return base, first


def _as_int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


@dataclass
class LLMBackendConfig:
    """Resolved LLM connection settings."""

    backend: str
    url: str
    model: str
    api_key: str = ""
    broker_service: str = ""
    timeout: int = DEFAULT_LLM_TIMEOUT
    disable_thinking: bool = True
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS

    @classmethod
    def from_entry_data(cls, data: Dict[str, Any]) -> "LLMBackendConfig":
        backend = data.get(CONF_LLM_BACKEND) or BACKEND_OLLAMA
        if backend not in BACKENDS:
            _LOGGER.warning("Unknown llm_backend '%s', using ollama", backend)
            backend = BACKEND_OLLAMA
        url = (
            data.get(CONF_LLM_URL)
            or data.get(LEGACY_CONF_URL)
            or DEFAULT_URLS[backend]
        )
        model = (
            data.get(CONF_LLM_MODEL)
            or data.get(LEGACY_CONF_MODEL)
            or DEFAULT_MODEL
        )
        service = (data.get(CONF_BROKER_SERVICE) or "").strip().strip("/")
        if backend == BACKEND_BROKER:
            base, pasted = split_broker_url(url)
            url = base
            if not service:
                service = pasted
        timeout = _as_int(data.get(CONF_LLM_TIMEOUT), DEFAULT_LLM_TIMEOUT)
        timeout = max(MIN_LLM_TIMEOUT, min(MAX_LLM_TIMEOUT, timeout))
        disable_thinking = data.get(CONF_DISABLE_THINKING, True)
        context_tokens = max(
            MIN_CONTEXT_TOKENS,
            _as_int(data.get(CONF_LLM_CONTEXT_TOKENS), DEFAULT_CONTEXT_TOKENS),
        )
        max_output = _as_int(data.get(CONF_LLM_MAX_OUTPUT_TOKENS), DEFAULT_MAX_OUTPUT_TOKENS)
        max_output = max(256, min(max_output, context_tokens // 2))
        return cls(
            backend=backend,
            url=normalize_url(url, backend),
            model=str(model).strip(),
            api_key=(data.get(CONF_LLM_API_KEY) or "").strip(),
            broker_service=service,
            timeout=timeout,
            disable_thinking=bool(disable_thinking),
            context_tokens=context_tokens,
            max_output_tokens=max_output,
        )

    @property
    def label(self) -> str:
        """Short provider label for logs, token stats and the dashboard."""
        if self.backend == BACKEND_BROKER:
            return f"broker:{self.broker_service or '?'}"
        return self.backend

    @property
    def base_url(self) -> str:
        """URL that API paths are appended to."""
        if self.backend == BACKEND_BROKER:
            return f"{self.url}/{self.broker_service}"
        return self.url


def broker_hold_seconds(timeout: int) -> int:
    """How long to ask the broker to hold a request while it swaps models.

    Kept a little under our own timeout so the broker answers (503 +
    Retry-After) before aiohttp gives up on the connection.
    """
    return max(10, min(BROKER_MAX_HOLD_SECONDS, int(timeout) - 15))


def api_for_service(service: Dict[str, Any]) -> Optional[str]:
    """Pick the API flavor for a broker service from its compute paths.

    Ollama native is preferred when offered because it reports timings.
    """
    paths = [str(p).strip("/") for p in (service.get("compute_paths") or [])]
    if "api/generate" in paths:
        return API_OLLAMA
    if "v1/chat/completions" in paths:
        return API_OPENAI
    return None


def is_llm_service(service: Dict[str, Any]) -> bool:
    return api_for_service(service) is not None


def model_is_listed(model: str, models: List[str]) -> bool:
    if not models:
        return False
    if model in models:
        return True
    if ":" not in model and f"{model}:latest" in models:
        return True
    return False


# ----------------------------------------------------------------------
# Request / response handling
# ----------------------------------------------------------------------

def strip_reasoning(text: Any) -> str:
    """Remove model reasoning from answer text.

    Handles complete <think>...</think> blocks, content that starts with
    reasoning and a closing </think> (the chat template opened the block in
    the prompt), and an unterminated <think> at the end (token limit hit).
    """
    if text is None:
        return ""
    if isinstance(text, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in text
        )
    text = str(text)
    text = _THINK_BLOCK_RE.sub("", text)
    lower = text.lower()
    idx = lower.rfind("</think>")
    if idx != -1:
        text = text[idx + len("</think>"):]
        lower = text.lower()
    idx = lower.find("<think>")
    if idx != -1:
        text = text[:idx]
    return text.strip()


def build_headers(cfg: LLMBackendConfig, module_id: Optional[str]) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    if cfg.backend == BACKEND_BROKER:
        headers["X-Broker-Requester"] = f"sophia/{module_id or 'core'}"
        headers["X-Broker-Hold-Seconds"] = str(broker_hold_seconds(cfg.timeout))
    return headers


def build_generate_request(
    cfg: LLMBackendConfig, api: str, prompt: str, send_thinking_flag: bool = True
) -> Tuple[str, Dict[str, Any]]:
    """Return (url, json payload) for one non-streaming completion."""
    if api == API_OLLAMA:
        return f"{cfg.base_url}/api/generate", {
            "model": cfg.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": cfg.max_output_tokens},
        }
    payload: Dict[str, Any] = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "max_tokens": cfg.max_output_tokens,
    }
    if cfg.disable_thinking and send_thinking_flag:
        # Honoured by vLLM, SGLang and llama.cpp chat templates (Qwen3,
        # DeepSeek-R1 style). Templates without the variable ignore it.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return f"{cfg.base_url}/v1/chat/completions", payload


def estimate_tokens(text: str) -> int:
    """Upper-bound token estimate for a prompt (CHARS_PER_TOKEN chars each)."""
    return (len(text or "") + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def check_context(cfg: LLMBackendConfig, prompt: str) -> None:
    """Raise LLMError when the prompt plus the output cap does not fit one slot."""
    need = estimate_tokens(prompt) + cfg.max_output_tokens + REQUEST_OVERHEAD_TOKENS
    if need > cfg.context_tokens:
        room = cfg.context_tokens - cfg.max_output_tokens - REQUEST_OVERHEAD_TOKENS
        raise LLMError(
            f"prompt is about {estimate_tokens(prompt)} tokens; the "
            f"{cfg.context_tokens}-token context slot leaves room for at most "
            f"{max(0, room)} prompt tokens with a {cfg.max_output_tokens}-token "
            f"answer. Shorten the prompt (fewer entities or history) or lower "
            f"{CONF_LLM_MAX_OUTPUT_TOKENS}."
        )


def parse_generate_response(api: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a completion into text, token counts and timings."""
    timing = {
        "eval_duration_ns": 0,
        "prompt_eval_duration_ns": 0,
        "total_duration_ns": 0,
        "load_duration_ns": 0,
    }
    if api == API_OLLAMA:
        timing["eval_duration_ns"] = _as_int(data.get("eval_duration"), 0)
        timing["prompt_eval_duration_ns"] = _as_int(data.get("prompt_eval_duration"), 0)
        timing["total_duration_ns"] = _as_int(data.get("total_duration"), 0)
        timing["load_duration_ns"] = _as_int(data.get("load_duration"), 0)
        return {
            "text": strip_reasoning(data.get("response", "")),
            "input_tokens": _as_int(data.get("prompt_eval_count"), 0),
            "output_tokens": _as_int(data.get("eval_count"), 0),
            "timing": timing,
        }

    choices = data.get("choices") or []
    if not choices:
        err = data.get("error")
        raise LLMError(f"response has no choices: {err or str(data)[:200]}")
    first = choices[0] or {}
    message = first.get("message") or {}
    content = message.get("content")
    if content is None:
        content = first.get("text", "")
    usage = data.get("usage") or {}
    return {
        "text": strip_reasoning(content),
        "input_tokens": _as_int(usage.get("prompt_tokens"), 0),
        "output_tokens": _as_int(usage.get("completion_tokens"), 0),
        "timing": timing,
    }


def _retry_after_seconds(resp: aiohttp.ClientResponse) -> float:
    value = resp.headers.get("Retry-After", "")
    try:
        return max(1.0, float(value))
    except (TypeError, ValueError):
        return float(DEFAULT_RETRY_AFTER)


async def generate(
    session: aiohttp.ClientSession,
    cfg: LLMBackendConfig,
    api: str,
    prompt: str,
    module_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one completion and return a module-facing result dict.

    The result always has "response" (clean answer text). For the Ollama API
    the rest of Ollama's reply is kept as before; for the OpenAI API the raw
    reply is under "raw". "_parsed" carries token counts and timings for the
    caller's usage tracking.
    """
    check_context(cfg, prompt)
    deadline = time.monotonic() + cfg.timeout
    send_thinking_flag = True
    attempts = 0
    last_error = "no attempt made"

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 1:
            raise LLMError(
                f"gave up after {cfg.timeout}s ({attempts} attempts): {last_error}"
            )
        attempts += 1
        url, payload = build_generate_request(cfg, api, prompt, send_thinking_flag)
        headers = build_headers(cfg, module_id)
        started = time.monotonic()
        async with session.post(
            url,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=remaining),
        ) as resp:
            body = await resp.text()
            status = resp.status

            if status == 200:
                try:
                    data = json.loads(body)
                except ValueError as err:
                    raise LLMError(f"invalid JSON from backend: {err}", status)
                parsed = parse_generate_response(api, data)
                wall_ns = int((time.monotonic() - started) * 1e9)
                if api == API_OPENAI:
                    # OpenAI-style replies carry no timings. Use wall clock
                    # for latency and end-to-end tokens/second.
                    parsed["timing"]["total_duration_ns"] = wall_ns
                    parsed["timing"]["eval_duration_ns"] = wall_ns
                    result = {
                        "model": data.get("model", cfg.model),
                        "response": parsed["text"],
                        "done": True,
                        "raw": data,
                    }
                else:
                    result = dict(data)
                    result["response"] = parsed["text"]
                result["_parsed"] = parsed
                result["_attempts"] = attempts
                return result

            snippet = body[:300].replace("\n", " ")
            last_error = f"HTTP {status}: {snippet}"

            if (
                status == 400
                and api == API_OPENAI
                and send_thinking_flag
                and "chat_template_kwargs" in payload
            ):
                _LOGGER.warning(
                    "Backend rejected chat_template_kwargs (%s); retrying without "
                    "it. Turn off 'disable thinking' for this endpoint to skip "
                    "this retry.", snippet
                )
                send_thinking_flag = False
                cfg.disable_thinking = False
                continue

            if status in (429, 502, 503, 504):
                wait = _retry_after_seconds(resp)
                remaining = deadline - time.monotonic()
                if remaining - wait <= 1:
                    raise LLMError(
                        f"gave up after {cfg.timeout}s ({attempts} attempts): "
                        f"{last_error}", status
                    )
                _LOGGER.info(
                    "LLM backend busy (%s), retrying in %.0fs", last_error, wait
                )
                await asyncio.sleep(wait)
                continue

            raise LLMError(last_error, status)


# ----------------------------------------------------------------------
# Discovery and health
# ----------------------------------------------------------------------

async def _get_json(
    session: aiohttp.ClientSession,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = PROBE_TIMEOUT,
) -> Any:
    async with session.get(
        url, headers=headers or {}, timeout=aiohttp.ClientTimeout(total=timeout)
    ) as resp:
        body = await resp.text()
        if resp.status != 200:
            raise LLMError(
                f"GET {url} returned HTTP {resp.status}: {body[:200]}", resp.status
            )
        try:
            return json.loads(body)
        except ValueError as err:
            raise LLMError(f"GET {url} returned invalid JSON: {err}")


async def fetch_broker_services(
    session: aiohttp.ClientSession, broker_url: str
) -> List[Dict[str, Any]]:
    data = await _get_json(session, f"{broker_url}/api/services")
    if isinstance(data, dict):
        data = data.get("services", data)
    if isinstance(data, dict):
        data = list(data.values())
    return [s for s in (data or []) if isinstance(s, dict)]


async def fetch_broker_status(
    session: aiohttp.ClientSession, broker_url: str
) -> Dict[str, Any]:
    data = await _get_json(session, f"{broker_url}/api/status")
    return data if isinstance(data, dict) else {}


def find_broker_service(
    services: List[Dict[str, Any]], name: str
) -> Optional[Dict[str, Any]]:
    for svc in services:
        if name in (svc.get("route_prefix"), svc.get("id")):
            return svc
    return None


async def resolve_api(
    session: aiohttp.ClientSession, cfg: LLMBackendConfig
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Return (api flavor, broker service dict or None)."""
    if cfg.backend == BACKEND_OLLAMA:
        return API_OLLAMA, None
    if cfg.backend == BACKEND_OPENAI:
        return API_OPENAI, None
    if not cfg.broker_service:
        raise LLMError("no broker service selected")
    services = await fetch_broker_services(session, cfg.url)
    svc = find_broker_service(services, cfg.broker_service)
    if svc is None:
        names = ", ".join(
            s.get("route_prefix") or s.get("id", "?")
            for s in services if is_llm_service(s)
        )
        raise LLMError(
            f"broker has no service '{cfg.broker_service}' (LLM services: {names or 'none'})"
        )
    prefix = svc.get("route_prefix") or svc.get("id")
    if prefix and prefix != cfg.broker_service:
        cfg.broker_service = prefix
    api = api_for_service(svc)
    if api is None:
        raise LLMError(
            f"broker service '{cfg.broker_service}' does not expose an LLM API"
        )
    return api, svc


async def list_models(
    session: aiohttp.ClientSession, cfg: LLMBackendConfig, api: str
) -> List[str]:
    headers = build_headers(cfg, "health")
    headers.pop("Content-Type", None)
    if api == API_OLLAMA:
        data = await _get_json(session, f"{cfg.base_url}/api/tags", headers)
        return [m.get("name", "") for m in (data.get("models") or []) if m.get("name")]
    data = await _get_json(session, f"{cfg.base_url}/v1/models", headers)
    return [m.get("id", "") for m in (data.get("data") or []) if m.get("id")]


async def probe(
    session: aiohttp.ClientSession, cfg: LLMBackendConfig
) -> Dict[str, Any]:
    """Check an endpoint without generating anything.

    Returns ok, api, models, model_found (True/False/None when unknown),
    error, and for the broker: service_active, active_service, queue_depth.
    A parked broker service is healthy: the broker wakes it on demand.
    """
    result: Dict[str, Any] = {
        "ok": False,
        "api": None,
        "models": [],
        "model_found": None,
        "error": None,
        "note": None,
    }
    try:
        api, svc = await resolve_api(session, cfg)
        result["api"] = api
        if cfg.backend == BACKEND_BROKER:
            status = await fetch_broker_status(session, cfg.url)
            lease = status.get("current_lease") or {}
            active = lease.get("service_id") or status.get("active_backend")
            svc_id = (svc or {}).get("id", cfg.broker_service)
            result["active_service"] = active
            result["service_active"] = active == svc_id
            result["queue_depth"] = status.get("queue_depth", 0)
            if result["service_active"]:
                try:
                    result["models"] = await list_models(session, cfg, api)
                except (LLMError, aiohttp.ClientError, asyncio.TimeoutError) as err:
                    result["note"] = f"service active but model list failed: {err}"
            else:
                result["note"] = (
                    f"'{cfg.broker_service}' is parked ('{active}' holds the GPU); "
                    "the broker swaps it in on the first request"
                )
        else:
            result["models"] = await list_models(session, cfg, api)
        if result["models"]:
            result["model_found"] = model_is_listed(cfg.model, result["models"])
        result["ok"] = True
    except (LLMError, aiohttp.ClientError, asyncio.TimeoutError, ValueError) as err:
        result["error"] = str(err) or err.__class__.__name__
    return result
