# -*- coding: utf-8 -*-
"""Tests for sophia_core.llm_backends against fake Ollama, OpenAI and broker servers.

Runs without Home Assistant: llm_backends.py is loaded straight from its file.
    python -m pytest -q tests/test_llm_backends.py
"""
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

# The fake servers listen on 127.0.0.1. When pytest-homeassistant-custom-component
# is installed it blocks sockets by default; this marker re-enables them.
pytestmark = pytest.mark.enable_socket


@pytest.fixture(autouse=True)
def _sockets_on(request):
    """Re-enable sockets when pytest-socket is loaded (HA test harness)."""
    try:
        import pytest_socket
    except ImportError:
        yield
        return
    pytest_socket.enable_socket()
    yield

_PATH = Path(__file__).absolute().parents[1] / "custom_components" / "sophia_core" / "llm_backends.py"
_spec = importlib.util.spec_from_file_location("sophia_llm_backends", _PATH)
lb = importlib.util.module_from_spec(_spec)
sys.modules["sophia_llm_backends"] = lb
_spec.loader.exec_module(lb)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def run(coro):
    # A private loop, so the current event loop that other plugins (Home
    # Assistant's test harness) rely on is left untouched.
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class FakeServer:
    """Tiny aiohttp server that records requests."""

    def __init__(self):
        self.app = web.Application()
        self.requests = []
        self.runner = None
        self.url = ""

    def route(self, method, path, handler):
        async def wrapped(request):
            body = await request.text()
            self.requests.append({
                "method": method,
                "path": request.path,
                "headers": dict(request.headers),
                "json": json.loads(body) if body else None,
            })
            return await handler(request, self.requests[-1])
        self.app.router.add_route(method, path, wrapped)

    async def __aenter__(self):
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc):
        await self.runner.cleanup()


def openai_reply(content, prompt_tokens=11, completion_tokens=7, reasoning=None):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "qwen3.8-27b",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content, "reasoning": reasoning},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ----------------------------------------------------------------------
# pure functions
# ----------------------------------------------------------------------

def test_strip_reasoning_variants():
    assert lb.strip_reasoning("\n\n{\"ok\":true}") == "{\"ok\":true}"
    assert lb.strip_reasoning("<think>plan</think>\nanswer") == "answer"
    assert lb.strip_reasoning("<THINK>a</THINK>x<think>b</think>y") == "xy"
    assert lb.strip_reasoning("reasoning only seen as tail</think>answer") == "answer"
    assert lb.strip_reasoning("answer<think>cut off by max tokens") == "answer"
    assert lb.strip_reasoning(None) == ""
    assert lb.strip_reasoning([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"


def test_config_from_legacy_entry():
    cfg = lb.LLMBackendConfig.from_entry_data(
        {"ollama_url": "http://10.0.0.5:11434/", "ollama_model": "mistral:latest"}
    )
    assert cfg.backend == "ollama"
    assert cfg.url == "http://10.0.0.5:11434"
    assert cfg.model == "mistral:latest"
    assert cfg.timeout == lb.DEFAULT_LLM_TIMEOUT
    assert cfg.label == "ollama"


def test_config_openai_strips_v1_and_new_keys_win():
    cfg = lb.LLMBackendConfig.from_entry_data({
        "llm_backend": "openai",
        "llm_url": "http://h:8000/v1/",
        "llm_model": "qwen",
        "ollama_url": "http://old:11434",
        "llm_timeout": "45",
    })
    assert cfg.url == "http://h:8000"
    assert cfg.base_url == "http://h:8000"
    assert cfg.timeout == 45


def test_config_broker_pasted_service_and_clamps():
    cfg = lb.LLMBackendConfig.from_entry_data({
        "llm_backend": "broker",
        "llm_url": "http://b:8700/vllm-qwen38/",
        "llm_model": "qwen3.8-27b",
        "llm_timeout": 99999,
    })
    assert cfg.url == "http://b:8700"
    assert cfg.broker_service == "vllm-qwen38"
    assert cfg.base_url == "http://b:8700/vllm-qwen38"
    assert cfg.label == "broker:vllm-qwen38"
    assert cfg.timeout == lb.MAX_LLM_TIMEOUT


def test_unknown_backend_falls_back_to_ollama():
    assert lb.LLMBackendConfig.from_entry_data({"llm_backend": "bogus"}).backend == "ollama"


def test_api_for_service_prefers_native_ollama():
    assert lb.api_for_service({"compute_paths": ["api/generate", "v1/chat/completions"]}) == "ollama"
    assert lb.api_for_service({"compute_paths": ["v1/chat/completions", "v1/messages"]}) == "openai"
    assert lb.api_for_service({"compute_paths": ["prompt", "api/prompt"]}) is None


def test_hold_seconds():
    assert lb.broker_hold_seconds(300) == 285
    assert lb.broker_hold_seconds(1800) == 600
    assert lb.broker_hold_seconds(20) == 10


def test_model_is_listed():
    assert lb.model_is_listed("mistral", ["mistral:latest"])
    assert lb.model_is_listed("qwen3.8-27b", ["qwen3.8-27b", "x"])
    assert not lb.model_is_listed("nope", ["a"])


def test_build_request_shapes():
    cfg = lb.LLMBackendConfig("openai", "http://h:8000", "m")
    url, payload = lb.build_generate_request(cfg, "openai", "hi")
    assert url == "http://h:8000/v1/chat/completions"
    assert payload["messages"] == [{"role": "user", "content": "hi"}]
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    cfg.disable_thinking = False
    _url, payload = lb.build_generate_request(cfg, "openai", "hi")
    assert "chat_template_kwargs" not in payload
    url, payload = lb.build_generate_request(cfg, "ollama", "hi")
    assert url == "http://h:8000/api/generate"
    assert payload == {"model": "m", "prompt": "hi", "stream": False,
                       "options": {"num_predict": lb.DEFAULT_MAX_OUTPUT_TOKENS}}


def test_openai_request_carries_the_output_cap():
    cfg = lb.LLMBackendConfig("broker", "http://b:8700", "m", broker_service="vllm-qwen38")
    _url, payload = lb.build_generate_request(cfg, "openai", "hi")
    assert payload["max_tokens"] == lb.DEFAULT_MAX_OUTPUT_TOKENS


def test_context_slot_defaults_and_clamps():
    cfg = lb.LLMBackendConfig.from_entry_data({"llm_backend": "broker",
                                               "llm_url": "http://b:8700/vllm-qwen38"})
    assert cfg.context_tokens == 151552 and cfg.max_output_tokens == 8192
    cfg = lb.LLMBackendConfig.from_entry_data({"llm_backend": "broker", "llm_url": "http://b:8700",
                                               "llm_context_tokens": 8000,
                                               "llm_max_output_tokens": 999999})
    assert cfg.context_tokens == 8000 and cfg.max_output_tokens == 4000


def test_prompt_that_fits_one_slot_passes_the_check():
    cfg = lb.LLMBackendConfig("broker", "http://b:8700", "m", broker_service="vllm-qwen38")
    lb.check_context(cfg, "x" * 300000)   # about 100k tokens, fits 151552


def test_prompt_over_one_slot_fails_before_sending():
    cfg = lb.LLMBackendConfig("broker", "http://b:8700", "m", broker_service="vllm-qwen38")
    with pytest.raises(lb.LLMError) as exc:
        lb.check_context(cfg, "x" * 500000)
    assert "151552-token context slot" in str(exc.value)

    async def main():
        async with aiohttp.ClientSession() as session:
            # no server listens here: the slot check must fail before any request
            await lb.generate(session, cfg, "openai", "x" * 500000, module_id="t")
    with pytest.raises(lb.LLMError):
        run(main())


# ----------------------------------------------------------------------
# Ollama native
# ----------------------------------------------------------------------

def test_ollama_generate_and_probe():
    async def main():
        srv = FakeServer()

        async def tags(_req, _rec):
            return web.json_response({"models": [{"name": "mistral:latest"}]})

        async def gen(_req, rec):
            assert rec["json"]["stream"] is False
            return web.json_response({
                "model": "mistral:latest",
                "response": "<think>hmm</think> Turn on the heat.",
                "done": True,
                "prompt_eval_count": 20,
                "eval_count": 6,
                "eval_duration": 300_000_000,
                "prompt_eval_duration": 50_000_000,
                "total_duration": 400_000_000,
                "load_duration": 10_000_000,
            })

        srv.route("GET", "/api/tags", tags)
        srv.route("POST", "/api/generate", gen)
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig.from_entry_data(
                {"ollama_url": srv.url, "ollama_model": "mistral"}
            )
            probe = await lb.probe(s, cfg)
            assert probe["ok"] and probe["api"] == "ollama"
            assert probe["model_found"] is True
            res = await lb.generate(s, cfg, "ollama", "prompt", "sophia_climate")
            assert res["response"] == "Turn on the heat."
            assert res["done"] is True
            p = res["_parsed"]
            assert (p["input_tokens"], p["output_tokens"]) == (20, 6)
            assert p["timing"]["eval_duration_ns"] == 300_000_000
            assert "X-Broker-Requester" not in srv.requests[-1]["headers"]
    run(main())


def test_ollama_http_error_raises():
    async def main():
        srv = FakeServer()

        async def gen(_req, _rec):
            return web.json_response({"error": "model not found"}, status=404)

        srv.route("POST", "/api/generate", gen)
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("ollama", srv.url, "x")
            try:
                await lb.generate(s, cfg, "ollama", "p")
            except lb.LLMError as err:
                assert err.status == 404
                assert "model not found" in str(err)
            else:
                raise AssertionError("expected LLMError")
    run(main())


# ----------------------------------------------------------------------
# OpenAI-compatible (vLLM)
# ----------------------------------------------------------------------

def test_openai_generate_strips_reasoning_and_auth():
    async def main():
        srv = FakeServer()

        async def models(_req, _rec):
            return web.json_response({"data": [{"id": "qwen3.8-27b"}]})

        async def chat(_req, rec):
            assert rec["json"]["chat_template_kwargs"] == {"enable_thinking": False}
            return web.json_response(openai_reply("\n\n{\"action\": \"heat\"}", reasoning="r"))

        srv.route("GET", "/v1/models", models)
        srv.route("POST", "/v1/chat/completions", chat)
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig.from_entry_data({
                "llm_backend": "openai", "llm_url": srv.url + "/v1",
                "llm_model": "qwen3.8-27b", "llm_api_key": "sk-test",
            })
            probe = await lb.probe(s, cfg)
            assert probe["ok"] and probe["api"] == "openai" and probe["model_found"]
            assert srv.requests[-1]["headers"]["Authorization"] == "Bearer sk-test"
            res = await lb.generate(s, cfg, "openai", "decide", "sophia_climate")
            assert res["response"] == "{\"action\": \"heat\"}"
            assert res["raw"]["choices"][0]["message"]["reasoning"] == "r"
            assert res["_parsed"]["input_tokens"] == 11
            assert res["_parsed"]["timing"]["total_duration_ns"] > 0
    run(main())


def test_openai_rejects_thinking_flag_then_retries_without():
    async def main():
        srv = FakeServer()

        async def chat(_req, rec):
            if "chat_template_kwargs" in rec["json"]:
                return web.json_response(
                    {"error": {"message": "Unrecognized request argument: chat_template_kwargs"}},
                    status=400,
                )
            return web.json_response(openai_reply("ok"))

        srv.route("POST", "/v1/chat/completions", chat)
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("openai", srv.url, "gpt")
            res = await lb.generate(s, cfg, "openai", "p")
            assert res["response"] == "ok"
            assert res["_attempts"] == 2
            assert cfg.disable_thinking is False
            res = await lb.generate(s, cfg, "openai", "p")
            assert res["_attempts"] == 1
    run(main())


def test_openai_model_not_found_in_probe():
    async def main():
        srv = FakeServer()

        async def models(_req, _rec):
            return web.json_response({"data": [{"id": "other"}]})

        srv.route("GET", "/v1/models", models)
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("openai", srv.url, "missing")
            probe = await lb.probe(s, cfg)
            assert probe["ok"] and probe["model_found"] is False
            assert probe["models"] == ["other"]
    run(main())


def test_ollama_backend_pointed_at_vllm_fails_clearly():
    """The original bug: native Ollama calls against a vLLM server."""
    async def main():
        srv = FakeServer()

        async def not_found(_req, _rec):
            return web.json_response({"detail": "Not Found"}, status=404)

        srv.route("POST", "/api/generate", not_found)
        srv.route("GET", "/api/tags", not_found)
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("ollama", srv.url, "qwen")
            probe = await lb.probe(s, cfg)
            assert not probe["ok"] and "404" in probe["error"]
    run(main())


# ----------------------------------------------------------------------
# GPU broker
# ----------------------------------------------------------------------

SERVICES = [
    {"id": "ollama", "display_name": "Ollama", "route_prefix": "ollama",
     "compute_paths": ["api/generate", "api/chat", "v1/chat/completions"],
     "resume": {"warmup_model": "qwen3.8:27b"}},
    {"id": "comfyui", "route_prefix": "comfyui", "compute_paths": ["prompt"]},
    {"id": "vllm-qwen38", "display_name": "vLLM", "route_prefix": "vllm-qwen38",
     "is_default": True, "compute_paths": ["v1/chat/completions", "v1/messages"]},
]


def make_broker(active="vllm-qwen38", busy_first=0):
    srv = FakeServer()
    state = {"busy": busy_first}

    async def services(_req, _rec):
        return web.json_response(SERVICES)

    async def status(_req, _rec):
        return web.json_response({
            "current_lease": {"service_id": active}, "queue_depth": 0,
            "default_service": "vllm-qwen38",
        })

    async def models(_req, _rec):
        if active != "vllm-qwen38":
            return web.json_response({"error": "parked"}, status=503)
        return web.json_response({"data": [{"id": "qwen3.8-27b"}]})

    async def chat(_req, _rec):
        if state["busy"] > 0:
            state["busy"] -= 1
            return web.json_response(
                {"error": "swap in progress"}, status=503, headers={"Retry-After": "1"}
            )
        return web.json_response(openai_reply("done"))

    async def ollama_gen(_req, _rec):
        return web.json_response({"response": "native", "eval_count": 1, "prompt_eval_count": 1})

    srv.route("GET", "/api/services", services)
    srv.route("GET", "/api/status", status)
    srv.route("GET", "/vllm-qwen38/v1/models", models)
    srv.route("POST", "/vllm-qwen38/v1/chat/completions", chat)
    srv.route("POST", "/ollama/api/generate", ollama_gen)
    return srv


def test_broker_resolve_probe_generate_with_headers():
    async def main():
        srv = make_broker()
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig.from_entry_data({
                "llm_backend": "broker", "llm_url": srv.url,
                "broker_service": "vllm-qwen38", "llm_model": "qwen3.8-27b",
                "llm_timeout": 120,
            })
            api, svc = await lb.resolve_api(s, cfg)
            assert api == "openai" and svc["id"] == "vllm-qwen38"
            probe = await lb.probe(s, cfg)
            assert probe["ok"] and probe["service_active"] and probe["model_found"]
            res = await lb.generate(s, cfg, api, "hello", "sophia_presence")
            assert res["response"] == "done"
            hdr = srv.requests[-1]["headers"]
            assert hdr["X-Broker-Requester"] == "sophia/sophia_presence"
            assert hdr["X-Broker-Hold-Seconds"] == "105"
    run(main())


def test_broker_ollama_service_uses_native_api():
    async def main():
        srv = make_broker()
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("broker", srv.url, "qwen3.8:27b", broker_service="ollama")
            api, _ = await lb.resolve_api(s, cfg)
            assert api == "ollama"
            res = await lb.generate(s, cfg, api, "x")
            assert res["response"] == "native"
            assert srv.requests[-1]["path"] == "/ollama/api/generate"
    run(main())


def test_broker_parked_service_is_healthy():
    async def main():
        srv = make_broker(active="comfyui")
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("broker", srv.url, "qwen3.8-27b", broker_service="vllm-qwen38")
            probe = await lb.probe(s, cfg)
            assert probe["ok"] is True
            assert probe["service_active"] is False
            assert probe["model_found"] is None
            assert "parked" in probe["note"]
    run(main())


def test_broker_503_retry_after_then_success():
    async def main():
        srv = make_broker(busy_first=2)
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("broker", srv.url, "qwen3.8-27b",
                                      broker_service="vllm-qwen38", timeout=60)
            res = await lb.generate(s, cfg, "openai", "x")
            assert res["response"] == "done"
            assert res["_attempts"] == 3
    run(main())


def test_broker_gives_up_when_budget_spent():
    async def main():
        srv = make_broker(busy_first=100)
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("broker", srv.url, "m",
                                      broker_service="vllm-qwen38", timeout=3)
            try:
                await lb.generate(s, cfg, "openai", "x")
            except lb.LLMError as err:
                assert "gave up" in str(err) and err.status == 503
            else:
                raise AssertionError("expected LLMError")
    run(main())


def test_broker_unknown_service_lists_llm_services():
    async def main():
        srv = make_broker()
        async with srv, aiohttp.ClientSession() as s:
            cfg = lb.LLMBackendConfig("broker", srv.url, "m", broker_service="nope")
            probe = await lb.probe(s, cfg)
            assert not probe["ok"]
            assert "ollama" in probe["error"] and "vllm-qwen38" in probe["error"]
            assert "comfyui" not in probe["error"]
    run(main())


def test_broker_service_matched_by_id_updates_prefix():
    async def main():
        srv = make_broker()
        async with srv, aiohttp.ClientSession() as s:
            services = await lb.fetch_broker_services(s, srv.url)
            assert lb.find_broker_service(services, "vllm-qwen38")["route_prefix"] == "vllm-qwen38"
    run(main())
