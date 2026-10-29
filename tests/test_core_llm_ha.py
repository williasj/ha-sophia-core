# -*- coding: utf-8 -*-
"""Home Assistant level tests for sophia_core LLM backend selection.

Needs pytest-homeassistant-custom-component:
    python -m pytest -q tests/test_core_llm_ha.py
"""
import pytest

from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

DOMAIN = "sophia_core"
BROKER = "http://broker.test:8700"

SERVICES = [
    {"id": "ollama", "display_name": "Ollama", "route_prefix": "ollama",
     "compute_paths": ["api/generate", "v1/chat/completions"],
     "resume": {"warmup_model": "qwen3.8:27b-orchestrail"}},
    {"id": "comfyui", "route_prefix": "comfyui", "compute_paths": ["prompt"]},
    {"id": "vllm-qwen38", "display_name": "vLLM Qwen", "route_prefix": "vllm-qwen38",
     "is_default": True, "compute_paths": ["v1/chat/completions", "v1/messages"]},
]


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    yield


def _chat_reply(text):
    return {
        "model": "qwen3.8-27b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text,
                                             "reasoning": "thinking"}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
    }


def _mock_broker(aioclient_mock):
    aioclient_mock.get(f"{BROKER}/api/services", json=SERVICES)
    aioclient_mock.get(f"{BROKER}/api/status", json={
        "current_lease": {"service_id": "vllm-qwen38"}, "queue_depth": 0})
    aioclient_mock.get(f"{BROKER}/vllm-qwen38/v1/models",
                       json={"data": [{"id": "qwen3.8-27b"}, {"id": "qwen3.8:27b-orchestrail"}]})
    aioclient_mock.post(f"{BROKER}/vllm-qwen38/v1/chat/completions",
                        json=_chat_reply("\n\n{\"setpoint\": 71}"))


async def _setup(hass, data):
    entry = MockConfigEntry(domain=DOMAIN, data=data, version=2)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def test_legacy_entry_still_uses_ollama(hass: HomeAssistant, aioclient_mock):
    aioclient_mock.post("http://ollama.test:11434/api/generate", json={
        "response": "<think>x</think>hello", "prompt_eval_count": 3, "eval_count": 2,
        "eval_duration": 1000000, "total_duration": 2000000,
    })
    await _setup(hass, {"ollama_url": "http://ollama.test:11434",
                        "ollama_model": "mistral:latest"})
    client = hass.data[DOMAIN]["llm_client"]
    assert client.backend == "ollama"
    res = await client.generate("hi", module_id="sophia_climate")
    assert res["response"] == "hello"
    assert res["_token_usage"]["output_tokens"] == 2


async def test_broker_entry_generates_via_vllm(hass: HomeAssistant, aioclient_mock):
    _mock_broker(aioclient_mock)
    await _setup(hass, {
        "llm_backend": "broker", "llm_url": BROKER, "broker_service": "vllm-qwen38",
        "llm_model": "qwen3.8:27b-orchestrail",
    })
    client = hass.data[DOMAIN]["llm_client"]
    assert client.provider == "broker:vllm-qwen38"
    res = await client.generate("decide", module_id="sophia_climate")
    assert res["response"] == "{\"setpoint\": 71}"
    assert res["_token_usage"]["input_tokens"] == 12
    call = [c for c in aioclient_mock.mock_calls if str(c[1]).endswith("/chat/completions")][-1]
    payload, headers = call[2], call[3]
    assert payload["model"] == "qwen3.8:27b-orchestrail"
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert headers["X-Broker-Requester"] == "sophia/sophia_climate"
    health = await client.health_check()
    assert health["status"] == "healthy", health
    assert health["api"] == "openai"


async def test_generate_returns_none_on_failure(hass: HomeAssistant, aioclient_mock):
    aioclient_mock.post("http://dead.test:11434/api/generate", status=404, text="nope")
    await _setup(hass, {"ollama_url": "http://dead.test:11434", "ollama_model": "m"})
    client = hass.data[DOMAIN]["llm_client"]
    assert await client.generate("hi", module_id="x") is None


async def test_options_flow_switches_to_broker(hass: HomeAssistant, aioclient_mock):
    aioclient_mock.post("http://10.20.0.27:8700/api/generate", status=404, text="Not Found")
    _mock_broker(aioclient_mock)
    # Old layout that broke: Ollama URL pointing at the broker root.
    entry = await _setup(hass, {
        "ollama_url": BROKER, "ollama_model": "qwen3.8:27b-orchestrail",
        "searxng_url": "http://s:8713", "qdrant_url": "http://q:6333", "tei_url": "http://t:8764",
    })

    # A module grabs the client at its own setup and keeps it.
    module_held_client = hass.data[DOMAIN]["llm_client"]
    assert await module_held_client.generate("x", module_id="sophia_power") is None

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] == FlowResultType.FORM and result["step_id"] == "init"

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"llm_backend": "broker"})
    assert result["step_id"] == "broker"

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"llm_url": BROKER + "/", "llm_timeout": 300,
                            "searxng_url": "http://s:8713", "qdrant_url": "http://q:6333",
                            "tei_url": "http://t:8764"})
    assert result["step_id"] == "broker_service", result
    schema_keys = {str(k): k for k in result["data_schema"].schema}
    assert schema_keys["broker_service"].default() == "vllm-qwen38"

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"broker_service": "vllm-qwen38",
                            "llm_model": "qwen3.8:27b-orchestrail",
                            "disable_thinking": True})
    assert result["type"] == FlowResultType.CREATE_ENTRY, result
    await hass.async_block_till_done()

    data = entry.data
    assert data["llm_backend"] == "broker"
    assert data["llm_url"] == BROKER
    assert data["broker_service"] == "vllm-qwen38"
    assert data["ollama_url"] == BROKER + "/vllm-qwen38"
    assert data["searxng_url"] == "http://s:8713"
    assert not any(k.startswith("_") for k in data)

    client = hass.data[DOMAIN]["llm_client"]
    assert client is module_held_client
    res = await module_held_client.generate("hi", module_id="sophia_power")
    assert res["response"] == "{\"setpoint\": 71}"


async def test_options_flow_rejects_unknown_model(hass: HomeAssistant, aioclient_mock):
    aioclient_mock.get("http://vllm.test:8000/v1/models", json={"data": [{"id": "real"}]})
    entry = await _setup(hass, {"ollama_url": "http://x:11434", "ollama_model": "m"})
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"llm_backend": "openai"})
    assert result["step_id"] == "openai"
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"llm_url": "http://vllm.test:8000/v1", "llm_model": "wrong",
                            "llm_api_key": "", "disable_thinking": True, "llm_timeout": 120})
    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {"llm_model": "model_not_found"}
    assert "real" in result["description_placeholders"]["detail"]


async def test_core_reload_keeps_modules_and_does_not_stack_listeners(
    hass: HomeAssistant, aioclient_mock
):
    """Saving core settings used to drop every module from the registry."""
    entry = await _setup(hass, {"ollama_url": "http://x:11434", "ollama_model": "m"})
    registry = hass.data[DOMAIN]["registry"]
    registry.register_module("sophia_fake", {"name": "Fake", "sensors": []})
    event = f"{DOMAIN}_module_registered"
    before = hass.bus.async_listeners().get(event, 0)

    for _ in range(3):
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()

    assert hass.data[DOMAIN]["registry"] is registry
    assert "sophia_fake" in registry.modules
    assert DOMAIN in registry.modules
    assert hass.bus.async_listeners().get(event, 0) == before

    # A module unloading later still finds the same registry.
    assert hass.data[DOMAIN]["registry"].unregister_module("sophia_fake")


async def test_status_sensor_reports_manifest_version(hass: HomeAssistant, aioclient_mock):
    import json
    from pathlib import Path
    import custom_components.sophia_core as core

    manifest = json.loads(
        (Path(core.__file__).parent / "manifest.json").read_text(encoding="utf-8"))
    assert core.SOPHIA_CORE_VERSION == manifest["version"]
    await _setup(hass, {"ollama_url": "http://x:11434", "ollama_model": "m"})
    state = hass.states.get("sensor.sophia_core_status")
    assert state is not None
    assert state.attributes["version"] == manifest["version"]
