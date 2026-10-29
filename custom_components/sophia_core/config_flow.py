# -*- coding: utf-8 -*-
"""Config flow for SOPHIA Core.

Step 1 picks the LLM backend:
  ollama - native Ollama API
  openai - any OpenAI-compatible server (vLLM, llama.cpp, LM Studio, ...)
  broker - GPU broker (pick one of its LLM services in a second step)
Step 2 asks for that backend's connection details plus the optional
augmentation services (SearXNG, Qdrant, TEI). Every connection is probed
before it is saved.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import voluptuous as vol

from homeassistant import config_entries
from homeassistant.core import callback
from homeassistant.data_entry_flow import FlowResult
from homeassistant.helpers import selector
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .__init__ import (
    DEFAULT_SEARXNG_URL,
    DEFAULT_QDRANT_URL,
    DEFAULT_TEI_URL,
)
from . import llm_backends as lb

_LOGGER = logging.getLogger(__name__)

DOMAIN = "sophia_core"

AUGMENTATION_DEFAULTS = {
    "searxng_url": DEFAULT_SEARXNG_URL,
    "qdrant_url": DEFAULT_QDRANT_URL,
    "tei_url": DEFAULT_TEI_URL,
}

BACKEND_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(value=lb.BACKEND_OLLAMA, label="Ollama"),
            selector.SelectOptionDict(
                value=lb.BACKEND_OPENAI,
                label="OpenAI-compatible (vLLM, llama.cpp, LM Studio, ...)",
            ),
            selector.SelectOptionDict(value=lb.BACKEND_BROKER, label="GPU broker"),
        ],
        mode=selector.SelectSelectorMode.LIST,
    )
)

TIMEOUT_SELECTOR = selector.NumberSelector(
    selector.NumberSelectorConfig(
        min=lb.MIN_LLM_TIMEOUT,
        max=lb.MAX_LLM_TIMEOUT,
        step=10,
        unit_of_measurement="s",
        mode=selector.NumberSelectorMode.BOX,
    )
)

PASSWORD_SELECTOR = selector.TextSelector(
    selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
)


def _augmentation_fields(current: Dict[str, Any]) -> Dict[Any, Any]:
    return {
        vol.Optional(key, default=current.get(key) or default): str
        for key, default in AUGMENTATION_DEFAULTS.items()
    }


def _clean_timeout(value: Any) -> int:
    try:
        value = int(float(value))
    except (TypeError, ValueError):
        value = lb.DEFAULT_LLM_TIMEOUT
    return max(lb.MIN_LLM_TIMEOUT, min(lb.MAX_LLM_TIMEOUT, value))


class _LLMFlowMixin:
    """Backend selection and connection steps shared by config and options flows.

    Subclasses set self._data (current values) and implement _async_finish().
    """

    _data: Dict[str, Any]
    _broker_services: List[Dict[str, Any]]

    async def _async_finish(self, data: Dict[str, Any]) -> FlowResult:
        raise NotImplementedError

    def _current_backend(self) -> str:
        backend = self._data.get(lb.CONF_LLM_BACKEND)
        return backend if backend in lb.BACKENDS else lb.BACKEND_OLLAMA

    def _default_url(self, backend: str) -> str:
        if self._data.get(lb.CONF_LLM_BACKEND) == backend:
            return lb.LLMBackendConfig.from_entry_data(self._data).url
        if backend == lb.BACKEND_OLLAMA and self._data.get(lb.LEGACY_CONF_URL):
            return self._data[lb.LEGACY_CONF_URL]
        return lb.DEFAULT_URLS[backend]

    def _default_model(self, backend: str) -> str:
        if self._data.get(lb.CONF_LLM_BACKEND, lb.BACKEND_OLLAMA) == backend:
            return (
                self._data.get(lb.CONF_LLM_MODEL)
                or self._data.get(lb.LEGACY_CONF_MODEL)
                or ""
            )
        return ""

    async def _async_select_backend(
        self, step_id: str, user_input: Optional[Dict[str, Any]]
    ) -> FlowResult:
        if user_input is not None:
            backend = user_input[lb.CONF_LLM_BACKEND]
            if backend == lb.BACKEND_BROKER:
                return await self.async_step_broker()
            if backend == lb.BACKEND_OPENAI:
                return await self.async_step_openai()
            return await self.async_step_ollama()
        return self.async_show_form(
            step_id=step_id,
            data_schema=vol.Schema({
                vol.Required(
                    lb.CONF_LLM_BACKEND, default=self._current_backend()
                ): BACKEND_SELECTOR,
            }),
        )

    async def _async_probe(
        self, cfg: lb.LLMBackendConfig, errors: Dict[str, str], field: str
    ) -> str:
        """Probe cfg; fill errors and return a human readable detail line."""
        session = async_get_clientsession(self.hass)
        result = await lb.probe(session, cfg)
        if not result["ok"]:
            errors[field] = "cannot_connect"
            _LOGGER.warning(
                "SOPHIA LLM probe failed for %s: %s", cfg.base_url, result["error"]
            )
            return f"Error: {result['error']}"
        if result["model_found"] is False:
            errors[lb.CONF_LLM_MODEL] = "model_not_found"
            return "Models served: " + ", ".join(result["models"])
        return result.get("note") or ""

    def _entry_data(
        self, cfg: lb.LLMBackendConfig, values: Dict[str, Any]
    ) -> Dict[str, Any]:
        data = {
            key: v for key, v in self._data.items()
            if key not in (lb.CONF_LLM_API_KEY, lb.CONF_BROKER_SERVICE)
            and not key.startswith("_")
        }
        data.update({
            lb.CONF_LLM_BACKEND: cfg.backend,
            lb.CONF_LLM_URL: cfg.url,
            lb.CONF_LLM_MODEL: cfg.model,
            lb.CONF_LLM_TIMEOUT: cfg.timeout,
            lb.CONF_DISABLE_THINKING: cfg.disable_thinking,
            # Mirrors for sophia_core <= 1.5.x so a rollback still loads.
            lb.LEGACY_CONF_URL: cfg.base_url,
            lb.LEGACY_CONF_MODEL: cfg.model,
        })
        if cfg.api_key:
            data[lb.CONF_LLM_API_KEY] = cfg.api_key
        if cfg.backend == lb.BACKEND_BROKER:
            data[lb.CONF_BROKER_SERVICE] = cfg.broker_service
        for key, default in AUGMENTATION_DEFAULTS.items():
            data[key] = str(values.get(key) or self._data.get(key) or default).strip()
        return data

    # ---------------- Ollama / OpenAI-compatible ----------------

    async def async_step_ollama(
        self, user_input: Optional[Dict[str, Any]] = None
    ) -> FlowResult:
        return await self._async_direct_step(lb.BACKEND_OLLAMA, user_input)

    async def async_step_openai(
        self, user_input: Optional[Dict[str, Any]] = None
    ) -> FlowResult:
        return await self._async_direct_step(lb.BACKEND_OPENAI, user_input)

    async def _async_direct_step(
        self, backend: str, user_input: Optional[Dict[str, Any]]
    ) -> FlowResult:
        errors: Dict[str, str] = {}
        detail = ""
        current = dict(self._data)
        if user_input is not None:
            current.update(user_input)
            cfg = lb.LLMBackendConfig.from_entry_data({
                lb.CONF_LLM_BACKEND: backend,
                lb.CONF_LLM_URL: user_input[lb.CONF_LLM_URL],
                lb.CONF_LLM_MODEL: user_input[lb.CONF_LLM_MODEL],
                lb.CONF_LLM_API_KEY: user_input.get(lb.CONF_LLM_API_KEY, ""),
                lb.CONF_LLM_TIMEOUT: _clean_timeout(user_input.get(lb.CONF_LLM_TIMEOUT)),
                lb.CONF_DISABLE_THINKING: user_input.get(lb.CONF_DISABLE_THINKING, True),
            })
            detail = await self._async_probe(cfg, errors, lb.CONF_LLM_URL)
            if not errors:
                return await self._async_finish(self._entry_data(cfg, user_input))

        url_default = (
            current.get(lb.CONF_LLM_URL) if user_input else self._default_url(backend)
        )
        model_default = (
            current.get(lb.CONF_LLM_MODEL) if user_input else self._default_model(backend)
        )
        fields: Dict[Any, Any] = {
            vol.Required(lb.CONF_LLM_URL, default=url_default): str,
            vol.Required(lb.CONF_LLM_MODEL, default=model_default): str,
        }
        if backend == lb.BACKEND_OPENAI:
            fields[vol.Optional(
                lb.CONF_LLM_API_KEY,
                default=current.get(lb.CONF_LLM_API_KEY, ""),
            )] = PASSWORD_SELECTOR
            fields[vol.Optional(
                lb.CONF_DISABLE_THINKING,
                default=bool(current.get(lb.CONF_DISABLE_THINKING, True)),
            )] = selector.BooleanSelector()
        fields[vol.Optional(
            lb.CONF_LLM_TIMEOUT,
            default=_clean_timeout(current.get(lb.CONF_LLM_TIMEOUT, lb.DEFAULT_LLM_TIMEOUT)),
        )] = TIMEOUT_SELECTOR
        fields.update(_augmentation_fields(current))

        return self.async_show_form(
            step_id=backend,
            data_schema=vol.Schema(fields),
            errors=errors,
            description_placeholders={"detail": detail},
        )

    # ---------------- GPU broker ----------------

    async def async_step_broker(
        self, user_input: Optional[Dict[str, Any]] = None
    ) -> FlowResult:
        errors: Dict[str, str] = {}
        detail = ""
        current = dict(self._data)
        if user_input is not None:
            current.update(user_input)
            base, pasted_service = lb.split_broker_url(user_input[lb.CONF_LLM_URL])
            base = lb.normalize_url(base, lb.BACKEND_BROKER)
            session = async_get_clientsession(self.hass)
            llm_services: List[Dict[str, Any]] = []
            try:
                services = await lb.fetch_broker_services(session, base)
                llm_services = [s for s in services if lb.is_llm_service(s)]
                if not llm_services:
                    errors["base"] = "no_llm_services"
            except Exception as err:  # noqa: BLE001
                errors[lb.CONF_LLM_URL] = "cannot_connect"
                detail = f"Error: {err}"
            if not errors:
                self._broker_services = llm_services
                self._data = {
                    **self._data,
                    lb.CONF_LLM_URL: base,
                    lb.CONF_LLM_TIMEOUT: _clean_timeout(user_input.get(lb.CONF_LLM_TIMEOUT)),
                }
                for key, default in AUGMENTATION_DEFAULTS.items():
                    self._data[key] = user_input.get(key) or default
                if pasted_service:
                    self._data["_pasted_service"] = pasted_service
                return await self.async_step_broker_service()

        url_default = (
            current.get(lb.CONF_LLM_URL) if user_input
            else self._default_url(lb.BACKEND_BROKER)
        )
        fields: Dict[Any, Any] = {
            vol.Required(lb.CONF_LLM_URL, default=url_default): str,
            vol.Optional(
                lb.CONF_LLM_TIMEOUT,
                default=_clean_timeout(current.get(lb.CONF_LLM_TIMEOUT, lb.DEFAULT_LLM_TIMEOUT)),
            ): TIMEOUT_SELECTOR,
        }
        fields.update(_augmentation_fields(current))
        return self.async_show_form(
            step_id="broker",
            data_schema=vol.Schema(fields),
            errors=errors,
            description_placeholders={"detail": detail},
        )

    async def async_step_broker_service(
        self, user_input: Optional[Dict[str, Any]] = None
    ) -> FlowResult:
        errors: Dict[str, str] = {}
        detail = ""
        services = getattr(self, "_broker_services", []) or []
        session = async_get_clientsession(self.hass)
        broker_url = self._data[lb.CONF_LLM_URL]

        active = None
        try:
            status = await lb.fetch_broker_status(session, broker_url)
            active = (status.get("current_lease") or {}).get("service_id")
        except Exception:  # noqa: BLE001
            pass

        def prefix(svc: Dict[str, Any]) -> str:
            return svc.get("route_prefix") or svc.get("id", "")

        if user_input is not None:
            cfg = lb.LLMBackendConfig.from_entry_data({
                lb.CONF_LLM_BACKEND: lb.BACKEND_BROKER,
                lb.CONF_LLM_URL: broker_url,
                lb.CONF_BROKER_SERVICE: user_input[lb.CONF_BROKER_SERVICE],
                lb.CONF_LLM_MODEL: user_input[lb.CONF_LLM_MODEL],
                lb.CONF_LLM_TIMEOUT: self._data.get(lb.CONF_LLM_TIMEOUT),
                lb.CONF_DISABLE_THINKING: user_input.get(lb.CONF_DISABLE_THINKING, True),
            })
            detail = await self._async_probe(cfg, errors, lb.CONF_BROKER_SERVICE)
            if not errors:
                return await self._async_finish(self._entry_data(cfg, self._data))

        options = []
        for svc in services:
            label = f"{svc.get('display_name') or svc.get('id')} ({prefix(svc)})"
            if svc.get("id") == active:
                label += " - active now"
            options.append(selector.SelectOptionDict(value=prefix(svc), label=label))

        names = [prefix(s) for s in services]
        wanted = (
            (user_input or {}).get(lb.CONF_BROKER_SERVICE)
            or self._data.get("_pasted_service")
            or self._data.get(lb.CONF_BROKER_SERVICE)
        )
        if wanted not in names:
            default_svc = next((s for s in services if s.get("is_default")), None)
            wanted = prefix(default_svc) if default_svc else (names[0] if names else "")

        model = (
            (user_input or {}).get(lb.CONF_LLM_MODEL)
            or (
                self._data.get(lb.CONF_LLM_MODEL)
                if self._data.get(lb.CONF_LLM_BACKEND) == lb.BACKEND_BROKER
                else ""
            )
            or ""
        )
        svc = next((s for s in services if prefix(s) == wanted), {})
        if not detail and svc.get("id") == active:
            try:
                probe_cfg = lb.LLMBackendConfig.from_entry_data({
                    lb.CONF_LLM_BACKEND: lb.BACKEND_BROKER,
                    lb.CONF_LLM_URL: broker_url,
                    lb.CONF_BROKER_SERVICE: wanted,
                    lb.CONF_LLM_MODEL: "x",
                })
                models = await lb.list_models(session, probe_cfg, lb.api_for_service(svc))
                if models:
                    model = model or models[0]
                    detail = "Models served by the active service: " + ", ".join(models)
            except Exception:  # noqa: BLE001
                pass
        if not model:
            model = (svc.get("resume") or {}).get("warmup_model") or ""

        return self.async_show_form(
            step_id="broker_service",
            data_schema=vol.Schema({
                vol.Required(lb.CONF_BROKER_SERVICE, default=wanted): selector.SelectSelector(
                    selector.SelectSelectorConfig(
                        options=options, mode=selector.SelectSelectorMode.LIST
                    )
                ),
                vol.Required(lb.CONF_LLM_MODEL, default=model): str,
                vol.Optional(
                    lb.CONF_DISABLE_THINKING,
                    default=bool(self._data.get(lb.CONF_DISABLE_THINKING, True)),
                ): selector.BooleanSelector(),
            }),
            errors=errors,
            description_placeholders={"detail": detail},
        )


class SophiaCoreConfigFlow(_LLMFlowMixin, config_entries.ConfigFlow, domain=DOMAIN):
    """Handle a config flow for SOPHIA Core"""

    VERSION = 2

    def __init__(self) -> None:
        self._data = {}
        self._broker_services = []

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> FlowResult:
        if self._async_current_entries():
            return self.async_abort(reason="single_instance_allowed")
        return await self._async_select_backend("user", user_input)

    async def _async_finish(self, data: Dict[str, Any]) -> FlowResult:
        return self.async_create_entry(title="SOPHIA Core", data=data)

    @staticmethod
    @callback
    def async_get_options_flow(config_entry):
        """Get the options flow for this handler"""
        return SophiaCoreOptionsFlow(config_entry)


class SophiaCoreOptionsFlow(_LLMFlowMixin, config_entries.OptionsFlow):
    """Change the LLM backend or augmentation URLs after setup."""

    def __init__(self, config_entry: config_entries.ConfigEntry):
        self._config_entry = config_entry
        self._data = dict(config_entry.data)
        self._broker_services = []

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> FlowResult:
        return await self._async_select_backend("init", user_input)

    async def _async_finish(self, data: Dict[str, Any]) -> FlowResult:
        _LOGGER.info(
            "SOPHIA Core LLM config changed: backend=%s url=%s model=%s",
            data.get(lb.CONF_LLM_BACKEND),
            data.get(lb.CONF_LLM_URL),
            data.get(lb.CONF_LLM_MODEL),
        )
        self.hass.config_entries.async_update_entry(self._config_entry, data=data)
        try:
            await self.hass.config_entries.async_reload(self._config_entry.entry_id)
        except Exception as err:  # noqa: BLE001
            _LOGGER.error("Failed to reload SOPHIA Core: %s", err)
        return self.async_create_entry(title="", data={})
