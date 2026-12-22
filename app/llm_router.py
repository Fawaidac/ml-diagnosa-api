from dataclasses import dataclass
import json
import time
from typing import Any

import httpx

from app.config import settings


@dataclass
class ProviderSpec:
    name: str
    api_key: str
    model: str
    url: str
    style: str  # "openai" | "gemini"


class LLMFallbackRouter:
    def __init__(self) -> None:
        self._cooldown_until: dict[str, float] = {}

    def _providers(self) -> list[ProviderSpec]:
        catalog: dict[str, ProviderSpec] = {
            "groq": ProviderSpec(
                name="groq",
                api_key=settings.groq_api_key,
                model=settings.groq_model,
                url="https://api.groq.com/openai/v1/chat/completions",
                style="openai",
            ),
            "cerebras": ProviderSpec(
                name="cerebras",
                api_key=settings.cerebras_api_key,
                model=settings.cerebras_model,
                url="https://api.cerebras.ai/v1/chat/completions",
                style="openai",
            ),
            "mistral": ProviderSpec(
                name="mistral",
                api_key=settings.mistral_api_key,
                model=settings.mistral_model,
                url="https://api.mistral.ai/v1/chat/completions",
                style="openai",
            ),
            "openrouter": ProviderSpec(
                name="openrouter",
                api_key=settings.openrouter_api_key,
                model=settings.openrouter_model,
                url="https://openrouter.ai/api/v1/chat/completions",
                style="openai",
            ),
            "gemini": ProviderSpec(
                name="gemini",
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
                url=(
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{settings.gemini_model}:generateContent"
                ),
                style="gemini",
            ),
        }

        order = [p.strip().lower() for p in settings.llm_provider_order.split(",") if p.strip()]
        now = time.monotonic()
        active: list[ProviderSpec] = []
        for name in order:
            spec = catalog.get(name)
            if not spec or not spec.api_key:
                continue
            if self._cooldown_until.get(name, 0.0) > now:
                continue
            active.append(spec)
        return active

    @staticmethod
    def _extract_json(raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").removeprefix("json").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)

    async def _call_openai_compat(self, client: httpx.AsyncClient, spec: ProviderSpec, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {spec.api_key}",
            "Content-Type": "application/json",
        }
        if spec.name == "openrouter":
            headers["HTTP-Referer"] = "http://localhost"
            headers["X-Title"] = "SIMRS Diagnosa ICD-10"

        payload = {
            "model": spec.model,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = await client.post(spec.url, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    async def _call_gemini(self, client: httpx.AsyncClient, spec: ProviderSpec, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        params = {"key": spec.api_key}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        resp = await client.post(spec.url, headers=headers, params=params, json=payload)
        resp.raise_for_status()
        candidates = resp.json().get("candidates") or []
        parts = candidates[0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts)

    async def complete_json(self, prompt: str) -> tuple[str, dict[str, Any] | None, list[str]]:
        errors: list[str] = []
        providers = self._providers()
        if not providers:
            return "", None, ["no_active_provider"]

        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
            for spec in providers:
                try:
                    if spec.style == "gemini":
                        content = await self._call_gemini(client, spec, prompt)
                    else:
                        content = await self._call_openai_compat(client, spec, prompt)

                    parsed = self._extract_json(content)
                    return spec.name, parsed, errors
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    errors.append(f"{spec.name}:http_{status}")
                    if status == 429:
                        self._cooldown_until[spec.name] = time.monotonic() + 180.0
                    elif status in (401, 403):
                        self._cooldown_until[spec.name] = time.monotonic() + 3600.0
                except Exception as exc:
                    errors.append(f"{spec.name}:{type(exc).__name__}")

        return "", None, errors