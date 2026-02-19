"""Chat proxy - routes to Claude or LM Studio with unified tracing."""

import hashlib
import json
import time
from typing import AsyncIterator

import httpx
from anthropic import AsyncAnthropic

from app.config import settings
from app.tracing import tracer

SESSION_ID_ATTR = "session.id"

# Model routing configuration
ANTHROPIC_MODELS = {"claude-sonnet", "claude-haiku"}
ANTHROPIC_MODEL_MAP = {
    "claude-sonnet": "claude-sonnet-4-20250514",
    "claude-haiku": "claude-3-5-haiku-20241022",
}


def generate_session_id(messages: list[dict]) -> str:
    """
    Generate stable session ID from conversation start.

    All turns in the same conversation will have the same session_id.
    """
    first_system = ""
    first_user = ""
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system" and not first_system:
            first_system = content
        elif role == "user" and not first_user:
            first_user = content
            break

    content_hash = hashlib.sha256(f"{first_system}:{first_user}".encode()).hexdigest()[:16]
    return f"sess_{content_hash}"


class ChatProxy:
    """Proxy that routes to Claude or LM Studio with unified tracing."""

    def __init__(self):
        self.anthropic_client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        self.http_client = httpx.AsyncClient(timeout=120.0)
        self.lmstudio_base_url = settings.lmstudio_base_url

    def _is_anthropic_model(self, model: str) -> bool:
        """Check if model should route to Anthropic."""
        return model in ANTHROPIC_MODELS

    async def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> dict:
        """
        Process chat request with tracing, routing to appropriate backend.

        Returns OpenAI-compatible response format.
        """
        session_id = generate_session_id(messages)
        start_time = time.time()

        # Determine backend
        backend = "anthropic" if self._is_anthropic_model(model) else "lmstudio"

        with tracer.start_as_current_span("chat_proxy") as root_span:
            root_span.set_attribute("openinference.span.kind", "CHAIN")
            root_span.set_attribute(SESSION_ID_ATTR, session_id)
            root_span.set_attribute("chat.model", model)
            root_span.set_attribute("chat.backend", backend)
            root_span.set_attribute("input.value", messages[-1].get("content", "") if messages else "")

            if backend == "anthropic":
                result = await self._call_anthropic(model, messages, temperature, max_tokens, session_id)
            else:
                result = await self._call_lmstudio(model, messages, temperature, max_tokens, session_id)

            end_time = time.time()

            root_span.set_attribute("output.value", result.get("content", ""))
            root_span.set_attribute("llm.token_count.prompt", result.get("input_tokens", 0))
            root_span.set_attribute("llm.token_count.completion", result.get("output_tokens", 0))
            root_span.set_attribute("latency_ms", int((end_time - start_time) * 1000))

            return result

    async def chat_stream(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        """
        Stream chat response with tracing.

        Yields OpenAI SSE format chunks.
        """
        session_id = generate_session_id(messages)
        backend = "anthropic" if self._is_anthropic_model(model) else "lmstudio"
        response_id = f"chatcmpl-{hashlib.sha256(str(time.time()).encode()).hexdigest()[:24]}"
        created = int(time.time())

        with tracer.start_as_current_span("chat_proxy") as root_span:
            root_span.set_attribute("openinference.span.kind", "CHAIN")
            root_span.set_attribute(SESSION_ID_ATTR, session_id)
            root_span.set_attribute("chat.model", model)
            root_span.set_attribute("chat.backend", backend)
            root_span.set_attribute("chat.streaming", True)
            root_span.set_attribute("input.value", messages[-1].get("content", "") if messages else "")

            collected_content = ""
            input_tokens = 0
            output_tokens = 0

            with tracer.start_as_current_span("llm_call") as llm_span:
                llm_span.set_attribute("openinference.span.kind", "LLM")
                llm_span.set_attribute("llm.model_name", model)
                llm_span.set_attribute(SESSION_ID_ATTR, session_id)

                # Initial chunk with role
                initial = {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]
                }
                yield f"data: {json.dumps(initial)}\n\n"

                if backend == "anthropic":
                    async for chunk, tokens in self._stream_anthropic(model, messages, temperature, max_tokens):
                        collected_content += chunk
                        if tokens:
                            input_tokens = tokens.get("input", input_tokens)
                            output_tokens = tokens.get("output", output_tokens)

                        delta_chunk = {
                            "id": response_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]
                        }
                        yield f"data: {json.dumps(delta_chunk)}\n\n"
                else:
                    async for chunk in self._stream_lmstudio(model, messages, temperature, max_tokens):
                        collected_content += chunk
                        delta_chunk = {
                            "id": response_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]
                        }
                        yield f"data: {json.dumps(delta_chunk)}\n\n"

                llm_span.set_attribute("output.value", collected_content)
                llm_span.set_attribute("llm.token_count.prompt", input_tokens)
                llm_span.set_attribute("llm.token_count.completion", output_tokens)

            # Final chunk
            final = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            }
            yield f"data: {json.dumps(final)}\n\n"
            yield "data: [DONE]\n\n"

            root_span.set_attribute("output.value", collected_content)

    async def _call_anthropic(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        session_id: str | None = None,
    ) -> dict:
        """Call Anthropic API."""
        anthropic_model = ANTHROPIC_MODEL_MAP.get(model, model)

        # Extract system prompt and convert messages
        system_prompt = None
        anthropic_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                anthropic_messages.append({"role": msg["role"], "content": msg["content"]})

        with tracer.start_as_current_span("llm_call") as llm_span:
            llm_span.set_attribute("openinference.span.kind", "LLM")
            llm_span.set_attribute("llm.model_name", anthropic_model)
            llm_span.set_attribute("llm.provider", "anthropic")
            if session_id:
                llm_span.set_attribute(SESSION_ID_ATTR, session_id)

            kwargs = {
                "model": anthropic_model,
                "max_tokens": max_tokens,
                "messages": anthropic_messages,
                "temperature": temperature,
            }
            if system_prompt:
                kwargs["system"] = system_prompt

            response = await self.anthropic_client.messages.create(**kwargs)

            content = ""
            for block in response.content:
                if block.type == "text":
                    content += block.text

            llm_span.set_attribute("llm.token_count.prompt", response.usage.input_tokens)
            llm_span.set_attribute("llm.token_count.completion", response.usage.output_tokens)
            llm_span.set_attribute("output.value", content)

            return {
                "content": content,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }

    async def _call_lmstudio(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        session_id: str | None = None,
    ) -> dict:
        """Call LM Studio API."""
        with tracer.start_as_current_span("llm_call") as llm_span:
            llm_span.set_attribute("openinference.span.kind", "LLM")
            llm_span.set_attribute("llm.model_name", model)
            llm_span.set_attribute("llm.provider", "lmstudio")
            if session_id:
                llm_span.set_attribute(SESSION_ID_ATTR, session_id)

            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }

            response = await self.http_client.post(
                f"{self.lmstudio_base_url}/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})

            llm_span.set_attribute("llm.token_count.prompt", usage.get("prompt_tokens", 0))
            llm_span.set_attribute("llm.token_count.completion", usage.get("completion_tokens", 0))
            llm_span.set_attribute("output.value", content)

            return {
                "content": content,
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            }

    async def _stream_anthropic(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[tuple[str, dict | None]]:
        """Stream from Anthropic API."""
        anthropic_model = ANTHROPIC_MODEL_MAP.get(model, model)

        system_prompt = None
        anthropic_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                anthropic_messages.append({"role": msg["role"], "content": msg["content"]})

        kwargs = {
            "model": anthropic_model,
            "max_tokens": max_tokens,
            "messages": anthropic_messages,
            "temperature": temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        async with self.anthropic_client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text, None

            # Get final usage
            final = await stream.get_final_message()
            yield "", {"input": final.usage.input_tokens, "output": final.usage.output_tokens}

    async def _stream_lmstudio(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Stream from LM Studio API."""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        async with self.http_client.stream(
            "POST",
            f"{self.lmstudio_base_url}/chat/completions",
            json=payload,
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        content = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue

    async def list_models(self) -> list[dict]:
        """List all available models from both backends."""
        models = []

        # Add Anthropic models
        for model_id in ANTHROPIC_MODELS:
            models.append({
                "id": model_id,
                "object": "model",
                "created": 1739600000,
                "owned_by": "anthropic",
            })

        # Fetch LM Studio models
        try:
            response = await self.http_client.get(f"{self.lmstudio_base_url}/models")
            if response.status_code == 200:
                lm_data = response.json()
                for model in lm_data.get("data", []):
                    models.append({
                        "id": model["id"],
                        "object": "model",
                        "created": model.get("created", 1739600000),
                        "owned_by": "lmstudio",
                    })
        except Exception:
            pass  # LM Studio might not be running

        return models

    async def close(self):
        """Close HTTP client."""
        await self.http_client.aclose()
