"""
OpenAI Client - Wrapper for OpenAI-compatible API interactions.

Mirrors the OllamaClient interface so the SwarmOrchestrator can swap
between Ollama and OpenAI backends transparently.
"""
import asyncio
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


def _usage(response) -> Dict[str, int]:
    """Token counts under the names Ollama uses, so callers read one shape."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    return {"prompt_eval_count": usage.prompt_tokens, "eval_count": usage.completion_tokens}


class OpenAIClient:
    """Wrapper for OpenAI-compatible APIs (OCA / LiteLLM / OpenAI direct)."""

    reasoning_effort: Optional[str] = None
    send_temperature: bool = True
    min_max_tokens: int = 0

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "gpt-5.4",
        timeout: int = 120,
        max_retries: int = 3,
        max_tokens: int = 4096,
        spend_governor=None,
        run_id: str = "",
        reasoning_effort: Optional[str] = None,
        send_temperature: bool = True,
        min_max_tokens: int = 0,
    ):
        from openai import AsyncOpenAI

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        # Reasoning-model presets (Muse-Glimmer) choose effort and leave
        # sampling to the server; other backends keep the old request shape.
        self.reasoning_effort = reasoning_effort
        self.send_temperature = send_temperature
        self.min_max_tokens = min_max_tokens
        # 4.9.5: optional cloud-cost guard — None disables the cap
        self.spend_governor = spend_governor
        self.run_id = run_id

        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=api_key or "not-needed",
            timeout=timeout,
        )

    async def chat(
        self,
        model: str,
        messages: List[Dict],
        options: Optional[Dict] = None,
        stream: bool = False,
    ) -> Dict:
        """Send chat request, matching OllamaClient.chat signature."""
        options = options or {}
        temperature = options.get("temperature", 0.7)
        # Reasoning models (deepseek-v4-flash) share one completion budget
        # between thinking and answer — cap it so a runaway chain-of-thought
        # cannot burn unbounded tokens/latency.
        max_tokens = int(options.get("num_predict", self.max_tokens))
        if self.min_max_tokens:
            # Thinking counts against max_tokens: a smaller cap would leave
            # no room for the answer.
            max_tokens = max(max_tokens, self.min_max_tokens)
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            # 4.9.5 cloud spend guard: metered backends are budgeted per run
            # and per session. Once the cap is hit, stop trying — returning an
            # empty response is cheaper than burning metered tokens.
            if self.spend_governor is not None and not self.spend_governor.try_acquire(
                self.run_id, backend="cloud"
            ):
                logger.warning(
                    f"Cloud spend cap reached for run {self.run_id or '?'}; "
                    f"refusing the call to {model}."
                )
                return {"message": {"content": ""}, "error": "spend_limit"}
            try:
                if stream:
                    return await self._stream_generator(model, messages, temperature, max_tokens)

                request = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                }
                if self.send_temperature:
                    request["temperature"] = temperature
                if self.reasoning_effort:
                    request["reasoning_effort"] = self.reasoning_effort
                response = await self.client.chat.completions.create(**request)

                choice = response.choices[0]
                message = choice.message
                content = message.content or ""
                # DeepSeek-style reasoning models return their chain-of-thought
                # in message.reasoning_content (opencode-go / deepseek-v4-flash).
                reasoning = getattr(message, "reasoning_content", None) or ""
                if not content and getattr(choice, "finish_reason", None) == "length":
                    return {"message": {"content": ""}, "error": self._length_error(model, max_tokens)}

                # Return in Ollama-compatible dict shape
                result = {"message": {"content": content}}
                if reasoning:
                    result["message"]["reasoning"] = reasoning
                result.update(_usage(response))
                return result

            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    backoff = 2 ** (attempt - 1)
                    logger.warning(
                        f"Chat attempt {attempt}/{self.max_retries} failed for {model}: {e}. "
                        f"Retrying in {backoff}s..."
                    )
                    await asyncio.sleep(backoff)
                else:
                    logger.warning("chat with %s failed after %d attempts: %s", model, self.max_retries, e)

        return {"message": {"content": ""}, "error": str(last_error)}

    def _length_error(self, model: str, max_tokens: int) -> str:
        hint = "; raise max_tokens"
        if self.reasoning_effort:
            hint += " or lower reasoning_effort"
        return f"{model} used all {max_tokens} completion tokens before answering (finish_reason=length){hint}"

    async def _stream_generator(self, model, messages, temperature, max_tokens=None):
        """Return an async generator that yields Ollama-shaped chunks."""
        request = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.send_temperature:
            request["temperature"] = temperature
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort
        stream = await self.client.chat.completions.create(**request)

        async def _chunks():
            answered = False
            finish_reason = None
            async for chunk in stream:
                if not chunk.choices:
                    counters = _usage(chunk)
                    if counters:
                        yield {"message": {"content": ""}, **counters}
                    continue
                choice = chunk.choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason
                delta = choice.delta
                if delta:
                    content = getattr(delta, "content", None)
                    reasoning = getattr(delta, "reasoning_content", None)
                    if content:
                        answered = True
                        yield {"message": {"content": content}}
                    elif reasoning:
                        # DeepSeek-style reasoning tokens; surface as reasoning
                        yield {"message": {"content": "", "reasoning": reasoning}}
            if not answered and finish_reason == "length":
                raise RuntimeError(self._length_error(model, max_tokens or self.max_tokens))

        return _chunks()

    async def health_check(self) -> bool:
        """Check if the OpenAI-compatible endpoint is reachable."""
        try:
            # A lightweight models list call
            await self.client.models.list()
            return True
        except Exception:
            return False
