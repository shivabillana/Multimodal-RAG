"""
Thin provider-agnostic LLM client using the OpenAI SDK.

Returns both the generated text AND token usage / cost, so downstream
code can track per-call cost without a second API roundtrip.
"""

import base64
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional

from openai import OpenAI

from ingestion.config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, cost_for


@dataclass
class LLMResponse:
    """Result of one LLM call, with token accounting."""
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@lru_cache(maxsize=1)
def _get_client() -> OpenAI:
    """One client per process, cached."""
    kwargs = {"api_key": LLM_API_KEY}
    if LLM_BASE_URL is not None:
        kwargs["base_url"] = LLM_BASE_URL
    return OpenAI(**kwargs)


def _image_to_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    """Convert PNG bytes to a base64 data URL for the OpenAI vision format."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_usage(response) -> tuple[int, int]:
    """Pull prompt/completion token counts from an OpenAI response.
    
    Returns (0, 0) if usage is missing — some providers don't return it.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    return (
        getattr(usage, "prompt_tokens", 0) or 0,
        getattr(usage, "completion_tokens", 0) or 0,
    )


def generate_with_images(
    prompt: str,
    image_bytes_list: List[bytes],
    temperature: Optional[float] = None,
) -> LLMResponse:
    """Text + images -> LLM response, with cost accounting."""
    client = _get_client()

    content_parts: List[dict] = [{"type": "text", "text": prompt}]
    for img_bytes in image_bytes_list:
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": _image_to_data_url(img_bytes)},
        })

    kwargs = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": content_parts}],
    }
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    prompt_tokens, completion_tokens = _extract_usage(response)

    return LLMResponse(
        text=response.choices[0].message.content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_for(prompt_tokens, completion_tokens),
    )


def generate_text_only(
    prompt: str,
    temperature: Optional[float] = None,
) -> LLMResponse:
    """Text-only prompt -> LLM response, with cost accounting.
    
    Used by the text-only baseline and by the judge.
    """
    client = _get_client()

    kwargs = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    prompt_tokens, completion_tokens = _extract_usage(response)

    return LLMResponse(
        text=response.choices[0].message.content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_for(prompt_tokens, completion_tokens),
    )