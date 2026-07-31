"""
Thin provider-agnostic LLM client using the OpenAI SDK.

Works with any OpenAI-compatible endpoint: OpenAI, Groq, Gemini, etc.
Provider is selected via LLM_PROVIDER in .env; base_url and API key come
from config.py based on that selection.

Only chat-completions and vision (image input) are used — the most stable
subset of the OpenAI API, supported by all major providers.
"""

import base64
from functools import lru_cache
from typing import List, Optional

from openai import OpenAI

from ingestion.config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL


@lru_cache(maxsize=1)
def _get_client() -> OpenAI:
    """One client per process, cached.

    OpenAI's Python SDK is used for all providers. Only base_url + api_key differ.
    Passing base_url=None uses OpenAI's default endpoint.
    """
    kwargs = {"api_key": LLM_API_KEY}
    if LLM_BASE_URL is not None:
        kwargs["base_url"] = LLM_BASE_URL
    return OpenAI(**kwargs)


def _image_to_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    """Convert raw PNG bytes to a base64 data URL for the OpenAI vision format.

    OpenAI-compatible vision APIs accept images as data URLs:
    data:image/png;base64,<base64-encoded-bytes>
    """
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def generate_with_images(
    prompt: str,
    image_bytes_list: List[bytes],
    temperature: Optional[float] = None,
) -> str:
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
    return response.choices[0].message.content


def generate_text_only(
    prompt: str,
    temperature: Optional[float] = None,
) -> str:
    """Send a text-only prompt, return text.

    Used by the text-only baseline and the LLM-as-judge.

    Args:
        prompt: the full text prompt.
        temperature: if provided, controls randomness (0 = deterministic).
                     Used by the judge for reproducibility.
    """
    client = _get_client()

    kwargs = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content