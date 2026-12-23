"""
Blog cover / illustration generation with swappable backends.

Free / open-source path (recommended):
  - ``huggingface`` — FLUX.1-schnell, SDXL, etc. via Hugging Face Inference API
    (free account + ``HF_TOKEN`` from huggingface.co/settings/tokens)
  - ``pollinations`` — no key; rate-limited, may HTTP 402

Paid optional: ``openai`` (DALL·E 3) if ``OPENAI_API_KEY`` is set.

Env:
  ``IMAGE_PROVIDER=auto`` (default) → Hugging Face if ``HF_TOKEN`` exists, else Pollinations.
  ``IMAGE_FALLBACK_PROVIDER=pollinations`` recommended with Hugging Face.
"""

from __future__ import annotations

import os
import re
import time
import urllib.parse
from io import BytesIO
from typing import Callable, List

import requests
from PIL import Image

_POLLINATIONS_HEADERS = {
    "User-Agent": "BlogForge-AI/1.0 (technical-blog-generator)",
    "Accept": "image/*",
}


def _hf_token() -> str:
    return (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or "").strip()


def _response_is_image(response: requests.Response) -> bool:
    ctype = (response.headers.get("content-type") or "").lower()
    return response.status_code == 200 and "image" in ctype and len(response.content) > 800


def shorten_prompt_for_pollinations(prompt: str, max_len: int = 155) -> str:
    cleaned = re.sub(r"\s+", " ", (prompt or "").strip())
    for marker in (
        ", isometric 3d",
        ", editorial tech",
        ", cinematic",
        " editorial tech cover",
        " photorealistic",
        " muted teal",
        " abstract unlabeled",
        " no text",
        " no watermark",
    ):
        idx = cleaned.lower().find(marker)
        if idx > 35:
            cleaned = cleaned[:idx].strip().rstrip(",")
    arch_lead = (
        "isometric", "architecture", "cutaway", "stack", "encoder", "decoder",
        "pipeline", "retrieval", "vector", "attention", "transformer", "rag",
        "modular", "schematic", "layer",
    )
    for prefix in (
        "isometric architecture diagram for ",
        "isometric architecture view: ",
        "high-level hero overview for ",
        "inline zoom for section ",
        "illustrating ",
        "metaphor for ",
        "editorial metaphor for ",
    ):
        p = prefix.lower()
        if p in cleaned.lower():
            start = cleaned.lower().index(p)
            cleaned = cleaned[start:].strip()
            break
    words = cleaned.split()
    if any(w.lower().strip(",") in arch_lead for w in words[:8]):
        short = " ".join(words[:30])
    else:
        short = " ".join(words[:26])
    if len(short) > max_len:
        short = short[:max_len].rsplit(" ", 1)[0]
    if not short or len(short) < 12:
        short = (
            "isometric system architecture modular blocks glowing data pipes teal amber dark background"
        )
    if "no text" not in short.lower():
        short += ", no text"
    return short


def _visual_prompt_for_diffusion(prompt: str, max_len: int = 900) -> str:
    """Longer prompt OK for HF / local OSS diffusion models."""
    visual = re.sub(r"\s+", " ", (prompt or "").strip())[:max_len]
    if "no text" not in visual.lower():
        arch = any(
            k in visual.lower()
            for k in ("isometric", "architecture", "cutaway", "schematic", "pipeline", "encoder")
        )
        if arch:
            visual += (
                ". Isometric unlabeled system architecture, modular blocks, luminous pipes, "
                "teal and amber on dark charcoal, highly detailed, no text, no logos, no watermark."
            )
        else:
            visual += (
                ". Editorial tech blog hero, cinematic lighting, muted teal and amber on dark "
                "charcoal, abstract conceptual metaphor, highly detailed, no text, no logos, no watermark."
            )
    return visual


def _pollinations(prompt: str) -> Image.Image:
    slug = shorten_prompt_for_pollinations(prompt)
    encoded = urllib.parse.quote(slug)
    urls = [
        f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&nologo=true",
        f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=576&nologo=true",
        f"https://image.pollinations.ai/prompt/{encoded}?width=768&height=432&nologo=true",
    ]
    last_err: Exception | None = None
    for url in urls:
        try:
            response = requests.get(url, headers=_POLLINATIONS_HEADERS, timeout=120)
            if not _response_is_image(response):
                last_err = RuntimeError(
                    f"HTTP {response.status_code} ({response.headers.get('content-type')})"
                )
                continue
            img = Image.open(BytesIO(response.content)).convert("RGBA")
            if img.width < 200 or img.height < 200:
                last_err = RuntimeError("image too small")
                continue
            return img
        except Exception as e:
            last_err = e
    raise last_err or RuntimeError("Pollinations returned no usable image")


def _huggingface_model(model_id: str, prompt: str, token: str) -> Image.Image:
    """Call Hugging Face Serverless Inference (open-source text-to-image checkpoints)."""
    url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {"Authorization": f"Bearer {token}"}
    width = int(os.environ.get("HF_IMAGE_WIDTH", "1280"))
    height = int(os.environ.get("HF_IMAGE_HEIGHT", "720"))
    body = {"inputs": prompt, "parameters": {"width": width, "height": height}}

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=180)
            if resp.status_code == 503 and attempt < 2:
                time.sleep(10 * (attempt + 1))
                continue
            if not _response_is_image(resp):
                snippet = (resp.text or "")[:400]
                raise RuntimeError(f"HTTP {resp.status_code}: {snippet}")
            img = Image.open(BytesIO(resp.content)).convert("RGBA")
            if img.width < 200 or img.height < 200:
                raise RuntimeError("image too small")
            return img
        except Exception as e:
            last_err = e
    raise last_err or RuntimeError(f"HF inference failed for {model_id}")


def _huggingface(prompt: str) -> Image.Image:
    token = _hf_token()
    if not token:
        raise RuntimeError(
            "HF_TOKEN (or HUGGINGFACE_API_KEY) is required — free at huggingface.co/settings/tokens"
        )

    visual = _visual_prompt_for_diffusion(prompt)
    primary = os.environ.get(
        "HF_IMAGE_MODEL",
        "black-forest-labs/FLUX.1-schnell",
    )
    fallback_raw = os.environ.get(
        "HF_IMAGE_FALLBACK_MODELS",
        "stabilityai/stable-diffusion-xl-base-1.0",
    )
    models = [primary] + [m.strip() for m in fallback_raw.split(",") if m.strip()]
    deduped: List[str] = []
    for m in models:
        if m not in deduped:
            deduped.append(m)

    last_err: Exception | None = None
    for model_id in deduped:
        try:
            print(f"  HF model: {model_id}")
            return _huggingface_model(model_id, visual, token)
        except Exception as e:
            print(f"  HF model {model_id} failed: {e}")
            last_err = e
    raise last_err or RuntimeError("All Hugging Face image models failed")


def _openai_dalle(prompt: str) -> Image.Image:
    """Paid provider — optional."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required when IMAGE_PROVIDER=openai")

    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("Install the openai package: pip install openai") from e

    client = OpenAI(api_key=api_key)
    model = os.environ.get("OPENAI_IMAGE_MODEL", "dall-e-3")
    size = os.environ.get("OPENAI_IMAGE_SIZE", "1792x1024")
    quality = os.environ.get("OPENAI_IMAGE_QUALITY", "standard")
    visual = _visual_prompt_for_diffusion(prompt)

    result = client.images.generate(
        model=model,
        prompt=visual,
        size=size,
        quality=quality,
        n=1,
    )
    item = result.data[0]
    if getattr(item, "url", None):
        resp = requests.get(item.url, timeout=120)
        resp.raise_for_status()
        raw = resp.content
    elif getattr(item, "b64_json", None):
        import base64

        raw = base64.b64decode(item.b64_json)
    else:
        raise RuntimeError("OpenAI image response had no url or b64_json")

    if len(raw) < 800:
        raise RuntimeError("OpenAI image payload too small")
    return Image.open(BytesIO(raw)).convert("RGBA")


_PROVIDERS: dict[str, Callable[[str], Image.Image]] = {
    "pollinations": _pollinations,
    "huggingface": _huggingface,
    "hf": _huggingface,
    "openai": _openai_dalle,
    "dalle": _openai_dalle,
}


def _provider_chain() -> List[str]:
    primary = os.environ.get("IMAGE_PROVIDER", "auto").strip().lower()
    fallback = os.environ.get("IMAGE_FALLBACK_PROVIDER", "").strip().lower()

    if primary == "auto":
        if _hf_token():
            primary, fallback = "huggingface", (fallback or "pollinations")
        else:
            primary = "pollinations"

    chain: List[str] = []
    for name in (primary, fallback):
        if name and name in _PROVIDERS and name not in chain:
            chain.append(name)
    return chain or ["pollinations"]


def generate_image(prompt: str) -> Image.Image:
    last_err: Exception | None = None
    for name in _provider_chain():
        try:
            print(f"Image provider: {name}")
            return _PROVIDERS[name](prompt)
        except Exception as e:
            print(f"Image provider {name} failed: {e}")
            last_err = e
    raise last_err or RuntimeError("All image providers failed")