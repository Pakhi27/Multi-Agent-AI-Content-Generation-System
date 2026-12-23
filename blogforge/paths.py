"""Filesystem layout for saved blogs (portfolio / GitHub-friendly)."""

from __future__ import annotations

import os
from pathlib import Path

# All generated Markdown + images live here (override for tests or deploy).
BLOG_OUTPUT_DIR = Path(os.environ.get("BLOG_OUTPUT_DIR", "generated_blogs"))


def blog_images_dir() -> Path:
    return BLOG_OUTPUT_DIR / "images"


def blog_markdown_path(filename: str) -> Path:
    name = filename if filename.endswith(".md") else f"{filename}.md"
    return BLOG_OUTPUT_DIR / name


def resolve_markdown_image_src(src: str) -> Path:
    """
    Markdown uses relative ``images/foo.png`` next to each ``.md`` file.
    """
    src = (src or "").strip().replace("\\", "/")
    if src.startswith("images/"):
        return BLOG_OUTPUT_DIR / src
    return Path(src)