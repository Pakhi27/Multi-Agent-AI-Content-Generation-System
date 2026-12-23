"""Normalize LaTeX delimiters for Streamlit / GitHub-flavored Markdown preview."""

from __future__ import annotations

import re


def normalize_math_delimiters(md: str) -> str:
    """Convert ``\\[...\\]`` / ``\\(...\\)`` to ``$$...$$`` / ``$...$``."""
    if not md:
        return md
    text = md
    text = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)", r"$\1$", text)
    # Collapse excessive blank lines around display math
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text