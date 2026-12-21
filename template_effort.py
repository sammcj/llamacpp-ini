"""Pick the default reasoning effort for a model from its chat template.

Templates that read `reasoning_effort` get a default level instead of a
thinking token budget. The level is "medium" when the template accepts it,
else "high". Qwen4's stock template, for one, raises on "medium" and every request
would fail if the server passed it as the default.

Acceptance is decided by rendering the template with Jinja2, because
llama.cpp's own level probe drops a level that renders the same as an unknown
one, and so reports froggeric's Qwen 3.x template (where "medium" is the
default and injects nothing) as not supporting "medium".
"""

from __future__ import annotations

import json
import mmap
import re
import struct
from functools import lru_cache
from pathlib import Path

import jinja2
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

EFFORT_PREFERENCE = ("medium", "high")

# Byte widths of GGUF scalar value types; 8 is string, 9 is array.
_GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_STRING, _GGUF_ARRAY = 8, 9
_TEMPLATE_KEY = "tokenizer.chat_template"

# {% generation %} marks assistant spans for HF training masks; it renders
# nothing, and plain Jinja2 does not know the tag.
_GENERATION_TAG = re.compile(r"{%-?\s*(?:end)?generation\s*-?%}")


def gguf_chat_template(path: Path) -> str | None:
    """The embedded chat template, read from the GGUF header only; None when
    absent or the file is not a readable GGUF."""
    try:
        return _read_template(path)
    except (OSError, ValueError, struct.error):
        return None


def _read_template(path: Path) -> str | None:
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        if m[:4] != b"GGUF":
            return None
        pos = 4 + 4 + 8  # magic, version, tensor count
        (n_kv,) = struct.unpack_from("<Q", m, pos)
        pos += 8

        def string(p: int) -> tuple[str, int]:
            (n,) = struct.unpack_from("<Q", m, p)
            return m[p + 8 : p + 8 + n].decode("utf-8", "replace"), p + 8 + n

        def skip(t: int, p: int) -> int:
            if t == _GGUF_STRING:
                (n,) = struct.unpack_from("<Q", m, p)
                return p + 8 + n
            if t == _GGUF_ARRAY:
                item, n = struct.unpack_from("<IQ", m, p)
                p += 12
                if item in _GGUF_SIZES:
                    return p + _GGUF_SIZES[item] * n
                for _ in range(n):
                    p = skip(item, p)
                return p
            return p + _GGUF_SIZES[t]

        for _ in range(n_kv):
            key, pos = string(pos)
            (t,) = struct.unpack_from("<I", m, pos)
            pos += 4
            if key == _TEMPLATE_KEY and t == _GGUF_STRING:
                return string(pos)[0]
            pos = skip(t, pos)
    return None


def _raise(msg: str) -> None:
    raise jinja2.TemplateError(msg)


def _environment() -> ImmutableSandboxedEnvironment:
    # Matches transformers' apply_chat_template setup, which these templates target.
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda _fmt: ""
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent
    )
    return env


@lru_cache(maxsize=None)
def default_effort(source: str) -> str | None:
    """The first of EFFORT_PREFERENCE the template renders without raising, or
    None when it does not read reasoning_effort or Jinja2 cannot run it."""
    if "reasoning_effort" not in source:
        return None
    try:
        tmpl = _environment().from_string(_GENERATION_TAG.sub("", source))
    except jinja2.TemplateError:
        return None
    for level in EFFORT_PREFERENCE:
        try:
            tmpl.render(
                messages=[{"role": "user", "content": "User message"}],
                add_generation_prompt=True,
                enable_thinking=True,
                reasoning_effort=level,
                bos_token="",
                eos_token="",
            )
        except Exception:  # templates raise anything from TemplateError to TypeError
            continue
        return level
    return None


def model_effort(files: list[Path], template_file: Path | None) -> str | None:
    """Default effort for a model served with template_file if given, else
    with the template embedded in its GGUF (first shard that has one)."""
    if template_file is not None:
        return default_effort(template_file.read_text())
    for f in sorted(files):
        source = gguf_chat_template(f)
        if source is not None:
            return default_effort(source)
    return None
