"""Run: uv run --with jinja2 python -m unittest test_template_effort"""

import struct
import tempfile
import unittest
from pathlib import Path

from template_effort import default_effort, gguf_chat_template, model_effort

# Shapes taken from real templates: Qwen4 validates against a closed set, gpt-oss
# interpolates any level, froggeric's Qwen 3.x fix maps unknown levels to its default.
QWEN4_LIKE = """{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- for m in messages %}<|im_start|>{{ m.role }}
{% generation %}{{ m.content }}{% endgeneration %}<|im_end|>
{% endfor %}"""
OPEN_LEVEL = "Reasoning: {{ reasoning_effort | default('medium') }}{% for m in messages %}{{ m.content }}{% endfor %}"
NO_EFFORT = "{% for m in messages %}{{ m.content }}{% endfor %}"
ALWAYS_RAISES = "{{ raise_exception('broken') }}{{ reasoning_effort }}"


def gguf_bytes(kv: list[tuple[str, int, bytes]]) -> bytes:
    """A header-only GGUF: magic, version 3, no tensors, the given KV pairs."""
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for key, vtype, payload in kv:
        k = key.encode()
        out += struct.pack("<Q", len(k)) + k + struct.pack("<I", vtype) + payload
    return out


def gguf_string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def gguf_string_array(items: list[str]) -> bytes:
    return struct.pack("<IQ", 8, len(items)) + b"".join(gguf_string(s) for s in items)


class DefaultEffortTests(unittest.TestCase):
    def test_template_rejecting_medium_gets_high(self):
        self.assertEqual(default_effort(QWEN4_LIKE), "high")

    def test_template_accepting_any_level_gets_medium(self):
        self.assertEqual(default_effort(OPEN_LEVEL), "medium")

    def test_template_without_effort_gets_none(self):
        self.assertIsNone(default_effort(NO_EFFORT))

    def test_template_that_never_renders_gets_none(self):
        self.assertIsNone(default_effort(ALWAYS_RAISES))

    def test_unparseable_template_gets_none(self):
        self.assertIsNone(default_effort("{% if reasoning_effort %}"))


class GgufTemplateTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def write(self, name: str, data: bytes) -> Path:
        p = self.dir / name
        p.write_bytes(data)
        return p

    def test_reads_template_after_skipping_arrays_and_scalars(self):
        p = self.write(
            "m.gguf",
            gguf_bytes(
                [
                    ("general.architecture", 8, gguf_string("qwen4exp")),
                    ("x.block_count", 4, struct.pack("<I", 41)),
                    (
                        "tokenizer.ggml.scores",
                        9,
                        struct.pack("<IQ", 6, 3) + struct.pack("<3f", 0, 1, 2),
                    ),
                    ("tokenizer.ggml.tokens", 9, gguf_string_array(["a", "bc", "def"])),
                    ("tokenizer.chat_template", 8, gguf_string(QWEN4_LIKE)),
                ]
            ),
        )
        self.assertEqual(gguf_chat_template(p), QWEN4_LIKE)

    def test_missing_template_and_non_gguf_return_none(self):
        bare = self.write(
            "bare.gguf", gguf_bytes([("general.name", 8, gguf_string("x"))])
        )
        junk = self.write("junk.gguf", b"not a gguf file")
        self.assertIsNone(gguf_chat_template(bare))
        self.assertIsNone(gguf_chat_template(junk))

    def test_model_effort_uses_first_shard_with_a_template(self):
        shard2 = self.write("m-00002-of-00002.gguf", gguf_bytes([]))
        shard1 = self.write(
            "m-00001-of-00002.gguf",
            gguf_bytes([("tokenizer.chat_template", 8, gguf_string(QWEN4_LIKE))]),
        )
        self.assertEqual(model_effort([shard2, shard1], None), "high")

    def test_template_file_overrides_embedded_template(self):
        model = self.write(
            "m.gguf",
            gguf_bytes([("tokenizer.chat_template", 8, gguf_string(QWEN4_LIKE))]),
        )
        override = self.dir / "fixed.jinja"
        override.write_text(OPEN_LEVEL)
        self.assertEqual(model_effort([model], override), "medium")


if __name__ == "__main__":
    unittest.main()
