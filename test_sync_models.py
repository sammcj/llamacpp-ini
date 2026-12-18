"""Run: uv run --with jinja2 python -m unittest test_sync_models"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

from test_template_effort import gguf_bytes, gguf_string

# The script's file name has a hyphen, so it cannot be imported by name.
_spec = importlib.util.spec_from_file_location(
    "sync_models", Path(__file__).with_name("sync-models.py")
)
assert _spec is not None and _spec.loader is not None
sm = importlib.util.module_from_spec(_spec)
sys.modules["sync_models"] = sm  # dataclasses resolve annotations through it
_spec.loader.exec_module(sm)

NEMOCHONK_HEAD = "mtp-NemoChonk-Nano-95B-A7B-Preview.gguf"


class NormaliseTest(unittest.TestCase):
    def test_quants_share_the_head_key(self):
        head = sm.normalise(NEMOCHONK_HEAD)
        self.assertEqual(head, "nemochonk-nano-95b-a7b-preview")
        for base in (
            "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf",
            "NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-00001-of-00002.gguf",
            "NemoChonk-Nano-95B-A7B-Preview-BF16-00001-of-00002.gguf",
        ):
            with self.subTest(base=base):
                self.assertEqual(sm.normalise(base), head)


class SamplerTest(unittest.TestCase):
    def test_nemochonk_gets_mistral_sampling(self):
        name = "lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF:MXFP4_MOE"
        self.assertEqual(
            sm.sampler_overrides(name),
            {"temp": "1.0", "top-p": "1.0", "min-p": "0.005", "top-k": "0"},
        )

    def test_other_models_unchanged(self):
        self.assertEqual(sm.sampler_overrides("gemma-4-31B-it-Q8_0"), {})
        self.assertEqual(
            sm.sampler_overrides("Qwen3.8-27B-UD-Q5_K_XL"),
            {"temp": "1.0", "top-k": "20", "min-p": "0.0"},
        )


class NemoChonkTemplateTest(unittest.TestCase):
    STRIPPED = (
        "{{ bos_token }}{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}"
    )
    OFFICIAL = "{% if message.reasoning_content %}[THINK]{{ message.reasoning_content }}[/THINK]{% endif %}"

    def run_rule(self, name: str, embedded: str, template_exists: bool = True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model-00001-of-00002.gguf"
            model.write_bytes(
                gguf_bytes([("tokenizer.chat_template", 8, gguf_string(embedded))])
            )
            official = root / "mistralai-NemoChonk.jinja"
            if template_exists:
                official.write_text(self.OFFICIAL)
            cfg = sm.Config(src=root, nemochonk_template=official)
            return sm.nemochonk_template_overrides(name, [model], cfg), official

    def test_stripped_template_gets_official(self):
        out, official = self.run_rule(
            "AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF:Q4_K_M", self.STRIPPED
        )
        self.assertEqual(out, {"chat-template-file": str(official)})

    def test_embedded_think_template_is_kept(self):
        out, _ = self.run_rule(
            "lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF:MXFP4_MOE",
            self.OFFICIAL,
        )
        self.assertEqual(out, {})

    def test_other_models_untouched(self):
        out, _ = self.run_rule("gemma-4-31B-it-Q8_0", self.STRIPPED)
        self.assertEqual(out, {})

    def test_missing_template_file_writes_nothing(self):
        out, _ = self.run_rule(
            "AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF:Q4_K_M",
            self.STRIPPED,
            template_exists=False,
        )
        self.assertEqual(out, {})


if __name__ == "__main__":
    unittest.main()
