"""Run: uv run --with jinja2 python -m unittest test_sync_models"""

import importlib.util
import plistlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


class QwenTemplateTest(unittest.TestCase):
    """Qwen 3.x and Qwen4 have different wire formats, so each family gets its
    own jinja. A path that does not exist aborts the load, so it is never written."""

    def sync(self, root: Path, *existing: str):
        for family in existing:
            (root / family).mkdir()
            (root / family / "chat_template.jinja").write_text("")
        return sm.Sync(
            sm.Config(
                src=root,
                dest=root / "farm",
                llama_gguf=str(root / "no-llama-gguf"),
                qwen_template=root / "qwen3" / "chat_template.jinja",
                qwen4_template=root / "qwen4" / "chat_template.jinja",
            )
        )

    def test_each_family_gets_its_own_template(self):
        cases = {
            "Qwen3-Embedding-4B.i1-Q5_K_M": None,
            "Qwen3.5-9B": "qwen3",
            "Qwen3.8-27B-UD-Q5_K_XL": "qwen3",
            "Qwen3.8-Flash-Next-MTP-Merged-GGUF": "qwen3",
            "unsloth/Qwen4-35B-A3B-GGUF:Q5_K_XL": "qwen4",
            "Qwen4.1-35B": "qwen4",
            "Qwen5-35B": None,
            "gemma-4-31B-it-Q8_0": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sync = self.sync(root, "qwen3", "qwen4")
            for name, family in cases.items():
                with self.subTest(name=name):
                    want = (
                        {
                            "chat-template-file": str(
                                root / family / "chat_template.jinja"
                            )
                        }
                        if family
                        else {}
                    )
                    self.assertEqual(sync._template_overrides(name), want)

    def test_missing_file_only_drops_its_own_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            sync = self.sync(Path(tmp), "qwen3")
            self.assertEqual(sync._template_overrides("Qwen4-35B-A3B"), {})
            self.assertIn("chat-template-file", sync._template_overrides("Qwen3.8-27B"))

    def test_finds_the_checkout_above_a_family_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sync = self.sync(root, "qwen3", "qwen4")
            self.assertEqual(sync._template_repos(), [])
            (root / ".git").mkdir()
            self.assertEqual(sync._template_repos(), [root])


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


class AppDraftTest(unittest.TestCase):
    """Llama.app pairs drafts itself (spec-draft-model in its models.ini). The
    draft's arch decides the spec-type written over the app's: draft-mtp
    rejects a DFlash-family draft."""

    def finalise(self, draft_name: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
            draft = root / draft_name
            for f in (model, draft):
                f.write_bytes(gguf_bytes([]))
            # No llama-gguf: probes fall back to the file-name conventions.
            cfg = sm.Config(
                src=root, dest=root / "farm", llama_gguf=str(root / "no-llama-gguf")
            )
            m = sm.Sync(cfg)._finalise(
                "unsloth/Muse-Glimmer-1.5-30B-GGUF:Q4_K_XL",
                model.name,
                [model],
                hf=True,
                draft=draft,
            )
            return m, sm.section_body(m), draft

    def test_dflash_draft_keeps_draft_dflash(self):
        m, body, draft = self.finalise("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
        self.assertIn("spec-type        = draft-dflash\n", body)
        self.assertIn(f"spec-draft-model = {draft}\n", body)
        self.assertIn("DFlash", m.tags)
        self.assertNotIn("MTP", m.tags)

    def test_mtp_head_stays_draft_mtp(self):
        m, body, draft = self.finalise("mtp-Muse-Glimmer-1.5-30B.gguf")
        self.assertIn("spec-type        = draft-mtp\n", body)
        self.assertIn(f"spec-draft-model = {draft}\n", body)
        self.assertIn("MTP", m.tags)


GLIMMER_KEYS = {
    "reasoning-effort": "high",
    "image-max-tokens": "4096",
    "spec-draft-p-min": "0.7",
}


class ModelOverridesTest(unittest.TestCase):
    GLIMMER = "unsloth/Muse-Glimmer-1.5-30B-GGUF:Q4_K_XL"

    def cfg(self, root: Path, ffmpeg: bool = True):
        bin_dir = root / "bin"
        bin_dir.mkdir()
        if ffmpeg:
            for b in ("ffmpeg", "ffprobe"):
                (bin_dir / b).write_text("")
        return sm.Config(
            src=root,
            dest=root / "farm",
            llama_gguf=str(root / "no-llama-gguf"),
            video_ffmpeg_dir=bin_dir,
        )

    def test_muse_glimmer_gets_its_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(Path(tmp))
            self.assertEqual(
                sm.model_overrides(self.GLIMMER, cfg),
                {**GLIMMER_KEYS, "video-ffmpeg-dir": str(cfg.video_ffmpeg_dir)},
            )

    def test_no_ffmpeg_dir_without_the_binaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(Path(tmp), ffmpeg=False)
            self.assertEqual(sm.model_overrides(self.GLIMMER, cfg), GLIMMER_KEYS)

    def test_other_models_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(Path(tmp))
            self.assertEqual(
                sm.model_overrides("unsloth/Qwen4-35B-A3B-GGUF:Q5_K_XL", cfg), {}
            )

    def test_wins_over_generic_rules(self):
        # The template rule gives "medium".
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
            model.write_bytes(
                gguf_bytes(
                    [
                        (
                            "tokenizer.chat_template",
                            8,
                            gguf_string("{{ reasoning_effort }}"),
                        )
                    ]
                )
            )
            cfg = self.cfg(root)
            m = sm.Sync(cfg)._finalise(self.GLIMMER, model.name, [model], hf=True)
        self.assertEqual(m.overrides["reasoning-effort"], "high")
        self.assertEqual(m.overrides["reasoning-budget"], "-1")
        self.assertNotIn("ctx-size", m.overrides)  # would lock the app's picker
        self.assertEqual(m.overrides["spec-draft-p-min"], "0.7")


class ContextSizeTest(unittest.TestCase):
    """Llama.app models: per-model ctx-size, else the app's pick, else [*]."""

    NAME = "org/chat:Q4_K_M"

    def sync(self, picks: dict | None, **overrides: str):
        """-> (the model's models.user.ini section, picks saved to the app)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefs = root / "prefs.plist"
            if picks is not None:
                prefs.write_bytes(plistlib.dumps({"selectedCtxTiers": picks}))
            cfg = sm.Config(
                src=root,
                llama_gguf=str(root / "no-llama-gguf"),
                app_user_ini=root / "models.user.ini",
                app_prefs=prefs,
            )
            router = root / "router.ini"
            router.write_text("[*]\nctx-size = 131072 ; default\n")
            sync = sm.Sync(cfg)
            sync.models = [
                sm.Model(
                    name=self.NAME,
                    kind=sm.ModelKind.NGRAM,
                    overrides={k.replace("_", "-"): v for k, v in overrides.items()},
                    hf=True,
                )
            ]
            with (
                mock.patch.object(sm.Config, "router_ini", router),
                mock.patch.object(sm.subprocess, "run") as run,
            ):
                sync._write_app_user_ini()
            section = sm.parse_ini(cfg.app_user_ini.read_text())[self.NAME]
            return section, [c.args[0][-4:] for c in run.call_args_list]

    def test_unpicked_model_gets_the_default_in_the_picker(self):
        for picks in ({"org/other:Q8_0": 65536}, {}, None):
            section, saved = self.sync(picks)
            self.assertNotIn("ctx-size", section)  # would lock the picker
            self.assertEqual(saved, [["-dict-add", self.NAME, "-int", "131072"]])

    def test_app_pick_is_kept(self):
        section, saved = self.sync({self.NAME: 65536})
        self.assertNotIn("ctx-size", section)
        self.assertEqual(saved, [])

    def test_model_override_wins(self):
        section, saved = self.sync({}, ctx_size="196608")
        self.assertEqual(section["ctx-size"], "196608")
        self.assertEqual(saved, [])

    def test_large_models_are_not_pinned(self):
        cfg = sm.Config()
        self.assertEqual(
            sm.size_overrides("big", cfg.ckpt_bytes + 1, cfg),
            {"ctx-checkpoints": cfg.ckpt_checkpoints},
        )

    def test_embedding_models_get_their_own_context(self):
        cases = {
            # name: (ctx-size, ubatch-size)
            "unsloth/bge-small-en-v1.5-GGUF:F16": ("0", "4096"),
            "embeddinggemma-2-UD-Q6_K_XL-no-mmproj": ("8192", "8192"),
            "Qwen3-Embedding-4B.i1-Q5_K_M": ("32768", "4096"),
        }
        probe = sm.ProbeResult(
            nextn=False,
            head=False,
            diffusion=False,
            embed=True,
            dflash=False,
            decision=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "embed.gguf"
            f.write_bytes(gguf_bytes([]))
            sync = sm.Sync(sm.Config(src=root, llama_gguf=str(root / "none")))
            for name, (ctx, ubatch) in cases.items():
                with (
                    self.subTest(name),
                    mock.patch.object(sync.prober, "probe", return_value=probe),
                ):
                    m = sync._finalise(name, f.name, [f])
                    self.assertEqual(m.kind, sm.ModelKind.NO_SPEC)
                    self.assertEqual(m.overrides["ctx-size"], ctx)
                    self.assertEqual(m.overrides["batch-size"], ubatch)
                    self.assertEqual(m.overrides["ubatch-size"], ubatch)


if __name__ == "__main__":
    unittest.main()
