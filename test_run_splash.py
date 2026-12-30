"""Run: python3 -m unittest test_run_splash"""

import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# The script's file name has a hyphen, so it cannot be imported by name.
_spec = importlib.util.spec_from_file_location(
    "run_splash", Path(__file__).with_name("run-splash.py")
)
assert _spec is not None and _spec.loader is not None
rs = importlib.util.module_from_spec(_spec)
sys.modules["run_splash"] = rs  # dataclasses resolve annotations through it
_spec.loader.exec_module(rs)


def write_gguf(path: Path, arch: str = "nemochonk") -> None:
    key, value = b"general.architecture", arch.encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key)) + key
        + struct.pack("<IQ", 8, len(value)) + value
    )  # fmt: skip


def write_mlx(root: Path, model_type: str, *, shards=("a", "b"), present=("a", "b")):
    root.mkdir(parents=True, exist_ok=True)
    config = {"model_type": model_type, "quantization": {"bits": 4}}
    (root / "config.json").write_text(json.dumps(config))
    weight_map = {s: f"{s}.safetensors" for s in shards}
    index = root / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    for name in present:
        (root / f"{name}.safetensors").write_bytes(b"1234")


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def snapshot(self, repo: str, commit: str = "c1") -> Path:
        folder = self.root / f"models--{repo.replace('/', '--')}"
        (folder / "refs").mkdir(parents=True, exist_ok=True)
        (folder / "refs/main").write_text(commit)
        return folder / "snapshots" / commit

    def hf_ids(self):
        return [m.id for m in rs.hf_models(self.root)]

    def test_variant_comes_from_the_folder_or_the_file_name(self):
        nemo = self.snapshot("unsloth/NemoChonk-Nano-GGUF")
        for part in (1, 2):
            write_gguf(
                nemo / f"UD-Q4_K_XL/NemoChonk-Nano-UD-Q4_K_XL-0000{part}-of-00002.gguf"
            )
        write_gguf(
            self.snapshot("unsloth/Muse-GGUF") / "Muse-UD-Q5_K_XL.gguf", "muse-glimmer"
        )
        self.assertEqual(
            self.hf_ids(),
            ["unsloth/Muse-GGUF:UD-Q5_K_XL", "unsloth/NemoChonk-Nano-GGUF:UD-Q4_K_XL"],
        )

    def test_companions_and_other_architectures_are_left_out(self):
        root = self.snapshot("a/Nemo-GGUF")
        write_gguf(root / "mmproj-BF16.gguf", "clip")
        write_gguf(root / "mtp-Nemo-Q8_0.gguf")  # carries the target's architecture
        write_gguf(root / "Nemo-Q8_0.gguf", "bert")
        self.assertEqual(self.hf_ids(), [])

    def test_partial_downloads_are_left_out(self):
        write_gguf(self.snapshot("a/Nemo-GGUF") / "Nemo-Q4-00001-of-00002.gguf")
        write_mlx(self.snapshot("a/Qwen-4bit"), "qwen4_moe", present=("a",))
        self.assertEqual(self.hf_ids(), [])

    def test_shared_ngram_table_completes_a_split(self):
        root = self.snapshot("a/Qwen4-GGUF")
        write_gguf(root / "Qwen4-Q4-00001-of-00002.gguf", "qwen4exp")
        write_gguf(root / "ngram/Qwen4-ngram-BF16.gguf", "qwen4exp")
        self.assertEqual(self.hf_ids(), ["a/Qwen4-GGUF:Q4"])

    def test_only_the_default_branch_snapshot_counts(self):
        write_gguf(self.snapshot("a/Nemo-GGUF", "old") / "Nemo-Q4.gguf")
        write_gguf(self.snapshot("a/Nemo-GGUF", "new") / "Nemo-Q6.gguf")
        self.assertEqual(self.hf_ids(), ["a/Nemo-GGUF:Q6"])

    def test_mlx_repo_has_no_variant(self):
        write_mlx(self.snapshot("a/Qwen-4bit"), "qwen4_moe")
        write_mlx(self.snapshot("a/Gemma-4bit"), "gemma4")
        [model] = rs.hf_models(self.root)
        self.assertEqual((model.id, model.size, model.args), ("a/Qwen-4bit", 8, ()))

    def test_lm_studio_models_are_served_from_their_path(self):
        repo = self.root / "unsloth/Qwen3.8-27B-GGUF"
        write_gguf(repo / "Qwen3.8-27B-Q5.gguf", "qwen35")
        write_gguf(repo / "mmproj-F16.gguf", "clip")
        write_mlx(self.root / "mlx/Muse-4bit", "muse_glimmer")
        mlx, gguf = rs.lm_studio_models(self.root)
        self.assertEqual(gguf.id, "unsloth/Qwen3.8-27B-GGUF:Q5")
        self.assertEqual(
            gguf.args,
            ("--model-dir", str(repo / "Qwen3.8-27B-Q5.gguf"),
             "--mmproj", str(repo / "mmproj-F16.gguf")),
        )  # fmt: skip
        self.assertEqual(mlx.args, ("--model-dir", str(self.root / "mlx/Muse-4bit")))


class CommandTest(unittest.TestCase):
    def test_context_default_env_and_extra_args(self):
        model = rs.Model("a/b:Q4", 1, "HF cache")
        base = ["splash", "serve", "--model", "a/b:Q4", "--max-context"]
        with mock.patch.dict(os.environ):
            os.environ.pop("SPLASH_CONTEXT", None)
            self.assertEqual(rs.command(model, []), [*base, "128K"])
            os.environ["SPLASH_CONTEXT"] = "64K"
            extra = ["--max-context", "32K"]
            self.assertEqual(rs.command(model, extra), [*base, "64K", *extra])


if __name__ == "__main__":
    unittest.main()
