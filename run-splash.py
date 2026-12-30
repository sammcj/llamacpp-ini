#!/usr/bin/env python3
"""Pick a downloaded model with fzf and serve it with splash.

Usage: ./run-splash.py [extra splash serve args, e.g. --port 8001]
Env:   SPLASH_CONTEXT          context limit (default 128K); --max-context also works
       HF_HUB_CACHE / HF_HOME  where the Hugging Face cache lives
       MODELS_SRC              LM Studio model tree (default ~/.lmstudio/models)

Lists GGUF and MLX models whose architecture splash serves. splash still has the
final say: it also checks model size and quant when it starts.
"""

import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# From splash 1.9.3: ARCHITECTURES in install/gguf.py, and the engine's config types.
GGUF_ARCHS = {
    "flint", "inkling2", "inkling2_loop", "muse-glimmer", "nemochonk",
    "qwen35", "qwen35moe", "qwen4exp",
}  # fmt: skip
MLX_TYPES = {
    "flint", "inkling2", "inkling2_loop", "mistral_large5", "muse_glimmer",
    "qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe",
}  # fmt: skip

SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")


@dataclass(frozen=True)
class Model:
    id: str
    size: int
    source: str
    args: tuple[str, ...] = ()  # beyond --model


def gguf_arch(path: Path) -> str | None:
    """general.architecture, which GGUF writers put first; None for anything else."""
    try:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.seek(24)  # version, tensor count, key count
            key = f.read(struct.unpack("<Q", f.read(8))[0])
            (kind,) = struct.unpack("<I", f.read(4))
            if key != b"general.architecture" or kind != 8:
                return None
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode()
    except (OSError, struct.error, UnicodeDecodeError):
        return None


def is_companion(path: Path) -> bool:
    """Projectors, draft heads and imatrix files, by splash's naming rules."""
    stem = path.stem.lower()
    return (
        "mmproj" in stem
        or stem.startswith(("mtp-", "dflash-", "imatrix"))
        or stem.endswith(("-imatrix", ".imatrix"))
    )


def variant(repo: str, stem: str) -> str:
    """The quant in a file name: what follows the words it shares with the repo name."""
    words = stem.split("-")
    base = re.sub(r"-gguf$", "", repo.lower()).split("-")
    shared = 0
    for word, expected in zip(words, base):
        if word.lower() != expected:
            break
        shared += 1
    return "-".join(words[max(shared, 1) :])


def gguf_models(root: Path, repo_id: str):
    """(model ID, first file, size) of each whole GGUF model in a repo directory."""
    groups: dict[tuple[Path, str, bool], list[Path]] = {}
    for path in sorted([*root.glob("*.gguf"), *root.glob("*/*.gguf")]):
        # exists() is false for a cache link whose blob is gone.
        if is_companion(path) or path.parent.name == "ngram" or not path.exists():
            continue
        split = SPLIT.search(path.stem)
        stem = SPLIT.sub("", path.stem)
        groups.setdefault((path.parent, stem, split is not None), []).append(path)

    for (folder, stem, _), files in groups.items():
        if split := SPLIT.search(files[0].stem):
            missing = int(split[2]) - len(files)
            # A split at the root can take its last part from the repo's ngram/ folder.
            shared_table = folder == root and any(root.glob("ngram/*.gguf"))
            if missing and not (missing == 1 and shared_table):
                continue
        if gguf_arch(files[0]) not in GGUF_ARCHS:
            continue
        name = folder.name if folder != root else variant(root_name(repo_id), stem)
        size = sum(f.stat().st_size for f in files)
        yield f"{repo_id}:{name}" if name else repo_id, files[0], size


def root_name(repo_id: str) -> str:
    return repo_id.split("/")[1]


def mlx_size(root: Path) -> int | None:
    """Weight bytes of a whole, servable MLX model directory, else None."""
    try:
        config = json.loads((root / "config.json").read_text())
        # Unquantised checkpoints are the original releases, not MLX conversions.
        if not (config.get("quantization") or config.get("quantization_config")):
            return None
        types = {
            config.get("model_type"),
            config.get("text_config", {}).get("model_type"),
        }
        if not {(t or "").removesuffix("_text") for t in types} & MLX_TYPES:
            return None
        index = root / "model.safetensors.index.json"
        if index.exists():
            names = set(json.loads(index.read_text())["weight_map"].values())
        else:
            names = {"model.safetensors"}
        return sum((root / name).stat().st_size for name in names)
    except (OSError, ValueError, KeyError, AttributeError):
        return None


def hf_models(cache: Path):
    for repo in sorted(cache.glob("models--*--*")):
        repo_id = repo.name.removeprefix("models--").replace("--", "/", 1)
        try:
            # splash serves the default branch, so other snapshots don't count.
            root = repo / "snapshots" / (repo / "refs/main").read_text().strip()
        except OSError:
            continue
        for model_id, _, size in gguf_models(root, repo_id):
            yield Model(model_id, size, "HF cache")
        if (size := mlx_size(root)) is not None:
            yield Model(repo_id, size, "HF cache")


def lm_studio_models(tree: Path):
    for root in sorted(p for p in tree.glob("*/*") if p.is_dir()):
        repo_id = f"{root.parent.name}/{root.name}"
        for model_id, path, size in gguf_models(root, repo_id):
            args = ["--model-dir", str(path)]
            folders = dict.fromkeys((path.parent, root))
            projectors = [p for d in folders for p in sorted(d.glob("*mmproj*.gguf"))]
            if projectors:
                args += ["--mmproj", str(projectors[0])]
            yield Model(model_id, size, "LM Studio", tuple(args))
        if (size := mlx_size(root)) is not None:
            yield Model(repo_id, size, "LM Studio", ("--model-dir", str(root)))


def pick(models: list[Model]) -> Model | None:
    width = max(len(m.id) for m in models)
    lines = [
        f"{i}\t{m.id:<{width}}  {m.size / 1e9:6.1f} GB  {m.source}"
        for i, m in enumerate(models)
    ]
    result = subprocess.run(
        ["fzf", "--delimiter=\t", "--with-nth=2", "--reverse", "--height=~50%",
         "--header=Enter to serve with splash, Esc to cancel"],
        input="\n".join(lines), stdout=subprocess.PIPE, text=True, check=False,
    )  # fmt: skip
    if result.returncode in (1, 130):  # no match, cancelled
        return None
    result.check_returncode()
    return models[int(result.stdout.split("\t")[0])]


def command(model: Model, extra: list[str]) -> list[str]:
    # extra goes last because splash takes the last value of a repeated flag.
    context = os.environ.get("SPLASH_CONTEXT") or "128K"
    return ["splash", "serve", "--model", model.id, *model.args,
            "--max-context", context, *extra]  # fmt: skip


def main() -> None:
    extra = sys.argv[1:]
    if extra and extra[0] in ("-h", "--help"):
        print(
            f"{(__doc__ or '').strip()}\n\nFor splash's own options: splash serve --help"
        )
        return
    for tool in ("splash", "fzf"):
        if not shutil.which(tool):
            sys.exit(f"error: {tool} not found on PATH")

    env, home = os.environ, Path.home()
    hf_home = Path(env.get("HF_HOME") or home / ".cache/huggingface")
    cache = Path(env.get("HF_HUB_CACHE") or hf_home / "hub")
    tree = Path(env.get("MODELS_SRC") or home / ".lmstudio/models")
    models = [*hf_models(cache), *lm_studio_models(tree)]
    if not models:
        sys.exit(f"error: no models splash can serve in {cache} or {tree}")

    model = pick(sorted(models, key=lambda m: m.id.lower()))
    if model is None:
        return
    argv = command(model, extra)
    print(f"+ {shlex.join(argv)}", flush=True)
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
