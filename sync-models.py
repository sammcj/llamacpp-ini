#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["jinja2>=3.1.6"]
# ///
"""Prepare ~/.lmstudio/models for `llama-server --models-dir` + wire up MTP.

Three things llama-server's own scanner cannot do:

1. It reads only the TOP level of --models-dir (loose *.gguf = one model, each
   immediate sub-dir = one multi-file model). LM Studio nests as
   <publisher>/<repo>/<file>.gguf, so we flatten that into a symlink farm.
   Every quant becomes its own model, named after its GGUF file (sharded models
   after their dir) - never after the containing folder, however few siblings
   it has: the web UI keys favourites on the name, so a folder-derived name
   would silently rename, and unfavourite, a model the moment a second quant
   landed beside it.

2. It does no MTP discovery. We probe each GGUF with llama-gguf and classify it
   (see ModelKind / KIND_SPEC below), which every model needs: the base preset
   turns speculation on globally, and that aborts the load of anything with no
   MTP unless we write it a spec-type of its own.

3. It cannot tell a runnable model from a file that merely looks like one.
   Kept out of the farm entirely:
     - MTP head stubs  - nextn tensors but only a handful of blocks; a head is
                         a draft for some other model, not a model
     - DFlash drafts   - arch = dflash. A DSpark draft (dflash.dspark.* keys)
                         is paired to its target by name, like an MTP head;
                         other DFlash variants are wired by hand in the base
                         ini via spec-type = draft-dflash (example in samm-mbp.ini).
                         Llama.app pairs drafts for its own models; those keep
                         draft-dflash
     - diffusion archs - cannot load in llama-server at all; listed in
                         .generated/diffusion-models.tsv for llama-diffusion-cli

Output is .generated/router.ini: the per-host base preset (<hostname>.ini) with
one generated section per model appended. When ~/.config/llama exists, the same
sections (with [*] folded in) also go to Llama.app's models.user.ini. Nothing is copied, only symlinked;
re-run whenever models change.

Llama.app's own Hugging Face cache models (the sections of its generated
models.ini) get the same per-model treatment in models.user.ini, under the
app's section names, so they pick up the same overrides as the farm. They are
left out of router.ini: the router only serves the farm.

Engram (Qwen4) models ship their lookup table as tensor per_layer_token_embd,
alone in the last shard. llama.cpp always loads it; by default it reads rows
on demand from disk (lazy-mode auto, for any tensor > 4 GiB). Under
engram_resident_gb we write lazy-mode = off to keep it in memory instead.

Templates that read reasoning_effort (Qwen 3.8, Qwen4, gpt-oss, ...) get a
default effort level instead of the base preset's thinking token budget:
"medium" where the template accepts it, else "high" (see template_effort.py).
Their reasoning-budget becomes effort_reasoning_budget, unlimited by default.

Tunables: paths and size thresholds in Config, each overridable by the env var
in its metadata or the matching CLI flag (CLI > env > default). The override
values those thresholds select are in the helpers just below Config.
"""

from __future__ import annotations

import argparse
import os
import plistlib
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from enum import Enum, auto
from pathlib import Path

from template_effort import gguf_chat_template, model_effort

GB = 1024**3
SCRIPT_DIR = Path(__file__).resolve().parent
PROG = Path(__file__).name


# --------------------------------------------------------------------------
# Configuration - the single source of truth for every tunable.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """Every tunable for this script, with its default. This is the only place
    to change behaviour; there are no magic numbers elsewhere (the size tiers in
    SIZE_TIERS read their values from here).

    Runtime/server defaults - ctx-size, KV quant, temp, spec-type - are NOT here;
    they live in the base preset this script extends (the per-host <hostname>.ini,
    default samm-mbp.ini; see the base_ini property). Config controls
    the sync itself and the per-model overrides it writes on top of that base.

    Fields built with field(..., metadata={"env": ...}) can also be overridden by
    that env var or its matching CLI flag; precedence is CLI > env > the default
    shown here. Plain fields (no metadata) are edit-in-place defaults.
    """

    # --- Where things live (env: MODELS_SRC / MODELS_DIR / LLAMA_GGUF) --------
    src: Path = field(
        default=Path.home() / ".lmstudio" / "models",
        metadata={"env": "MODELS_SRC", "conv": Path},
    )
    dest: Path = field(
        default=SCRIPT_DIR / "models", metadata={"env": "MODELS_DIR", "conv": Path}
    )
    llama_gguf: str = field(
        default="llama-gguf", metadata={"env": "LLAMA_GGUF", "conv": str}
    )

    # --- MTP / architecture detection ----------------------------------------
    head_max_blocks: int = (
        8  # nextn tensors + <= this many distinct blocks == head stub, not a model
    )
    probe_timeout: int = 120  # seconds per llama-gguf probe (it reads headers only)
    diffusion_arch: tuple[str, ...] = (
        "diffusion",
        "dream",
        "llada",
    )  # only llama-diffusion-cli runs these
    # PrismML ternary quants: only their llama.cpp fork loads these (and the official
    # llama-gguf aborts on them), so they run via run-llama-server.sh --bonsai.
    fork_only_quant: str = r"(?i)[._-]P(?:T?Q)[0-9]+_[0-9]+\.gguf$"
    cache_version: int = 10  # probe-cache schema; bump to invalidate old caches

    # --- Size-tier thresholds, in GB (env: SIZE_SMALL_KV_GB / SIZE_CKPT_GB) ---
    # They stack: a model can match more than one tier. See SIZE_TIERS for wiring.
    small_kv_gb: int = field(
        default=40, metadata={"env": "SIZE_SMALL_KV_GB", "conv": int}
    )  # under this: upgrade KV cache
    ckpt_gb: int = field(
        default=80, metadata={"env": "SIZE_CKPT_GB", "conv": int}
    )  # over this: fewer ctx-checkpoints

    # --- What each size tier writes (the override values themselves) ----------
    small_kv_qwen: str = (
        "bf16"  # KV cache type for Qwen under small_kv_gb (Qwen handles bf16 well)
    )
    small_kv_other: str = "f16"  # KV cache type for every other model under small_kv_gb
    ckpt_checkpoints: str = "32"  # ctx-checkpoints for models over ckpt_gb

    # --- Chat template fixes for Qwen 3.5+ (env: QWEN_CHAT_TEMPLATE for 3.x,
    # QWEN4_CHAT_TEMPLATE for 4.x) ---------------------------------------------
    # The templates shipped inside Qwen 3.5+ GGUFs are broken (tool calls and
    # thinking blocks); point those models at the corrected jinja instead.
    qwen_template: Path = field(
        default=Path.home()
        / "git"
        / "Qwen-Fixed-Chat-Templates"
        / "qwen3"
        / "chat_template.jinja",
        metadata={"env": "QWEN_CHAT_TEMPLATE", "conv": Path},
    )
    # Qwen4's own template renders the same prompt but fails requests: it raises
    # on effort "medium" and "max", and on enable_thinking=false while any other
    # effort is set, which the reasoning-effort written below always does.
    qwen4_template: Path = field(
        default=Path.home()
        / "git"
        / "Qwen-Fixed-Chat-Templates"
        / "qwen4"
        / "chat_template.jinja",
        metadata={"env": "QWEN4_CHAT_TEMPLATE", "conv": Path},
    )
    qwen_template_min: tuple[int, int] = (3, 5)  # lowest Qwen version that gets one
    # Where the 4.x file takes over: Qwen4 renders tool results as their own
    # <|im_start|>tool turn, the 3.x fix in the old <tool_response> shape.
    qwen4_template_min: tuple[int, int] = (4, 0)
    # First version neither file may reach: each family changed the wire format.
    qwen_template_max: tuple[int, int] = (5, 0)

    # --- Chat template for NemoChonk (env: NEMOCHONK_CHAT_TEMPLATE) -----------
    # AtomicChat's NemoChonk GGUFs embed a stripped template with no [THINK] or
    # tool-call markup: llama-server drops the [THINK] token, reasoning lands in
    # content and tools are ignored. Those get llama.cpp's own template, from
    # the worktree that builds the served binary (see update-mtp-build.sh).
    nemochonk_template: Path = field(
        default=Path.home()
        / "git"
        / "llama.cpp-pr27836"
        / "models"
        / "templates"
        / "mistralai-NemoChonk.jinja",
        metadata={"env": "NEMOCHONK_CHAT_TEMPLATE", "conv": Path},
    )

    # --- ffmpeg for video input (env: VIDEO_FFMPEG_DIR) ------------------------
    # llama.cpp runs ffmpeg / ffprobe from PATH for video input. Llama.app,
    # started from Finder, gets launchd's PATH, which has no Homebrew. Models
    # in model_overrides get this dir when it holds both binaries.
    video_ffmpeg_dir: Path = field(
        default=Path("/opt/homebrew/bin"),
        metadata={"env": "VIDEO_FFMPEG_DIR", "conv": Path},
    )

    # --- Engram residency (env: ENGRAM_RESIDENT_GB) ----------------------------
    # Engram models whose weights (table included) are under this get
    # lazy-mode = off: the table stays in memory rather than being read from
    # disk per token. Qwen4-35B-A3B UD-Q5_K_XL (41 GB, 15 GB Q5_1 table), M5 Max:
    # pp2048 2225 vs 2166 t/s, tg128 85.7 vs 82.3 (lazy auto). Above it, memory
    # is tight enough that the 11-41 GB table is better left on disk.
    engram_resident_gb: int = field(
        default=80, metadata={"env": "ENGRAM_RESIDENT_GB", "conv": int}
    )

    # --- Reasoning effort (env: EFFORT_REASONING_BUDGET) -----------------------
    # reasoning-budget for models whose template takes an effort level: the
    # level bounds thinking instead. -1 is unlimited. Kept reasoning is echoed
    # back every turn, so a long trace stays in all later requests; a large cap
    # (e.g. 32768) is the fallback if agent sessions fill context too fast.
    effort_reasoning_budget: int = field(
        default=-1, metadata={"env": "EFFORT_REASONING_BUDGET", "conv": int}
    )

    # --- Llama.app (env: LLAMA_APP_USER_INI) -----------------------------------
    # The menu bar app runs its own router from a models.ini it regenerates, and
    # merges this user file into it. Written only when its directory exists
    # (the app creates it on first launch).
    app_user_ini: Path = field(
        default=Path.home() / ".config" / "llama" / "models.user.ini",
        metadata={"env": "LLAMA_APP_USER_INI", "conv": Path},
    )
    # The app's generated config, one section per Hugging Face cache model.
    # Read only, for its section names and model paths.
    app_models_ini: Path = field(
        default=Path.home()
        / "Library"
        / "Application Support"
        / "Llama"
        / "models.ini",
        metadata={"env": "LLAMA_APP_MODELS_INI", "conv": Path},
    )
    # The app's preferences: the context picker's choices. The sync adds the [*]
    # ctx-size for models without one and leaves the rest alone.
    app_prefs: Path = field(
        default=Path.home() / "Library" / "Preferences" / "app.llama.Llama.plist",
        metadata={"env": "LLAMA_APP_PREFS", "conv": Path},
    )

    @property
    def small_kv_bytes(self) -> int:
        return self.small_kv_gb * GB

    @property
    def ckpt_bytes(self) -> int:
        return self.ckpt_gb * GB

    @property
    def engram_resident_bytes(self) -> int:
        return self.engram_resident_gb * GB

    @property
    def gen_dir(self) -> Path:
        return SCRIPT_DIR / ".generated"

    @property
    def base_ini(self) -> Path:
        """Base preset to extend: LLAMA_BASE_INI, else <hostname>.ini, else the
        M5 Max preset. Lets one repo serve hosts with different RAM budgets."""
        env = os.environ.get("LLAMA_BASE_INI")
        if env:
            return Path(env)
        host_ini = SCRIPT_DIR / f"{socket.gethostname().split('.')[0]}.ini"
        return host_ini if host_ini.exists() else SCRIPT_DIR / "samm-mbp.ini"

    @property
    def router_ini(self) -> Path:
        return self.gen_dir / "router.ini"

    @property
    def diffusion_tsv(self) -> Path:
        return self.gen_dir / "diffusion-models.tsv"

    @property
    def cache_path(self) -> Path:
        return self.gen_dir / f"probe-cache-v{self.cache_version}.tsv"

    def __post_init__(self) -> None:
        if not self.small_kv_gb < self.ckpt_gb:
            raise ValueError("size tiers must be ordered: small_kv < ckpt")
        # os.symlink stores its target verbatim and the kernel resolves a
        # relative one against the link's directory, not our cwd - a relative
        # --src would build a farm of dangling links. abspath, not resolve, so a
        # symlinked source tree keeps the path the user recognises.
        for name in (
            "src",
            "dest",
            "qwen_template",
            "qwen4_template",
            "nemochonk_template",
            "video_ffmpeg_dir",
            "app_user_ini",
            "app_models_ini",
            "app_prefs",
        ):
            object.__setattr__(self, name, Path(os.path.abspath(getattr(self, name))))

    @classmethod
    def load(cls, **cli_overrides) -> Config:
        """Build a Config with precedence CLI arg > env var > field default."""
        values: dict = {}
        for f in fields(cls):
            if cli_overrides.get(f.name) is not None:
                values[f.name] = cli_overrides[f.name]
                continue
            env = f.metadata.get("env")
            if env and env in os.environ:
                conv = f.metadata.get("conv", str)
                values[f.name] = conv(os.environ[env])
        return cls(**values)


# --------------------------------------------------------------------------
# MTP classification -> the spec-type each kind needs. Lives here with the rest
# of the per-model policy, not in the writer, which only formats what it is
# given. EMBEDDED_MTP is absent on purpose: it inherits [*] spec-type.
# --------------------------------------------------------------------------
class ModelKind(Enum):
    EMBEDDED_MTP = auto()  # nextn in the model (Qwen): self-drafts, inherits [*]
    PAIRED = auto()  # no nextn, separate head exists (Gemma 4): spec-draft-model
    DSPARK = auto()  # no MTP, DSpark draft exists (Inkling): spec-draft-model
    DFLASH = auto()  # no MTP, Llama.app paired a DFlash-family draft: spec-draft-model
    NGRAM = auto()  # no MTP at all: model-free ngram speculation fallback
    NO_SPEC = auto()  # embedding model; speculation is meaningless
    DECISION = auto()  # System One decision model (<arch>.decision.type): no generation


KIND_SPEC: dict[ModelKind, str] = {
    # Re-stated (not inherited) so the pairing is readable in one section.
    ModelKind.PAIRED: "draft-mtp",
    ModelKind.DSPARK: "draft-dspark",
    # draft-dflash runs every DFlash-family draft (DFlash, DFlash2, DSpark,
    # LiliCorr), taking the variant from the draft GGUF.
    ModelKind.DFLASH: "draft-dflash",
    # Replaces the inherited draft-mtp, which would abort the load. No draft
    # model needed - it drafts from recent-context n-grams.
    ModelKind.NGRAM: "ngram-mod",
    # Speculation is meaningless for an embedding model.
    ModelKind.NO_SPEC: "none",
    ModelKind.DECISION: "none",
}

# Decision models (served on /v1/systemone) read the whole prompt in one ubatch,
# so ubatch-size caps the prompt: at the 512 default a 2.5K-token state fails
# with "input is too large". 16K measured on GLiDE-27B Q4_K_M: 2456-token state
# in 3.4 s, 12 GB footprint beyond the weights. One slot: a 4-question request
# on a 2.5K state took 17.5 s at -np 1 vs 24.0 (np 4) and 22.8 (np 8), same
# answers - questions are full non-causal passes, so packing them into one
# ubatch only adds cross-sequence attention work. With one slot, ctx-size only
# needs one full prompt. f16 KV beat q8_0 (22.9 s); -fa off fails to create
# the context at this ubatch. cache-ram = 0 restores llama-server's
# decision-model default (states rarely repeat), which the explicit [*]
# cache-ram would otherwise override.
DECISION_UBATCH = 16384
DECISION_OVERRIDES: dict[str, str] = {
    "batch-size": str(DECISION_UBATCH),
    "ubatch-size": str(DECISION_UBATCH),
    "ctx-size": str(DECISION_UBATCH),
    "parallel": "1",
    "cache-type-k": "f16",
    "cache-type-v": "f16",
    "cache-ram": "0",
}

# The [*] chat default fits no embedding model. 0 = the context length in the GGUF.
# EmbeddingGemma and bge must read an input in one ubatch, so ubatch-size (512 by
# default) caps it, and batch-size (default 2048) caps ubatch-size. All three keys
# are set because Llama.app copies ctx-size, even 0, into the two batch sizes.
EMBED_OVERRIDES: dict[str, str] = {
    "ctx-size": "0",
    "batch-size": "4096",
    "ubatch-size": "4096",
}
# Models whose GGUF overstates the model card's context (256K and 40K).
EMBED_MODEL_OVERRIDES: dict[str, dict[str, str]] = {
    "embeddinggemma-2": {
        "ctx-size": "8192",
        "batch-size": "8192",
        "ubatch-size": "8192",
    },
    "qwen3-embedding": {"ctx-size": "32768"},
}


def embed_overrides(name: str) -> dict[str, str]:
    out = dict(EMBED_OVERRIDES)
    for key, values in EMBED_MODEL_OVERRIDES.items():
        if key in name.lower():
            out.update(values)
    return out


# --------------------------------------------------------------------------
# Size tiers as data: predicate -> ini overrides. Later tiers win on key clash.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SizeTier:
    name: str
    applies: Callable[[int, Config], bool]  # (weight_bytes, cfg) -> in this tier?
    make: Callable[[str, Config], dict[str, str]]  # (model_name, cfg) -> ini keys


def _kv_override(name: str, cfg: Config) -> dict[str, str]:
    kv = cfg.small_kv_qwen if "qwen" in name.lower() else cfg.small_kv_other
    return {"cache-type-k": kv, "cache-type-v": kv}


SIZE_TIERS: list[SizeTier] = [
    SizeTier("small-kv", lambda b, c: b < c.small_kv_bytes, _kv_override),
    SizeTier(
        "ckpt",
        lambda b, c: b > c.ckpt_bytes,
        lambda _n, c: {"ctx-checkpoints": c.ckpt_checkpoints},
    ),
]


def size_overrides(name: str, weight_bytes: int, cfg: Config) -> dict[str, str]:
    out: dict[str, str] = {}
    for tier in SIZE_TIERS:
        if tier.applies(weight_bytes, cfg):
            out.update(tier.make(name, cfg))
    return out


# --------------------------------------------------------------------------
# Chat-template override: Qwen 3.5 and newer ship broken in-GGUF templates.
# --------------------------------------------------------------------------
# Matches Qwen3.5, qwen-3.6, Qwen_Qwen3.8, ThinkingCap-Qwen3.6-27B, ... The
# version is optional-minor so a bare "Qwen4" reads as 4.0 (still newer).
QWEN_VERSION_RE = re.compile(r"(?i)qwen[._-]?(\d+)(?:\.(\d+))?")


def qwen_version(name: str) -> tuple[int, int] | None:
    """Highest Qwen version in a model name, or None if it names no Qwen.

    Highest, not first: "Qwen2.5-coder-distill-Qwen3.6" is a 3.6 model, and a
    publisher prefix ("Qwen_Qwen3.6-27B") repeats the vendor token harmlessly.
    """
    versions = [
        (int(maj), int(minor or 0)) for maj, minor in QWEN_VERSION_RE.findall(name)
    ]
    return max(versions) if versions else None


# Lowest Qwen version that gets the measured 3.8 draft/sampler tuning below.
QWEN_TUNED_MIN = (3, 8)


def template_overrides(name: str, cfg: Config) -> dict[str, str]:
    ver = qwen_version(name)
    if ver is None or not cfg.qwen_template_min <= ver < cfg.qwen_template_max:
        return {}
    qwen4 = ver >= cfg.qwen4_template_min
    return {
        "chat-template-file": str(cfg.qwen4_template if qwen4 else cfg.qwen_template)
    }


def nemochonk_template_overrides(
    name: str, files: list[Path], cfg: Config
) -> dict[str, str]:
    """llama.cpp's NemoChonk template for a NemoChonk model whose embedded
    template has no [THINK] markup; one that has it keeps its own. Nothing if
    the file is missing: a chat-template-file that does not exist aborts the load."""
    if "nemochonk" not in name.lower():
        return {}
    embedded = next(
        (t for f in sorted(files) if (t := gguf_chat_template(f)) is not None), None
    )
    if embedded is not None and "[THINK]" in embedded:
        return {}
    if not cfg.nemochonk_template.is_file():
        print(
            f"warning: '{name}' embeds no reasoning markup and "
            f"'{cfg.nemochonk_template}' is missing; its reasoning stays in content.",
            file=sys.stderr,
        )
        return {}
    return {"chat-template-file": str(cfg.nemochonk_template)}


def model_overrides(name: str, cfg: Config) -> dict[str, str]:
    """Per-model keys beyond the generic rules. Applied after them (template
    effort included), so they win.

    Muse Glimmer 1.5:
    - reasoning-effort high, image-max-tokens 4096: Meta's GETTING_STARTED.md
      and Unsloth's guide. Effort high or xhigh for coding and agents (the
      template defaults to xhigh, Meta benchmarks at xhigh); images up to 4096
      tokens where llama.cpp caps them at 1024.
    - spec-draft-p-min 0.7: ends a DFlash draft at the first token the drafter
      is under 70% sure of. Against p-min 0 over two prompts on the M5 Max:
      70% fewer drafted tokens, tokens per verify step no lower (3.01 vs 2.91,
      2.78 vs 2.34). t/s split one prompt each way under other load (34.6 vs
      39.7, 33.9 vs 22.3), so speed is unmeasured; retest on an idle machine.
    - video-ffmpeg-dir: see Config.video_ffmpeg_dir.
    Meta also gives spec-draft-n-max 15 for its DFlash-2 drafter. On the M5 Max
    it lost to Llama.app's 7 (same prompt: 23.2 vs 34.1 t/s, 409 vs 400 tokens
    accepted for twice the drafted tokens), so the app's value stands."""
    if "muse-glimmer" not in name.lower():
        return {}
    out = {
        "reasoning-effort": "high",
        "image-max-tokens": "4096",
        "spec-draft-p-min": "0.7",
    }
    d = cfg.video_ffmpeg_dir
    if (d / "ffmpeg").is_file() and (d / "ffprobe").is_file():
        out["video-ffmpeg-dir"] = str(d)
    return out


def mtp_draft_overrides(name: str) -> dict[str, str]:
    """Draft tuning for embedded-MTP Qwen 3.8 models (caller checks the kind).
    Measured on Qwen3.8-27B UD-Q6_K_L (M5 Max, ~450-token prompt): n-max 4 with
    GPU-side draft sampling 37.9 t/s vs 36.7 at the inherited n-max 3; 5 and 6
    were slower (rejected deep drafts waste the verify batch). Plain decode is
    ~19-20 t/s; a DFlash2 draft measured 34.1 t/s on the same model, so
    embedded MTP stays the default. The Flash-Next graft is unaffected: it is
    not farm-scanned and keeps its own section (single-layer head, best at 6).

    Gated >= 3.8, like the chat-template fix: an exact == would drop the tuning
    silently the day a 3.9 lands. Re-measure when one does.

    Qwen4 gets n-max 2: Unsloth measured depth 2 fastest on an M5 Max with the
    built-in head (code 1.40x vs 1.33x at depth 1), depth 3 and 4 slower."""
    ver = qwen_version(name)
    if ver is None or ver < QWEN_TUNED_MIN:
        return {}
    n_max = "2" if ver >= (4, 0) else "4"
    return {"spec-draft-n-max": n_max, "spec-draft-backend-sampling": "1"}


def sampler_overrides(name: str) -> dict[str, str]:
    """Qwen 3.8 recommended sampling: temp 1.0, top-p 0.95, top-k 20, min-p 0.0,
    presence/repeat penalties off. Only the values that differ from llama-server
    defaults (temp 0.8, top-k 40, min-p 0.05) or the base [*] (temp 0.6) are
    written; top-p 0.95 and zero penalties are already the server defaults.
    Gated >= 3.8 for the reason in mtp_draft_overrides.

    NemoChonk (Mistral 5 Nano / Flash): the model card gives temperature 1.0,
    top_p 1.0 and min_p 0.005. It names no top-k, and vLLM's default has none, so
    top-k 0 turns off llama-server's default of 40."""
    if "nemochonk" in name.lower():
        return {"temp": "1.0", "top-p": "1.0", "min-p": "0.005", "top-k": "0"}
    ver = qwen_version(name)
    if ver is None or ver < QWEN_TUNED_MIN:
        return {}
    return {"temp": "1.0", "top-k": "20", "min-p": "0.0"}


# --------------------------------------------------------------------------
# GGUF probing (cached by path|size:mtime, TSV-compatible with the bash cache).
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ProbeResult:
    nextn: bool  # has nextn tensors (embedded MTP or a head stub)
    head: bool  # nextn tensors + few blocks -> a standalone MTP head, not a model
    diffusion: bool  # arch only runs under llama-diffusion-cli
    embed: bool  # carries <arch>.pooling_type -> an embedding model
    dflash: bool  # arch = dflash -> a speculative draft, not a runnable model
    decision: bool  # carries <arch>.decision.type -> a /v1/systemone decision model
    dspark: bool = False  # dflash arch + dflash.dspark.* keys -> a DSpark draft
    dspark_conf: bool = False  # DSpark draft with a confidence head (conf_proj)
    dspark_foreign: bool = False  # DSpark keys, but a head llama.cpp cannot load
    engram: bool = False  # carries per_layer_token_embd (Qwen4 engram table)
    ok: bool = True  # False = never probed; every flag above is "unknown", not "no"


class Prober:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.have_gguf = shutil.which(cfg.llama_gguf) is not None
        if not self.have_gguf:
            print(
                f"warning: '{cfg.llama_gguf}' not found; MTP detection disabled.",
                file=sys.stderr,
            )
        self.cache: dict[str, str] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cfg.cache_path.exists():
            for line in self.cfg.cache_path.read_text().splitlines():
                if "\t" in line:
                    k, v = line.split("\t", 1)
                    self.cache[k] = v

    def probe(self, f: Path) -> ProbeResult:
        st = f.stat()
        key = f"{f}|{st.st_size}:{int(st.st_mtime)}"
        val = self.cache.get(key)
        if val is None:
            val = self._probe_raw(f)
            if val is None:
                # Never cache an unprobed result: the key is path|size:mtime, so
                # installing llama-gguf or clearing a transient failure does not
                # change it - the misclassification would outlive its cause.
                return ProbeResult(
                    nextn=False,
                    head=False,
                    diffusion=False,
                    embed=False,
                    dflash=False,
                    decision=False,
                    ok=False,
                )
            self.cache[key] = val
        cnt, blk, dif, emb, dfl, dec, dsp, eng = self._parse(val)
        nextn = cnt > 0
        return ProbeResult(
            nextn=nextn,
            head=nextn and blk <= self.cfg.head_max_blocks,
            diffusion=dif > 0,
            embed=emb > 0,
            dflash=dfl > 0,
            decision=dec > 0,
            dspark=dsp in (1, 2),
            dspark_conf=dsp == 2,
            dspark_foreign=dsp == 3,
            engram=eng > 0,
        )

    def _probe_raw(self, f: Path) -> str | None:
        """Classification counters for f, or None if it could not be probed."""
        if not self.have_gguf:
            return None
        out = self._run_gguf(f)
        if out is None:
            return None
        cnt = sum(1 for ln in out.splitlines() if re.search(r"name = .*nextn", ln))
        # Distinct blocks, not the highest index: a head extracted without
        # renumbering keeps its layer index (the Qwen3.8-27B head is blk.64 alone).
        blk = len(set(re.findall(r"blk\.(\d+)\.", out)))
        am = re.search(r"[a-z0-9_-]+\.block_count", out)
        arch = am.group(0)[: -len(".block_count")] if am else ""
        dif = 1 if arch.startswith(self.cfg.diffusion_arch) else 0
        dfl = 1 if arch == "dflash" else 0
        emb = 1 if any(".pooling_type" in ln for ln in out.splitlines()) else 0
        dec = 1 if any(".decision.type" in ln for ln in out.splitlines()) else 0
        # 0 = not DSpark, 1 = DSpark, 2 = DSpark with a confidence head,
        # 3 = DSpark whose Markov head llama.cpp cannot load. Heads are read off
        # their tensors: llama-gguf prints key names, not values, so
        # dflash.has_confidence_head itself is unreadable here. llama.cpp
        # requires markov_w2; Unsloth's fork-only drafts (Inkling 2 Mini) ship
        # a different head without it and abort the target's load.
        dsp = 0
        if dfl and ".dspark." in out:
            if not re.search(r"name = markov_w2\.", out):
                dsp = 3
            elif re.search(r"name = conf_proj\.", out):
                dsp = 2
            else:
                dsp = 1
        # A shard holding only per_layer_token_embd, as llama.cpp's loader
        # recognises it: Gemma E-series carry the same tensor beside the rest
        # of their weights, and are not engram models.
        eng = (
            1
            if re.search(r"n_tensors: 1\n", out)
            and re.search(r"name = per_layer_token_embd\.", out)
            else 0
        )
        return f"{cnt}:{blk}:{dif}:{emb}:{dfl}:{dec}:{dsp}:{eng}"

    def _run_gguf(self, f: Path) -> str | None:
        """llama-gguf's dump for f, or None if it did not run cleanly.

        The returncode matters: llama-gguf aborts (134) on a malformed file
        after printing part of its output, and that partial dump parses as a
        plausible model - no nextn, no arch - so a head would look servable."""
        try:
            r = subprocess.run(
                [self.cfg.llama_gguf, str(f), "r", "n"],
                capture_output=True,
                text=True,
                timeout=self.cfg.probe_timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"warning: probe of '{f}' failed: {e}", file=sys.stderr)
            return None
        if r.returncode != 0:
            print(
                f"warning: probe of '{f}' failed: {self.cfg.llama_gguf} exited "
                f"{r.returncode}; treating it as unclassified.",
                file=sys.stderr,
            )
            return None
        return r.stdout or ""

    @staticmethod
    def _parse(val: str) -> tuple[int, int, int, int, int, int, int, int]:
        # Pad older short cache entries with zeros; treat any garbage as 0
        # (a corrupt cache degrades to "unknown", it never crashes the run).
        def to_int(x: str) -> int:
            try:
                return int(x)
            except ValueError:
                return 0

        p = [to_int(x) for x in (val.split(":") + ["0"] * 8)[:8]]
        return (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7])

    def save_cache(self) -> None:
        lines = [f"{k}\t{v}" for k, v in sorted(self.cache.items())]
        self.cfg.cache_path.write_text("".join(f"{ln}\n" for ln in lines))


# --------------------------------------------------------------------------
# Model records. spec-draft-model only exists for PAIRED, DSPARK and DFLASH, so it
# hangs off the record, not a side table.
# --------------------------------------------------------------------------
@dataclass
class Model:
    name: str
    kind: ModelKind
    tags: list[str] = field(default_factory=list)
    draft_model: Path | None = None
    overrides: dict[str, str] = field(default_factory=dict)
    hf: bool = False  # a Llama.app Hugging Face cache model, not in the farm


# --------------------------------------------------------------------------
# Pure filename helpers.
# --------------------------------------------------------------------------
def extract_quant(basename: str) -> str:
    """Quant label (Q6_K, UD-Q5_K_XL, IQ4_NL, BF16) or "" if the name encodes none.

    GGUF's general.file_type would be more authoritative, but llama-gguf prints
    key names only, not their values.
    """
    b = basename[:-5] if basename.endswith(".gguf") else basename
    matches = re.findall(r"(?i)(?:UD-)?(?:IQ|Q)[0-9]+(?:_[0-9A-Za-z]+)*", b)
    q = matches[-1] if matches else ""
    if not q:
        matches = re.findall(r"(?i)BF16|F16|F32|MXFP4", b)
        q = matches[-1] if matches else ""
    return q.upper()


def normalise(name: str) -> str:
    """A base-model identity key for pairing heads to models: lowercased, with
    quant / shard / format / variant tokens stripped. E.g. both
    "gemma-4-31B-it-MTP-Q8_0" and "gemma-4-31B-it-qat-UD-Q4_K_XL" -> gemma-4-31b-it.

    The quant pattern covers IQ as well as Q: without the optional i, an
    IQ-quantised file keeps its quant tokens (gemma-4-31b-it-iq4-xs), matches no
    base identity, and silently falls back to ngram instead of pairing.
    """
    s = (name[:-5] if name.endswith(".gguf") else name).lower()
    s = re.sub(r"-[0-9]+-of-[0-9]+", "", s)
    s = re.sub(r"[._-]i?q[0-9]+(_[0-9a-z]+)*", "", s)
    s = re.sub(
        r"[._-](ud|k_xl|k_m|k_s|k_l|f16|bf16|fp16|f32|mxfp4_moe|mxfp4|i1|imatrix)",
        "",
        s,
    )
    s = s.replace("_", "-")
    tokens = [
        t for t in s.split("-") if t and t not in ("mtp", "dspark", "qat", "gguf")
    ]
    return "-".join(tokens)


def is_quant_label(name: str) -> bool:
    """True for a dir named only for its quant (unsloth's <repo>/UD-Q5_K_XL/)."""
    return extract_quant(name) == name.upper()


def sharded_name(d: Path, first_shard: Path) -> str:
    """A sharded model takes its dir's name, unless the dir is only a quant
    label: then the shard file's, minus -00001-of-0000N, which names the model."""
    if not is_quant_label(d.name):
        return d.name
    return re.sub(r"-[0-9]+-of-[0-9]+$", "", first_shard.stem)


def shard_set(first: Path) -> list[Path]:
    """Every present shard of the split model first belongs to, else [first]."""
    m = re.match(r"(.*)-[0-9]{5}-of-([0-9]{5})\.gguf$", first.name)
    if not m:
        return [first]
    stem, count = m.group(1), m.group(2)
    shards = (
        first.with_name(f"{stem}-{i:05d}-of-{count}.gguf")
        for i in range(1, int(count) + 1)
    )
    return [s for s in shards if s.is_file()]


def force_symlink(src: Path, dst: Path) -> None:
    """ln -sfn: replace an existing link/file at dst, never deref a dir link."""
    if dst.is_symlink() or dst.exists():
        if dst.is_dir() and not dst.is_symlink():
            raise IsADirectoryError(f"refusing to replace real directory: {dst}")
        dst.unlink()
    os.symlink(src, dst)


def only_symlinks(d: Path) -> bool:
    """True if every entry under d (recursively) is a symlink - i.e. a directory
    we generated. A real file or nested real dir makes it False.
    """
    for root, dirs, files in os.walk(d):  # followlinks=False: don't recurse links
        for entry in (*dirs, *files):
            if not (Path(root) / entry).is_symlink():
                return False
    return True


def iter_ggufs(src: Path):
    """Every real *.gguf under src. followlinks so a symlinked src tree (e.g.
    ~/.lmstudio/models -> ~/.cache/lm-studio/models) or symlinked publisher dirs
    are scanned; the visited dev/inode set stops a symlink cycle looping forever.

    Symlinked *files* are skipped (so not `find -L`): they are the farm's own
    links, or a second route to a file the walk already yields under its real
    path - linking both would give one model two farm names.
    """
    seen: set[tuple[int, int]] = set()
    for root, dirs, files in os.walk(src, followlinks=True):
        try:
            st = os.stat(root)
        except OSError:
            dirs.clear()
            continue
        if (st.st_dev, st.st_ino) in seen:
            dirs.clear()  # already walked this directory via another path
            continue
        seen.add((st.st_dev, st.st_ino))
        for fn in files:
            if fn.endswith(".gguf"):
                p = Path(root) / fn
                if p.is_file() and not p.is_symlink():
                    yield p


# [*] keys folded into Llama.app's Hugging Face sections. Not the rest of [*]:
# the KV / speculation keys are chosen per model by the app or by this script, and
# ctx-size here would lock the app's context picker (see save_app_ctx_pick).
HF_STAR_KEYS = (
    "ctx-checkpoints",
    "cache-ram",
    "cache-reuse",
    "reasoning-budget",
    "reasoning-budget-message",
)

# Tags Llama.app writes itself, kept on its Hugging Face models.
APP_TAGS = frozenset({"chat", "embedding"})


def section_body(m: Model) -> str:
    """A model's preset keys. Order is deliberate and must be kept: llama-server
    applies a section top-down, so spec-type comes first (it decides whether the
    draft keys mean anything), then spec-draft-model, then tags, then the
    size/template/sampler overrides."""
    out = ""
    spec = KIND_SPEC.get(m.kind)
    if spec is not None:
        out += f"{'spec-type'.ljust(16)} = {spec}\n"
    if m.draft_model is not None:
        out += f"{'spec-draft-model'.ljust(16)} = {m.draft_model}\n"
    if m.tags:
        out += f"tags = {','.join(m.tags)}\n"
    out += "".join(f"{k.ljust(16)} = {v}\n" for k, v in m.overrides.items())
    return out


# --------------------------------------------------------------------------
# Llama.app preset.
# --------------------------------------------------------------------------
def parse_ini(text: str) -> dict[str, dict[str, str]]:
    """[section] -> {key: value}, in file order. Inline "; comments" are
    dropped from values; keys before the first section are ignored."""
    sections: dict[str, dict[str, str]] = {}
    cur: dict[str, str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith((";", "#")):
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = sections.setdefault(line[1:-1].strip(), {})
            continue
        if cur is None or "=" not in line:
            continue
        key, val = line.split("=", 1)
        cur[key.strip()] = re.sub(r"\s+;.*$", "", val).strip()
    return sections


def app_ctx_picks(prefs: Path) -> set[str]:
    """Models with a context size picked in Llama.app; other chat models get 32K."""
    try:
        with prefs.open("rb") as f:
            return set(plistlib.load(f).get("selectedCtxTiers", {}))
    except FileNotFoundError:
        return set()
    except (OSError, ValueError, plistlib.InvalidFileException) as e:
        print(f"warning: cannot read '{prefs}': {e}", file=sys.stderr)
        return set()


def save_app_ctx_pick(prefs: Path, name: str, ctx: str) -> bool:
    """Save ctx as the model's choice in Llama.app's context picker, where it can
    still be changed. Through defaults, not the file: macOS caches preferences
    and would write its own copy back over an edit."""
    cmd = ["defaults", "write", str(prefs.with_suffix("")), "selectedCtxTiers"]
    try:
        subprocess.run(
            [*cmd, "-dict-add", name, "-int", ctx],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as e:
        print(f"warning: context of '{name}' not saved: {e}", file=sys.stderr)
        return False
    return True


def flatten_for_app(router_ini: str) -> str:
    """Router preset -> Llama.app models.user.ini sections.

    The app merges this file into its own models.ini, so a [*] section would
    also reach the app's Hugging Face models; [*] spec-type = draft-mtp would
    abort every one of those without MTP. Instead each section here gets the
    [*] keys folded in, with its own keys replacing them in place, so [*] order
    (spec-type before the spec-draft-* keys) is kept. Inline "; comments" are dropped: the app copies values
    verbatim, and keys before the first section (version) are router-only.
    """
    sections = parse_ini(router_ini)
    star = sections.pop("*", {})
    out = [
        f"; AUTO-GENERATED by {PROG} from .generated/router.ini - do not edit;\n"
        "; edits are lost on the next sync. [*] is folded into every section.\n"
    ]
    for name, keys in sections.items():
        merged = {**star, **keys}
        out.append(f"\n[{name}]\n" + "".join(f"{k} = {v}\n" for k, v in merged.items()))
    return "".join(out)


# --------------------------------------------------------------------------
# The sync itself.
# --------------------------------------------------------------------------
class Sync:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.prober = Prober(cfg)
        self.head_index: dict[str, Path] = {}
        self.dspark_index: dict[str, Path] = {}
        self.models: list[Model] = []
        self.diffusion: list[tuple[str, Path]] = []
        self.linked = 0
        self.skipped_heads = 0
        self.skipped_dflash = 0
        self.skipped_fork = 0
        self.nommproj_twins = 0
        self.templated = 0
        self.size_tiered = 0
        self.engram = 0
        self.effort = 0
        self.warned_templates: set[str] = set()

    # -- classification helpers ------------------------------------------------
    def _is_head(self, g: Path) -> bool:
        pr = self.prober.probe(g)
        if pr.ok:
            return pr.head
        # Unprobed: fall back to the mtp- filename convention rather than assume
        # "not a head" - a head admitted to the farm aborts on load.
        return g.name.startswith("mtp-") and g.name.endswith(".gguf")

    def _is_fork_only(self, g: Path) -> bool:
        # Filename only: probing would abort in llama-gguf anyway.
        return re.search(self.cfg.fork_only_quant, g.name) is not None

    def _is_diffusion(self, g: Path) -> bool:
        # No filename convention to fall back on; unprobed reads as "not one".
        return self.prober.probe(g).diffusion

    def _is_dflash(self, g: Path) -> bool:
        pr = self.prober.probe(g)
        if pr.ok:
            return pr.dflash
        # Fall back to the -DFlash filename convention (see _is_head).
        return "dflash" in g.name.lower()

    def _template_overrides(self, name: str) -> dict[str, str]:
        """Qwen 3.5+ chat-template fix, dropped if the jinja file is absent -
        pointing chat-template-file at a missing path aborts the model load."""
        out = template_overrides(name, self.cfg)
        path = out.get("chat-template-file")
        if path is None or Path(path).is_file():
            return out
        if path not in self.warned_templates:
            print(
                f"warning: chat template '{path}' not found; "
                "the Qwen models that use it keep their built-in template.",
                file=sys.stderr,
            )
            self.warned_templates.add(path)
        return {}

    def _unique_name(self, desired: str, suffix: str, prefix: str) -> str:
        """A free farm name: the bare name, else <prefix>_<desired>, else a
        numbered <prefix>_<desired>_N. The first to claim a bare name keeps it,
        so callers must iterate in a stable order (see _build_farm) or a rename
        would orphan a web-UI favourite. The numbered tail is there because the
        prefixed name can collide too; returning it unchecked let force_symlink
        silently overwrite the earlier model's link.
        """

        def free(n: str) -> bool:
            t = self.cfg.dest / f"{n}{suffix}"
            return not (t.exists() or t.is_symlink())

        if free(desired):
            return desired
        prefixed = f"{prefix}_{desired}"
        if free(prefixed):
            return prefixed
        n = 2
        while not free(f"{prefixed}_{n}"):
            n += 1
        return f"{prefixed}_{n}"

    # -- model finalisation ----------------------------------------------------
    def _finalise(
        self,
        name: str,
        match: str,
        files: list[Path],
        twin: bool = False,
        hf: bool = False,
        draft: Path | None = None,
    ) -> Model:
        """Probe the model's file(s), record size-tier keys off the summed weight
        bytes (mmproj is never passed in), then classify it for MTP.

        twin marks a -no-mmproj twin - a second view of a model already counted -
        and hf a Llama.app model; both are left out of the summary counters.
        draft is a draft the caller already paired (the app's own pairing): an
        MTP head or a DFlash-family draft.
        """
        tags: list[str] = []
        quant = extract_quant(match)  # quant first, so a badge reads "Q6_K MTP vision"
        if quant:
            tags.append(quant)

        embedded = is_embed = is_decision = engram = False
        weight_bytes = 0
        for f in files:
            pr = self.prober.probe(f)
            embedded |= pr.nextn and not pr.head
            is_embed |= pr.embed
            is_decision |= pr.decision
            engram |= pr.engram
            weight_bytes += f.stat().st_size

        overrides = size_overrides(name, weight_bytes, self.cfg)
        sized = bool(overrides)
        overrides.update(self._template_overrides(name))
        overrides.update(nemochonk_template_overrides(name, files, self.cfg))
        template_file = overrides.get("chat-template-file")
        effort = model_effort(files, Path(template_file) if template_file else None)
        if effort:
            overrides["reasoning-effort"] = effort
            overrides["reasoning-budget"] = str(self.cfg.effort_reasoning_budget)
        overrides.update(sampler_overrides(name))
        overrides.update(model_overrides(name, self.cfg))
        if engram and weight_bytes < self.cfg.engram_resident_bytes:
            overrides["lazy-mode"] = "off"
        if not (twin or hf):
            self.size_tiered += sized
            self.templated += "chat-template-file" in overrides
            self.engram += engram
            self.effort += effort is not None

        if is_decision:
            kind, tags = ModelKind.DECISION, tags + ["decision"]
            head = None
            overrides.update(DECISION_OVERRIDES)
        elif embedded:
            kind, tags = ModelKind.EMBEDDED_MTP, tags + ["MTP"]
            head = None
            overrides.update(mtp_draft_overrides(name))
        elif draft is not None and draft.is_file() and self._is_dflash(draft):
            # draft-mtp would reject a DFlash-family draft.
            kind, tags, head = ModelKind.DFLASH, tags + ["DFlash"], draft
        else:
            key = normalise(match)
            head = draft or self.head_index.get(key)
            dspark = self.dspark_index.get(key)
            if head is not None:
                kind, tags = ModelKind.PAIRED, tags + ["MTP"]
            elif dspark is not None:
                # After an MTP head on purpose: the only like-for-like measure
                # (Qwen3.8-27B) had MTP beating a DFlash-family draft.
                kind, tags, head = ModelKind.DSPARK, tags + ["DSpark"], dspark
                if not self.prober.probe(dspark).dspark_conf:
                    # DSpark reads p-min as its confidence-head cutoff and
                    # refuses to load without that head while [*] p-min > 0.
                    overrides["spec-draft-p-min"] = "0"
            elif is_embed:
                kind = ModelKind.NO_SPEC
                overrides.update(embed_overrides(name))
            else:
                kind, tags = ModelKind.NGRAM, tags + ["ngram"]

        if engram:
            tags = tags + ["engram"]
        model = Model(
            name=name,
            kind=kind,
            tags=tags,
            draft_model=head,
            overrides=overrides,
            hf=hf,
        )
        self.models.append(model)
        return model

    def _link_twin(self, base: str, files: list[Path]) -> None:
        """A text-only twin (weights only, mmproj excluded) so a multimodal model
        can also be served without the projector. It flows through _finalise, so
        it inherits the same spec/size keys; only the -no-mmproj name and the
        absent projector distinguish it (no --no-mmproj flag needed).
        """
        twin = f"{base}-no-mmproj"
        tdir = self.cfg.dest / twin
        tdir.mkdir(parents=True, exist_ok=True)
        for g in files:
            force_symlink(g, tdir / g.name)
        self.linked += 1
        self.nommproj_twins += 1
        self._finalise(twin, files[0].name, files, twin=True)

    # -- passes ----------------------------------------------------------------
    def _template_repos(self) -> list[Path]:
        """The git checkouts holding the Qwen templates, once each. Looks at the
        template's folder and the one above it (the repo keeps one folder per
        family), no higher, so a template kept elsewhere never pulls some
        unrelated enclosing repo."""
        repos: list[Path] = []
        for template in (self.cfg.qwen_template, self.cfg.qwen4_template):
            for d in template.parents[:2]:
                if (d / ".git").exists():
                    if d not in repos:
                        repos.append(d)
                    break
        return repos

    def _update_template_repos(self) -> None:
        """Pull the latest Qwen chat-template fixes before wiring models to them.
        Non-fatal: offline, a dirty checkout, or a plain non-git dir just means
        the template already on disk is used."""
        for repo in self._template_repos():
            self._pull(repo)

    @staticmethod
    def _pull(repo: Path) -> None:
        try:
            r = subprocess.run(
                ["git", "-C", str(repo), "pull", "--ff-only", "--quiet"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if r.returncode != 0:
                msg = r.stderr.strip() or r.stdout.strip() or f"exit {r.returncode}"
                print(f"warning: git pull in '{repo}' failed: {msg}", file=sys.stderr)
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"warning: git pull in '{repo}' failed: {e}", file=sys.stderr)

    def _check_src(self) -> None:
        if not self.cfg.src.is_dir():
            sys.exit(f"error: source models directory '{self.cfg.src}' not found.")
        # Checked up front: at read time the farm has already been rebuilt.
        if not self.cfg.base_ini.is_file():
            sys.exit(
                f"error: base preset '{self.cfg.base_ini}' not found "
                "(set LLAMA_BASE_INI or add a <hostname>.ini)."
            )
        self.cfg.dest.mkdir(parents=True, exist_ok=True)
        self.cfg.gen_dir.mkdir(parents=True, exist_ok=True)

    def _clean_dest(self) -> None:
        """Remove what we generated: top-level symlinks, plus per-quant/twin dirs
        (those whose contents are entirely symlinks). Real files and dirs placed
        here by hand survive; a hand-placed *symlink* does not, being
        indistinguishable from ours - place a real one, as the MTP graft is.
        """
        dest = self.cfg.dest
        for p in list(dest.iterdir()):
            if p.is_symlink():
                p.unlink()
        for p in list(dest.iterdir()):
            if p.is_dir() and not p.is_symlink() and only_symlinks(p):
                shutil.rmtree(p)

    def _index_heads(self) -> None:
        """Pass 1: index standalone MTP heads and DSpark drafts by their
        normalised base name (dspark-Inkling-2-Mini-Q8_0 -> inkling-2-mini).

        More than one head can normalise to the same base (e.g. a quantised head
        beside the weights AND a purpose-named mtp- stub). Pick deterministically:
        prefer a file named like a standalone head (mtp-*), then the first by
        name - never by directory-walk order, which is unspecified.
        """
        candidates: dict[str, list[Path]] = {}
        dsparks: dict[str, list[Path]] = {}
        for g in iter_ggufs(self.cfg.src):
            b = g.name
            if "mmproj" in b or "-of-" in b:  # mmproj / shards are never heads
                continue
            if self._is_fork_only(g):
                continue
            if self._is_head(g):
                candidates.setdefault(normalise(b), []).append(g)
            elif self.prober.probe(g).dspark:
                dsparks.setdefault(normalise(b), []).append(g)
            elif self.prober.probe(g).dspark_foreign:
                print(
                    f"warning: '{g}' is a DSpark draft llama.cpp cannot load "
                    "(no markov_w2; fork-only format); not pairing it.",
                    file=sys.stderr,
                )
        for key, heads in candidates.items():
            self.head_index[key] = min(
                heads, key=lambda p: (not p.name.startswith("mtp-"), p.name)
            )
        for key, drafts in dsparks.items():
            self.dspark_index[key] = min(drafts, key=lambda p: p.name)

    def _build_farm(self) -> None:
        """Pass 2: build the model farm and classify each model for MTP.

        Sort the dirs: directory-walk order is unspecified, and _unique_name's
        collision fallback (first one wins the bare name) depends on a stable
        order - unsorted, adding or removing a model could silently rename
        another, and the web UI keys favourites on the model name.

        Each directory is handed the files iter_ggufs found for it rather than
        re-globbing, which would also pick up the symlinked GGUFs iter_ggufs
        skips and link one file twice under two names.
        """
        by_dir: dict[Path, list[Path]] = {}
        for g in sorted(iter_ggufs(self.cfg.src)):
            by_dir.setdefault(g.parent, []).append(g)
        for d in sorted(by_dir):
            if d == self.cfg.src:
                self._process_toplevel(by_dir[d])
            else:
                self._process_dir(d, by_dir[d])

    def _process_toplevel(self, ggufs: list[Path]) -> None:
        """Loose *.gguf at the top of the source tree: each is its own model."""
        for g in ggufs:
            if self._is_fork_only(g):
                self.skipped_fork += 1
                continue
            if self._is_head(g):
                self.skipped_heads += 1
                continue
            if self._is_dflash(g):
                self.skipped_dflash += 1
                continue
            if self._is_diffusion(g):
                self.diffusion.append((g.stem, g))
                continue
            name = self._unique_name(g.stem, ".gguf", "root")
            force_symlink(g, self.cfg.dest / f"{name}.gguf")
            self.linked += 1
            self._finalise(name, g.name, [g])

    def _process_dir(self, d: Path, ggufs: list[Path]) -> None:
        if not ggufs:
            return

        mmprojs: list[Path] = []
        first_shard: Path | None = None
        shards: list[Path] = []
        quants: list[Path] = []
        for g in ggufs:
            base = g.name
            if "mmproj" in base:
                mmprojs.append(g)
            elif "-of-" in base:
                shards.append(g)
                if "-00001-of-" in base:
                    first_shard = g
            elif self._is_fork_only(g):
                self.skipped_fork += 1
            elif self._is_head(g):
                self.skipped_heads += 1
            elif self._is_dflash(g):
                self.skipped_dflash += 1
            else:
                quants.append(g)

        parent = d.parent.name

        # unsloth's <repo>/<QUANT>/ layout keeps the projector at the repo root.
        if not mmprojs and is_quant_label(d.name) and d.parent != self.cfg.src:
            mmprojs = sorted(p for p in d.parent.glob("*mmproj*.gguf") if p.is_file())

        # A repo can ship two projectors (mmproj-F16 beside mmproj-F32); first
        # sorted, so walk order cannot silently change which one a model gets.
        mmproj = mmprojs[0] if mmprojs else None
        if len(mmprojs) > 1:
            print(
                f"warning: '{d}' has {len(mmprojs)} mmproj files; using {mmproj.name}.",  # type: ignore[union-attr]
                file=sys.stderr,
            )

        if shards and first_shard is None:
            # Unloadable without shard 1, and the quant loop skips shards, so
            # this would otherwise vanish silently.
            print(
                f"warning: '{d}' has {len(shards)} shard(s) but no -00001-of- "
                "shard; skipping the sharded model (incomplete download?).",
                file=sys.stderr,
            )
        elif first_shard is not None:
            # Sharded model == one model: a dir of links to its shards (and
            # projector), probing every shard. Links, not the source dir, so a
            # projector from the repo root comes along and single-file quants
            # beside the shards stay out.
            if self._is_diffusion(first_shard):
                self.diffusion.append((d.name, first_shard))
            else:
                name = self._unique_name(sharded_name(d, first_shard), "", parent)
                mdir = self.cfg.dest / name
                mdir.mkdir(parents=True, exist_ok=True)
                for s in shards:
                    force_symlink(s, mdir / s.name)
                if mmproj is not None:
                    force_symlink(mmproj, mdir / mmproj.name)
                self.linked += 1
                model = self._finalise(name, first_shard.name, shards)
                if mmproj is not None:
                    model.tags.append("vision")
                    self._link_twin(name, shards)

        # Reached even when the dir also holds a sharded model: a repo commonly
        # ships a sharded big quant beside single-file small ones.
        # Every quant is its own model, named after its GGUF file - never after
        # the containing dir, even when it is the only quant (see module docs).
        # With an mmproj we build a per-quant directory (model + mmproj) so
        # multimodal pairing survives.
        for q in quants:
            qname = q.stem
            if self._is_diffusion(q):
                self.diffusion.append((qname, q))
                continue
            if mmproj is not None:
                name = self._unique_name(qname, "", parent)
                (self.cfg.dest / name).mkdir(parents=True, exist_ok=True)
                force_symlink(q, self.cfg.dest / name / f"{qname}.gguf")
                force_symlink(mmproj, self.cfg.dest / name / mmproj.name)
            else:
                name = self._unique_name(qname, ".gguf", parent)
                force_symlink(q, self.cfg.dest / f"{name}.gguf")
            self.linked += 1
            model = self._finalise(name, q.name, [q])
            if mmproj is not None:
                model.tags.append("vision")
                self._link_twin(name, [q])

    def _scan_app_models(self) -> None:
        """Pass 3: Llama.app's Hugging Face cache models, read from the app's
        generated models.ini. Each gets the farm's per-model keys under the
        app's own section name; its model/mmproj keys are left to the app.
        The app's tags (chat / embedding) are kept in front of ours."""
        ini = self.cfg.app_models_ini
        if not (ini.is_file() and self.cfg.app_user_ini.parent.is_dir()):
            return
        for name, keys in parse_ini(ini.read_text()).items():
            first = Path(keys.get("model", ""))
            if not first.name.endswith(".gguf") or not first.is_file():
                continue
            if (
                self._is_fork_only(first)
                or self._is_head(first)
                or self._is_dflash(first)
                or self._is_diffusion(first)
            ):
                continue
            app_draft = keys.get("spec-draft-model")
            model = self._finalise(
                name,
                first.name,
                shard_set(first),
                hf=True,
                draft=Path(app_draft) if app_draft else None,
            )
            if keys.get("mmproj"):
                model.tags.append("vision")
            # Only the app's own tags: models.ini also carries back the tags
            # this script wrote last run, which would otherwise never drop out.
            app_tags = [t for t in keys.get("tags", "").split(",") if t in APP_TAGS]
            model.tags = app_tags + [t for t in model.tags if t not in app_tags]

    # -- output ----------------------------------------------------------------
    def _write_diffusion_tsv(self) -> None:
        self.cfg.diffusion_tsv.write_text(
            "".join(f"{n}\t{p}\n" for n, p in self.diffusion)
        )

    def _write_router_ini(self) -> None:
        c = self.cfg
        farm = [m for m in self.models if not m.hf]
        mtp = [m for m in farm if m.kind is ModelKind.EMBEDDED_MTP]
        paired = [m for m in farm if m.kind is ModelKind.PAIRED]
        dspark = [m for m in farm if m.kind is ModelKind.DSPARK]
        ngram = [m for m in farm if m.kind is ModelKind.NGRAM]
        nospec = [m for m in farm if m.kind is ModelKind.NO_SPEC]
        decision = [m for m in farm if m.kind is ModelKind.DECISION]

        parts: list[str] = [c.base_ini.read_text(), "\n"]
        parts.append(
            "; ====================================================================\n"
            f"; AUTO-GENERATED by {PROG} - do not edit; re-run to refresh.\n"
            f"; Why each key is here is documented in {PROG} itself (module docstring\n"
            "; + the override helpers); read it there rather than a copy that drifts.\n"
            "; Host-specific values in effect for this run:\n"
            f";   KV cache upgrade below {c.small_kv_gb} GB: {c.small_kv_qwen} (Qwen) / {c.small_kv_other} (others)\n"
            f";   above {c.ckpt_gb} GB: ctx-checkpoints = {c.ckpt_checkpoints}\n"
            f";   Qwen {c.qwen_template_min[0]}.{c.qwen_template_min[1]}+ chat-template-file = {c.qwen_template}\n"
            f";   Qwen {c.qwen4_template_min[0]}.{c.qwen4_template_min[1]}+ chat-template-file = {c.qwen4_template}\n"
            f";   reasoning-effort templates: reasoning-budget = {c.effort_reasoning_budget}\n"
            "; Not listed here: diffusion-arch models (router cannot load them - see\n"
            "; .generated/diffusion-models.tsv, run under llama-diffusion-cli) and non-DSpark\n"
            "; DFlash drafts (wire manually in the base ini via spec-type = draft-dflash).\n"
            "; ===================================================================="
        )

        if mtp:
            parts.append(
                "\n\n; --- embedded MTP (self-draft; inherits global spec-type) ---"
            )
            for m in mtp:
                parts.append(f"\n\n[{m.name}]\n{section_body(m)}".rstrip("\n"))

        if paired:
            parts.append("\n\n; --- base models paired with a separate MTP head ---")
            for m in paired:
                parts.append(f"\n\n[{m.name}]\n{section_body(m)}".rstrip("\n"))

        if dspark:
            parts.append("\n\n; --- no MTP: paired with a DSpark draft ---")
            for m in dspark:
                parts.append(f"\n\n[{m.name}]\n{section_body(m)}".rstrip("\n"))

        if ngram:
            parts.append(
                "\n\n; --- no MTP: model-free ngram speculation fallback ---\n"
                "; spec-type = ngram-mod replaces the inherited draft-mtp\n"
                "; (which would abort the load); no draft model needed, drafts from\n"
                "; recent-context n-grams."
            )
            for m in ngram:
                parts.append(f"\n\n[{m.name}]\n{section_body(m)}".rstrip("\n"))

        if nospec:
            parts.append("\n\n; --- no speculation (embedding models) ---")
            for m in nospec:
                parts.append(f"\n\n[{m.name}]\n{section_body(m)}".rstrip("\n"))

        if decision:
            parts.append(
                "\n\n; --- decision models (POST /v1/systemone, no generation) ---"
            )
            for m in decision:
                parts.append(f"\n\n[{m.name}]\n{section_body(m)}".rstrip("\n"))

        c.router_ini.write_text("".join(parts) + "\n")

    def _write_app_user_ini(self) -> None:
        dest = self.cfg.app_user_ini
        if not dest.parent.is_dir():
            return
        # Hugging Face sections are merged by the app into its own sections.
        # Only the HF_STAR_KEYS subset of [*] is folded in.
        router = self.cfg.router_ini.read_text()
        star = parse_ini(router).get("*", {})

        def shared(m: Model) -> str:
            # A model's own key (e.g. the ckpt tier's ctx-checkpoints, or the
            # effort rule's reasoning-budget) replaces the [*] one, so each key
            # appears once per section.
            return "".join(
                f"{k.ljust(16)} = {star[k]}\n"
                for k in HF_STAR_KEYS
                if k in star and k not in m.overrides
            )

        hf = "".join(
            f"\n[{m.name}]\n{shared(m)}{section_body(m)}" for m in self.models if m.hf
        )
        if hf:
            hf = (
                "\n; --- Llama.app Hugging Face models: per-model keys plus a\n"
                "; subset of [*], merged into the app's own sections ---\n" + hf
            )
        dest.write_text(flatten_for_app(router) + hf)
        print(f"Llama.app preset: {dest}")
        self._default_app_ctx(star.get("ctx-size"))

    def _default_app_ctx(self, ctx: str | None) -> None:
        """Give [*] ctx-size to the app's models that have no context of their
        own: neither a ctx-size override nor a choice in the app's picker."""
        if ctx is None:
            return
        picked = app_ctx_picks(self.cfg.app_prefs)
        saved = [
            m.name
            for m in self.models
            if m.hf
            and "ctx-size" not in m.overrides
            and m.name not in picked
            and save_app_ctx_pick(self.cfg.app_prefs, m.name, ctx)
        ]
        if saved:
            print(f"Llama.app context set to {ctx}: {', '.join(saved)}")

    def _summary(self) -> None:
        farm = [m for m in self.models if not m.hf]
        mtp = sum(1 for m in farm if m.kind is ModelKind.EMBEDDED_MTP)
        paired = sum(1 for m in farm if m.kind is ModelKind.PAIRED)
        dspark = sum(1 for m in farm if m.kind is ModelKind.DSPARK)
        ngram = sum(1 for m in farm if m.kind is ModelKind.NGRAM)
        nospec = sum(1 for m in farm if m.kind is ModelKind.NO_SPEC)
        decision = sum(1 for m in farm if m.kind is ModelKind.DECISION)
        size_tiered = self.size_tiered
        print(
            f"linked {self.linked} model(s): {mtp} embedded-MTP, {paired} base+head paired, "
            f"{dspark} DSpark paired, {ngram} ngram fallback, {nospec} no-spec (embeddings), {decision} decision, "
            f"{size_tiered} size-tiered, {self.engram} engram, "
            f"{self.templated} Qwen chat-template fix, {self.effort} reasoning-effort, "
            f"{self.nommproj_twins} no-mmproj twin(s); skipped {self.skipped_heads} MTP head(s), "
            f"{self.skipped_dflash} DFlash draft(s), "
            f"{self.skipped_fork} PrismML-fork model(s) (run via --bonsai), "
            f"{len(self.diffusion)} diffusion model(s) (run via llama-diffusion-cli)."
        )
        print(f"router preset: {self.cfg.router_ini}")
        n_hf = len(self.models) - len(farm)
        if n_hf:
            print(f"{n_hf} Llama.app Hugging Face model(s) configured.")

    def run(self) -> None:
        self._update_template_repos()
        self._check_src()
        self._clean_dest()
        self._index_heads()
        self._build_farm()
        self._scan_app_models()
        self.prober.save_cache()
        self._write_diffusion_tsv()
        self._write_router_ini()
        self._summary()
        self._write_app_user_ini()


def parse_args() -> argparse.Namespace:
    summary = (__doc__ or "").splitlines()[0]
    ap = argparse.ArgumentParser(
        description=summary, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--src", type=Path, help="source model tree to scan (env MODELS_SRC)"
    )
    ap.add_argument("--dest", type=Path, help="flat staging dir (env MODELS_DIR)")
    ap.add_argument(
        "--llama-gguf", dest="llama_gguf", help="llama-gguf binary (env LLAMA_GGUF)"
    )
    ap.add_argument(
        "--small-kv-gb",
        dest="small_kv_gb",
        type=int,
        help="KV-upgrade threshold, GB (env SIZE_SMALL_KV_GB)",
    )
    ap.add_argument(
        "--ckpt-gb",
        dest="ckpt_gb",
        type=int,
        help="ctx-checkpoint threshold, GB (env SIZE_CKPT_GB)",
    )
    ap.add_argument(
        "--qwen-template",
        dest="qwen_template",
        type=Path,
        help="chat template jinja for Qwen 3.5 to 3.x (env QWEN_CHAT_TEMPLATE)",
    )
    ap.add_argument(
        "--qwen4-template",
        dest="qwen4_template",
        type=Path,
        help="chat template jinja for Qwen 4.x (env QWEN4_CHAT_TEMPLATE)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config.load(**{k: v for k, v in vars(args).items() if v is not None})
    Sync(cfg).run()


if __name__ == "__main__":
    main()
