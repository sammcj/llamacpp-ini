# Local patches

Applied to the `~/git/llama.cpp-pr27836` worktree by `update-mtp-build.sh`, after the `EXTRA_PRS` merges and before the build. They live here rather than as uncommitted edits or stashes because `checkout -B` rebuilds the branch from master on every run and would discard either one - silently, in the case of the checkpoint offset.

Regenerate after changing them by hand. The script leaves patches staged, so stage the edit and diff the index (a plain `git diff` misses staged changes, and an unstaged edit trips the next run's dirty-tree check):

    git -C ~/git/llama.cpp-pr27836 add -- tools/server/server-context.cpp common/speculative.cpp
    git -C ~/git/llama.cpp-pr27836 diff --cached -- tools/server/server-context.cpp > patches/0001-server-context-local.patch
    git -C ~/git/llama.cpp-pr27836 diff --cached -- common/speculative.cpp > patches/0005-speculative-mtp-zero-carrier.patch

If two patches ever touch the same file, regenerate them one hunk at a time (stage the other first, then `git diff` gives only the unstaged hunk). On 2026-10-17 a `--3way` fallback on one patch silently dropped another's hunk in the same file, so the script now stops if any patch is missing from the tree after applying.

## 0001-server-context-local.patch

One change, in `tools/server/server-context.cpp`.

**A third context checkpoint at 64 tokens.** `checkpoint_offsets` upstream is `{4 + n_ubatch, 4}`, so a prefix that diverges anywhere inside a ubatch falls back to replaying the whole ubatch. On the shape a new agent session actually produces this measured 2047 tokens / 3.6 s against 63 tokens / 0.45 s with the extra offset. See UPSTREAM-CANDIDATES.md.

Retired 2026-09-03: a `(long long)` cast on `last_write_time().count()` in PR #28092's disk cache key, without which the server did not compile on macOS at all (libc++'s `file_clock` has an `__int128` rep and no `operator<<` accepts it). Submitted upstream as [yitizi/llama.cpp#1](https://github.com/yitizi/llama.cpp/pull/1) into #28092's own branch; the author force-pushed it in as `static_cast<long long>` (head `6deebd45f`), at which point our half stopped applying and had to be dropped by hand. The PR was closed as superseded on 2026-09-07. A force-push to a PR that a local patch touches is the failure mode to expect here.

## 0002-qwen4exp-sparse-fa.patch (retired 2026-09-22)

Passed `top_k->ne[0]` as `n_kv_max` to `build_attn_mha` in `src/models/qwen4exp.cpp`, so the QSA layers ran the sparse Flash Attention kernel from [#28098](https://github.com/ggml-org/llama.cpp/pull/28098) instead of masking the whole cache. Measured 2026-09-03: **760 vs 664 tok/s cold prefill (+14%)**, pp2048 388 -> 702 t/s at d65536, decode unchanged. Upstream [#28770](https://github.com/ggml-org/llama.cpp/pull/28770) (merged 2026-09-20 as `3cf03257f`) made the identical one-line change, so it now arrives through `origin/master` and the patch was dropped. Full numbers stay in UPSTREAM-CANDIDATES.md.

## 0003-qwen4exp-mtp-hc-head-norm-shape.patch (retired 2026-10-02)

Retired with the move from PR #27836 to a master base: #29761's loader creates `nextn.hc_head_norm` and `nextn.hnorm` as `{n_embd, hc}` with `TENSOR_ALLOW_RESHAPE`, so the grafted head's flat tensors load as is. Original notes follow.

**MTP head norm shape after upstream #28896.** Upstream [#28896](https://github.com/ggml-org/llama.cpp/pull/28896) (merged 2026-09-16) changed the trunk's hyper-connection gammas (`hc_attn_norm`, `hc_ffn_norm`, `hc_head_norm`) from flat `{hc_dim}` to `{n_embd, hc}` with `TENSOR_ALLOW_RESHAPE`, so `build_hc_mix` can multiply the 3D `[n_embd, hc, T]` stream directly and fuse rms_norm + mul. PR #27836's `nextn.hc_head_norm` is created by its own code and stayed `{hc_dim}`, so the MTP graph aborts at context creation with `GGML_ASSERT(ggml_can_repeat(b, a))` inside `build_hc_mix`. This patch creates it as `{n_embd, hc}` to match. `nextn.hnorm` stays flat: the MTP graph reshapes to 2D before that multiply. Drop this patch once #27836 rebases past #28896.

## 0004-server-context-has-better-args.patch (retired 2026-10-28)

Retired with #28092: without its extended `load()` signature, #28992 merges in its own two-argument form. Original notes follow.

**Pass #28092's arguments to `has_better()`.** #28992 splits the prompt-cache search out of `load()` and asks it from `get_available_slot()` before deciding whether to touch the cache. In our tree `load()` carries #28092's extra parameters (`ctx_tgt`, `id_slot`, `cache_prompt`, `needs_checkpoint`, `n_swa`, `slot_prompt_similarity`) because the disk entries need them for checkpoint admissibility, so `find_better()`/`has_better()` take the same set. The `server-task.*` half of that lives in a rerere resolution; this hunk is the call site, which git auto-merges to the PR's two-argument form and which rerere therefore cannot carry. It hoists `needs_checkpoint` above the call and passes what `prompt_load()` passes. Drop with #28992, or when #28992 rebases onto #28092. The script skips it, with a warning, on runs where #28092 or #28992 does not merge.

## 0005-speculative-mtp-zero-carrier.patch

One block, in `common/speculative.cpp`. Port of [#28333](https://github.com/ggml-org/llama.cpp/pull/28333), which no longer merges after master moved draft-mtp onto `llama_batch_ext` (#29385, #29601).

**Zero the MTP carrier at sequence start.** `pending_h` holds the last target embedding per sequence and feeds the first token of the next catch-up batch. Nothing cleared it when a slot started a new request, so the first draft of a fresh sequence used the previous request's hidden state and identical deterministic requests could produce different tokens against a long-lived server. Drop when #28333 lands or rebases onto master.

The zeroing must run before `llama_set_embeddings_nextn_rows()` uploads `pending_h`. [#31927](https://github.com/ggml-org/llama.cpp/pull/31927) (2026-11-09) added that upload ahead of the token loop where the patch used to zero, so on the device-row path the patch applied but had no effect until it was moved on 2026-12-24.

## 0006-server-task-full-restore-lcp.patch (retired 2026-11-16)

Retired with #28992, dropped after #32154 moved the prompt cache into `server-slot-sched.cpp`. Original notes follow.

One line, in `tools/server/server-task.cpp`. Fix-up for #28992 on top of master.

**Recompute the prefix length for the full-restore tag.** #30779 (merged 2026-11-07) tracks `lcp_best` in `server_prompt_cache::load()` to log `__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__`. #28992 moves the search, and `lcp_best` with it, into `find_better()`, so the merged `load()` refers to an undeclared variable. The conflict at the function header is a rerere resolution (`find_better()` with a non-const `lcp_best`, since master's loop assigns it); this line sits outside that hunk, so rerere cannot carry it. Drop when #28992 rebases past #30779. Fails to apply, and stops the build, if #28992 does not merge.

## 0007-slot-sched-cache-check.patch (retired 2026-11-27)

Retired when #28992 merged upstream (2026-11-24 as `82dd97047`). The merged version moves the `has_better()` check into `server_slot_sched::select()` instead of the launch site, makes `find_better()` const and returns the prefix length from it. Original notes follow.

Touches `tools/server/server-slot-sched.cpp`, `server-slot-sched.h` and `server-context.cpp`. Port of #28992's cache check onto master after #32154 moved the prompt cache and slot selection into `server-slot-sched.cpp`.

**Ask the prompt cache before keeping a slot's own prefix.** `server_slot_sched::select()` only flags a cache update when the chosen slot would lose over half its context, or for an LRU pick. A slot holding a short prefix of the request therefore kept it even when the cache held a longer one, and re-prefilled the difference. Measured with #28992 on 2026-09-22: a request landing on a slot with a 1385-token prefix of its 10727-token prompt prefilled 4 tokens instead of ~9.3k. The patch splits the search out of `load()` as `find_better()`/`has_better()` and calls `has_better()` at the launch site in `server-context.cpp`, keeping `select()` const. `load()` recomputes the prefix for the full-restore test tag, which 0006 used to do. Since the patch touches `server-context.cpp` with 0001, regenerate it with 0001 staged (see above).
