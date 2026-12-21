#!/usr/bin/env bash
set -euo pipefail

# Update the llama.cpp worktree build that serves Qwen3.8-Flash-Next MTP (see
# QWEN_NEXT.md): origin/master plus the open PRs and local patches below, rebuilt
# without touching the main repo's installed binaries.
#
# qwen4exp MTP itself landed on master via #29761 (merged 2026-10-01), which
# superseded PR #27836, the original base of this worktree. The worktree path
# still carries the old PR number because samm-mbp.env and samm-mba.env point
# LLAMA_SERVER_BIN at it.
#
# Usage: ./update-mtp-build.sh    (nothing changed: prompts to rebuild anyway on a
#                                  terminal, skips silently when non-interactive)
#
# Every run also pulls the Qwen chat templates and refreshes the model presets.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${LLAMA_REPO:-${HOME}/git/llama.cpp}"
WORKTREE="${LLAMA_MTP_WORKTREE:-${HOME}/git/llama.cpp-pr27836}"
BRANCH="mtp-extras"
# Extra PRs merged on top of master, in order. Stacking is NOT free - #27992
# plus #27977 together regressed TG ~18% at 32K - so each entry earns its place
# with a both-orders A/B before it is added, and the reason lives beside it.
#   28007 - falls back to full reprocessing when hybrid seq_rm refuses a rollback
#           past the RS ring instead of aborting the server (upstream issue #27931).
#           13 lines, safety only.
# Ported rather than merged: 28333 (zeroes the MTP carrier at sequence start, so
# identical deterministic requests stop diverging against a long-lived server) is
# patches/0005 because master's batch_ext migration (#29385/#29601) rewrote the
# lines it touches and the PR has not moved since 2026-09-04.
# Candidates not yet taken: 27210 (adaptive MTP draft depth) needs
# spec-draft-n-max >= 7 (we run 5), so it is a retune, not a drop-in. 25592 (hybrid checkpoint validity) was parked for
# rewriting the same checkpoint-selection predicate as 28092; unblocked now 28092
# is gone, but not yet measured.
# Merged upstream, so they now arrive through origin/master and are no longer
# listed: 27941 (qwen4exp follow-up fixes) and 28121 (ssm_a/ggml_scan flag), both
# squash-merged 2026-09-01; 28330 (indexer KV cache drops its unused V half,
# 612 -> 204 MiB at 131072 ctx), squash-merged 2026-09-10 as 311d4211b; 29075
# (Metal fa-vec tuned table keyed by GPU family), merged 2026-09-23; 27694
# (probabilistic drafter with rejection sampling, --spec-draft-sampling
# probabilistic), squash-merged 2026-10-02 as 1fb7ef3e3 - the merged content is
# line-for-line identical to the head the last build carried, so no functional
# change for the running binary. A squash
# lands the code under a new SHA, so the ancestry check below never fired for
# any of them and they were being re-merged on every run; the GitHub state check
# is what caught them.
# Dropped: 27977 (closed upstream). 25788 (Metal gated_delta_net cache fusion,
# closed 2026-09-12): its hunk landed on master through ggerganov's 28164
# (single-source fusion table, merged 2026-09-11 as a2878d30d), which was never
# carried here. 28136 (--lazy-mode on-direct) - null on Metal
# at both a 5K and a 32K prompt, and needs a hand-applied ple_w compile fix every
# run. 28213 (QSA gather) - the author's +6% at 31k and +50% at 130k are CUDA; on
# Metal it measured slightly negative to 32k, null at 64k and +1.4% only at 128k,
# so it loses at the depths this machine actually runs. 28301 (Metal mul_mm_id
# half-tile skip) - costs 4.1% prefill and 5.1% decode here, reproducibly. 28118
# (on-device speculative checkpoints) - null on Metal and it aborts the server on
# the first cached follow-up. 28439 (Metal flash-attn 16-row query tile, dropped
# 2026-09-22) - null at 33k cold prefill and at d65536/d131072 because the sparse
# path carries our attention; its fa_pick table keys on ggml_metal_device_id via
# an include that 29075 removes from ggml-metal-tuning.h, so the two do not
# compile together. 29166 (QSA per-block bias with several sequences, dropped
# 2026-09-22 the same day it went in): bench-slots.sh bisected it as the cause of
# garbled replies when two slots run concurrently on the unified cache (PR+master
# and PR+28699 pass the probe, adding 29166 fails it), and the symptom it claims
# to fix does not reproduce here without it. See QWEN_NEXT.md.
# Dropped 2026-10-12: 28232 (EOG truncation, issue #28049) - still open, but
# superseded by #29638 (merged 2026-09-29 as d280808f5), which stops accepting
# draft tokens at EOG inside common_sampler_sample_and_accept_n and needs no
# server change. Builds since 2026-09-29 carried both.
# Dropped 2026-10-28: 28785 (ggml-cpu skips the threadpool wake-up when the graph
# has no CPU work) - measured null 2026-09-13 on short decode (57.2 vs 56.7-57.4)
# and cold prefill (777.9 vs 783.2 tok/s); only added merge surface.
# Dropped 2026-11-16: 28992 (prompt-cache lookup when the slot's f_keep >= 0.5)
# and 29370 (ggml-alloc stale plan on output-flag change, issue #29313). Both open,
# unreviewed, untouched since 2026-09 and conflicting with master; #29313 closed
# not planned on 2026-11-08. #32154 moved the prompt cache and slot selection into
# server-slot-sched.cpp, which also stopped the empty-slot 0/0 that 28992 fixed.
# patches/0006 only existed to fix up 28992 and went with it. 28992's cache check
# (the bug #32154 did not fix) was ported onto server-slot-sched.cpp as patches/0007,
# retired 2026-11-27 once 28992 itself merged (2026-11-24 as 82dd97047).
# Dropped 2026-10-28: 28022 (--sleep-preserve-cache, prompt cache survives idle
# sleep; 38.1 s -> 0.08 s on wake) and 28092 (--cache-dir, prompt cache persists to
# disk across restarts; 39.7 s -> 0.09 s). Both open but unreviewed and stalled
# (last activity 2026-08-30 and 2026-09-24), and every master change to the
# kv-cache ctor or server-context needed a hand re-resolve. 28092 has an
# unanswered livelock report from writing GPU state into a MAP_SHARED mapping.
# #29408 duplicates 28022 (issue #29322); take whichever lands. With both gone,
# 28992 merges in its own two-argument form and patches/0004 was deleted.
# Dropped 2026-10-28: 28473 (MTP stops drafting at the per-sequence n_max, for
# cross-slot contamination issue #28286). Master's generic draft truncation
# (#27694/#29924) already trims an over-long MTP draft before verify, so the PR
# only saves a few draft steps. Without it, 4 concurrent slots on two unrelated
# topics (300+ tokens, ~270 drafted each, temp 0 and 1.0) showed 0/12 replies with
# the other topic's vocabulary, and temp-0 same-topic slots were token-identical;
# bench-slots.sh also 3/3. Draft since 2026-09-06; #28286 stale-closed 2026-10-18.
# Dropped 2026-10-02 with the move to a master base: 27836 (superseded by #29761).
# 28305 (static backend sampling subgraph) - measured null on 2026-09-08 and now
# conflicts with master's rewrite of graph_max_nodes; 29370 is the actual fix for
# the multi-slot sampling corruption. 28699 (QSA pooled-key cache, +16% tg at
# d32768 / +34% at d65536) - conflicts with #29761's llama-memory-hybrid-idx and
# qwen4exp changes, and was already disabled at runtime by LLAMA_QSA_NO_POOLED_CACHE=1
# because it aborts with two slots on the unified cache. Retake it once it rebases
# onto master and passes bench-slots.sh.
EXTRA_PRS=(28007)
MARKER="${WORKTREE}/.last-mtp-build"

die() {
  echo "Error: ${1}" >&2
  exit 1
}

# Ancestry against origin/master cannot tell a PR that was closed without merging
# from one that is still open - both stay non-ancestors forever - so a dead PR
# keeps being merged in silently (#27977 did exactly that). Ask GitHub instead.
# Best-effort: no gh, no auth or no network leaves every state empty and the rest
# of the script behaves as before.
REPO_SLUG="$(git -C "${REPO}" remote get-url origin 2>/dev/null \
  | sed -E 's#^.*github\.com[:/]##; s#\.git$##')"

pr_state() {
  [[ -n "${REPO_SLUG}" ]] || return 0
  # An exported GITHUB_TOKEN outranks gh's own stored credentials and 401s when it
  # is stale. The interactive shell hides this behind a `gh` function that blanks
  # the variable (shell_config/9-functions.rc); a script inherits the variable but
  # not the function, so blank it here too and let gh use its keyring auth.
  GITHUB_TOKEN="" GH_TOKEN="" gh pr view "${1}" --repo "${REPO_SLUG}" --json state --jq .state 2>/dev/null || true
}

[[ -d "${REPO}/.git" ]] || die "llama.cpp repo not found at ${REPO}"
# The build number is `git rev-list --count HEAD`, which a shallow clone undercounts.
# Llama.app skips any llama binary below its pinned build number and silently runs
# its own prebuilt instead, so the history must be complete.
if [[ "$(git -C "${REPO}" rev-parse --is-shallow-repository)" == true ]]; then
  echo "Unshallowing ${REPO} so the build number is correct..."
  git -C "${REPO}" fetch --unshallow origin || die "could not unshallow ${REPO}"
  # Heads are unchanged, so the marker would skip the rebuild that fixes the number.
  rm -f "${MARKER}"
fi
# First run on a host: create the worktree. Its starting commit does not matter,
# since checkout -B below resets the branch to origin/master every run. Prune first
# so a worktree whose directory was deleted does not block re-adding the path.
if [[ ! -d "${WORKTREE}" ]]; then
  echo "Creating worktree at ${WORKTREE}..."
  git -C "${REPO}" worktree prune
  git -C "${REPO}" worktree add -q --detach "${WORKTREE}" origin/master \
    || die "could not create worktree at ${WORKTREE}"
fi

# sync-models.py pulls the template repo, then rewrites the presets to match. A bare
# git pull is not enough: upstream has moved the files before, and a preset pointing
# at a missing template aborts the model load. Runs ahead of the already-built skip so
# templates update without a new build, and ahead of the Llama.app restart, which is
# when the app reads the presets. The subshell keeps the host's sync thresholds (as
# in run-llama-server.sh) out of the build.
sync_presets() (
  host_env="${SCRIPT_DIR}/$(hostname -s).env"
  if [[ -f "${host_env}" ]]; then
    # shellcheck source=/dev/null
    source "${host_env}" || exit 1
  fi
  "${SCRIPT_DIR}/sync-models.py"
)
echo "Updating chat templates and model presets..."
sync_presets || echo "warning: template and preset sync failed; continuing with the existing ones." >&2

echo "Fetching origin/master and ${#EXTRA_PRS[@]} extra PR(s)..."
fetch_args=(origin master)
for p in "${EXTRA_PRS[@]}"; do
  fetch_args+=("+refs/pull/${p}/head:refs/pr/${p}")
done
git -C "${REPO}" fetch "${fetch_args[@]}"

master_head="$(git -C "${REPO}" rev-parse origin/master)"
# Parallel to EXTRA_PRS; indexed arrays rather than an associative one so the
# ordering stays explicit (merge order changes the result).
extra_heads=()
for p in "${EXTRA_PRS[@]}"; do
  extra_heads+=("$(git -C "${REPO}" rev-parse "refs/pr/${p}")")
done

# Queried before the already-built skip below, because closing a PR does not move
# its head - the marker stays valid and a no-op run would otherwise never mention it.
extra_states_upstream=()
closed_prs=()
if command -v gh >/dev/null 2>&1; then
  for p in "${EXTRA_PRS[@]}"; do
    extra_states_upstream+=("$(pr_state "${p}")")
  done
  if [[ -z "${extra_states_upstream[*]// /}" ]]; then
    echo "warning: could not read PR state from GitHub (gh unauthenticated or offline);" >&2
    echo "         skipping the closed-PR check." >&2
  fi
else
  echo "note: gh not installed; skipping the closed-PR check." >&2
fi

for i in "${!EXTRA_PRS[@]}"; do
  if [[ "${extra_states_upstream[$i]:-}" == "CLOSED" ]]; then
    closed_prs+=("${EXTRA_PRS[$i]}")
    echo "warning: PR #${EXTRA_PRS[$i]} was CLOSED upstream without merging; it is still" >&2
    echo "         merged here. Drop it from EXTRA_PRS unless you mean to keep carrying it." >&2
  fi
done

# The marker records the revisions built plus each extra PR's outcome, so a
# skipped run can still say the existing binary is missing one.
marker_key="${master_head}"
for h in "${extra_heads[@]}"; do
  marker_key+="+${h}"
done

if [[ -f "${MARKER}" ]] && [[ "$(cut -d' ' -f1 "${MARKER}")" == "${marker_key}" ]]; then
  echo "Already built against this master and these PR heads."
  missing="$(cut -d' ' -f2- "${MARKER}" | tr ' ' '\n' | grep ':MISSING$' || true)"
  if [[ -n "${missing}" ]]; then
    echo "warning: that build is MISSING ${missing//:MISSING/}" >&2
  fi
  # Only offer the rebuild when someone is there to answer; piped or scheduled
  # runs keep the old skip-and-exit behaviour rather than blocking on read.
  if [[ ! -t 0 ]]; then
    echo "Nothing to do."
    exit 0
  fi
  read -r -p "Build anyway? (y/N) " reply || reply=""
  if [[ ! "${reply}" =~ ^[Yy]([Ee][Ss])?$ ]]; then
    echo "Nothing to do."
    exit 0
  fi
  echo "Rebuilding at the same revisions."
fi

# The previous run left patches/ applied, which is a dirty tree as far as the guard
# below is concerned. Reverse them first: if that restores a clean tree, the only
# edits were ours and there is nothing to warn about. Anything that fails to reverse
# was not ours and still trips the guard.
shopt -s nullglob
patches=("${SCRIPT_DIR}"/patches/*.patch)
shopt -u nullglob
# --index because the forward apply below uses --3way, which stages what it applies -
# reverting the working tree alone would leave the index dirty and trip the guard.
# Not --3way here: that insists the file already matches the index. Falling back to a
# working-tree-only revert covers a tree that was reset but not unstaged.
for patch in "${patches[@]}"; do
  git -C "${WORKTREE}" apply -R --index "${patch}" >/dev/null 2>&1 \
    || git -C "${WORKTREE}" apply -R "${patch}" >/dev/null 2>&1 \
    || true
done

# checkout -B rebuilds the branch from master every run, so a tracked file
# edited by hand (a local compile fix, say) both blocks the checkout with a bare
# git error and cannot survive anyway. Say which files and how to park them.
dirty="$(git -C "${WORKTREE}" status --porcelain --untracked-files=no)"
if [[ -n "${dirty}" ]]; then
  {
    echo "Error: ${WORKTREE} has uncommitted changes:"
    echo "  ${dirty//$'\n'/$'\n'  }"
    echo "checkout -B would discard them. Park or drop them first:"
    echo "  git -C ${WORKTREE} stash push -m 'wip'"
    echo
    echo
    echo "The local patches this build needs are applied from patches/ automatically;"
    echo "they are not what this is complaining about. If you edited one by hand,"
    echo "regenerate it (see patches/README.md) rather than leaving it in the tree."
  } >&2
  exit 1
fi

echo "Updating ${BRANCH} to origin/master ${master_head:0:9}..."
# --no-track: origin and upstream both map refs/remotes/origin/master in this repo,
# so the default tracking setup fails as ambiguous. Nothing here pulls the branch.
git -C "${WORKTREE}" checkout -q --no-track -B "${BRANCH}" "${master_head}"

# Merge a ref, reporting what actually broke. The old version sent conflict
# output to /dev/null, so a dropped merge looked like a one-line warning with no
# way to tell a trivial comment clash from a real code divergence.
# rerere is enabled on this repo (rerere.enabled/autoupdate), so a conflict you
# resolve by hand once is replayed automatically on later runs - worth doing,
# since checkout -B above discards the branch every time.
try_merge() {
  local ref="${1}" label="${2}" out conflicts
  if out="$(git -C "${WORKTREE}" merge --no-edit "${ref}" 2>&1)"; then
    echo "Merged ${label}."
    return 0
  fi
  conflicts="$(git -C "${WORKTREE}" diff --name-only --diff-filter=U)"
  # rerere replays a recorded resolution and stages it, but `git merge` still
  # exits non-zero and leaves the merge uncommitted. Nothing unmerged plus a
  # live MERGE_HEAD means exactly that, so finish the commit rather than abort
  # the merge rerere just fixed.
  if [[ -z "${conflicts}" ]] && git -C "${WORKTREE}" rev-parse -q --verify MERGE_HEAD >/dev/null; then
    git -C "${WORKTREE}" commit --no-edit -q
    echo "Merged ${label} (conflicts replayed from rerere)."
    return 0
  fi
  {
    echo "warning: ${label} does not merge cleanly; building WITHOUT it."
    if [[ -n "${conflicts}" ]]; then
      echo "         conflicting files:"
      echo "           ${conflicts//$'\n'/$'\n'           }"
      echo "         resolve once by hand and rerere will replay it next run:"
      echo "           cd ${WORKTREE} && git merge ${ref}"
    else
      echo "         ${out//$'\n'/$'\n'         }"
    fi
  } >&2
  git -C "${WORKTREE}" merge --abort
  return 1
}

# Ancestry only catches a plain merge upstream; a squash or rebase merge lands
# the same code under a new SHA and still fails this test, so the merge below is
# what actually decides.
extra_states=()
for i in "${!EXTRA_PRS[@]}"; do
  p="${EXTRA_PRS[$i]}"
  h="${extra_heads[$i]}"
  if git -C "${REPO}" merge-base --is-ancestor "refs/pr/${p}" origin/master; then
    echo "PR #${p} has merged upstream; skipping its merge (drop it from EXTRA_PRS)."
    extra_states+=("#${p}:upstream")
    continue
  fi
  if [[ "${extra_states_upstream[$i]:-}" == "MERGED" ]]; then
    echo "PR #${p} shows MERGED upstream under a different SHA (squash or rebase);" >&2
    echo "         its merge below is likely a no-op. Drop it from EXTRA_PRS." >&2
  fi
  if try_merge "refs/pr/${p}" "PR #${p} (${h:0:9})"; then
    extra_states+=("#${p}:merged")
  else
    extra_states+=("#${p}:MISSING")
  fi
done

# Local patches, applied after the merges and before the build. checkout -B above
# rebuilds the branch from master every run, so these cannot be carried as
# working-tree edits or stashes - 0001 alone is a silent 8x on cached turns.
# --3way lets them survive upstream moving the surrounding code. See
# patches/README.md.
for patch in "${patches[@]}"; do
  git -C "${WORKTREE}" apply --3way "${patch}" \
    || die "local patch $(basename "${patch}") no longer applies; fix it before building"
  echo "Applied $(basename "${patch}")."
done
# A --3way fallback on one patch can drop an earlier patch's hunk in the same file
# without an error (a since-deleted 0004 erased 0001's checkpoint offset on
# 2026-10-17). Check each patch's result is still in the tree; regenerate any that
# fall back.
for patch in "${patches[@]}"; do
  git -C "${WORKTREE}" apply -R --check "${patch}" 2>/dev/null \
    || die "local patch $(basename "${patch}") is not in the tree after applying; regenerate it (see patches/README.md)"
done

# The `local` cmake preset is tracked in this repo so every host builds the same
# way; -f repoints a link left from when it lived untracked in the main repo. The
# preset installs to ~/.local, where this build is the only one: Llama.app runs
# ~/.local/bin/llama (`llama serve`) and only accepts a real file at or above its
# pinned build number. Full build, because `cmake --install` installs every
# target and fails on any that were not built.
[[ -f "${SCRIPT_DIR}/CMakeUserPresets.json" ]] \
  || die "CMakeUserPresets.json missing from ${SCRIPT_DIR} (a global gitignore may have kept it out of git)"
ln -sfn "${SCRIPT_DIR}/CMakeUserPresets.json" "${WORKTREE}/CMakeUserPresets.json"

# Re-resolve OpenSSL on every configure. LLAMA_OPENSSL defaults ON, and CMake
# caches the absolute library path it finds; Homebrew deletes the old Cellar
# directory on upgrade, after which FindOpenSSL still reports OpenSSL_FOUND (the
# cache vars are non-empty) but skips creating OpenSSL::SSL (the dylib is gone),
# so configure fails with "links to OpenSSL::SSL but the target was not found".
# Clearing the three path vars re-runs the search; OPENSSL_ROOT_DIR points it at
# the versionless opt symlink, which brew repoints in place across upgrades.
ssl_opts=(-UOPENSSL_INCLUDE_DIR -UOPENSSL_SSL_LIBRARY -UOPENSSL_CRYPTO_LIBRARY)
if ssl_prefix="$(brew --prefix openssl@3 2>/dev/null)" && [[ -d "${ssl_prefix}" ]]; then
  ssl_opts+=(-DOPENSSL_ROOT_DIR="${ssl_prefix}")
fi

# CMake can pick CommandLineTools/SDKs/MacOSX.sdk as the sysroot, which
# a CLT update repointed to a 27.0 SDK on 2026-09-11 while xcode-select still
# resolves the Xcode ld (ld-1267). That ld rejects the new SDK's tbd files
# ("unknown architecture: arm64e.x1-macos"). Ask the toolchain xcode-select
# resolves for its own SDK instead, so ld and SDK always come from the same
# place.
sdk_opts=()
if sdk_path="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null)" && [[ -d "${sdk_path}" ]]; then
  sdk_opts+=(-DCMAKE_OSX_SYSROOT="${sdk_path}")
fi

echo "Building all targets (preset: local)..."
(cd "${WORKTREE}" && cmake --preset local "${ssl_opts[@]}" "${sdk_opts[@]}" >/dev/null) \
  || die "cmake configure failed"
# Explicit job count: the preset leaves the generator to each build dir, and a bare
# -j under Makefiles runs unlimited jobs, which LTO links turn into swap on 16 GB.
cmake --build "${WORKTREE}/build" -j "$(sysctl -n hw.ncpu)" \
  || die "build failed"

# Llama.app serves from ~/.local/bin/llama. Quit it before the install replaces
# that binary and its dylibs under the running server, then reopen it so it picks
# up the new build. Addressed by bundle id, so no process-name matching.
LLAMA_APP_ID="app.llama.Llama"
llama_app_running() {
  [[ "$(osascript -e "application id \"${LLAMA_APP_ID}\" is running" 2>/dev/null)" == "true" ]]
}
reopen_app=false
if llama_app_running; then
  echo "Quitting Llama.app for the install..."
  osascript -e "tell application id \"${LLAMA_APP_ID}\" to quit" >/dev/null \
    || die "could not quit Llama.app; install skipped"
  for _ in {1..30}; do
    llama_app_running || break
    sleep 0.5
  done
  llama_app_running && die "Llama.app did not quit within 15 s; install skipped"
  reopen_app=true
fi
install_ok=true
cmake --install "${WORKTREE}/build" >/dev/null || install_ok=false
if [[ "${reopen_app}" == true ]]; then
  echo "Reopening Llama.app..."
  open -b "${LLAMA_APP_ID}" || echo "warning: could not reopen Llama.app" >&2
fi
[[ "${install_ok}" == true ]] || die "install to ~/.local failed"

echo "${marker_key} ${extra_states[*]}" > "${MARKER}"
"${WORKTREE}/build/bin/llama-server" --version
for s in "${extra_states[@]}"; do
  case "${s##*:}" in
    merged)   echo "${s%%:*}: included." ;;
    upstream) echo "${s%%:*}: merged upstream, no longer carried separately." ;;
    MISSING)  echo "warning: ${s%%:*} is NOT in this build (see QWEN_NEXT.md)." >&2 ;;
  esac
done
# Repeated here because the state query runs before the merges and the build, far
# enough up the output to be scrolled away by the time the build finishes.
if [[ ${#closed_prs[@]} -gt 0 ]]; then
  echo "warning: CLOSED upstream but still carried: ${closed_prs[*]/#/#}" >&2
fi
echo "Done. The router picks this up via LLAMA_SERVER_BIN in <host>.env; Llama.app via ~/.local/bin/llama."
