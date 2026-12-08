#!/usr/bin/env bash
set -euo pipefail

# Copy GGUF models from the Hugging Face cache (where Llama.app downloads them) to
# a plain models directory on another host. Pick models with fzf; each lands in
# its own folder named after the model file, holding the model (all split parts)
# plus the repo's mmproj / MTP / engram files, under their real names.
#
# Usage: ./copy-hf-models.sh [extra rsync args, e.g. -n for a dry run]
# Env:   HF_COPY_HOST  rsync/ssh target, e.g. user@host (default root@nas); set
#                       it empty to copy to a local directory
#        HF_COPY_DIR   models directory on that host (default /mnt/llm/models)
#        HF_HUB_CACHE / HF_HOME  where the Hugging Face cache lives

HOST="${HF_COPY_HOST-root@nas}"
DIR="${HF_COPY_DIR:-/mnt/llm/models}"
DEST="${HOST:+${HOST}:}${DIR}"
CACHE="${HF_HUB_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/hub}"

die() {
  echo "Error: ${1}" >&2
  exit 1
}

command -v fzf >/dev/null || die "fzf not found (brew install fzf)"
[[ -d "${CACHE}" ]] || die "no Hugging Face cache at ${CACHE}"

tmp="$(mktemp -d "${TMPDIR:-/tmp}/hf-copy.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

# Companion files ship beside the model and belong with every quant of the repo.
is_extra() {
  local name="${1,,}"
  [[ "${name}" == mmproj* || "${name}" == *mtp* || "${name}" == *engram* ]]
}

# Index: one line per model with its name, size, repo and files (absolute snapshot
# paths joined by "|"). Snapshots are read newest first and the first copy of each
# relative path wins, so a file re-downloaded at a later revision replaces the
# old one. find -L -type f skips links whose blob is gone (interrupted or pruned).
declare -A seen mains
index="${tmp}/index"
for repo_dir in "${CACHE}"/models--*; do
  [[ -d "${repo_dir}/snapshots" ]] || continue
  repo="${repo_dir##*/models--}"
  repo="${repo/--//}"
  seen=()
  mains=()
  extras=""
  # shellcheck disable=SC2012 # snapshot dirs are commit hashes; ls -t gives mtime order
  while IFS= read -r snap; do
    while IFS= read -r -d '' f; do
      rel="${f#"${snap}"/}"
      [[ -z "${seen[${rel}]:-}" ]] || continue
      seen["${rel}"]=1
      base="${f##*/}"
      if is_extra "${base}"; then
        extras+="${f}|"
      else
        stem="$(sed -E 's/(-[0-9]{5}-of-[0-9]{5})?\.gguf$//' <<<"${base}")"
        mains["${stem}"]+="${f}|"
      fi
    done < <(find -L "${snap}" -type f -name '*.gguf' -print0)
  done < <(ls -td "${repo_dir}"/snapshots/*/ | sed 's|/$||')
  for stem in "${!mains[@]}"; do
    list="${mains[${stem}]}${extras}"
    list="${list%|}"
    size="$(printf '%s' "${list}" | tr '|' '\0' | xargs -0 du -chL | tail -1 | cut -f1)"
    printf '%s\t%s\t%s\t%s\n' "${stem}" "${size}" "${repo}" "${list}"
  done
done >"${index}"

[[ -s "${index}" ]] || die "no GGUF models found in ${CACHE}"

selected="$(
  sort -f "${index}" | fzf --multi --delimiter='\t' --with-nth=1,2,3 \
    --header="Tab to select, Enter to copy to ${DEST}" \
    --preview="tr '|' '\n' <<<{4} | sed 's|.*/||'" --preview-window=down,30%
)" || exit 0

while IFS=$'\t' read -r stem _ repo list; do
  stage="${tmp}/${stem}"
  mkdir -p "${stage}"
  IFS='|' read -ra paths <<<"${list}"
  for p in "${paths[@]}"; do
    ln -s "${p}" "${stage}/${p##*/}"
  done
  echo "==> ${repo}: ${stem} -> ${DEST}/${stem}/"
  # -L sends the blob each name links to. No -a: as root on the far side it would
  # keep this Mac's uid/gid, so only times are kept (reruns skip unchanged files).
  # --append-verify resumes an interrupted file in place instead of rebuilding it
  # through a delta pass, and resends it whole if the final checksum disagrees.
  rsync -rtLh --append-verify --info=progress2 "$@" "${stage}/" "${DEST}/${stem}/"
done <<<"${selected}"
