# llamacpp-ini - llama.cpp router configuration and model syncing

- builds must be run outside the sandbox

## Pending on samm-mbp (changed on the MacBook Air, 2026-12-20)

`update-mtp-build.sh` was made to work on the Air (`samm-mba`). If `hostname -s` is `samm-mbp`, do this before its next run there, then delete this section:

- `CMakeUserPresets.json` (the `local` preset) is now tracked in this repo; `.gitignore` re-includes it past the global gitignore. The script links the worktree to it with `ln -sfn`, replacing the link to `~/git/llama.cpp/CMakeUserPresets.json`. That original file is left alone.
- The repo copy was rebuilt from the docs because samm-mbp was unreachable, so diff it against the original. Move any setting the original has into the repo copy, keeping it free of host-specific paths since the M1 Air builds from it too. Skip `CMAKE_OSX_SYSROOT`, which the script sets from `xcrun`.
- Keep `CMAKE_INSTALL_RPATH = @loader_path/../lib` unless the original solves rpath another way. Without it `~/.local/bin/llama` can't load `~/.local/lib`.
- Delete `~/git/llama.cpp-pr27836/build` before the first run. Otherwise its cache keeps values from the old preset, so diffing the preset files would not show what actually gets built. The preset sets no generator, and the script passes an explicit `-j`.
- If `~/git/llama.cpp` is shallow, the first run unshallows it (large fetch). Llama.app skips binaries below its pinned build number, which is the commit count.
- After the run, `~/.local/bin/llama --version` should show a build number above the app's own prebuilt (12970 on 2026-12-20), and `pgrep -fl "llama serve"` should show Llama.app running `~/.local/bin/llama`.
