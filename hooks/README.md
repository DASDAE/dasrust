# dascore hooks dasrust pins

dasrust pins dascore 15645889d on dev through GitHub (`git+https://github.com/DASDAE/dascore@<commit>` in `pyproject.toml`), since dev holds every hook dasrust has needed; no hooks branch is pinned and no bundle is kept.

When dasrust next needs a hook dascore dev lacks, its branch is committed in the dascore worktree `worktrees/daso3-hooks`, never pushed, and the pin moves to that branch's tip through the local clone (`git+file:///home/derrick/Gits/dascore@<commit>`). A bundle of the branch's commits on top of dev then goes here, so a dascore clone can restore it:

    git fetch /path/to/dasrust/hooks/<branch>.bundle <branch>:<branch>

The commit ids come back unchanged, so the pin resolves. When the hooks reach dev, the pin goes back to GitHub and the bundle goes.

Before moving the pin, run `python scripts/pin_changes.py OLD NEW --repo /path/to/dascore`. It shows `git diff --stat` for changed files in `docs/follows.toml` and the modules in `python/dasrust/borrowed.toml`; inspect those diffs and run boundary checks. Update both dependency entries in `pyproject.toml`, which also supplies the native reader gate's build-time pin. No function hashes need updating.
