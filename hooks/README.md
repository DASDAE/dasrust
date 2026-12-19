# dascore hooks dasrust pins

dasrust pins the dascore release 1.0.0b1 from PyPI (`dascore==1.0.0b1` in `pyproject.toml`), since it holds every hook dasrust has needed; no hooks branch is pinned and no bundle is kept. Built-in readers are native only while the installed dascore reports that version (a local part such as `+local` allowed, as `==` allows it); a checkout past the tag reports a `.dev` version and reads through dascore.

When dasrust next needs a hook dascore lacks, its branch is committed in the dascore worktree `worktrees/daso3-hooks`, never pushed, and the pin moves to that branch's tip through the local clone (`git+file:///home/derrick/Gits/dascore@<commit>`). The pin's parser (`crates/dasrust-core/src/io/pin.rs`, which the bindings' build script reads) and the reader gate (`crates/dasrust-py/src/io/eligible.rs`) then need back the commit form they had before 1.0.0b1. A bundle of the branch's commits on top of dev then goes here, so a dascore clone can restore it:

    git fetch /path/to/dasrust/hooks/<branch>.bundle <branch>:<branch>

The commit ids come back unchanged, so the pin resolves. When the hooks reach a release, the pin goes back to PyPI and the bundle goes.

Before moving the pin, run `python scripts/pin_changes.py OLD NEW --repo /path/to/dascore` with the two pins' commits (1.0.0b1 is d36b3e18). It shows `git diff --stat` for changed files in `docs/follows.toml` and the modules in `python/dasrust/borrowed.toml`; inspect those diffs and run boundary checks. Update both dependency entries in `pyproject.toml`, which also supplies the native reader gate's build-time pin. No function hashes need updating.
