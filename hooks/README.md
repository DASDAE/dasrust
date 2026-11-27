# dascore hooks daso3 pins

daso3 pins dascore dev c6007aee (`pyproject.toml`), which holds every hook daso3 has needed, so no hooks branch is pinned and no bundle is kept. uv fetches a `git+file` commit only through a branch or tag, so the local dascore clone holds the branch `daso3-dev` at the pinned commit (`git branch daso3-dev c6007aee`), moved forward when the pin moves along dev.

When daso3 next needs a hook dascore dev lacks, its branch is committed in the dascore worktree `worktrees/daso3-hooks`, the pin moves to that branch's tip, and a bundle of the branch's commits on top of dev goes here, so a dascore clone can restore it:

    git fetch /path/to/DASO3/hooks/<branch>.bundle <branch>:<branch>
