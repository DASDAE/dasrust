# dascore hooks daso3 pins

`daso3-hooks-5.bundle` holds the seventeen commits of the local dascore branch `daso3-hooks-5` (tip a9fcbcb1, the commit `pyproject.toml` pins), on top of dascore dev 4da98a87. To restore the branch in a dascore clone that has 4da98a87:

    git fetch /path/to/DASO3/hooks/daso3-hooks-5.bundle daso3-hooks-5:daso3-hooks-5

The commit ids come back unchanged, so the pin resolves. Refresh the bundle whenever the pin moves.
