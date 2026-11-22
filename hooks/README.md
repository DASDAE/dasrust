# dascore hooks daso3 pins

`daso3-hooks-2.bundle` holds the seven commits of the local dascore branch `daso3-hooks-2` (tip 2acc27c4, the commit `pyproject.toml` pins), on top of dascore dev 924c528b. To restore the branch in a dascore clone that has 924c528b:

    git fetch /path/to/DASO3/hooks/daso3-hooks-2.bundle daso3-hooks-2:daso3-hooks-2

The commit ids come back unchanged, so the pin resolves. Refresh the bundle whenever the pin moves.
