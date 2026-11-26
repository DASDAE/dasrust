# dascore hooks daso3 pins

`daso3-hooks-8.bundle` holds the five commits of the local dascore branch `daso3-hooks-8` (tip d190d959, the commit `pyproject.toml` pins), on top of dascore dev d6c67d0f. To restore the branch in a dascore clone that has d6c67d0f:

    git fetch /path/to/DASO3/hooks/daso3-hooks-8.bundle daso3-hooks-8:daso3-hooks-8

The commit ids come back unchanged, so the pin resolves. Refresh the bundle whenever the pin moves.
