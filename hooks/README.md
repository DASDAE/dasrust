# dascore hooks daso3 pins

`daso3-hooks-7.bundle` holds the eight commits of the local dascore branch `daso3-hooks-7` (tip cc20c0ec, the commit `pyproject.toml` pins), on top of dascore dev cf323c87. To restore the branch in a dascore clone that has cf323c87:

    git fetch /path/to/DASO3/hooks/daso3-hooks-7.bundle daso3-hooks-7:daso3-hooks-7

The commit ids come back unchanged, so the pin resolves. Refresh the bundle whenever the pin moves.
