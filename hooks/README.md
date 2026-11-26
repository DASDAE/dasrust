# dascore hooks daso3 pins

`daso3-hooks-6.bundle` holds the seven commits of the local dascore branch `daso3-hooks-6` (tip 5ca0205e, the commit `pyproject.toml` pins), on top of dascore dev cf323c87. To restore the branch in a dascore clone that has cf323c87:

    git fetch /path/to/DASO3/hooks/daso3-hooks-6.bundle daso3-hooks-6:daso3-hooks-6

The commit ids come back unchanged, so the pin resolves. Refresh the bundle whenever the pin moves.
