# dascore hooks daso3 pins

`daso3-hooks-4.bundle` holds the fifteen commits of the local dascore branch `daso3-hooks-4` (tip 09236c8b, the commit `pyproject.toml` pins), on top of dascore dev 865d88cd. To restore the branch in a dascore clone that has 865d88cd:

    git fetch /path/to/DASO3/hooks/daso3-hooks-4.bundle daso3-hooks-4:daso3-hooks-4

The commit ids come back unchanged, so the pin resolves. Refresh the bundle whenever the pin moves.
