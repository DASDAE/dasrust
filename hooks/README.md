# dascore hooks daso3 pins

`daso3-hooks-3.bundle` holds the seven commits of the local dascore branch `daso3-hooks-3` (tip 7764a70c, the commit `pyproject.toml` pins), on top of dascore dev 473df2f7. To restore the branch in a dascore clone that has 473df2f7:

    git fetch /path/to/DASO3/hooks/daso3-hooks-3.bundle daso3-hooks-3:daso3-hooks-3

The commit ids come back unchanged, so the pin resolves. Refresh the bundle whenever the pin moves.
