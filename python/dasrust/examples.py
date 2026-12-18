"""dascore's examples, their patches and spools as dasrust's."""

from dasrust._engine import example as __getattr__  # noqa: F401
from dasrust._engine import get_example_patch as get_example_patch
from dasrust._engine import get_example_spool as get_example_spool
