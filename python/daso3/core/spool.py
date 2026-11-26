"""daso3's Spool: a spool by dascore's interface, its verbs the engine's."""

from dascore.core.interfaces import BaseSpool as BaseSpool

from daso3 import _engine

Spool = _engine.spool_class()
spool = _engine.spool
