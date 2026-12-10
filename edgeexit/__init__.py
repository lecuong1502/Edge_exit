"""EdgeExit offline tier.

Everything in this package runs offline and never on a measured path (ADR-0002).
The engine, NanoInfer, lives in ``nanoinfer/`` and is driven through files and CLIs.
"""

from importlib.metadata import version as _version

__version__ = _version("edgeexit")
