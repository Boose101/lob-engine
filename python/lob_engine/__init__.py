"""Python interface to the lob-engine limit order book.

The compiled extension is optional at import time, so pure-Python parts stay
usable in a source checkout where it has not been built.
"""

# Only a missing extension is tolerated; one that is present but fails to load
# raises a plain ImportError, which should surface.
try:
    from ._core import __version__
except ModuleNotFoundError:
    __version__ = "0.0.0+unbuilt"

__all__ = ["__version__"]
