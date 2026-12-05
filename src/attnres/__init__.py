"""CUDA BF16 Attention Residuals with full-width values and sliced tail keys."""

# Keep the version available from a source checkout as well as an installed
# distribution.  The project version in ``pyproject.toml`` is intentionally
# kept in sync with this value.
__version__ = "2.1.0+idlr.11"

from .api import attnres
from .modules import LearnedQuery
from .multiquery import attnres_multi, attnres_selected

__all__ = [
    "IDLRBlock",
    "IDLRRoute",
    "IDLRState",
    "RoutingTransform",
    "attnres_routed",
    "LearnedQuery",
    "__version__",
    "attnres",
    "attnres_multi",
    "attnres_selected",
]

def __getattr__(name):
    if name in ("IDLRBlock", "IDLRRoute", "IDLRState"):
        from .idlr import IDLRBlock, IDLRRoute, IDLRState
        globals().update(IDLRBlock=IDLRBlock, IDLRRoute=IDLRRoute, IDLRState=IDLRState)
        return globals()[name]
    if name in ("RoutingTransform", "attnres_routed"):
        from .routing import RoutingTransform, attnres_routed
        globals().update(RoutingTransform=RoutingTransform, attnres_routed=attnres_routed)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
