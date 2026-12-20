"""Compatibility for historical replay scripts and the legacy installed CLI."""

from importlib.util import find_spec
import sys

# Source checkouts already expose the subpackage, even before installation.
if find_spec(__name__ + ".empirical_isopach") is None:
    import empirical_isopach
    sys.modules[__name__ + ".empirical_isopach"] = empirical_isopach

from .empirical_isopach.core import projection as Laea

sys.modules[__name__ + ".Laea"] = Laea
