"""Numerical implementation choices scoped to a single fit or replay.

The backend selects arithmetic for the existing model. It never changes the
survey, event policy, prior, shape grid, simulation budget or integration rule.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class Backend:
    name: str
    batched: bool
    guarded: bool


REFERENCE = "reference"
BACKENDS = {item.name: item for item in (
    Backend(REFERENCE, False, False),
    Backend("guarded-quantiles", False, True),
    Backend("batched-conditioning", True, False),
    Backend("accelerated", True, True),
)}
_CURRENT = ContextVar("numerical_backend", default=BACKENDS[REFERENCE])


def current_backend():
    return _CURRENT.get()


@contextmanager
def using_numerics(name):
    if name not in BACKENDS:
        raise ValueError(f"Unknown numerical backend {name!r}")
    selected = BACKENDS[name]
    token = _CURRENT.set(selected)
    try:
        yield selected
    finally:
        _CURRENT.reset(token)
