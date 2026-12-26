"""Audited pairs for read-only replay of the original Chaitén influence experiments."""

import hashlib
import json


# Archived recipe -> exact compatible reader recipe. Only challenge.verify
# (grid round-trip) and the two calls to matches in verify changed.
# The coastal plan now links to the same historical fit at a pinned revision.
# Production, checkpoint and packet generation continue to use live hashes.
_READERS = {
    # Coastal site
    "2ec67961c56bce0a8b70ffca959024a9c00799987a9a007e1345bced6134ec68":
    "2686090d53c083e61107a7d612e6b8de3a68072f4ca7ceaebe531586752c47b3",
    # Lago Teo. Only the replay paths and corresponding plan and provenance hashes moved.
    "672607222c07008653c7a3dbea79c7da9e07a46b8b6eae97854035d9bcacdd0c":
    "9f21af09234774a4455133b807d9e2a12ea5161ac3c1b1328140b38e37654eed",
}


def _key(recipe):
    encoded = json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def matches(archived, current):
    """Bind the full plan, settings and scorer set on both sides of a review."""
    source = _key(archived)
    target = _key(current)
    return source == target or _READERS.get(source) == target
