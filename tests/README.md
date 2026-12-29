# Verification tests

Install `.[test]` and run `python -m pytest -q`. Tests cover the audited field inputs, reported minima and bounds, angular geometry, source separation, posterior and draw volume replays, contour support and map rendering.

Run `python -m scripts.publish_catalogue --verify` to verify all published packets and `python scripts/check_repository_navigation.py` to check the case, evidence and documentation links. [Validation](../docs/VALIDATION.md) · [Source benchmarks](../benchmarks/README.md)
