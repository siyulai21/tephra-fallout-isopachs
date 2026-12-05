# Wrapped fallout reconstruction

- [CLI](cli.py) loads an audited input and runs the fit or volume calculation.
- [Core](core/README.md) supplies observations, geometry, likelihoods and training-only validation.
- [Wrapped angular covariance](models/wrapped_angular/README.md) fits a shared thickness field to all accepted observations.
- [Visualization](visualization/README.md) renders the signed median field and verifies its integral.
- [Thickness–area estimates](thickness_area/estimates.py) choose contour ranks and integrate the three empirical tail continuations.
