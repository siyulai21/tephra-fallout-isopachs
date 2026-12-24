# Fallout reconstruction

- [CLI](cli.py) loads an audited input and runs the fit or volume calculation.
- [Core](core/README.md) supplies observations, geometry, likelihoods and training-only validation.
- [Preferred models](models/README.md) include the primary Angular Reach + gap and flank thinning and second-choice Angular Reach + smooth narrow.
- [Publication](publication/packet.py) checks model, grid, input and split identities and publishes the signed maps and four volumes.
- [Wrapped angular covariance](models/wrapped_angular/README.md) fits a shared thickness field to all accepted observations.
- [Visualization](visualization/README.md) renders the signed median field and verifies its integral.
- [Thickness–area estimates](thickness_area/estimates.py) choose contour ranks and integrate the three empirical tail continuations.
