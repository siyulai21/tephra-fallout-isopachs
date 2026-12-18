# Does the change in directional support explain the endpoint result?

18 December 2026 UTC. Exploratory follow-up after seeing the endpoint and four-profile challenges in the [frozen roster](ROSTER.md). Adding the 13 sample locations activates the local directional term. The same four withheld exposures have much larger median prediction errors with the additional samples. The first tests therefore combine a change of measurements with a change of model behaviour.

Repeat `endpoints`, `distinct` and `withhold-endpoints` with the continuation fixed to `crosswind-polar`, the mode already selected without these sites. Keep data, engine, held rows and diagnostics unchanged. Require identical input hashes within each pair. Compare the integral, 1 and 10 cm areas, and typical error factor (exponential of mean absolute log error) for the same four profiles. Use the main study's descriptive cutoffs. If holding the mode removes the deterioration, revisit the directional term. If the failure persists, switching the term cannot explain it on its own.

The polar model still learns angular support from the training sites. This is a control for the local directional term only. It cannot isolate values from every effect of site geometry. No change to the published model or new validation claim.
