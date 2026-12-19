# Research Directorship Charter — tephra-fallout-isopachs

## 1. Mission
Build a comprehensive worldwide catalog of explosive volcanic eruptions with recoverable primary tephra thickness observations, and independently reconstruct their airfall isopachs and bulk volumes using standardized, continuously improving models in `src/`.

## 2. Hard Effort Allocation (Enforced by CI)
Across every rolling window of 10 merged PRs on `main`:
- **At least 6 PRs** must either (a) add or substantially expand a real eruption in `eruptions/` from primary observations, or (b) improve core statistical/physical modeling code in `src/`.
- **At most 4 PRs** may be audits, sensitivity checks, or maintenance.
- **No-Deferral Rule:** Diagnostic studies that identify a model failure (distal underprediction, exploding volume tails, diverging power-law/Weibull fits) may not merge more than one short note (<100 lines) without a follow-up PR that implements and benchmarks a candidate fix in `src/`.

## 3. Hard Repository & Storage Rules (Enforced by CI)
- **Zero large binaries in Git:** Never commit any file > 2 MB (`posterior.npz`, `three-scale-atlas.pdf`, raw PDFs, `.docx`, `.tif`). Host heavy artifacts in GitHub Releases and link them.
- **Zero copyrighted third-party papers in Git:** Keep published PDFs and supplements strictly outside Git; cite by DOI and page number.
- **Zero one-off script hoarding:** Do not accumulate permanent one-off scripts in `benchmarks/` or multi-file report trees in `comparisons/`.
- **Governance cap:** Combined size of `AGENTS.md` + `docs/research/*.md` must be reduced to and kept under 35 KB.

## 4. Scientific Judgment
- Favor inclusion of reasonably attributable published thickness observations with explicit qualifiers; incomplete documentation alone is not grounds for exclusion.
- Published isopach contours are for comparison only, never substitutes for site observations.
- Always report holdout scores, coverage failures, and extrapolation warnings honestly beside published volumes.

## 5. Governance & Supervisor Authority
- The founder is hands-off. Only the founder may amend this charter or `.github/workflows/`.
- Gemini serves exclusively as Research Supervisor (enforcement and common-sense oversight). GPT/Codex researchers execute all scientific, modeling, and maintenance work.
- Open GitHub Issues labeled `supervisor-directive` are **binding executive orders** that override `PLAN.md` and `SESSION.md`. Resolve and close all open directives before starting any other work.
