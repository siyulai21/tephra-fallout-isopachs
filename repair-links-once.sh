python3 - << 'PY'
import re, pathlib

ARCHIVE_URL = "https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive"
DEAD_TARGETS = (
    "docs/research/work/",
    "work/andes.md",
    "target-robustness.md",
    "quantile-ranks.md",
    "report-refitting.md",
    "paired-visits.md",
    "visit-order.md",
)

FILES = [
    "comparisons/README.md",
    "comparisons/phase-fields/mazama/README.md",
    "comparisons/phase-fields/winds/README.md",
    "comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/selection/PLAN.md",
    "comparisons/wrapped-angular-covariance/calibration/monte-carlo/README.md",
    "comparisons/wrapped-angular-covariance/idw-control/HELENS-TARGETS.md",
    "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/routes/PLAN.md",
    "comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/routes/README.md",
    "data/audits/Pinatubo-1991/reaudit/README.md",
    "data/audits/aniakchak-1931/reconstruction/READINGS.md",
    "data/audits/aniakchak-1931/reconstruction/README.md",
    "data/audits/calbuco-2015/primary/README.md",
    "data/audits/cotopaxi/DESIGN.md",
    "data/audits/tambora-1815/README.md",
    "data/audits/tambora-1815/marine/EVIDENCE.md",
    "docs/methods/reported-minimum-fitting.md",
    "docs/methods/wrapped-angular-covariance.md",
    "docs/research/DECISIONS.md",
    "docs/research/PLAN.md",
]

pattern = re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
for rel in FILES:
    p = pathlib.Path(rel)
    txt = p.read_text()
    def repl(m):
        label, target = m.group(1), m.group(2)
        if any(dead in target for dead in DEAD_TARGETS):
            return f"[{label}]({ARCHIVE_URL})"
        return m.group(0)
    new_txt = pattern.sub(repl, txt)
    if new_txt != txt:
        p.write_text(new_txt)
        print("Fixed:", rel)
PY

