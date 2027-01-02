"""Verify registered field evidence and sensitivity checks in a checkout or CI."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from src.empirical_isopach.core.catalog import datasets

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Check:
    """Each command checks the listed cases together, in a clean Python process."""

    command: str
    cases: tuple[str, ...]

    def argv(self):
        return (sys.executable, "-m", "benchmarks." + self.command.split()[0], *self.command.split()[1:])


JAPAN = ("aira-osumi", "shikotsu-1")
MOCHO = ("mocho-neltume", "mocho-pirehueico", "mocho-huilo", "mocho-enco")
TOYA_CAULLE = ("toya", "cordon-caulle-2011")
# Source replay and field sensitivity are distinct. The names are explicit so
# removing a check or adding an edition without replay is visible in review.
CHECKS = (
    Check("minimum_fit_inputs --direct-sections al-madinah-1256", ("al-madinah-1256",)),
    Check("minimum_fit_inputs --direct-sections sii-aks-1700", ("sii-aks-1700",)),
    Check("minimum_fit_inputs --direct-sections kilauea-1924", ("kilauea-1924",)),
    Check("minimum_fit_inputs --direct-sections corbetti-wkyp", ("corbetti-wkyp",)),
    Check("minimum_fit_inputs --direct-sections upper-scoriae-2", ("upper-scoriae-2",)),
    Check("minimum_fit_inputs --direct-sections vourvoulos", ("vourvoulos",)),
    Check("minimum_fit_inputs --direct-sections raluan-scoria", ("raluan-scoria",)),
    Check("minimum_fit_inputs --direct-sections cotopaxi-layer-3", ("cotopaxi-layer-3",)),
    Check("minimum_fit_inputs --direct-sections cotopaxi-layer-5", ("cotopaxi-layer-5",)),
    Check("minimum_fit_inputs --bed-sums kurile-lake-ko", ("kurile-lake-ko",)),
    Check("minimum_fit_inputs --bed-sums belbashani", ("belbashani",)),
    Check("minimum_fit_inputs --direct-sections cape-tripiti", ("cape-tripiti",)),
    Check("minimum_fit_inputs --direct-sections kolumbo-1650", ("kolumbo-1650",)),
    Check("minimum_fit_inputs --phase-sums deception-island-1967", ("deception-island-1967",)),
    Check("minimum_fit_inputs --phase-sums deception-island-1969", ("deception-island-1969",)),
    Check("minimum_fit_inputs --phase-sums deception-island-1970", ("deception-island-1970",)),
    Check("minimum_fit_inputs --phase-sums kusatsu-shirane-2018", ("kusatsu-shirane-2018",)),
    Check("minimum_fit_inputs --phase-sums taranaki-paetahi-a", ("taranaki-paetahi-a",)),
    Check("minimum_fit_inputs --phase-sums taranaki-paetahi-c", ("taranaki-paetahi-c",)),
    Check("minimum_fit_inputs --phase-sums los-chocoyos", ("los-chocoyos",)),
    Check("minimum_fit_inputs --phase-sums bishop-tuff", ("bishop-tuff",)),
    Check("minimum_fit_inputs --phase-sums katla-1918", ("katla-1918",)),
    Check("minimum_fit_inputs --phase-sums nisyros-lower-pumice", ("nisyros-lower-pumice",)),
    Check("minimum_fit_inputs --direct-sections nisyros-upper-pumice", ("nisyros-upper-pumice",)),
    Check("minimum_fit_inputs --direct-sections milos-firiplaka", ("milos-firiplaka",)),
    Check("minimum_fit_inputs --direct-sections hudson-ho", ("hudson-ho",)),
    Check("minimum_fit_inputs --direct-sections hudson-h1", ("hudson-h1",)),
    Check("minimum_fit_inputs --direct-sections hudson-h2", ("hudson-h2",)),
    Check("minimum_fit_inputs --direct-sections maca-mac1", ("maca-mac1",)),
    Check("minimum_fit_inputs --phase-sums cape-thera", ("cape-thera",)),
    Check("minimum_fit_inputs --phase-sums middle-pumice", ("middle-pumice",)),
    Check("minimum_fit_inputs --phase-sums upper-scoriae-1", ("upper-scoriae-1",)),
    Check("minimum_fit_inputs --phase-sums cerro-blanco", ("cerro-blanco",)),
    Check("minimum_fit_inputs --phase-sums lower-pumice-2", ("lower-pumice-2",)),
    Check("minimum_fit_inputs --phase-sums okmok-ii", ("okmok-ii",)),
    Check("minimum_fit_inputs --phase-sums akutan-nateekin", ("akutan-nateekin",)),
    Check("minimum_fit_inputs --phase-sums akutan-1600", ("akutan-1600",)),
    Check("minimum_fit_inputs --phase-sums taupo-oruanui", ("taupo-oruanui",)),
    Check("minimum_fit_inputs --phase-sums fuji-enryaku", ("fuji-enryaku",)),
    Check("minimum_fit_inputs --phase-sums fuji-s19", ("fuji-s19",)),
    Check("minimum_fit_inputs --phase-sums mocho-hua-hum", ("mocho-hua-hum",)),
    Check("minimum_fit_inputs --phase-sums fuji-s13", ("fuji-s13",)),
    Check("minimum_fit_inputs --phase-sums fuji-s17", ("fuji-s17",)),
    Check("minimum_fit_inputs --phase-sums fuji-ginmeisui", ("fuji-ginmeisui",)),
    Check("minimum_fit_inputs --phase-sums glacier-peak-g", ("glacier-peak-g",)),
    Check("minimum_fit_inputs --phase-sums glacier-peak-b", ("glacier-peak-b",)),
    Check("minimum_fit_inputs --phase-sums fuji-nishifutatsuzuka", ("fuji-nishifutatsuzuka",)),
    Check("minimum_fit_inputs --phase-sums fuji-su-1", ("fuji-su-1",)),
    Check("minimum_fit_inputs --phase-sums fuji-su-6", ("fuji-su-6",)),
    Check("minimum_fit_inputs --phase-sums fuji-su-7", ("fuji-su-7",)),
    Check("minimum_fit_inputs --phase-sums etna-122-bce", ("etna-122-bce",)),
    Check("minimum_fit_inputs --phase-sums rungwe-pumice", ("rungwe-pumice",)),
    Check("minimum_fit_inputs --phase-sums isongole-pumice", ("isongole-pumice",)),
    Check("minimum_fit_inputs --phase-sums fuji-futatsuzuka", ("fuji-futatsuzuka",)),
    Check("minimum_fit_inputs --phase-sums fuji-aramaki", ("fuji-aramaki",)),
    Check("minimum_fit_inputs --phase-sums whakamaru-rangitawa", ("whakamaru-rangitawa",)),
    Check("minimum_fit_inputs --phase-sums aguilera-a1", ("aguilera-a1",)),
    Check("minimum_fit_inputs --phase-sums fuji-omuro", ("fuji-omuro",)),
    Check("minimum_fit_inputs --phase-sums makushin-driftwood", ("makushin-driftwood",)),
    Check("minimum_fit_inputs --phase-sums makushin-valley", ("makushin-valley",)),
    Check("minimum_fit_inputs --phase-sums misti-sacarosa", ("misti-sacarosa",)),
    Check("minimum_fit_inputs --phase-sums michinmahuida-lepue", ("michinmahuida-lepue",)),
    Check("minimum_fit_inputs --phase-sums monte-burney-mb1", ("monte-burney-mb1",)),
    Check("minimum_fit_inputs --phase-sums pelee-p1", ("pelee-p1",)),
    Check("minimum_fit_inputs --phase-sums pelee-p2", ("pelee-p2",)),
    Check("minimum_fit_inputs --phase-sums pelee-p5", ("pelee-p5",)),
    Check("minimum_fit_inputs --phase-sums zavaritskii-1831", ("zavaritskii-1831",)),
    Check("minimum_fit_inputs --direct-sections mentolat-men1", ("mentolat-men1",)),
    Check("minimum_fit_inputs --direct-sections monte-burney-mb2", ("monte-burney-mb2",)),
    Check("minimum_fit_inputs --direct-sections salak-orange-tuff", ("salak-orange-tuff",)),
    Check("pacific_salak_registration --verify", ("salak-orange-tuff",)),
    Check("pacific_salak_marks --verify", ("salak-orange-tuff",)),
    Check("pacific_salak_visual --verify", ("salak-orange-tuff",)),
    Check("spurr_1992 --verify", ("spurr-1992",)),
    Check("spurr_1992_archive --verify", ("spurr-1992",)),
    Check("mazama_young_centroids --verify", ("mazama",)),
    Check("phase_sources --verify-companions", ("b-tm", "mazama", "aniakchak-1931-t1", "aira-osumi",
                                               "pinatubo-1991-layer-c", "taupo-232", "askja-1875",
                                               "el-chichon-1982", "hudson-1991", "calbuco-2015")),
    Check("verify_btm_two_phase", ("b-tm",)),
    Check("european_airfall --verify", ("laacher-see", "campanian-ignimbrite")),
    Check("toya_caulle_airfall --verify", TOYA_CAULLE),
    Check("japanese_caldera_airfall --verify", JAPAN),
    Check("askja_airfall --verify", ("askja-1875",)),
    Check("veidivotn", ("veidivotn-1477",)),
    Check("st_vincent_airfall", ("soufriere-st-vincent-2021",)),
    Check("st_vincent_sequence", ("soufriere-st-vincent-2021",)),
    Check("minimum_fit_inputs --bed-sums cerro-negro-1995", ("cerro-negro-1995",)),
    Check("minimum_fit_inputs --bed-sums kelud-2014", ("kelud-2014",)),
    Check("minimum_fit_inputs --bed-sums reclus-r1", ("reclus-r1",)),
    Check("minimum_fit_inputs --bed-sums santa-maria-1902", ("santa-maria-1902",)),
    Check("minimum_fit_inputs --bed-sums sunset-crater-1085", ("sunset-crater-1085",)),
    Check("minimum_fit_inputs --bed-sums oldoinyo-lengai-2007", ("oldoinyo-lengai-2007",)),
    Check("hunga", ("hunga-2022",)),
    Check("novarupta", ("novarupta-1912",)),
    Check("reventador", ("reventador-2002",)),
    Check("aniakchak_1931_replay", ("aniakchak-1931-t1",)),
    Check("andes_calbuco --verify", ("calbuco-2015",)),
    Check("andes_calbuco_primary --verify", ("calbuco-2015",)),
    Check("andes_calbuco_water --verify", ("calbuco-2015",)),
    Check("tajogaite_airfall --verify", ("tajogaite-2021",)),
    Check("tajogaite_shoreline --verify", ("tajogaite-2021",)),
    Check("chichon_airfall --verify", ("el-chichon-1982",)),
    Check("fuji_airfall --verify", ("fuji-1707",)),
    Check("fuji_speedway --verify", ("fuji-1707",)),
    Check("helens_airfall --verify", ("mount-st-helens-1980",)),
    Check("helens_reinspection --verify", ("mount-st-helens-1980",)),
    Check("helens_davis", ("mount-st-helens-1980",)),
    Check("helens_loading --verify", ("mount-st-helens-1980",)),
    Check("helens_montana --verify", ("mount-st-helens-1980",)),
    Check("helens_wood --verify", ("mount-st-helens-1980",)),
    Check("hudson_airfall --verify", ("hudson-1991",)),
    Check("kikai_airfall --verify", ("kikai-akahoya",)),
    Check("mediterranean_airfall --verify", ("vesuvius-pollena-472", "vesuvius-1631")),
    Check("nz_airfall --verify", ("taupo-232",)),
    Check("fontijn_airfall --verify", MOCHO),
    Check("liquine_registration --verify", MOCHO),
    Check("mocho_airfall --verify", MOCHO),
    Check("pinatubo", ("pinatubo-1991-layer-c",)),
    Check("pinatubo_offshore", ("pinatubo-1991-layer-c",)),
    Check("pinatubo_archive_review", ("pinatubo-1991-layer-c",)),
    Check("ilopango", ("ilopango-tbj",)),
    Check("ilopango_total_airfall", ("ilopango-tbj",)),
    Check("sakurajima_historical --verify", ("sakurajima-bunmei", "sakurajima-anei")),
    Check("minimum_fit_inputs --phase-sums atitlan-w", ("atitlan-w",)),
    Check("minimum_fit_inputs --phase-sums sakurajima-p7", ("sakurajima-p7",)),
    Check("minimum_fit_inputs --phase-sums sakurajima-take", ("sakurajima-take",)),
    Check("minimum_fit_inputs --phase-sums sakurajima-tenpyo-hoji", ("sakurajima-tenpyo-hoji",)),
    Check("minimum_fit_inputs --phase-sums sakurajima-p11", ("sakurajima-p11",)),
    Check("minimum_fit_inputs --phase-sums sakurajima-p13", ("sakurajima-p13",)),
    Check("minimum_fit_inputs --phase-sums sakurajima-p12", ("sakurajima-p12",)),
    Check("minimum_fit_inputs --phase-sums sakurajima-p15", ("sakurajima-p15",)),
    Check("minimum_fit_inputs --phase-sums sakurajima-p17", ("sakurajima-p17",)),
    Check("sakurajima_satsuma", ("sakurajima-satsuma",)),
    Check("ytt", ("ytt",)),
    Check("minoan_occurrences", ("minoan",)),
    Check("aso_occurrence_evidence", ("aso-4",)),
    Check("tambora_archive --verify", ("tambora",)),
    Check("tambora_readings", ("tambora",)),
    Check("tambora_marine", ("tambora",)),
    Check("tambora_land", ("tambora",)),
    Check("tambora_trenches", ("tambora",)),
)
SENSITIVITY = (
    Check("tajogaite_profiles --verify", ("tajogaite-2021",)),
    Check("tajogaite_sensitivity --verify", ("tajogaite-2021",)),
    Check("helens_wood --verify --fit", ("mount-st-helens-1980",)),
)
PENDING = frozenset()


def validate(records):
    slugs = {r["slug"] for r in records}
    source = {s for c in CHECKS for s in c.cases}
    if len(slugs) != len(records):
        raise ValueError("Duplicate case in dataset registry")
    missing, unknown = slugs - source, source - slugs
    if missing != PENDING or unknown:
        raise ValueError(f"Update source replay coverage. Missing {sorted(missing)}, unknown {sorted(unknown)}")
    if {r["slug"] for r in records if not r.get("audit")} != PENDING:
        raise ValueError("Update the explicit list of surveys without registered audits")
    for check in (*CHECKS, *SENSITIVITY):
        if not check.cases or not set(check.cases) <= slugs:
            raise ValueError(f"Unregistered or empty check: {check.command}")
    return slugs


def plan(records, requested=None):
    slugs = validate(records)
    selected = set(requested or slugs)
    if unknown := selected - slugs:
        raise ValueError(f"Unregistered surveys: {sorted(unknown)}")
    # The translation is cheap, and includes a check of the catalogue-wide policy.
    yield Check("minimum_fit_inputs", tuple(sorted(slugs)))
    for check in (*CHECKS, *SENSITIVITY):
        if selected.intersection(check.cases):
            yield check


def check_source_files(record, root=ROOT / "data"):
    """Verify audits that supply a fitting digest and a data-relative file manifest."""
    if not record.get("audit"):
        return
    audit = json.loads((root / record["audit"]).read_bytes())
    if "fitting_sha256" not in audit or "files" not in audit:
        return
    for name, expected in [*audit["files"].items(), (record["file"], audit["fitting_sha256"])]:
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Check source edition for {record['slug']}: {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", action="append", metavar="SLUG", help="Only relevant checks. May be repeated.")
    p.add_argument("--list", action="store_true", help="Print the commands without running them")
    args = p.parse_args()
    if not __debug__:
        p.error("Run without Python optimization. Replay requires assertions.")
    records = datasets()
    checks = list(plan(records, args.case))
    if not args.list:
        from scripts.source_fixtures import prepare_sources

        prepare_sources()
        for record in records:
            if not args.case or record["slug"] in args.case:
                check_source_files(record)
    if not args.list and (not args.case or "mazama" in args.case):
        from benchmarks.source_documents import check_document

        folder = ROOT / "data/sources/mazama"
        manifest = (folder / "source-manifest.json").read_bytes()
        receipt = json.loads((ROOT / "data/audits/Mazama/original-payload-verification.json").read_bytes())
        if sha256(manifest).hexdigest() != receipt["source_manifest_sha256"]:
            raise ValueError("Review the Mazama source inventory")
        linked = 0
        for source in json.loads(manifest):
            path = folder / source["file"]
            if not source["bundled"] and not path.exists():
                linked += 1
                continue
            if not check_document(path, receipt["sources_verified"][source["file"]]):
                raise FileNotFoundError(path)
        print(f"Mazama: {linked} linked originals absent locally. Their bytes were not checked.")
    pending = PENDING.intersection(args.case) if args.case else PENDING
    for slug in sorted(pending):
        print(f"{slug}: accepted source audit pending. Check the provisional crosswalk and sensitivity separately.", flush=True)
    failures = []
    for check in checks:
        print("python", *check.argv()[1:], flush=True)
        if not args.list and subprocess.run(check.argv(), cwd=ROOT).returncode:
            failures.append(check.command)
    if failures:
        raise SystemExit("Failed checks:\n" + "\n".join(failures))
    if not args.list:
        print(f"Passed {len(checks)} evidence and sensitivity checks.")


if __name__ == "__main__":
    main()
