"""Interpret S3 and the companion's response fields without consulting predictions."""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from .calibration_calbuco_sources import Row, require

NUM = r"[0-9]+(?:\.[0-9]+)?"
REPORT = re.compile(rf"([<>]?)({NUM})(?:-({NUM}))?")
QUANTITATIVE = ("measurement", "lower", "upper", "interval")


def decimal(value: Decimal | None) -> str:
    if value is None:
        return ""
    return format(value.normalize(), "f")


@dataclass(frozen=True)
class Reading:
    """All numeric fields in cm, preserving order for ambiguous signed ranges."""
    kind: str
    first: Decimal | None = None
    second: Decimal | None = None

    def raw(self, prefix: str) -> Row:
        return {prefix + "_kind": self.kind, prefix + "_first_cm": decimal(self.first),
                prefix + "_second_cm": decimal(self.second)}

    def bounds(self) -> Row:
        require(self.kind in QUANTITATIVE, "A signed range, absence or comment is not a limit")
        return dict(point_cm=decimal(self.first) if self.kind == "measurement" else "",
                    lower_cm=decimal(self.first) if self.kind in ("interval", "lower") else "",
                    upper_cm=(decimal(self.second) if self.kind == "interval" else
                              decimal(self.first) if self.kind == "upper" else ""))


def reading(text: str, unit: str = "cm") -> Reading:
    require(unit in ("mm", "cm"), "Thickness units")
    text = text.strip()
    if text in ("", "-", "–", "—"):
        return Reading("blank" if not text else "dash")
    match = REPORT.fullmatch(text)
    require(match, f"Unreviewed numeric format {text}")
    sign, l, h = match.groups()
    scale = Decimal("0.1" if unit == "mm" else "1")
    first = Decimal(l) * scale
    if h is not None:
        second = Decimal(h) * scale
        require(0 < first < second and sign in ("", ">"), "Unreviewed range")
        return Reading("signed_range" if sign else "interval", first, second)
    require(first > 0 or not sign, "Nonpositive threshold")
    if not first:
        return Reading("zero", first)
    return Reading({"<": "upper", ">": "lower", "": "measurement"}[sign], first)


def companion(row: Row) -> tuple[Reading, str]:
    """Return the main numeric part of F and the unit used, never an automatic admission."""
    text = row["F"].strip()
    if text in ("", "-", "–", "—"):
        return reading(text), ""
    if text in ("?", "(PDCs)", "pumice heap"):
        return Reading("comment"), ""
    if text == "<1; accum. to 2-3":
        return Reading("mixed"), "mm"
    if text == "5 - 10 mm accum":
        require(row["A"] == "CAL032", "Unexpected accumulation")
        return reading("5-10", "mm"), "mm"
    primary = re.sub(r"^fine dusting,\s*|^~\s*", "", text)
    # CAL034, CAL035 have parenthetic extremes. CAL112 has a second original reading.
    # Keep the full text, use the principal wording here and list the others separately.
    primary = re.sub(r"\s*\([^()]+\)", "", primary).replace("?", "").replace(" ", "")
    unit = "cm" if primary.endswith("cm") else "mm"
    return reading(primary.removesuffix(unit), unit), unit


def compare(summary_mm: str, source: Reading) -> str:
    """Compare numeric D or E to S3. A matching threshold is still a signed event."""
    if not summary_mm:
        return "blank"
    parsed = reading(summary_mm, "mm")
    if parsed.kind == "dash":
        return "dash"
    require(parsed.kind in ("measurement", "zero"), "Unexpected numeric companion field")
    x = parsed.first
    if source.kind in ("upper", "lower") and x == source.first:
        return "boundary"
    if source.kind == "interval":
        if x == source.first:
            return "lower_endpoint"
        if x == source.second:
            return "upper_endpoint"
        if source.first < x < source.second:
            return "interior"
    if source.kind in ("measurement", "zero") and x == source.first:
        return "equal"
    return "different"


def flags(row: Row | None) -> list[str]:
    if row is None:
        return []
    site, text, notes = row["A"], row["F"], row["M"]
    out = []
    if site in ("CAL006", "CAL032"):
        out.append("accumulation")
    if "not prim" in text or "non-primary" in text:
        out.append("nonprimary")
    if "?" in text:
        out.append("tentative_limit" if "<" in text else "tentative_depth")
    if "ash?" in notes:
        out.append("ash_identity")
    if site == "CAL093":
        out.append("factor_ten")
    if site == "CAL052":
        out.append("feed_extra_max")
    if "(-" in text:
        out.append("parenthetic_extreme")
    if "orig" in text:
        out.append("two_targets" if site == "CAL112" else "original")
    if "~" in text:
        out.append("approximate")
    if "contamin" in notes:
        out.append("contamination_note")
    if "phases?" in notes:
        out.append("possible_phases")
    return out


def era(text: str) -> str:
    """Separate measurement date from eruption date and from inferred sample timing."""
    if text == "27-30 April 2015":
        return "april_window"
    if text == "30 Apr 2015":
        return "april_30"
    if re.fullmatch(r"2[789] Apr 2015", text):
        return "april_before_30"
    if text == "30 Jun 2015" or re.fullmatch(r"(?:[1-9]|1[0-4]) Jul 2015", text):
        return "june_july"
    raise ValueError("Unreviewed measurement date")


def exclusion(site: str, s: Reading, annotations: list[str]) -> str:
    """First disjoint reason for a sensitivity exclusion. Keep all flags separately."""
    if s.kind == "zero":
        return "no_threshold"
    if site == "CAL026":
        return "possible_repeat"
    if s.kind == "signed_range":
        return "signed_range"
    if s.kind not in QUANTITATIVE:
        raise ValueError("No supported observation")
    reasons = ("nonprimary", "accumulation", "factor_ten", "tentative_limit",
               "tentative_depth", "ash_identity")
    return next((k for k in reasons if k in annotations), "")


def proposal(site: str, source: Reading, annotations: list[str]) -> Row:
    reason = exclusion(site, source, annotations)
    kind = "omit" if reason else source.kind
    quantities = dict(point_cm="", lower_cm="", upper_cm="") if reason else source.bounds()
    return {"candidate_kind": kind, **quantities, "omit_reason": reason}


def alternatives(site: str, source: Reading, notes: Row | None) -> list[Row]:
    """Separate hypotheses for selected disagreements, never duplicate observations."""
    def row(scenario, measure, basis):
        return dict(evidence_id="V-" + site, scenario=scenario, kind=measure.kind,
                    **measure.bounds(), basis=basis)

    if source.kind == "signed_range":
        # The 0.1 cm lower reading is conditional on the notation applying at least
        # to the left edge, not an assertion about what the authors intended.
        return [row("inherited_unsigned", Reading("interval", source.first, source.second),
                    "feed endpoints with sign lost"),
                row("weak_lower", Reading("lower", source.first),
                    "if the sign implies at least the first value")]
    if not notes:
        return []
    f, _ = companion(notes)
    if site == "CAL093":
        require(f == reading("1.1-1.2") and source == reading("0.11-0.12"), "CAL093 units")
        return [row("s3_small", source, "S3, feed"),
                row("location_large", f, "location F and repeated grain F, mm to cm")]
    if site == "CAL112":
        original = reading(notes["D"], "mm")
        require(f == source and original == reading("10") and "10 cm orig" in notes["F"],
                "CAL112 targets")
        return [row("preserved", source, "S3 and location F"),
                row("estimated_original", original, "location D and parenthesis in F")]
    if site == "CAL052":
        return [row("s3_nominal", source, "S3 and tentative F"),
                row("inherited_range", reading("0.1-0.2"), "feed only")]
    if "tentative_limit" in flags(notes):
        require(f == reading("<0.1") and source == reading("0.05"), "Tentative sub-mm series")
        return [row("nominal", source, "S3 and location E"),
                row("uncertain_upper", f, "tentative wording in F")]
    if "parenthetic_extreme" in flags(notes):
        match = re.search(r"\(-(\d+)\) mm", notes["F"])
        require(match and source == f, "Local extreme")
        extended = Reading("interval", source.first, Decimal(match.group(1)) / 10)
        require(source.second < extended.second, "Parenthetic maximum")
        return [row("principal", source, "S3 and main F"),
                row("with_extreme", extended, "if F parenthesis denotes a comparable maximum")]
    return []
