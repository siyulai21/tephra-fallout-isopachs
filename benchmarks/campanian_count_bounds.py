"""Conditional bulk-thickness ceilings from the registered Adriatic dry-weight counts."""
import numpy as np
import pandas as pd


def profile_tables(audit):
    prad = pd.read_csv(audit.parent / "northern-flank/prad-profile.csv")
    prad = prad.loc[prad.role != "background"].copy()
    prad["index"] = prad.bin_width_cm * prad.clear_shards_per_g
    controls = pd.read_csv(audit / "prad-controls.csv")
    controls["index"] = controls.bin_width_cm * controls.clear_shards_per_g
    reference = controls.groupby("layer").agg(index_min=("index", "sum"), bins=("index", "size"),
                                              width_cm=("visible_thickness_cm", "first")).reset_index()
    reference["response_min"] = reference.index_min / reference.width_cm
    weakest = reference.response_min.min()
    rows = []
    for fraction in (1, .5, .25, .2, .1, .05, .01):
        response = fraction * weakest
        # A capped numerator supplies no upper mass. Its host is the remaining physical constraint.
        cap = np.where(prad.qualifier == "counting cutoff", prad.bin_width_cm,
                       np.minimum(prad.bin_width_cm, prad["index"] / response))
        rows.append(dict(core="PRAD1-2", placement="four CI bins", bed_top_cm=np.nan,
                         reference_min=weakest, fraction=fraction, assumed_response=response,
                         upper_cm=cap.sum(), outward_cm=int(np.ceil(cap.sum()))))

    cores = pd.read_csv(audit / "adriatic-profiles.csv")
    sa = cores.loc[cores.role == "CI window"].copy()
    assert len(sa) == 37 and (sa.base_cm - sa.top_cm).eq(1).all()
    # With integer bin edges and a 7 cm bed, membership changes only at integer placements.
    # Half steps represent every open interval between those breakpoints.
    for top in (412.5, *np.arange(398, 405.5, .5)):
        base = top + 7
        inside = (sa.top_cm >= top) & (sa.base_cm <= base)
        touches = (sa.base_cm > top) & (sa.top_cm < base)
        response_min = sa.loc[inside, "clear_shards_per_g"].sum() / 7
        for fraction in (1, .75, .5, .25, .1, .05):
            response = response_min * fraction
            outer = np.minimum(1, sa.loc[~touches, "clear_shards_per_g"] / response)
            upper = touches.sum() + outer.sum()
            rows.append(dict(core="SA03-03", placement="logged contacts" if top == 412.5 else "includes 405 cm",
                             bed_top_cm=top, reference_min=response_min, fraction=fraction,
                             assumed_response=response, upper_cm=upper, outward_cm=int(np.ceil(upper))))
    return reference, pd.DataFrame(rows)
