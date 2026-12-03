"""Check the B-Tm field audits and interpreted limits."""
from benchmarks.btm_cryptotephra import NEW, OLD, interpreted_limits, rows
from benchmarks.verify_btm_two_phase import verify as verify_two_phase
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.audit import audited_data


def test_two_phase_source_and_fitting_edition():
    verify_two_phase()


def test_core_profiles_add_one_upper_likelihood_per_site():
    old, _ = audited_data(OLD)
    new, meta = audited_data(NEW)
    assert len(new.xy) == len(old.xy) + 3
    assert rows(NEW)[:len(old.xy)] == rows(OLD)
    assert interpreted_limits() == {"longgang":.06, "quanyang":.64, "old-084":.45}
    for limit in meta["interpreted_upper_limits"]:
        index, = (new.row_ids == limit["row_id"]).nonzero()[0]
        assert new.censored[index] and not new.lower_censored[index]
        assert limit["limit_cm"] == interpreted_limits()[limit["id"]]
    inventory, _ = load_inventory(NEW)
    assert inventory["scenarios"] == [] and not inventory.get("validation_scenario")
