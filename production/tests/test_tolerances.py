"""Model-specific bounds across reconciliation, persistence and reports."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_organizational_hierarchy import pay_model, settings, source

from labor_cost import (
    AnalysisRequest,
    Catalog,
    DatasetSnapshot,
    ModelSpec,
    analyze,
    build_state,
    compile_model,
    cost,
    export_run,
    labor_cost_model,
    load_run,
    plot_organization_waterfall,
    publish_model,
    report,
)


@pytest.mark.parametrize(("options", "original_hash"), [
    ({}, "8c1c5816b8465efa77ba324fa20cfaacea3ad80f896daebe56c07e1a09c5e990"),
    ({"schema_version": 2},
     "cbdb8d7123a97113dc03eac507be17d20ecffa23f59fc71bbaffafa555f874ef"),
    ({"schema_version": 2, "line_source": "lane"},
     "bd05a6a523912e08074533ba5794fb1f173d36cb2ae37439b58822018688ddbe"),
])
def test_model_identity(options, original_hash):
    """Defaults preserve historical identities across all factory branches."""
    default = labor_cost_model(**options, rtol=1e-10, atol=1e-6)
    assert default.fingerprint == original_hash
    assert {"rtol", "atol"}.isdisjoint(default.to_dict())
    for name in ("rtol", "atol"):
        model = labor_cost_model(**options, **{name: 0})
        assert model.fingerprint != original_hash
        assert model.to_dict() == {**default.to_dict(), name: 0.0}
        assert ModelSpec.from_dict(model.to_dict()).fingerprint == (
            model.fingerprint
        )
        assert compile_model(model).inspect()[name] == 0


@pytest.mark.parametrize("name", ["rtol", "atol"])
@pytest.mark.parametrize("value", [
    -1, True, np.bool_(False), "0.001", None, np.nan, np.inf, -np.inf,
])
def test_invalid_model_tolerances(name, value):
    """Reject invalid declarations, including on deserialization."""
    with pytest.raises(ValueError, match=name):
        replace(pay_model(), **{name: value})
    with pytest.raises(ValueError, match=name):
        ModelSpec.from_dict({**pay_model().to_dict(), name: value})


@pytest.mark.parametrize(("expected", "difference", "rtol", "atol"), [
    (-1_000_000., 1., 1e-6, 0.), (0., 0.125, 0., 0.125),
])
def test_signed_reference_threshold(expected, difference, rtol, atol):
    """Accept the inclusive bound and reject a discrepancy just beyond it."""
    model = replace(pay_model(), rtol=rtol, atol=atol)
    base = source(((1,), (1,)), ((expected,), (expected,))).frame
    base["reference"] = expected
    for extra in (0., 0.001):
        base["actual"] = expected + difference + extra
        dataset = DatasetSnapshot("signed", "1", base)
        if extra:
            with pytest.raises(AssertionError, match="source_cost"):
                build_state(model, dataset, "2025-01",
                            source_cost_column="reference")
        else:
            state = build_state(model, dataset, "2025-01",
                                source_cost_column="reference")
            assert cost(state, model) == expected + difference


def test_tighter_than_default_catches_offsetting_leaf_residuals():
    """Compare each leaf even when errors cancel at the team and root."""
    data = source(((1, 1), (1, 1)), ((0, 0), (0, 0)))
    frame = data.frame
    frame["reference"] = [5e-7, -5e-7, 0., 0.]
    data = DatasetSnapshot("offset", "1", frame)
    req = replace(settings(("team", "line")), source_cost_column="reference")
    default = pay_model()
    assert analyze(default, data, req).table("validation").passed.all()
    with pytest.raises(AssertionError, match="source_cost"):
        analyze(replace(default, atol=0.), data, req)


def test_v1_tolerance_isolation(complete_frame, months):
    """Both public entry points use the passed v1 model on alternating runs."""
    frame = complete_frame.copy()
    frame.iloc[0, frame.columns.get_loc("actual_cost")] += 0.025
    dataset = DatasetSnapshot("test", "1", frame)
    req = AnalysisRequest(*map(str, months), source_cost_column="actual_cost",
                          explainer="permutation", n_permutations=1)
    strict = labor_cost_model()
    loose = compile_model(labor_cost_model(atol=0.03))
    for model in (strict, loose, strict):
        if model is strict:
            with pytest.raises(AssertionError, match="source"):
                analyze(model, dataset, req)
            with pytest.raises(AssertionError, match="source"):
                build_state(model, dataset, frame.period.iloc[0],
                            source_cost_column="actual_cost")
        else:
            run = analyze(model, dataset, req)
            assert run.table("validation").atol.eq(0.03).all()
            state = build_state(model, dataset, frame.period.iloc[0],
                                source_cost_column="actual_cost")
            assert np.isfinite(cost(state, model))


@pytest.mark.parametrize(("order", "method"), [
    (("team", "line"), "exact"), (("line", "team"), "permutation"),
])
def test_hierarchy_round_trip(order, method, tmp_path):
    """Preserve signed allocations, bounds and audit evidence after export."""
    data = source(((1, 2, 1, 2), (2, 1, 2, 1)), ((1, -3, 5, 2), (4, 2, 0, 3)))
    strict = pay_model()
    loose = replace(strict, rtol=0., atol=0.05)
    req = settings(order, explainer=method, n_permutations=1)
    before = analyze(strict, data, req)
    frame = data.frame
    frame["reference"] = frame.actual.astype(float)
    frame.loc[0, "reference"] += 0.03125
    req = replace(req, source_cost_column="reference")
    changed = DatasetSnapshot("test", "1", frame)
    with pytest.raises(AssertionError):
        analyze(strict, changed, req)
    run = analyze(loose, changed, req)
    for name in ("bridge", "driver_bridge", "local_bridges", "node_summary"):
        pd.testing.assert_frame_equal(before.table(name), run.table(name))
    restored = load_run(export_run(run, tmp_path / "run"))
    checks = restored.table("validation")
    assert checks.rtol.eq(0).all() and checks.atol.eq(0.05).all()
    assert checks.maximum_absolute_error.max() == pytest.approx(0.03125)
    for name in ("rtol", "atol"):
        assert restored.manifest["settings"][name] == getattr(loose, name)
    filename = publish_model(loose, tmp_path / "model", validated_result=run)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"models": [{
        "id": loose.model_id, "version": loose.version, "path": filename.name,
        "fingerprint": loose.fingerprint,
    }]}))
    assert Catalog(catalog).model(loose.model_id, loose.version).spec == loose

    # Probe table-only consumers with a residual above the historical bound.
    for result in (restored, before):
        result.tables["bridge"].iloc[
            0, result.tables["bridge"].columns.get_loc("impact")
        ] += 0.03125
    assert report(restored, show=False, top_n=1).metadata["atol"] == 0.05
    assert plot_organization_waterfall(restored).data
    manifest_path = tmp_path / "run" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["settings"]["rtol"] = 1.
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="rtol differs"):
        load_run(tmp_path / "run")
    with pytest.raises(ValueError, match="reconciliation"):
        report(before, show=False)


@pytest.mark.parametrize("method", ["exact", "permutation"])
def test_cell_checks_use_model_tolerance(method, monkeypatch):
    """A controlled SHAP base discrepancy follows the model in both games."""
    import shap

    model = pay_model()
    data = source(((1,), (1,)), ((1,), (2,)))
    cls = (shap.ExactExplainer if method == "exact"
           else shap.PermutationExplainer)
    original = cls.__call__

    def perturbed(self, *args, **kwargs):
        """Perturb only the reported base, leaving actual impacts untouched."""
        explanation = original(self, *args, **kwargs)
        explanation.base_values = explanation.base_values + 0.03125
        return explanation

    monkeypatch.setattr(cls, "__call__", perturbed)
    req = settings(("team", "line"), explainer=method, n_permutations=1)
    with pytest.raises(AssertionError, match=method.capitalize() + " base"):
        analyze(model, data, req)
    assert analyze(replace(model, atol=0.05), data, req).table(
        "validation"
    ).passed.all()


def test_relaxed_costs_preserve_probability_and_share_rules():
    """Large currency bounds cannot validate invalid mixes or hide shares."""
    model = replace(pay_model(), atol=10.)
    data = source(((1, 1), (1, 1)), ((1, 2), (1, 3)))
    run = analyze(model, data, settings(("team", "line")))
    assert run.table("driver_bridge").share_of_net_change.notna().all()
    state = build_state(model, data, "2025-02", hierarchy=("team", "line"))
    state["nodes"][()]["mix"] = (0.99,)
    with pytest.raises(ValueError, match="share vector"):
        cost(state, model)
