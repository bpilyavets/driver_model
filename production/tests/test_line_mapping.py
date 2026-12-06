"""Source mappings, saved model identities and effective-payroll parity."""

import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
from test_aggregates import examples
from test_organizational_hierarchy import pay_model, settings, source

from labor_cost import (
    AnalysisRequest,
    Catalog,
    DatasetSnapshot,
    FieldSpec,
    ModelSpec,
    OrganizationalHierarchy,
    SourceSchema,
    analyze,
    build_state,
    compile_model,
    export_run,
    labor_cost_model,
    load_run,
    prepare_input,
    report,
)

# Exported by the pre-migration engine at 690737e from synthetic payroll.
LEGACY_HASH = (
    "c2e6682d9ac44ae071f8d43db6d9714ac2bab639f55bd975b8d7a127e7a4274a"
)


@pytest.fixture
def saved_model(tmp_path):
    """Unpack the original 0.4.0 catalog and its validated schema-3 run."""
    archive = Path(__file__).parent / "fixtures" / "hierarchy_0_4_0.zip"
    with ZipFile(archive) as fixture:
        fixture.extractall(tmp_path)
    return Catalog(tmp_path / "catalog.json").model(
        "pay-comparison-effective", "1.0.0"
    )


@pytest.mark.parametrize("order", OrganizationalHierarchy().orders)
def test_saved_and_new_effective_rate_models(saved_model, order, tmp_path):
    """Both declaration layouts produce identical local and outer bridges."""
    frozen = load_run(tmp_path / "run")
    assert frozen.manifest["bundle_version"] == 3
    assert saved_model.fingerprint == LEGACY_HASH
    assert frozen.manifest["model_fingerprint"] == LEGACY_HASH
    assert saved_model.spec.graph.source.line == "business_line"
    assert saved_model.spec.to_dict() == frozen.manifest["model"]

    spec = examples.comparison_models()["effective"]
    model = replace(
        spec,
        graph=replace(
            spec.graph,
            source=replace(spec.graph.source, line="business_line"),
            hierarchy=OrganizationalHierarchy(),
        ),
    )
    wire = model.to_dict()
    assert wire["graph"]["source"]["line"] == "business_line"
    assert "line_source" not in wire["graph"]["hierarchy"]
    assert model.fingerprint != LEGACY_HASH
    assert ModelSpec.from_dict(wire).fingerprint == model.fingerprint

    dataset = DatasetSnapshot(
        "effective-hierarchy", "1", frozen.table("source_snapshot")
    )
    request = AnalysisRequest(
        "2026-01",
        "2026-08",
        hierarchy=order,
        source_cost_column="actual",
        exposure_column="e",
    )
    old, new = (analyze(m, dataset, request) for m in (saved_model, model))
    assert new.table("validation").passed.all()
    for name in ("node_summary", "bridge", "driver_bridge", "local_bridges"):
        pd.testing.assert_frame_equal(old.table(name), new.table(name))
    if order == ("team", "line"):
        restored = load_run(export_run(new, tmp_path / "new"))
        for name in (
            "node_summary",
            "bridge",
            "driver_bridge",
            "local_bridges",
        ):
            pd.testing.assert_frame_equal(
                frozen.table(name), restored.table(name)
            )
        assert restored.manifest["model"] == wire
        assert restored.manifest["model_fingerprint"] == model.fingerprint


def test_old_bundle_reports_default_tolerances(saved_model, tmp_path):
    """Recover historical bounds from a bundle predating tolerance fields."""
    restored = load_run(tmp_path / "run")
    assert "rtol" not in restored.manifest["settings"]
    metadata = report(restored, show=False).metadata
    assert metadata["rtol"] == saved_model.spec.rtol == 1e-10
    assert metadata["atol"] == saved_model.spec.atol == 1e-6


def test_legacy_identity_verification(saved_model, tmp_path):
    """Historical identity checks reject changed mappings in both readers."""
    new_revision = replace(saved_model.spec, version="2")
    assert new_revision.to_dict()["graph"]["source"]["line"] == "business_line"
    for filename, key in (
        ("model.json", "spec"),
        ("run/manifest.json", "model"),
    ):
        path = tmp_path / filename
        saved = json.loads(path.read_text())
        saved[key]["graph"]["hierarchy"]["line_source"] = "different"
        path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        Catalog(tmp_path / "catalog.json").model(
            saved_model.spec.model_id, saved_model.spec.version
        )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_run(tmp_path / "run")
    both = saved_model.spec.to_dict()
    both["graph"]["source"]["line"] = "business_line"
    with pytest.raises(ValueError, match="both layouts"):
        ModelSpec.from_dict(both)


def test_constructor_and_compile_contract():
    """Only explicit hierarchy orders enable line in the public API."""
    with pytest.raises(TypeError, match="positional"):
        OrganizationalHierarchy("lane")
    with pytest.raises(TypeError, match="line_source"):
        OrganizationalHierarchy(line_source="lane")
    # Keep the six original positional source arguments in their old slots.
    positional = SourceSchema("who", "kind", "month", "group", "e", ())
    assert positional.exposure == "e" and positional.line is None

    model = pay_model()
    for line in (None, " ", 42):
        graph = replace(model.graph, source=SourceSchema(line=line))
        with pytest.raises(ValueError, match=r"source\.line"):
            compile_model(replace(model, graph=graph))
    for edit in (
        {"source": SourceSchema(line="lane", dimensions={"line": "lane"})},
        {"fields": model.graph.fields + (FieldSpec("line", "actual"),)},
    ):
        with pytest.raises(ValueError, match="canonical line"):
            compile_model(replace(model, graph=replace(model.graph, **edit)))
    for schema in (
        SourceSchema(line="lane"),
        SourceSchema(dimensions={"line": "lane"}),
    ):
        plain = replace(model.graph, source=schema, hierarchy=None)
        compiled = compile_model(replace(model, graph=plain))
        with pytest.raises(ValueError, match="Unsupported hierarchy"):
            compiled.inspect(hierarchy=("line",))
    only_team = OrganizationalHierarchy(orders=(("team",),))
    compile_model(
        replace(
            model,
            graph=replace(
                model.graph, source=SourceSchema(), hierarchy=only_team
            ),
        )
    )
    built_in = labor_cost_model(schema_version=2, line_source="lane")
    assert built_in.graph.source.line == "lane"
    assert built_in.version == "2.2.0"


@pytest.mark.parametrize(
    "order,column,required",
    [
        (("team",), "lane", False),
        (("line",), "team", True),
        (("team", "line"), "lane", True),
    ],
)
def test_required_columns_follow_order(order, column, required):
    """Preparation, costing and analysis share the active mapping rules."""
    rows = source(((1, 1, 1, 1),) * 2, ((1, 2, 3, 4),) * 2).frame
    data = DatasetSnapshot("missing", "1", rows.drop(columns=column))
    model = pay_model()
    calls = (
        lambda: analyze(model, data, settings(order)),
        lambda: prepare_input(model, data, settings(order)),
        lambda: build_state(model, data, "2025-01", hierarchy=order),
    )
    for call in calls:
        if required:
            with pytest.raises(ValueError, match=column):
                call()
        else:
            call()
