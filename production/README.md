# Production labor-cost library

An installable, in-process calculation library and declarative model SDK.
Everything in this implementation lives in this directory. The original
PoC notebook remains unchanged; production uses it only as a test oracle.
It remains separately runnable as a legacy workflow.

The analytical requirements in `../docs/labor-cost-decomposition.md`
remain authoritative. The production package changes the deployment and
authoring interface, not the built-in model's interpretation. General engine
requirements and template-specific rules are explicitly scoped there.
The [gap register](docs/architecture-gaps.md) records outstanding runtime
requirements; this package is progressing toward production readiness.

## Руководства на русском языке

- [Методология факторного анализа затрат на персонал](docs/METHODOLOGY_RU.md)
  показывает на примере, как распределить изменение затрат между факторами
  с помощью значений Шепли.
- [Руководство аналитика](docs/ANALYST_GUIDE_RU.md) поможет собрать модель
  в Python, сверить результаты, сравнить команды и опубликовать модель.

## Install and run

For a hosted Jupyter environment that installs code from an internal
GitLab repository, use the [deployment guide](docs/gitlab-deployment.md)
and [direct-loading notebook](examples/gitlab_load.ipynb). They load a
commit-pinned copy into the current kernel without installing our package:
use `lc = CODE.package`, then `lc.analyze(...)` and `lc.report(...)`.
Third-party dependencies come from your existing environment process.
The [pip installation notebook](examples/gitlab_install.ipynb) remains an
alternative for environments that support ordinary package installation.

Python 3.10 or later:

```bash
cd production
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

If the system lacks `ensurepip`, `uv venv .venv` followed by
`uv pip install --python .venv/bin/python -e '.[test]'` is equivalent.
The core dependency set contains no notebook or plotting
requirement. SHAP is imported only when attribution is requested.

```python
from labor_cost import (
    AnalysisRequest, DatasetSnapshot, analyze, export_run, labor_cost_model,
)

# production_df is supplied by your existing data-loading process.
dataset = DatasetSnapshot("payroll", "2026-09-close-v1", production_df)
request = AnalysisRequest(
    "2026-08", "2026-09",
    source_cost_column="actual_cost",  # Omit to reconstruct payroll.
    explainer="exact",
)
result = analyze(labor_cost_model(), dataset, request)
bridge = result.table("driver_bridge")
team_view = result.select_teams(["Your team"])
export_run(result, "runs/2026-08-to-09")  # Requires a new directory.
```

Periods are explicit month starts or month strings. This quickstart uses
the built-in template's PoC source schema. Custom v2 models declare their
own source mappings, populations, fields and applicability at the same
employee/employment-type/month grain. Negative
payments and totals are accepted; missing applicable values are errors.
Default exposure splits one person's monthly workforce unit equally
across observed employment types. A selected exposure column bypasses
that assumption without renormalization.

If exclusions are an accepted input policy, use optional `prepare_input`
and pass its `PreparedInput` result to `analyze`. It reports every excluded
row and rejects exclusions above 1% of selected-period rows. An explicit
`missing_team="Unassigned"` can retain otherwise valid rows lacking a team.
Ordinary analysis never drops rows. See the
[preparation contract](docs/model-authoring.md#explicit-input-preparation).

A `DatasetSnapshot` copies its input. Its `frame` property returns another
copy. Dataset/model versions and content fingerprints are included in
results. All teams in the two selected months participate in calculation
and employee matching. `select_teams` selects existing results only.
Organizational contributions and local team bridges must not be combined.

`analyze_labor_cost` remains available as a compatibility entry point
returning the original dictionary structure through the extracted legacy
engine. It does not delegate to the graph runtime. New clients should use
`analyze` and `AnalysisResult`.

## Analyst model creation

The v2 API gives analysts control over scoped row formulas, aggregate
cost expressions, distributions, atomic switches and nested games.
The source grain is always employee × employment type × month; team
costs remain additive. Employment categories and dimension names are
model declarations, not special engine branches.

Start with [the step-by-step walkthrough](examples/GUIDE.MD),
[the authoring reference](docs/model-authoring.md) and
[the independent hourly model](examples/author_models.py). It defines
all layers explicitly, including grade-first or region-first composition,
grouped rate/hour switches and optional nested earnings games.

```python
from labor_cost import compile_model, labor_cost_model

model = labor_cost_model(schema_version=2)
compiled = compile_model(model)
print(compiled.inspect())
```

Set monetary reconciliation tolerances when declaring the model, for example
`labor_cost_model(schema_version=2, rtol=1e-8, atol=0.01)`. Custom
`ModelSpec` declarations accept the same keywords. See
[monetary reconciliation tolerances](docs/model-authoring.md#monetary-reconciliation-tolerances).

For mathematical notation in Jupyter, use `render_model(model)` or
`render_formula(expression)` while authoring. Both return a rich preview
with a symbol legend. `Notation` overrides symbols without changing model
identity. Start with [the authoring notebook](examples/model_authoring.ipynb)
and [notation reference](docs/model-authoring.md#mathematical-previews).

`labor_cost_model()` retains its v1 declaration/fingerprint and legacy
output tables. Both declaration versions run through the graph compiler.
Existing `InputSpec` extensions remain supported; new populations and
nesting use `ModelSpec(..., graph=ModelGraph(...))`.

Run the full analyst-to-business example with supplied hourly data:

```bash
python examples/model_lifecycle.py payroll.parquet new-catalog \
  --period-a 2026-08 --period-b 2026-09 --source-cost-column actual
```

It defines, compiles, validates and publishes a model, writes the catalog
index, resolves the published model/dataset and exports an analysis.
A catalog is an ordinary JSON file in a directory you choose. Business
clients load its declarations and use the installed library; they do not
import analyst authoring scripts. The installed implementation remains
accessible in its execution environment.

## Results and reporting integration

See [the bundle contract](docs/run-bundles.md).

For interactive notebook charts, install `.[reporting]` (also included in
`.[notebook]`) and use `report(result, teams=[...])`. The
[reporting reference](docs/reporting.md) covers the default ranked driver
impacts with separate period totals, optional organizational/local
waterfalls, driver contributions by team and offline HTML export.
Cost increases are red and decreases green; driver tooltips show the
individual impact. `report(result, chart="waterfall", top_n=5)` retains
the five largest absolute impacts and sums the rest into Other.
Run the self-contained [reporting showcase](examples/reporting_showcase.ipynb)
to explore these features using the experimental model and its mock data.
Reporting consumes existing results, including those restored by `load_run`,
without recalculating attribution.

```python
from labor_cost import load_run

saved = load_run("runs/2026-08-to-09")
source = saved.table("source_snapshot")
canonical = saved.table("canonical_data")
dashboard_bridge = saved.table("bridge")
```

Loading verifies file checksums, model identity and the source snapshot.
It neither runs an analysis nor imports an estimator. The bundle includes
source/canonical tables, hierarchy, separate organizational/local bridges,
assumptions, validation and currently implemented graph diagnostics.
Some legacy support/movement summaries and independent validation checks
remain outstanding. V1/v2 model table schemas are not identical; consult
the bundle contract before consuming them. Internal Python state objects are
not serialized.

For standalone costing, use `build_state(model, dataset, period)` followed
by `cost(state, model)`. No comparison month or attribution is required.
Completion of historical missing economics happens in the comparison
builder; `cost` never silently copies history or fills unknown rates.

## Frontend examples

- Jupyter is the supported user-facing interface; install `.[notebook]`.
- `examples/model_authoring.ipynb`: data-free formula authoring, notation
  overrides, conditional distributions and nested equation sheets.
- `examples/notebook_client.ipynb`: a thin, unexecuted notebook using the
  package and catalog, with model preview before analysis and no embedded
  implementation or payroll data.
- `examples/publish_catalog.py`: a command-line publication example using
  an existing Parquet dataset and a successful validation run.

No dashboard, source acquisition, server or scheduler is included.

## Verification and execution limits

```bash
python -m pytest
ruff check src tests examples
pycodestyle src tests examples
```

Run these commands from `production/`. From the repository root use
`production/.venv/bin/python -m pytest -c production/pyproject.toml production/tests`.
The root PoC suite is separate:
`production/.venv/bin/python -m pytest -c pytest.ini tests`.
Select `production/.venv/bin/python` in your editor/kernel to avoid importing
with an unrelated system interpreter.

Tests retain the original compatibility regressions and compare both
compiled template versions against the read-only notebook in exact and
permutation modes. New-model tests exercise unrelated formulas, scoped
inputs, arbitrary dimensions, conditional distributions and nested games.
Additional tests cover model compilation, multiplicative inputs,
publication, bundles and frontend-independent imports. The regression
oracle tests require this repository checkout; deployed packages do not.
The reused `model` fixture tests the extracted engine; explicit graph API
tests cover the new runtime. Do not equate total test count with graph
coverage. See [GAP-004](docs/architecture-gaps.md#gap-004-coverage-by-execution-path).

Exact remains the default, with the 15-player exact-game guard.
Permutation must be selected explicitly; defaults are 256 forward/reverse
cycles and seed 0. Small upper games and multipliers stay exact. Numerical
reconciliation does not measure sampling accuracy.

Execution is synchronous. Do not run multiple analyses concurrently in
threads: the pinned estimator temporarily uses NumPy's global RNG. Use
separate processes for concurrent runs. Salary caches remain local to a
single game and are not retained in returned states.

`examples/benchmark.py` measures the complete validated public workflow
against a supplied dataset. Its output is workload evidence, not a latency
commitment. No production-sized dataset was supplied with this repository.
See [verification results](docs/verification.md) for regression coverage,
installed-wheel checks and a reproducible synthetic runtime measurement.


Compare employee-aligned, grouped, and effective-rate specifications with
[the comparison notebook](examples/model_comparison.ipynb). Engine 0.3.0
adds typed cell means and workload-weighted rates to v2 declarations;
existing models retain their identities and behavior. See the
[aggregation contract](docs/model-authoring.md#effective-rate-and-worked-time-engine-030).


For the four team and line analysis orders, see the
[worked hierarchy notebook](examples/organizational_hierarchy.ipynb) and
[model options](docs/model-authoring.md#organizational-hierarchy-selection).
