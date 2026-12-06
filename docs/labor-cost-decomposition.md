# Labor Cost Decomposition Methodology

## Scope and status

This document defines analytical requirements for the production library
and the preserved built-in labor-cost template. Requirements are not
suggestions. Implementation coverage is tracked separately in the
[architecture gap register](../production/docs/architecture-gaps.md);
missing checks or diagnostics must not be treated as waived requirements.

The active implementation is the installable package under `production/`.
There are three distinct execution paths:

| Path | Contract and implementation |
| --- | --- |
| `labor_cost.analyze(model, dataset, request)` | Production graph runtime for v1/v2 declarations; returns `AnalysisResult`. |
| `labor_cost.analyze_labor_cost(...)` | Extracted legacy engine; returns the original dictionary contract. |
| PoC notebook | Preserved implementation and read-only regression oracle; includes its own presentation helpers. |

The production runtime never imports or executes notebook cells. New
analyst models use v2 graph declarations. V1 declarations remain supported
through graph compilation; they are not the same execution path as the
legacy dictionary API.

Use these scopes when reading the retained numbered sections:

| Sections | Scope |
| --- | --- |
| 1–4, 13, 19 | General analytical principles; template examples are illustrative. |
| 5–10 | Built-in template formulas, composition choices and identification assumptions. Bridge separation and paired arithmetic also apply generally. |
| 11–12 | Production interfaces/declarations, with separately labeled legacy contracts. |
| 14–15 | General estimator/propagation rules plus template-specific player counts and M/K/L formulas. |
| 16 | General completion rules; template defaults and legacy reference schema explicitly separated. |
| 17–18 | Required validation/reporting, actual graph availability and legacy presentation. |
| 20 | Future planning boundary; no optimizer is implemented. |
| 21 | Built-in source mappings and legacy adapter/notebook workflow. |

The numbered headings retain their existing anchors. For executable
analyst examples, start with the
[permanent/temporary walkthrough](../production/examples/GUIDE.MD) and
[authoring reference](../production/docs/model-authoring.md). The
[bundle contract](../production/docs/run-bundles.md) specifies portable
outputs; internal state objects are not a dashboard interface.

## General declaration and interpretation contract

The source grain is fixed: employee × employment type × month, with unique
keys and exactly one team per employee-month. Models map source columns
and declare their own employment populations, categorical dimensions,
applicable fields, units and value constraints. Grade, region and the
original payroll columns are not mandatory for every model.

Optional library input preparation is an explicit preprocessing policy,
separate from economic completion. `prepare_input(model, dataset, request)`
may exclude invalid applicable source rows, reporting counts and every
reason, but must stop if more than 1% of rows across the selected comparison
months would be dropped. Exactly 1% is allowed; multiple reasons count once
per row. Team replacements require an explicit label and are audited, not
counted as exclusions. Raw selected rows, exclusions, policy and original
snapshot identity accompany successful analyses and exported runs; a limit
failure retains the audit on its exception. Ordinary analysis remains
strict. Results describe the retained workforce only, with default exposure
assigned after exclusions. This does not complete missing economics or
establish independent payroll reconciliation.

The analyst declares four separate layers:

1. Scoped actual-row formulas and constraints (`RowCost`, `FieldSpec`).
2. Workforce representations (`Factor` distributions, aligned inputs,
   sparse memberships, payments, policies and exposure totals).
3. Aggregate cost expressions over those state factors.
4. Whole-object interventions and nested explanations (`Switch`, `Game`).

Compilation validates the supported grammar, units, axes and ownership.
It does not infer a business interpretation, train a model or run Shapley.
Analysis supplies data and periods, constructs states and evaluates games.
Supported arithmetic is finite constants, addition, subtraction and
multiplication, plus named-axis sum/selection and aligned aggregation.
New operations require engine extensions; arbitrary callbacks are not a
v2 model-declaration mechanism.

Jupyter formula previews render these declaration trees without data or
attribution. `render_formula` supports unfinished expressions;
`render_model` presents a compiled equation sheet. Short display symbols
and legends are separate notebook settings, not economic declarations or
model identity. Rendering retains conditional distributions, paired
products and membership conversion factors. A preview does not establish
business correctness or reconciliation against source data. See the
[notation contract](../production/docs/model-authoring.md#mathematical-previews).

Conditional distributions are chosen explicitly: for example,
`P(region) * P(grade|region)` and `P(grade) * P(region|grade)` can reproduce
the same endpoints while defining different attribution games. A complete
conditional table is one state object, not one game per conditioning row.
Grouping factors into one switch is also an explicit modeling choice.
Nested boundaries must be affine in each scalar child cost; shared state
ownership across child boundaries is rejected. Organization costs are additive across the declared organizational leaves. The standard N/team-share outer game is a reusable
choice, not the only supported aggregate expression.

Membership represents which employee profiles contribute to an average,
with their weights and exposure conversions. It affects the entire
expression inside `aligned_mean`: base pay only in the built-in template,
but potentially bonuses or temporary payroll in another model. Aligned
input switches describe changes to matched employee inputs under the
recorded carry assumptions. They do not absorb all changes in population
averages caused by entry, exit or movement. Identity itself has no causal
payroll effect. Redistributing membership impacts among rate/hour/bonus
players would require a different counterfactual definition; it is not
part of the current methodology.

All models must preserve paired products, whole probability switches,
signed amounts where declared, separate organizational/local allocations
and explicit unknown economics. The code's current reconciliation gaps
are identified in section 17; compilation and aggregate efficiency alone
do not prove that every population's cost formula is correct.

## 1. Objective

The tool explains the change in total labor cost between two observed periods:

$$
\Delta C=C_B-C_A
$$

by attributing the change to economically interpretable business drivers.

The primary output is a monetary bridge:

$$
\Delta C
=
\sum_k \phi_k
$$

where \(\phi_k\) is the Shapley contribution of driver \(k\).

The decomposition must reconcile to the modeled cost change within numerical tolerance.

The tool is initially **fact-oriented**:

> Which factors influenced labor cost between periods A and B, and by how much?

The architecture should leave open a future **plan-oriented** use case:

> What workforce composition should we target under operational constraints?

---

# 2. Why Shapley decomposition

Labor-cost drivers interact multiplicatively and through workforce composition.

Sequential substitution is therefore order-dependent.

Shapley attribution solves this by defining each driver's contribution as its average marginal effect across possible orders in which period-A drivers can be replaced by period-B drivers.

For a set of drivers \(F\), the contribution of driver \(i\) is conceptually:

$$
\phi_i
=
\sum_{S\subseteq F\setminus\{i\}}
w(S)
\left[
v(S\cup\{i\})-v(S)
\right].
$$

Here \(v(S)\) is the modeled cost of a counterfactual workforce where drivers in \(S\) use period-B state and the remaining drivers use period-A state.

The difficult part is therefore not the Shapley formula itself but defining economically coherent \(v(S)\).

---

# 3. Counterfactual semantics

A SHAP feature should represent a **business driver**, not necessarily a single raw variable.

For example:

0 = use period-A regional composition
1 = use period-B regional composition

If regional composition is a vector, the entire vector switches together.
Similarly, a conditional grade-distribution matrix switches as a single driver.
Counterfactual states do not need to have occurred historically.

They do need to be:

* mathematically valid;
* compatible with payroll rules;
* interpretable as business counterfactuals.

For example:

> February regional footprint under January grade composition within each region

is a valid counterfactual even if that exact workforce never existed.
By contrast, switching a grade while retaining a grade coefficient deterministically belonging to another grade is structurally invalid.
Such variables must be grouped into one driver or derived inside the cost engine.
---

# 4. Level of source data vs level of decomposition

The raw analytical dataset is stored at the **employee-month-employment-type level**.
For the built-in template, these records contain the information needed
to reconstruct the following fields. Custom models declare their own
applicable inputs at the same fixed grain:

* employment type;
* workforce exposure;
* region;
* grade;
* base salary;
* regional salary coefficient;
* actual/planned hours fraction;
* bonus/KPI variables;
* overtime;
* holiday pay;
* and other payroll components.

However, the Shapley decomposition itself is **not performed at employee level**.

Employee-level observations are first aggregated into a **period-level workforce state** containing economically meaningful business objects such as:

$$
N,\quad
P(ContractType),\quad
P(R),\quad
P(G\mid R),\quad
w_{i\mid t,r,g},\quad B_i,\quad h_i,\quad
\ldots
$$

The attribution game switches complete workforce-state business objects between
periods A and B. Salary and time inputs retain employee pairing; employees are
not individual players. Exposure-weighted membership profiles determine their
contribution within cells.

The intended pipeline is therefore:

```text
employee-month-employment-type records
        ↓
aggregate / derive workforce state
        ↓
period-A state vs period-B state
        ↓
counterfactual cost engine
        ↓
Shapley decomposition
```

This distinction is methodologically important.

For example, the business concept:

> grade composition effect

is **not** equal to the sum of grade changes made by individual employees.

Grade composition may change because:

* existing employees are promoted or demoted;
* higher-grade employees leave;
* lower-grade employees are hired;
* different grades enter/leave at different rates.

Therefore composition effects must be defined through changes in the aggregate workforce distribution rather than through employee-level attribution.

Employee identity may still be used for:

* constructing period-level states;
* reconciliation;
* diagnostics;
* identifying joiners/leavers;
* validating payroll logic.

But employee identity is not itself a SHAP player in the primary workforce-cost decomposition.

---

# 5. Workforce hierarchy and the two reporting views

**Scope: built-in template hierarchy.** Custom v2 games may use other
permitted structures. The distinction between organizational and local
bridges applies to every model.

Teams are operationally distinct. Each employee-month has exactly one recorded team;
sharing bonuses are charged to that team. Team names identify branches exactly: upstream
renames/reorganizations need an explicit crosswalk if they should represent the same team.

```text
Total labor cost
├── Workforce scale
├── Team mix
└── Team economics (one branch for each team)
    ├── Contract type mix
    ├── Temp reimbursement
    ├── Outsource reimbursement
    └── Permanent unit cost
        ├── Regional coefficient-band mix
        ├── Grade composition within region
        ├── Within-cell workforce mix — base pay
        ├── Base salary changes
        ├── Proportion of planned hours worked
        └── Nine registered payment drivers
```

For team t, define blended cost per exposure:

$$
u_t=p_{P,t}c_{P,t}+p_{T,t}r_{T,t}+p_{O,t}r_{O,t}.
$$

The organization costs:

$$
C=N\sum_tq_tu_t,\qquad q_t=N_t/N.
$$

N is organizational workforce exposure; q is a normalized team-share vector. Contract
shares are conditional on team and sum to one. Neither vector's elements are separate players.

The **organizational bridge** has scale, team mix, and one economics player per team.
Its propagated team leaves reconcile to that team's organizational economics parent,
which need not equal that team's own observed cost change.

The **local team bridge** first explains C_t=N_t u_t using two players, local scale and
unit economics, then reuses the same nested team/permanent games. It reconciles to that
team's cost change. Sum local team endpoint changes to recover the organization change,
but never combine organizational and local bridge rows: they allocate scale interactions
differently. A one-team organization's bridge equals its local bridge, with zero team-mix impact.

An optional aggregated-driver presentation sums organizational leaf impacts by
driver across teams. Workforce scale and team mix remain separate rows. For a
permanent driver \(k\), its organizational total is
\(\sum_t M_t K_t \psi_{t,k}\).
This is a summary of the same organizational bridge, not a pooled workforce
model or another Shapley game. Its team breakdown uses organizational
contributions exclusively; local impacts do not substitute for them.

---

## Selectable team and line hierarchies

A v2 model can opt into team, line, team → line, or line → team. A run
chooses one declared order. The source schema maps the team and optional
line columns. The hierarchy declares allowed orders and a default.
With team first, organizational cost is total
exposure times the sum over teams of team share times blended team unit
cost. That unit cost is the sum over lines of the conditional line share
times the team–line unit cost. Reversing the order conditions team shares
on line. Single-dimension models pool the workforce at the selected grain.

Each employee-month has one team and, in analyses using line, one line
across every contract row. Exposure assignment and employee matching use
the full organization. Detailed economic games run once per observed
leaf in the union of the comparison periods. Each parent switches its
whole child-share vector. Exact additive term games allocate interactions
and exact zero-to-one games propagate unit economics to their children.

Organizational children sum to their organizational economics parent.
A separate bridge at every non-root node allocates that node's observed
payroll change between local scale and unit economics, then expands the
unit economics. For example, moving organizational exposure from 100 to
200 while a team's share falls from 40% to 20% leaves its own exposure at
40. A unit-cost increase of 3 gives a local change of 120. Its economic
contribution in the organizational bridge is 130, since the outer game
also evaluates the two cross-period scale/share combinations.

Sparse cell fallback stays within the same economic leaf, population and
period. An absent leaf retains zero exposure. Missing unit economics and
a wholly absent parent's child-share vector use the declared completion
policy. Carry uses the same node in the other period. The recorded mix
can have positive conditional shares even when the parent's observed
exposure is zero. A node absent in both periods has no game.
See the [worked example](../production/examples/organizational_hierarchy.ipynb).

# 6. Permanent workforce model

**Scope: built-in labor-cost template**, in either declaration schema.
Custom models declare their own row and aggregate formulas.

The actual payroll formula for each permanent employment-type row is:

```python
cost = reg_coef * (
    base_stavka * vyrabotka_percent
    + sum_pay_bl_reg_base
    + sum_pay_otpusk_reg_base
    + sum_pay_prazdnik_reg_base
    + sum_pay_oklad_night_reg_base
) + bonus_kpi_comp + bonus_overtime_comp + reg_coef * (
    bonus_sharing_comp_reg_base + bonus_quarterly_comp_reg_base
) + sum_pay_compacted
```

Vacation and holiday pay are distinct. KPI is a realized payout, not a bonus base to be
multiplied by another achievement factor. Quarterly bonuses are recognized in the recorded
month, without amortization. Sharing is a distinct payment to the employee's recorded team,
not a transfer to the team receiving help. Other bundled pay is an explicit source component,
not a residual inserted to force reconciliation.

Payroll contributions and regional eligibility belong in model declarations,
not in SHAP or reporting code. The compatibility implementation uses its
driver registry; v1 is lowered to the same graph primitives used by native
v2 declarations. The unextended template has 14 permanent drivers: five
composition/salary/time drivers and nine separate payment drivers.

---

# 7. Employee-aligned base salary and worked fraction

**Scope: built-in template.** Its specific base-pay membership boundary
and labels do not restrict other v2 models.

`vyrabotka_percent` is actual hours divided by planned hours. For example,
100/160 is 0.625. It is not workforce exposure: a person can work zero hours
and still be employed and receive sick-leave or vacation payments. Default
exposure is one per person-month, shared equally across their observed
employment types. A selected source exposure column overrides this rule.
The fraction multiplies base salary only; its product with salary already
represents earned base pay. Do not multiply it by exposure again or apply
it to other payments. Values above one are permitted.

For each team-period, keep an aligned employee axis, pre-regional salary vector
B, worked-fraction vector h, and sparse cell membership profiles w. Each profile
contains employee indices, normalized exposure weights and positive base-pay
conversion factors \(a\). Production adaptation sets \(a_i = 1/e_i\);
canonical per-exposure inputs default to \(a_i = 1\). At observed cells:

$$
w_{i\mid t,r,g}=\frac{e_i}{\sum_{j\in(t,r,g)}e_j},\qquad
S_{t,r,g}=\sum_i w_{i\mid t,r,g}a_{i\mid t,r,g}B_i h_i.
$$

The permanent formula is:

$$
c_{P,t}=\sum_{r,g}p_{r|t}p_{g|r,t}
\left[R_r(S_{t,r,g}+Sick+Vacation+Holiday+Night+Sharing+Quarterly)
+KPI+Overtime+Other\right].
$$

This reproduces the employee formula exactly, with salary and time paired by
identity. Do not replace it with a product of independent averages or with a
salary-weighted time factor. The former loses association; the latter can create
a time impact from a salary increase even when nobody's worked fraction changed.

The three separate complete business switches are:

- `underlying_salary_level`: **Base salary changes**, now an employee vector.
- `worked_hours`: **Proportion of planned hours worked**, now an employee vector.
- `within_cell_workforce_mix`: **Within-cell workforce mix — base pay**, a complete
  collection of normalized sparse profiles and their base-pay conversion
  factors. These objects switch together as one driver.

The membership driver affects base pay only, including conversion associated
with exposure allocation. Salary and worked-fraction vectors stay observed;
equal splitting cannot itself create raises or changed worked fractions.
Supplemental payments retain per-cell, per-exposure definitions, which can
include changing membership and allocation denominators. Reimbursement and
payment impacts need not indicate a change in actual row payments.

For one fixed employee and regional coefficient one, salary 100,000→110,000 and
worked fraction 0.625→0.75 give a 20,000 increase. The isolated two-driver Shapley
split is 6,875 salary and 13,125 time. If the fraction stays 0.625, salary gets
6,250 and time gets zero. The full hierarchy allocates additional composition
interactions through its specified games, not a separate employee bridge.

Match permanent employees by ID across the organization before constructing
team comparisons. Transfers use that person's actual other-period salary/time,
not another team's average. If a person is permanent in only one period,
including a contract transition, carry their observed salary/time values to
the missing endpoint. This assumption never adds employees or exposure.
Both employee values are positive/nonnegative as before; membership weights
are normalized and nonnegative. Joined/leaving profile IDs cannot create an
inferred raise or time change under this default.

The ratio does not distinguish changes in actual hours from changes in planned
hours. Base-salary changes include promotion-related increases, decreases and
other observed changes; the data do not identify their cause.

Salary stays the observed pre-regional rate; its product with worked fraction
is converted per exposure by the profile factor. Canonical eligible payments
are pre-regional currency per exposure.
Signed payments stay signed. Apply the destination coefficient once to salary,
sick/vacation/holiday/night pay and sharing/quarterly bonuses; leave KPI, overtime
and other bundled pay unadjusted. Eligibility remains registry metadata.

The legacy helper `normalize_regional_inputs(frame, already_regionalized=(...))`
divides identified
eligible inputs by their source coefficient before building vectors/profiles or
fallbacks. Apply it once, preserving an already-correct source payroll total.

This helper is not a top-level graph API. Graph template inputs must
already satisfy the documented pre-regional source contract.

Production coefficient bands are not identified geography. Fixed coefficient
policy remains an assumption; differing A/B coefficient schedules fail explicitly.

---

## Optional v2 effective-rate representation

Custom models may instead represent a base-pay cell by effective rate R
and worked quantity per exposure H. With actual quantities h_i and rates
r_i, define R = sum(h_i r_i) / sum(h_i) and H = sum(h_i) / sum(e_i).
Then cell payroll before regional adjustment is sum(e_i) × H × R.
This preserves paired payroll; it is not a product of independent means.
For supplied per-exposure quantities, replace h_i by e_i h_i in both sums.
Hours and worked fractions need their own units and accurate labels.

The complete rate and quantity tables are separate switches. A rate effect
can reflect reassignment of hours, workforce turnover, and individual rate
changes. It does not retain the employee-aligned template's unchanged-rate
zero-impact guarantee. Grade/region distributions and fixed regional policy
remain separate declarations; the original built-in model remains unchanged.

For a populated zero-quantity cell, the explicitly selected policy
`zero_weight="exposure_mean"` supplies sum(e_i r_i) / sum(e_i) from that
cell's donor pool. Quantity and observed base payroll remain zero. Record
this assumption because it affects positive-quantity counterfactuals.
Without an explicit zero-weight policy, construction fails. Sparse support
and complete missing-population/team completion retain their existing
boundaries; no positive workload is manufactured for zero-workload cells.

The two primitives and production-data comparison workflow are documented
in the [authoring reference](../production/docs/model-authoring.md#effective-rate-and-worked-time-engine-030).
Comparisons must use identical source data and row formulas. Equal endpoint
costs do not imply equivalent attribution definitions, and existing general
population-reconciliation and diagnostic gaps remain open.

---

# 8. Grade and salary identification

**Scope: identification limits of the built-in template dataset.** Other
models must likewise avoid attributing effects to unobserved economics.

Grades determine permitted salary ranges, but employees can occupy different positions within those ranges.

The available dataset contains:

* grade;
* pre-regional base salary (or regionalized source salary normalized as above);
* region;
* regional coefficient.

It does not currently contain:

* official grade-range median;
* CR / compa-ratio;
* a unique grade coefficient.

Therefore it is not possible to identify a pure:

```text
grade coefficient
```

or:

```text
CR effect
```

from the available data.

Do not infer one using arbitrary salary normalization.

Instead use observed base-salary changes and explicit workforce-composition
components. A promotion does not establish what portion of a raise it caused.

---

# 9. Team-conditional, region-first composition

**Scope: built-in template factorization.** V2 also supports grade-first
or other declared acyclic conditional distributions.

For permanent workers in team t, deliberately parameterize:

$$
P(R,G\mid T=t,Permanent)=p_{r|t}p_{g|r,t}.
$$

The regional share vector is one driver. The complete conditional-grade matrix is another;
each region row sums to one, including fallback rows for absent regions. Team membership
is handled by the outer team-share vector and nested team economics, not by splitting
regional/grade probabilities into independently switchable scalar shares.

Within each team/region/grade, a further membership profile specifies who
occupies the cell. It is separate from the cell's share of the workforce.
The entire collection switches atomically. This keeps salary/time changes
separate from composition even when employees enter, leave or move cells.

Grade mix and within-cell membership can offset. A person moving grades without
a salary change must not produce a base-salary-change impact. These are
hierarchical accounting counterfactuals, not causal estimates of promotion pay.
Keep provenance and matched-employee diagnostics beside the bridge.

---

# 10. Salary composition identity

**Scope: built-in salary contribution.** The general requirement is to
share cost arithmetic between costing, attribution and audits.

Within a team:

$$
\bar S_t=\sum_{r,g}p_{r|t}p_{g|r,t}R_r
\sum_i w_{i\mid t,r,g}a_{i\mid t,r,g}B_i h_i.
$$

Composition weights count exposure. The payroll contribution is the profile's
weighted mean of paired salary × worked fraction × conversion factor.
With production factors 1/e_i, multiplying by the cell exposure recovers
the sum of actual earned base pay. This shared formula must be
used by standalone costing, exact attribution, cached salary scenarios and
cell-impact audits. Attribution must not redefine payroll.

---

# 11. Workforce states and the DataFrame entry point

## Production graph API

Use the installed `labor_cost` package. Public interfaces are:

| Interface | Responsibility |
| --- | --- |
| `compile_model(spec)` | Validate declarations and return an inspectable `CompiledModel`. |
| `DatasetSnapshot(id, version, frame)` | Own a copied source frame and fingerprint. |
| `AnalysisRequest(period_a, period_b, ...)` | Select periods, source reference, exposure/completion overrides and estimator settings. |
| `prepare_input(model, dataset, request, *, missing_team=None)` | Optional audited exclusions with a fixed 1% limit; returns `PreparedInput` for analysis. |
| `analyze(model, dataset, request)` | Adapt source, construct/complete states, cost, attribute and assemble `AnalysisResult`. |
| `build_state(model, dataset, period, ...)` | Observed-only state construction; no comparison-month borrowing. |
| `cost(state, model)` | Pure signed cost evaluation; no historical completion or SHAP. |
| `publish_model(..., validated_result=...)` | Write model JSON after a matching successful validation run. |
| `Catalog(path)` | Resolve explicit model/dataset versions from filesystem configuration. |
| `export_run(result, destination)` / `load_run(path)` | Write/read portable tables and metadata without executing stored model code on load. |
| `render_formula(expr, ...)` / `render_model(model, ...)` | Data-free mathematical previews with optional notation overrides. |
| `report(result, ...)` | Optional Plotly presentation of existing results, including loaded bundles. |

Period selection includes all teams before alignment. Team selection
uses presentation views such as `result.select_teams(...)` and report/plot
team arguments; it does not change employee
matching or recalculate a filtered-population game. `AnalysisRequest` has
no team filter. Caller DataFrames remain unchanged.

`result.table(name)` provides tables; `result.manifest` identifies the
model, dataset, policies, reference values, engine and estimator settings.
`result.states` is optional in-memory inspection data. Graph states carry
typed tensors/profiles and model identity, not the legacy `_employees` /
registry dictionary schema below. Supply the matching model to cost a
custom state. Exported runs deliberately omit internal state objects.

Four version concepts are independent:

| Identity | Current example |
| --- | --- |
| Distribution / engine version | `0.3.0` in `pyproject.toml` / `ENGINE_VERSION` |
| Model declaration schema | Legacy v1 or explicit graph schema 2 |
| Analyst model version | Built-in `1.0.0` (v1) / `2.0.0` (native v2); custom versions are analyst-assigned |
| Bundle schema | 2 for new exports; schema 1 remains readable |

Known implementation inconsistency as of 2026-11-22:
`labor_cost.__version__` still reports `0.2.0`, including in direct-source
loader provenance. This differs from the distribution and engine versions
above. The documentation audit records the mismatch without changing
runtime code; version strings alone do not identify the loaded revision.
The `mean` and `weighted_mean` primitives require engine 0.3.0 or later.

`labor_cost_model()` retains its v1 default and fingerprint.
`labor_cost_model(schema_version=2)` selects the native graph template.
Both use `analyze`'s graph runtime. Publication binds a model fingerprint
to a validation run; it is not proof of business correctness or a registry
service. Catalog paths resolve relative to their JSON index. Source data
acquisition remains the caller's responsibility.

## Legacy dictionary and notebook interfaces

The remainder of this section describes `analyze_labor_cost` and the
preserved notebook, not modern `AnalysisResult` or graph state formats.
The notebook contains its own complete legacy implementation and one
input/settings cell. The installed compatibility API uses extracted
package code without loading the notebook. Its entry point is:


```python
analysis = analyze_labor_cost(
    input_df,
    period_a,
    period_b,
    source_cost_column=None,
    exposure_column=None,
    references=None,
    missing_economics="carry_observed",
    explainer="exact",
    n_permutations=256,
    random_seed=0,
)
```

It selects the requested months, copies/adapts the production DataFrame, builds
comparison states, performs the selected attribution, reconciles results and gathers
diagnostics. All dates are explicit; no function assumes January/February.
The caller's frame is unchanged. Without an independent source-cost column,
permanent reference payroll is reconstructed and labeled accordingly.

The result contains `bridge`, `driver_bridge`, `local_bridges`, `hierarchy`,
`permanent`, `upper`, `coalition_audit`, `states`, `periods`, `frame`,
`team_summary`, `validation`,
`assumptions`, `diagnostics`, `exposure_config`, `explainer_config` and
`elapsed_seconds`.

States retain the original structure: organizational `workforce_scale`, complete
`team_mix`, `_teams` axis, and a dictionary of nested team economics. Each team
holds complete `contract_type_mix`, reimbursement rates and its permanent state.
Permanent states hold fixed region/grade axes and coefficients, `_employees`,
registered composition/payment matrices, employee salary/time vectors and
`within_cell_workforce_mix`. Its keys are `(region_index, grade_index)`; values
are `{"indices": integer_array, "weights": probability_array,
"base_pay_factors": positive_array}`. Factors align with the sparse indices,
are finite and strictly positive, and switch with the complete membership
driver. Existing aligned profiles without factors mean an array of ones;
aggregate-only legacy references still fail. Every aligned cell has a
supported profile, even when its observed exposure is zero.

Unavailable economics are `None`, not zero unit rates. An observed absent whole
team may have a `None` team state. Zero-share unknowns contribute zero cost;
positive-share unknowns fail. The comparison builder completes the economics
needed by A/B counterfactuals before running any games.

Legacy implementation interfaces remain separate (these are not all
top-level package exports, and `report` belongs to notebook presentation):

- `make_policy(frame)` aligns axes; teams with no permanent observations need no
  permanent policy unless an explicit reference supplies one.
- `build_state(frame, period, policy, ...)` returns an observed state, fallbacks
  and coverage. Missing economics remain explicit and observed costs are usable.
- `build_comparison_states(frame, period_a, period_b, ...)` completes the pair
  according to section 16 and returns states, periods, fallbacks, coverage and
  an assumption table. This comparison-aware step owns automatic copying.
- `permanent_cost(state)`, `team_unit_cost(state)` and `cost(state)` evaluate signed
  costs without historical comparison, automatic completion or SHAP.
- `decompose(a, b, ...)` explains completed states; `reconcile(...)` and
  `diagnostics(...)` use the actual state periods, not notebook-wide defaults.
- `report(analysis, *, team=None, organization_view="teams", driver=None,
  plots=True)` shows organizational results or one local team. The default
  organizational presentation is the team overview; `"drivers"` shows the
  aggregated driver bridge and optional organizational team contributions.
  `show_diagnostics(analysis, details=False, team=None)` controls diagnostic detail.

Employees are aligned inside state construction; no employee-level SHAP players
or separate employee attribution bridge are introduced.

---

# 12. Driver registry

**Production graph:** centralize each model's source, factor, expression
and switch declarations in its `ModelSpec`. `Factor` builds a whole state
object; `Switch` identifies the intervention; `Game` specifies its cost
expression and child boundaries. Labels do not define economic behavior.
New supported drivers should not require unrelated reporting edits.

Population IDs, source category values and game IDs are distinct. For
example, `Population("gpd", {"employment_type": "temporary"})` selects
source rows containing `temporary`; a partition lists member `gpd` and
`select(mix, "kind", "gpd")` selects that share. A corresponding game may
be named `temp_game`, so its parent refers to `child("temp_game")`.
`FieldSpec.source` maps a source column, while `Factor.source` for an
aligned factor names a declared field. Compile checks cannot infer which
business names the analyst intended.

**V1 / compatibility:** the original registry specifies names, labels,
parents, state builders, cost contributions and regional eligibility.
Its default IDs/order remain part of compatibility behavior. V1 authoring
retains its original restrictions; use v2 for different populations,
conditioning or nested games. New mathematical operations need explicit
engine extensions and semantic validation, not arbitrary v2 callbacks.

---

# 13. SHAP switch game

For a decomposition between states \(A\) and \(B\), expose one binary switch feature per business driver:

```text
0 -> use state A for this driver
1 -> use state B for this driver
```

Example:

```text
[0, 1, 0, 1]
```

means some drivers use period B while others remain at period A.

A generic wrapper should construct the corresponding hybrid state and run it through the cost engine.

For small driver sets, exact Shapley enumeration is preferred.

---

# 14. Exact and sampled hierarchical games

**General graph rules:** `AnalysisRequest.explainer` selects the leaf-game
estimator. Parents and auxiliary multiplier games remain exact and must
fit the exact-game safeguard; a large parent must be simplified rather
than silently sampled. Stable seeds incorporate game/team identity (the
built-in permanent game preserves its legacy team seed). Conditional axes
alone do not create child games. Exact and sampled games use the same cost
expressions and valid whole-object interventions.

**Built-in / compatibility details:** the unextended permanent game has
14 players. `analyze_labor_cost` / legacy `decompose` select its estimator;
original upper/local games have 2–4 players. The template's reduced
organizational term games remain exact regardless of team count. The
following baseline mechanics also inform the generic graph implementation.

`explainer="exact"` remains the default. Use `shap.ExactExplainer` with one zero
background and explain the one vector, allowing 2**d evaluations. Require all
binary coalitions to be evaluated. The explicit 15-driver guard is a
retained resource safeguard, not a SHAP hard limit. Over-limit leaves must
request permutation explicitly; over-limit parents require simplification.
Never switch silently.

`explainer="permutation"` uses `shap.PermutationExplainer` with the same background
and business switches. The default `n_permutations=256` means 256 complete
forward/reverse cycles. Set `max_evals=n_permutations*(2*d+1)` for pinned SHAP
0.48.0. There is no exact-mode driver cap in this path. Sampling budgets must be
positive integers; `random_seed=0` defaults to a nonnegative integer. Reject
booleans and invalid settings, even when sampling settings are unused in exact
mode. The compatibility/permanent-template seed uses SHA-256 of the configured
seed and team name. Other graph games include game identity as well. Seeds
are independent of iteration order; restore NumPy's caller RNG state.

For the template, permutation games return vector-valued permanent cell
costs. Sum each driver's cell impacts to obtain its permanent-unit impact. Use the same sampled cell
values for salary/time/membership audits, without a separate exact recalculation
or post-hoc rescaling. Every evaluated state must pass the same distribution,
alignment and finite-cost checks as exact mode. Antithetic sampling preserves
numerical efficiency; efficiency is not a claim of exact individual impacts.

Run details record method, exhaustive strategy flag, requested cycles, effective
seed, evaluation budget, model-row evaluations (including the two endpoint
checks), distinct coalition count, extrema, runtime and numerical-check status.
Approximate extrema cover evaluated states only. The `exhaustive` flag describes
the strategy: even visiting every coalition with unequal sampling weights does
not turn a permutation estimate into exact enumeration.

For the unextended template, keep the eight salary-scenario matrices local
to their synchronous game/audit. Other graphs have expression-dependent
cache sizes; eight is not an engine-wide limit or promise.
Both explainers reuse the shared costing contribution. Cost/state interfaces
remain independent of estimation settings. The empirical accuracy assessment is
an external artifact, not an additional notebook analysis or validation gate.

For the built-in organizational formula, exploit exact Shapley additivity:

$$
C=\sum_tNq_tu_t.
$$

Compute one three-player game per term, with scale, **whole** team-share vector and
that team's economics. Other teams' economics are dummy players for the term. Sum scale
and mix impacts across terms and retain team economics impacts. This equals the full
outer game, verified by full enumeration on the three-team fixture. Term evaluation
must use the same cost-engine contributions, not redefine costing inside SHAP.

This preserves the declared hierarchy's allocation of interactions. It is not equivalent
to an unrestricted flat-player Shapley game, nor to placing scale beside the four team
unit drivers in an alternative five-player local game.

---

# 15. Interaction-consistent propagation

**General requirement:** recursively propagate child impacts through exact
auxiliary games that replace the child's scalar cost by 0 and 1, preserving
all other A/B endpoints. Affine-child validation makes the resulting
multiplier meaningful. Check parent replacement and flattened efficiency,
including zero-change parents with offsetting children.

**Built-in template:** M/K/L below are its specific multipliers, not fixed
names or formulas for all v2 hierarchies. The independent analytical checks
remain required for this template; their absence in graph execution is
tracked as [GAP-003](../production/docs/architecture-gaps.md#gap-003-validation-evidence).

For each team, obtain M by running its organizational term game with unit economics
endpoints replaced by 0 and 1. Obtain K from its team-unit game with permanent cost 0→1.
Obtain L from its local two-player game with unit economics 0→1. Other drivers keep
normal A/B endpoints. Check independently:

$$
M_t=\frac{N_Aq_{t,A}}3+\frac{N_Aq_{t,B}+N_Bq_{t,A}}6+\frac{N_Bq_{t,B}}3,
\quad K_t=\frac{p_{P,t,A}+p_{P,t,B}}2,
\quad L_t=\frac{N_{t,A}+N_{t,B}}2.
$$

For team-unit impacts phi and permanent-unit impacts psi:

- Organizational team-unit children: M_t phi; permanent leaves: M_t K_t psi.
- Local team-unit children: L_t phi; permanent leaves: L_t K_t psi.

Replace each parent by its children, with reconciliation assertions at each boundary.
Never divide by a parent's observed change. Offsetting children are meaningful even when
permanent-unit or team-unit change is exactly zero. Auxiliary zero/one scalar endpoints
are used to measure sensitivity, not to impute unknown employee salary cells.

---

# 16. Sparse support and automatic missing-economics completion

## General graph completion and reference contract

Each sparse factor declares its ordered `fallbacks`. These drop cell or
conditioning dimensions but stay in the same team, population and period.
`fallbacks=((),)` permits population-level support; `fallbacks=()` permits
no fallback. The built-in order below is a template default, not an
engine-wide restriction. Never fabricate missing applicable values.

Aligned inputs match employee/employment-type identities across the full
organization within the declared population. A missing observation carries
that person's observed endpoint value without creating membership or
exposure. Complete missing-population/team copying may override these
aligned changes by assumption. `carry_observed` is the default economic
completion policy; `require_reference` rejects unsupported one-sided
absence. Explicit references replace missing economics only.

Graph `AnalysisRequest.references` uses `(period, team)` keys and either
population-ID-to-complete-factor mappings or a `team_state` mapping for an
absent team. Factors must have compatible named axes, aligned identities,
constraints and amount bases. `Tensor` / `Profiles` values currently come
from `labor_cost.graph_cost`; this is not the legacy scalar reimbursement
or `_employees` reference schema. See the
[authoring reference](../production/docs/model-authoring.md#missing-support-and-explicit-references).
Do not transfer reference dictionaries between APIs without rebuilding
against the relevant model/state schema.

## Built-in template defaults and legacy reference schema

The following fallback/default rules preserve the original template.
The concrete dictionary representation shown below applies to the legacy
API; graph execution implements its own typed representation.

Distinguish empty populations from missing payment values for actual employees.
Presence is determined from employee records/exposure, never from payment sign or
whether a rate equals zero. Missing applicable values remain input errors.

## Sparse cells in an observed permanent population

Fallbacks remain within the same period and team:

1. observed region × grade population;
2. that team's corresponding grade population;
3. that team's corresponding region population;
4. that team's permanent population.

Payments recompute their exposure-weighted means. Salary fallback selects the
complete normalized employee profile from the chosen population. An absent
region uses that team-period's marginal grade distribution. Never fill unknown
salary/payment cells with zero or automatically borrow another team's pay.
Disabling needed fallback must fail explicitly.

Payment fallbacks are currency per exposure, pre-regional when eligible.
Salary profiles contain dimensionless probabilities and positive conversion
factors from the same donor rows. Employee salary inputs remain observed
pre-regional rates and worked fractions are dimensionless. Canonical data
already expressed per exposure defaults missing conversion factors to one.
Signed payments remain signed through normalization, pooling and destination
adjustment. Counts of zero indicate absence, not zero unit economics.

Salary-profile fallback is distinct from identity matching: populations stay
within team and period, but a matched employee's own salary/time history may come
from their other team. Missing individual values are carried only when there is
no permanent observation in that period; missing applicable payroll is an error.

## Missing categories and teams

The default `missing_economics="carry_observed"` policy is:

| Situation | Completion |
|---|---|
| Category observed in both periods | Preserve both observed economics. |
| Temporary/outsourced category observed in one period | Copy that same team's observed-period reimbursement into the missing period. |
| Permanent category observed in one period | Copy its complete permanent state, including profiles, employee vectors, distributions and payment matrices. |
| Category share zero in both completed endpoint states | Inactive; no rate or reference is required and no economics player is run. |
| Whole team absent in one period | Copy the observed team's complete unit economics, retaining its observed zero team exposure/share. |

Copying means zero economics change **by assumption**, not an observed unchanged
rate. Whole-team appearances/disappearances are allocated through organization
scale/team mix and local team scale when economics are copied. The hierarchy's
interaction allocation remains unchanged. Complete-copy assumptions still give
zero branch economics change when some employees are observed elsewhere; this
qualifies the interpretation of individual-input drivers for absent branches.

Explicit business references take precedence over copying missing economics;
they never replace an actually observed category. Reference keys are `(period, team)`:

```python
references = {
    (period, team): {
        "temporary": ...,   # signed all-in rate if missing
        "outsourced": ...,  # signed all-in rate if missing
        "permanent": ...,   # complete aligned permanent state if missing
        "team_state": ...,  # complete unit economics for an absent team
    }
}
```

Supply only applicable entries. Permanent references must use the revised state
schema: `_employees`, paired positive/nonnegative salary/time vectors, normalized
membership profiles and all registered matrices. The employee axis must equal
the sorted union of IDs in the team's comparison/profile states. Use revised
state builders to create reference states, then supply aligned business values.
Legacy salary/time-matrix-only references fail with a rebuild instruction; no
employee pairing can be recovered from two averages. The optional `"require_reference"` policy rejects
one-sided missing economics without explicit references, but still skips inactive
categories. Whole-team references include their counterfactual contract mix;
category references do not overwrite observed shares. If such a reference gives a
category positive counterfactual share, its economics must be completed even if
its actual organizational exposure is zero.

Unavailable values remain `None`. A planning state assigning positive share to an
unavailable category or team must supply economics. Cost engines never silently
carry history or interpret unknown rates as zero. Permanent branches inactive in
both states need neither salary profiles/vectors nor permanent games/audits.

## Provenance

The compact assumptions table records team, contract category, missing period,
source period, method, affected economics and interpretation. Distinguish inactive,
explicit-reference and carried-observation cases. Copy actual economics only; do
not manufacture employees or copy exposure into an absent period.

Legacy detailed value diagnostics contain `period`, `team`, `region`, `grade`, `variable`,
`fallback_level`, `fallback_value`, `source_period` and, for employee vectors,
`employee_id`. Profile provenance rows store normalization mass 1, not a salary
or worker count; `membership_profiles` exposes weights and conversion
factors. Preserve all reference/copy
records, including later explicit refinements of an automatically copied team;
cell audits use the final effective value/provenance. Coverage and maximum
unsupported counterfactual exposure remain available in the legacy engine.
Equivalent graph support diagnostics remain required but are incomplete;
see [GAP-002](../production/docs/architecture-gaps.md#gap-002-diagnostic-completeness).
Support shares are not uncertainty intervals.

---

# 17. Validation and external regression tests

The model declares the tolerances for monetary reconciliation. Defaults
are `rtol=1e-10` and `atol=1e-6`. Compare each signed amount using
`abs(actual - expected) <= atol + rtol * abs(expected)`, without
intermediate rounding. Apply the same pair to totals, unit costs, game
efficiency and parent replacement. The absolute bound takes the units of
each comparison, including currency per exposure. Probability and membership
normalization have independent bounds. The legacy dictionary API and
notebook oracle use the historical defaults.

Required checks include source/row/aggregate reconciliation at meaningful
population, team and organization boundaries, game efficiency, parent
replacement and both flattened views. The built-in template also requires
independent analytical M/K/L checks.

Current graph execution checks organization/team aggregate endpoints,
row/source totals by team/employment type, game efficiency and parent
replacement. It does not independently establish every population's
aggregate-to-row cost: offsetting population errors can pass total checks
([GAP-001](../production/docs/architecture-gaps.md#gap-001-population-level-aggregate-reconciliation)).
Its `validation` table also omits some internally executed checks and the
template's independent analytical M/K/L checks are absent from this path
([GAP-003](../production/docs/architecture-gaps.md#gap-003-validation-evidence)).
These are outstanding requirements, not accepted reductions in rigor.

The aggregated driver bridge also reconciles to the organizational cost change, and each driver total reconciles to its
organizational leaf contributions. Inactive branches have no artificial games.
Every evaluated counterfactual has valid probabilities, aligned policies and
finite costs, including when costs are negative. Exact mode additionally checks
full coalition coverage. Approximate efficiency checks do not measure accuracy.

Keep regression fixtures outside user-facing notebooks. Root tests execute
tagged PoC cells. Production tests separately exercise the extracted legacy
engine, native graph models, clients and bundles; parity tests use the
unchanged notebook as an oracle. Compatibility tests do not establish
coverage of graph implementation paths. See
[GAP-004](../production/docs/architecture-gaps.md#gap-004-coverage-by-execution-path)
for the current evidence map. Required analytical cases include:

- signed components, reimbursements, references, unit costs and negative endpoints;
- positive coefficients/base salary, nonnegative worked time, valid exposure and
  normalized complete probability objects;
- category appearance/disappearance in either direction, entire team entry/exit,
  copied complete permanent states and explicit-reference precedence;
- categories absent in both periods, including all-temporary/outsourced datasets;
- observed zero/negative payments distinguished from absent populations;
- strict-mode failures, invalid/missing values and unavailable fallback support;
- same-team fallback isolation, salary/time reconciliation, signed regional
  normalization and pure regional/team-mix changes;
- identical/reversed comparisons, one-team local equivalence, complete outer-game
  equivalence and unchanged-driver zero impacts;
- zero-change parents with offsetting signed children and automatic extension
  through one payment registration plus independently calculated source payroll;
- arbitrary months, period-correct diagnostics and unchanged caller frames;
- salary-only/time-only independence, unequal raises, joint interaction arithmetic,
  and changed salary/time association with unchanged ordinary means;
- employee entry/exit, contract transitions, promotions and cross-team matching;
- sparse profile normalization, invalid indices, legacy-reference migration,
  cached/direct salary equality and the 15-driver exact extension limit;
- successful 20-driver permutation analysis, method metadata and sampled cell
  reconciliation, same-seed/reversed comparisons and team-order independence;
- preservation of external RNG state, invalid options, pinned-version cycle
  counts, scalar/vector sampling agreement, signed costs and zero-change parents.

Run PoC fresh-kernel workflow tests with no configured input and with a
small production-shaped test frame, including its plots and diagnostics.
Test thin production clients separately with catalog/model/dataset inputs.
Exercise exact and permutation modes and negative endpoints. Executed
fixture outputs remain temporary; do not embed example or real payroll
results in the delivered notebook.

Require PEP-8 style checks on notebook code/tests and docstrings on all named
functions/classes. Show a compact validation/assumption summary in the normal
workflow; detailed reconciliation, salary and support tables remain optional.

---

# 18. Reporting and salary diagnostics

## Production graph result contract

`AnalysisResult` separates tables, manifest metadata and optional internal
states. `result.table("bridge")` is the organizational leaf bridge;
`driver_bridge` aggregates those leaves; `local_bridges/<team>` is a
separate local bridge. `select_teams` is presentation-only. Consumers must
not sum parents with leaves or combine local and organizational impacts.
The engine returns data; it does not build the legacy waterfalls/report.

The separate optional `labor_cost.report` layer consumes these tables.
Its default `chart="impacts"` shows ranked driver impacts with separate
period totals. Positive cost changes are red and negative changes green;
tooltips show individual impacts. `chart="waterfall", top_n=5` retains the
five largest absolute impacts and sums the rest into Other, including an
offsetting zero remainder. Report selections never recalculate attribution.
See the [reporting API](../production/docs/reporting.md).

Both graph declaration versions expose aligned inputs, memberships,
state-factor values, matching/carry records, exposure allocation,
fallback records, aggregate-factor evidence and cell impacts. The
`diagnostics/aggregate_factors` table records effective values, donor
statistics and zero-weight completion for `mean`/`weighted_mean` factors;
it can be empty for other models. `input_quality/*` tables accompany
analyses receiving `PreparedInput` and retain preparation evidence.
They do not yet provide the legacy
coverage, unsupported-support and matched-movement summaries below.
Generic `diagnostics/cell_impacts` currently contains inner-game rows
only; `impact_unit` is currency/exposure. Outer games have separate audits
and do not emit rows in this table. These cell impacts are not propagated
organizational/local currency amounts.

V1 graph rendering preserves selected legacy bridge/hierarchy/team-summary
schemas, not all diagnostics. V2 `team_summary` has local endpoints,
change and exposure; it lacks v1's organizational economics-impact column.
See the exact [table contract](../production/docs/run-bundles.md) and
[GAP-002](../production/docs/architecture-gaps.md#gap-002-diagnostic-completeness).

`export_run` writes a JSON manifest and Parquet tables for the selected
full-organization source snapshot, canonical data and analysis outputs.
Source and normalized inputs are distinguishable. `load_run` verifies
checksums/identity and restores tables without recalculation or internal
states. Dashboard consumers use this contract; dashboard development is
outside the calculation library.

## Legacy presentation and retained diagnostic requirements

The following reporting helpers, table descriptions and enriched salary
support diagnostics belong to the legacy engine/notebook. Their required
graph counterparts remain explicit gaps where not implemented.

Return complete hierarchy and separate flattened organizational/local bridge
frames. Include dataset, view, team, driver/path, parent, level, units, A/B costs,
impact and signed share of the relevant net change. Shares are undefined near
zero net change. Only leaves belong in flattened bridges.

Default output is an organizational overview waterfall, leaf table, team summary,
source-reference basis and compact validation/assumption summary. A selected team
gets its local bridge and waterfall. Detailed salary/fallback diagnostics are
opt-in. Tables and plots must handle negative A/B costs and signed effects.

Set `organization_view = "drivers"` in the notebook input cell, or call
`report(analysis, organization_view="drivers")`, for the optional driver table
and waterfall. `analysis["driver_bridge"]`, returned by both `decompose` and
`analyze_labor_cost`, stores one row per present organizational leaf driver in
registry order, with registry labels, no team assignment, original endpoints
and currency units. Sum signed impacts; retain active drivers with a zero net
impact and omit drivers inactive across every team. Recompute shares against
the organizational net change, leaving them undefined near zero. Intermediate
parents are excluded. Keep this summary separate from the hierarchy and original
bridges; adding a summary to its source rows would double-count impacts.

In this presentation, counts are grouped by period and contract, and the driver
table replaces the full team leaf table and team comparison. Source-reference
information, attribution methods and validation/assumption output remain
available. Exact and permutation summaries both reuse their calculated leaf
impacts without new games, rescaling or changed workforce states.

Optionally set `selected_driver` to a displayed driver identifier, or pass
`driver=...` to `report`, for its signed organizational contributions by team and
the matching aggregate total. This table does not use the selected driver's net
impact as a percentage denominator, so offsetting teams remain interpretable.
The selector requires the organizational drivers presentation and accepts only
team-associated economics leaves present in the results. Unknown/inactive
identifiers, parents, workforce scale, team mix and incompatible local/team-view
selections raise a clear error. `selected_team` independently adds a **LOCAL**
bridge with that team's endpoints and interaction allocations.

`exposure_config` identifies the equal-split assumption or selected source
column. Normal reports include period totals for source records, distinct
employees and assigned exposure. Contract-level distinct-person counts are not
additive when people have multiple employment types; exposure is additive.
`diagnostics["exposure_allocation"]` shows each row's type count, exposure and
base-pay factor. Team/organization movement diagnostics deduplicate each
employee-month/team membership; permanent matching still has one observation
per person and period because the employment-type key is unique.

Cell audits separately reconcile salary, worked fraction and within-cell base-pay
membership to their full-game players. They share the registered salary costing
formula and use M*K / L*K multipliers for organizational/local currency. By
Shapley additivity and dummy-player invariance, additive payment players can be
omitted from exact marginal calculations; assertions compare against the full
exact game. In permutation mode, reuse the sampled cell impacts from the parent
game and assert their sum against that sampled player. Cells and employees are
not additional players.

Descriptive mean salary/time columns explain cell populations but are not the
switched driver values. Retain coverage, fallback provenance and net/absolute
support shares. Skip these audits for inactive permanent branches.

`employee_alignment` records matching/carry decisions and donor periods/teams.
`employee_inputs` records final effective vectors, including references and whole
copied states; `membership_profiles` exposes their weights and conversion
factors. Descriptive salary/time means omit conversion factors. Category
references
and copied economics are qualified by the assumptions/fallback tables. Matched
records include salary/time changes, grades, region bands, transfers and sample
entries/exits. They do not establish hiring dates or causes of salary changes.
Organizational and local bridge rows must never be combined.

---

# 19. Interpretation

The bridge is an accounting / analytical attribution, not necessarily a causal decomposition.

For example:

```text
grade composition within region
```

means:

> effect associated with replacing the period-A conditional grade distribution with the period-B conditional grade distribution under Shapley counterfactual averaging.

It does not establish that grade changes causally produced all downstream payroll changes.

The label **Base salary changes** denotes observed input changes, including
promotions; it does not establish discretionary raises or CR. Unchanged salary
or worked-fraction vectors must have zero impacts, regardless of how their
membership weights change. Explicit hypothetical references can supply changes
that are assumptions rather than observations.

Use labels consistent with what is actually observed and identified.

---

# 20. Future optimization

A future planner could construct a model-compatible state and call
`cost(state, model)` through the graph API (`cost(state)` in legacy code).
There is no general planner or planning-state authoring API yet. Decision
variables can include workforce size, team shares, and within-team contract, regional and
conditional-grade distributions. Explicit employee salary/time vectors, cell
membership profiles, payment and reimbursement assumptions complete the planned
economics, with references for unsupported categories.

Business constraints could impose team staffing minima, service capacity, regional labor
availability, contract limits, grade/skill coverage, quality/SLA requirements and hiring
limits. Sharing-pay components do not establish cross-team capacity effects; those would
need a separate planning model. Historical builders, costing, attribution and any future
optimizer remain separate. Do not implement optimization unless requested.

---


# 21. Production schema, signed values and notebook workflow

**Scope: built-in template source contract and preserved legacy adapter.**
Custom v2 models use their own `SourceSchema`, fields and row formulas at
the same fixed source grain. The adapter/function names and canonical
column names below describe the legacy path, not graph public APIs.
Graph canonical data retains mapped row inputs plus explicit
`per_exposure__<factor>` columns; employment categories use the mapped
`employment_type` column and declared populations. Legacy contract type
labels are not a universal graph schema.

`adapt_production(frame, *, source_cost_column=None, exposure_column=None,
registry=...)` copies a Pandas DataFrame. Keys are month, employee and employment
type; all rows for one employee-month must share a team. `resolve_exposure`
isolates the assignment policy. With no selected column, each observed type gets
1/k of the person's monthly workforce unit, where k is the number of distinct
types that month. Presence depends on records, including zero and signed pay.
This is an allocation assumption, not a measurement of FTE or working time.

An explicitly selected `exposure_column` supplies finite values in (0, 1] per
row. Use them as supplied without normalizing employee totals to one; totals
below or above one are permitted. Invalid values never fall back to equal
splitting. An unselected source exposure column has no effect. Canonical input
callers continue to supply their own exposure, without automatic assignment.

Production payments and source costs are actual amounts for each employment-type
row. Save source totals before dividing registered supplemental payments and
contract reimbursements by exposure. Do not divide base salary or worked fraction;
set canonical `base_pay_factor` to 1/exposure on permanent rows and use it in
sparse membership profiles. This preserves source payroll and employee pairing.
The coefficient is still applied exactly once. Salary/time unchanged across
periods must retain zero impacts even when exposure allocation changes.

`vyrabotka_percent` is nonnegative (0.8 = 80%; values above one are allowed), not
an integer percentage or an extra availability weight. Its product with salary
already gives earned base pay before regional adjustment. Canonical data with
per-exposure economics defaults an omitted `base_pay_factor` to one, preserving
existing standalone costing and reference behavior.

| Production column | Canonical field |
|---|---|
| period | period |
| mdm_employee_rk_hash | employee_id |
| lvl7_mapped_management_unit_nm | team |
| motivation_type | contract_type: ТК permanent, ГПД temporary, ПКЦ outsourced |
| grade | grade |
| reg_coef | regional_coefficient; derive coefficient band |
| base_stavka | base_salary |
| vyrabotka_percent | worked_fraction |
| sum_pay_bl_reg_base | sick_leave_pay |
| sum_pay_otpusk_reg_base | vacation_pay |
| sum_pay_prazdnik_reg_base | holiday_pay |
| sum_pay_oklad_night_reg_base | night_shift_pay |
| bonus_kpi_comp | bonus_kpi |
| bonus_overtime_comp | overtime_pay |
| bonus_sharing_comp_reg_base | sharing_bonus |
| bonus_quarterly_comp_reg_base | quarterly_bonus |
| sum_pay_compacted | other_pay |
| gpd_pay | temporary reimbursement/source reference |
| pkc_pay | outsourced reimbursement/source reference |

Required identifiers are nonempty strings, periods are timezone-naive month starts,
and month/employee/employment-type triples are unique. Legacy adapters
expect their schema columns even if a category is absent; inapplicable
row values may be null. Graph fields/dimensions are required only where
applicable to observed rows. Applicable monetary values
must be finite and nonmissing but **may be negative**. This includes all payment
components, contract reimbursements, source totals, monetary references and derived
costs. Never clip, take absolute values or replace negative amounts with zero.

Base salary and regional coefficients remain strictly positive; worked time is
nonnegative; exposure and composition retain their quantity constraints. Signed
payments do not create negative aggregation weights; base salary and
worked fraction keep their separate constraints. Interpretation is recorded
monthly net payroll, including reversals; a negative source total still needs explaining components.

Without `source_cost_column`, permanent payroll is reconstructed using section 6
and other contract references use gpd_pay/pkc_pay. An independent source column
covers all employment-type rows and is never altered by exposure or regional
normalization.
For a newly registered payment beyond the known production formula, supply its
canonical source column and an independent source total including the addition;
one registry entry handles state construction, costing and attribution.

The preserved PoC notebook has one input/settings cell, no synthetic
generator and no automatic
legacy CSV adapter. All calculation functions remain in collapsible notebook
sections. With no data selected it gives setup guidance; with data it runs the
analysis directly. Detailed docstrings explain function purpose, inputs, units,
returns and errors. Use PEP-8 formatting: descriptive snake_case, grouped imports,
four-space indentation and 79-character code lines; wrap prose at 72 where practical.
The notebook is delivered without stored payroll outputs. See the README for the
copy-and-run workflow and external test commands.
