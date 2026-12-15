# BI guide to payroll reconciliation and driver rollups

[Русская версия](BI_RECONCILIATION_RU.MD)

**Choose whose payroll change the chart explains before summing impacts.**
In a `team → line` analysis, both lines' contributions to a team's rate
impact add up to that team's rate impact **within the team's own
decomposition**. The rate impacts from the two lines' independent local
decompositions can add up to a different amount.

This guide uses a hierarchy-enabled analysis result called `result`, either
from `analyze` or from `load_run`. Period A is the starting period, period B
is the ending period, and change means B minus A. All monetary equalities
are subject to the model's `rtol` and `atol`.

## 1. Three business perspectives

```text
Organization
├── Team A
│   ├── Line X
│   └── Line Y
└── Team B
    ├── Line X
    └── Line Y
```

This example produces seven complete decompositions, also called bridges.
Each bridge has one **owner**, the organizational unit whose payroll change
it explains.

| Perspective | Business question | Target for the sum of impacts |
| --- | --- | --- |
| Organization (one bridge) | Why did total payroll change? | Organization's payroll change |
| Local team (two bridges) | Why did Team A's payroll change? | Team A's payroll change |
| Local team–line (four bridges) | Why did Line X within Team A change? | Payroll change for Team A × Line X |

A single team–line combination can appear in three bridges. Its contribution
to the organization, its contribution to the team, and its own local impact
can all differ. Each bridge allocates the interactions between workforce
size, composition and pay from its owner's perspective.

## 2. Organizational decomposition

Use this view to explain the organization's overall financial result.
For a `team → line` run, the attribution tree looks like this. The detailed
payroll drivers depend on the model.

```text
Organizational payroll change
├── Workforce scale
├── Team mix
├── Team A economics
│   ├── Line mix within Team A
│   ├── Line X economics
│   │   ├── Contract mix
│   │   ├── Rate
│   │   ├── Hours
│   │   └── Other payroll drivers
│   └── Line Y economics
│       ├── Contract mix
│       ├── Rate
│       ├── Hours
│       └── Other payroll drivers
└── Team B economics
    └── …
```

| Driver | Business meaning |
| --- | --- |
| Workforce scale (`workforce_scale`) | Effect of the change in total workforce exposure, the model's measure of workforce size |
| Team mix (`team_mix`) | Effect of changes in how workforce exposure is distributed across teams |
| Line mix within team (`line_mix_within_team`) | Effect of changes in the shares of lines within a team |
| Team or line economics | Contribution of changes in that unit's cost per unit of exposure, including any composition effects inside it |
| Contract mix | Effect of changes in employment-type shares within a team–line combination |
| Rate and hours | Effects of changes in the pay rate and working hours as defined by the model |

With an hours-weighted rate, shifting hours between employees with different
rates can change the effective rate even when individual rates stay fixed.

### How the amounts add up

```text
Organization's payroll change
    = Workforce scale + Team mix
    + Team A economics + Team B economics

Team A economics
    = Line mix within Team A
    + Line X economics within Team A + Line Y economics within Team A

Line X economics within Team A
    = Contract mix + Rate + Hours + All other economic driver impacts
```

For an economic driver such as rate, add the contributions across all four
team–line combinations to recover the organizational driver total. Team A's
economics branch explains its contribution through unit costs. Team A's
observed payroll change also reflects changes in its workforce size.

### Data access

```python
org = result.table("bridge")
org_drivers = result.table("driver_bridge")

org_totals = org.groupby("driver", as_index=False)["impact"].sum()

org_breakdown = org.groupby(
    ["driver", "team", "line"], dropna=False, as_index=False
)["impact"].sum()
```

Keep `dropna=False`. Missing dimension values identify effects that belong
to a higher level. In a BI matrix, label these as organization-wide or
team-wide.

| Driver | Team | Line |
| --- | --- | --- |
| Workforce scale | NULL | NULL |
| Team mix | NULL | NULL |
| Line mix within team | A | NULL |
| Rate | A | X |
| Hours | A | Y |

Selecting Team A's organizational contributions leaves workforce scale and
team mix at the root. Selecting Line X within Team A also leaves line mix
with Team A. Show these higher-level effects separately when reconciling
the complete chart.

## 3. Local team decomposition

Use this view when Team A's manager wants to explain the team's own payroll
change. The team has its own workforce scale effect. Shifts between teams
are captured in the organization's team mix.

```text
Team A payroll change
├── Team A workforce scale
└── Team A unit economics
    ├── Line mix within Team A
    ├── Line X economics
    │   ├── Rate
    │   ├── Hours
    │   └── Other drivers
    └── Line Y economics
        ├── Rate
        ├── Hours
        └── Other drivers
```

Within this bridge, the following rules apply.

```text
Team A payroll change
    = Team A workforce scale + Line mix within Team A
    + Line X economics + Line Y economics

Team A rate impact
    = Line X contribution to Team A's rate impact
    + Line Y contribution to Team A's rate impact
```

The second rule applies to every economic driver attributed to the lines,
including hours. Team workforce scale and line mix belong to the whole team.

```python
team_path = (("team", "A"),)
selection = result.select_node(team_path)
team_a = selection["local_bridge"]
team_a_in_org = selection["organization_contributions"]

team_drivers = team_a.groupby("driver", as_index=False)["impact"].sum()
team_by_line = team_a.groupby(
    ["driver", "line"], dropna=False, as_index=False
)["impact"].sum()
```

A team dashboard can show this matrix. All figures come from `team_a`.

| Driver | Line X | Line Y | Team-wide | Total |
| --- | ---: | ---: | ---: | ---: |
| Workforce scale | | | 395 | 395 |
| Line mix | | | 90 | 90 |
| Unit pay | 45 | 150 | | 195 |
| **Total** | **45** | **150** | **485** | **680** |

The X and Y column totals are contributions to Team A's economics.
For each line's observed payroll change, use `node_summary`.

## 4. Local team–line decomposition

Use this view to explain payroll for Line X within Team A. The line has its
own workforce scale effect. A change in the split between X and Y belongs
to the level above.

```text
Team A / Line X payroll change
    = Local workforce scale + Local contract mix
    + Local rate + Local hours + All other local economic impacts
```

```python
line_path = (("team", "A"), ("line", "X"))
line_x = result.select_node(line_path)["local_bridge"]
line_drivers = line_x.groupby("driver", as_index=False)["impact"].sum()
```

For a standalone line dashboard, use these local impacts and the endpoints
of this exact team–line combination.

## 5. Worked example with two teams and two lines

The example uses a synthetic model with one economic driver, unit pay.
Amounts are in currency units. The library produces the following results.

### Observed payroll

| Unit | Period A | Period B | Change |
| --- | ---: | ---: | ---: |
| Team A / Line X | 100 | 140 | +40 |
| Team A / Line Y | 200 | 840 | +640 |
| **Team A** | **300** | **980** | **+680** |
| Team B / Line X | 120 | 720 | +600 |
| Team B / Line Y | 120 | 720 | +600 |
| **Team B** | **240** | **1,440** | **+1,200** |
| **Organization** | **540** | **2,420** | **+1,880** |

### Organization's explanation

| Driver | Impact |
| --- | ---: |
| Organizational workforce scale | +1,765 |
| Team mix | −217.50 |
| Team A — Line mix | +105 |
| Team A / Line X — Unit pay | +52.50 |
| Team A / Line Y — Unit pay | +175 |
| Team B — All economic drivers | 0 |
| **Total** | **+1,880** |

Team A's organizational economics contribution is **332.50** (105 + 52.50 +
175). Team B's payroll rose by 1,200 while its unit pay stayed fixed.
The organization accounts for that growth through workforce scale and mix.

### Team A's explanation

| Driver | Impact |
| --- | ---: |
| Team A workforce scale | +395 |
| Line mix within Team A | +90 |
| Line X — Unit pay | +45 |
| Line Y — Unit pay | +150 |
| **Total** | **+680** |

### Independent explanations for Team A's lines

| Driver | Line X | Line Y | Sum |
| --- | ---: | ---: | ---: |
| Workforce scale | 0 | +480 | +480 |
| Unit pay | +40 | +160 | +200 |
| **Total** | **+40** | **+640** | **+680** |

### Same pay driver, three perspectives

| Unit pay impact | Contribution to organization | Contribution to Team A | Independent local lines |
| --- | ---: | ---: | ---: |
| Team A / Line X | 52.50 | 45 | 40 |
| Team A / Line Y | 175 | 150 | 160 |
| **Sum for Team A** | **227.50** | **195** | **200** |

The cost of a pay increase depends on how much workforce it applies to.
In this example, Line X stays at 10 units of exposure while Line Y grows
from 10 to 30. Team A doubles in size and Line Y's share rises from 50% to
75%. The team bridge distinguishes growth from the shift toward Line Y.
Line Y's own bridge sees its workforce grow from 10 to 30. Each perspective
shares the interaction between growth and pay across its own drivers.

The two line totals add up to **680**. Adding their local unit pay impacts
gives **200**, whereas the pay impact in Team A's bridge is **195**.
For a drilldown of the 195 bar, show **45 and 150**.

## 6. Reconciliation rules at a glance

| Rollup | Guaranteed? |
| --- | --- |
| Lines' payroll amounts → team payroll amount | Yes |
| Teams' payroll amounts → organizational payroll amount | Yes |
| Lines' payroll changes → team payroll change | Yes |
| Teams' payroll changes → organizational payroll change | Yes |
| All organizational leaf impacts → organizational payroll change | Yes |
| All local team leaf impacts for one team → that team's payroll change | Yes |
| All local line leaf impacts for one team–line pair → that pair's payroll change | Yes |
| Line contributions to one economic driver → that team's contribution to that driver in the same organizational bridge | Yes |
| Team contributions to an economic driver → organizational driver total | Yes |
| Line contributions to one economic driver in a team's bridge → team's local driver impact | Yes |
| Immediate children of an economic parent → parent's impact within the same bridge | Yes |
| Independent local line rate impacts → local team rate impact | No |
| Independent local team rate impacts → organizational rate impact | No |
| Team economics in the organizational bridge → team's observed payroll change | No |
| Sum of teams' local scale impacts → organizational workforce scale impact | No |

“Yes” assumes all relevant children are included once. “No” means the
amounts can coincide on particular data but BI should never enforce equality.

## 7. DataFrames for BI

| Table | Purpose | Aggregation rule |
| --- | --- | --- |
| `node_summary` | Observed payroll, exposure and changes | Sum disjoint units at one depth |
| `bridge` | Detailed organizational impacts | Sum signed leaf impacts, retaining higher-level effects for the full bridge |
| `driver_bridge` | Organizational totals by driver | Already summarized from `bridge`. Use either representation once |
| `local_bridges` | Local impacts for all teams and team–line combinations | Filter to exactly one `owner_path` per bridge |
| `hierarchy` | Complete attribution tree, including intermediate parents | Within one owner, show a parent or its expansion once |

### 7.1. Actual payroll and exposure

```python
summary = result.table("node_summary")

organization = summary.loc[summary.depth.eq(0)]
teams = summary.loc[summary.depth.eq(1)]
lines = summary.loc[summary.depth.eq(2)]

measures = [
    "exposure_A", "exposure_B", "period_A_cost", "period_B_cost",
    "cost_change",
]
```

In `team → line`, depth 0 is the organization, depth 1 is teams, and depth
2 is team–line pairs. Summing all depths counts the same payroll repeatedly.
Use `node_summary` for endpoints. The cost columns on impact rows repeat
the **owner's** endpoints on every row.

### 7.2. All local decompositions in one table

`owner_path` identifies whose change is explained. `node_path` identifies
where a contribution sits in the organizational structure.

| Owner | Node | Driver | Meaning |
| --- | --- | --- | --- |
| Team A | Team A | Workforce scale | Team A's workforce growth |
| Team A | Team A | Line mix | Redistribution between lines in Team A |
| Team A | Team A / Line X | Rate | Line X's rate contribution to Team A |
| Team A / Line X | Team A / Line X | Rate | Line X's own local rate impact |

The last two rows can share `team`, `line` and `driver`. Include the owner
in your BI filters and keys. These columns make that owner easy to select.

```python
local = result.table("local_bridges")
local["owner_depth"] = local["owner_path"].map(len)
local["owner_team"] = local["owner_path"].map(lambda p: dict(p).get("team"))
local["owner_line"] = local["owner_path"].map(lambda p: dict(p).get("line"))

team_local = local.loc[local.owner_depth.eq(1)]
line_local = local.loc[local.owner_depth.eq(2)]

team_impacts = (
    team_local.groupby(
        ["owner_team", "driver", "line"], dropna=False, as_index=False
    )["impact"].sum()
)

line_impacts = (
    line_local.groupby(
        ["owner_team", "owner_line", "driver"], dropna=False, as_index=False
    )["impact"].sum()
)
```

### 7.3. Intermediate games and drilldowns

```python
hierarchy = result.table("hierarchy")
leaves = hierarchy.loc[hierarchy.leaf]
team_tree = hierarchy.loc[hierarchy.owner_path.map(lambda p: p == team_path)]
```

| Column | Meaning |
| --- | --- |
| `view` | `organization` or `local` |
| `owner_path` | Owner of this bridge. The organization uses `()` |
| `path` | Position in the attribution tree |
| `parent_path` | Immediate parent in the attribution tree |
| `level` | Depth in the attribution tree |
| `leaf` | Whether this impact has no further breakdown |
| `impact` | Signed amount in currency |

For example, permanent employee economics of 100 may comprise grade mix
of 30, rate of 50 and hours of 20. Display 100 when collapsed and 30, 50,
20 when expanded. Summing all four rows would give 200.

Within one run and owner, link a parent's `path` to its children's
`parent_path`. Apply the same rule recursively to team economics, line
economics, contract economics and custom games. A zero parent can contain
offsetting positive and negative children. Preserve them in the drilldown.

The organizational tree in `node_summary` uses `node_path` and `parent_path`.
Its `depth` counts organizational dimensions. The attribution tree in
`hierarchy` can go deeper as payroll drivers expand. Keep the two trees
distinct. Even `leaves` contains multiple owners, so select one per chart.

## 8. Suggested dashboard views

| View | Data source | Visualization |
| --- | --- | --- |
| Payroll overview | `node_summary` | KPI cards, organizational matrix, period comparison |
| Organizational drivers | `bridge` | Waterfall, driver × team × line matrix |
| Team performance | `local_bridges`, owner depth 1 | Team waterfall, driver × line matrix |
| Line performance | `local_bridges`, owner depth 2 | Team–line waterfall, driver comparison |

Offer two actions when someone selects Team A.

- **Drill into contribution** keeps the organizational bridge and expands
  Team A's economics of 332.50 into 105, 52.50 and 175.
- **Open team performance** switches to Team A's own bridge and explains
  its observed increase of 680.

Use the same distinction when moving from a team to one of its lines.

### Display and calculation rules

- Preserve signed impacts. Positive amounts increase payroll and negative
  amounts decrease it. Rank by absolute size and sum “Other” with signs.
- Keep organization-wide and team-wide effects visible at their own level.
  Avoid allocating them across lower levels simply to fill a matrix.
- Use `driver` as the aggregation key and `label` for display.
- Calculate shares as signed impact divided by the owner's net payroll
  change. The library leaves `share_of_net_change` blank when the absolute
  change is at most `1e-6`. Offsetting impacts can produce negative shares
  or shares above 100%.
- Sum full-precision values and round for display. Keep different runs
  and hierarchy orders separate. Include `result.run_id` in exported keys.
- Use currency impacts from the bridges. Diagnostic cell impacts in
  `diagnostics/cell_impacts` are per exposure and require propagation
  through the parent games before they become monetary contributions.

## 9. Reversing the hierarchy

Check the active order with `result.metadata()["settings"]["hierarchy"]`.
The code above assumes `team → line`. For `line → team`, exchange the two
dimensions in the paths and the first-level owner filters.

| Component | Team → line | Line → team |
| --- | --- | --- |
| First-level local bridge | Team | Line |
| Second-level local bridge | Team × line | Line × team |
| Organizational mix driver | `team_mix` | `line_mix` |
| Conditional mix driver | `line_mix_within_team` | `team_mix_within_line` |
| Primary management perspective | Team management | Line management |

For the same underlying records and payroll model, observed payroll for
each team–line intersection stays the same. Organizational driver impacts
can differ because the hierarchy changes how the model allocates interactions.

To explain **Line X across the entire organization** as its own unit, use
a `line → team` or `line` run. Summing Line X's organizational contributions
in a team-first run answers how Line X's economics contributed to the
organization under that team-first structure.

**Keep the owner fixed while drilling into an impact. Switch owners when
the question changes to explaining another unit's own payroll change.**

Further reading · [Run bundle tables](run-bundles.md#hierarchy-enabled-runs-bundle-schema-3)
· [Reporting](reporting.md)
· [Methodology](../../docs/labor-cost-decomposition.md#selectable-team-and-line-hierarchies)
