# wellfield

**Pumping tests, wellhead protection zones, river water in wells and injection-well screening for confined and leaky aquifers, in plain Python.**

Give it a pumping test, a few observation-well heads and a list of wells. It returns the aquifer's transmissivity and storativity (and the aquitard's leakance, if the aquifer is leaky), the regional flow, time-of-travel protection zones around supply wells, how much of a well's water comes from a nearby river and how long it spent underground, and whether (and when) water from an injection well reaches a supply well.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/example_maps-night.png">
  <img src="docs/example_maps.png" alt="Example: a brine well 200 m up-gradient of a town well (left) and 1.2 km down-gradient (right)">
</picture>

Typical uses: drinking-water protection zones (e.g. the 50-day zone), bank filtration beside rivers and lakes, brine or wastewater injection wells, geothermal and ATES doublet spacing, managed aquifer recharge, quick checks of well interference.

## Install and run

```bash
pip install git+https://github.com/RisaRezaei/wellfield
wellfield examples/brine_case/plan.toml        # or: python -m wellfield config.toml
wellfield examples/river_case/plan.toml
```

Outputs go to the folder named in the config: `report.md`, `results.json`, `zones.geojson` (opens in QGIS/ArcGIS) and figures. Figures come in two looks: `day` (light, the default) and `night` (dark); choose with `--theme night` or `[figures] theme = "night"` in the config.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/example_outputs-night.png">
  <img src="docs/example_outputs.png" alt="Pumping-test fit, breakthrough at the supply well, and a siting scan">
</picture>

## Your inputs

| File | Columns | Notes |
|---|---|---|
| pumping test | `time, drawdown` | drawdown in m; time unit set in the config |
| recovery (optional) | `time, drawdown` | time since the pump stopped, residual drawdown in m |
| observation wells | `name, x, y, head` | ≥ 3 wells, projected coordinates in m |
| wells | `name, x, y, rate` | m³/day, **+ extraction, − injection** |

The config (TOML) says what to compute; see [`examples/brine_case/plan.toml`](examples/brine_case/plan.toml) and [`examples/river_case/plan.toml`](examples/river_case/plan.toml). Every section except `aquifer` and `wells` is optional; give `aquifer.transmissivity` directly if you have no pumping test, and `regional_flow.gradient` + `flow_azimuth` if you have no observation wells.

New in 0.2:

```toml
[pumping_test]
model = "auto"                  # "theis", "hantush" (leaky aquifer) or "auto": the better one by AICc
recovery_file = "recovery.csv"  # residual drawdown after the pump stopped
pumping_duration = 2880         # how long the pump ran, in time_unit

[boundary]                      # one straight boundary
type = "river"                  # "river" (constant head) or "barrier" (no flow: a fault, the edge of the aquifer)
points = [[-150, -3000], [-150, 3000]]

[[connection]]
retardation = 1.5               # the solute moves 1.5 times slower than the water
half_life_days = 365            # first-order breakdown

[figures]
theme = "night"                 # or "day" (default)
```

## Methods

| Step | Method |
|---|---|
| T and S | Theis fit by least squares (with 95 % ranges), checked by the Cooper–Jacob line on data with u < 0.05 |
| Leaky aquifer | Hantush–Jacob fit of T, S and the leakage factor B; well function W(u, r/B) by Gauss–Legendre quadrature; Theis or Hantush–Jacob chosen by the corrected Akaike criterion (AICc) |
| Recovery | Theis recovery line s′ against log(t/t′) on the late data, and a superposition fit for T and S |
| Regional flow | Plane h = Ax + By + C through the observation wells (least squares for > 3) |
| Flow field | Uniform flow + point sinks/sources (superposition), stagnation points by root finding |
| Rivers and barriers | Method of images for one straight boundary: an image well of opposite sign for a river (constant head), of the same sign for a barrier (no flow) |
| Zones and paths | 4th-order Runge–Kutta particle tracking, steps shortened near wells and stagnation points |
| River water | Particles tracked back from the well: share of river water, travel times from the river, and the rate π q₀ d above which a lone well starts to draw it |
| Breakthrough | Advection–dispersion per streamtube, mixed at the well by flow: Ogata–Banks, or with retardation and first-order decay (van Genuchten and Alves 1982); Crank–Nicolson solver as a check |

`pytest` runs the checks against textbook results: Theis W(u) table values, the Hantush W(u, r/B) against direct numerical integration and its limits (E₁(u) as r/B → 0, 2K₀(r/B) as u → 0), the radial isochrone area Qt/(nb), the stagnation point Q/(2πq₀), the catchment width Q/q₀, the doublet recirculation threshold 2Q/(πq₀), constant head along a river and no flow across a barrier, the shortest river-to-well travel time 2πnbd²/(3Q), the critical rate πq₀d for drawing river water, recovery of known parameters from synthetic Theis, Hantush–Jacob and recovery tests, the steady-state concentration with decay, and both transport solutions against the finite-difference solver.

## Limits

Homogeneous, isotropic aquifer, confined or leaky; steady regional flow; fully penetrating wells; at most one straight boundary, and a river in full contact with the aquifer (no clogged riverbed, no partly penetrating channel); no density effects. Leakage is used to interpret the pumping test; flow paths and zones treat the aquifer as confined, which draws them on the large side. For anything more, use a numerical model such as MODFLOW. These results are a first screening.

## Examples

[`examples/brine_case`](examples/brine_case) is a fictional coastal site: should a desalination plant inject 1,500 m³/day of brine 200 m up-gradient of a town well pumping 1,500 m³/day? Result: all of the brine reaches the town well and the water exceeds 1 g/L after about 50 days; down-gradient it is safe from about 770 m. Write-up: [risarezaei.github.io/groundwater.html](https://risarezaei.github.io/groundwater.html).

[`examples/river_case`](examples/river_case) is a fictional bank-filtration site: two wells pump 2,000 m³/day each, 70 m from a river, with regional flow toward the river. The pumping test shows a leaky aquifer (B ≈ 1.5 km), and the recovery gives the same T. Result: almost half of each well's water comes from the river, the first of it after about 40 days, and a fifth of what the wells pump left the river less than 50 days ago. A trace organic compound in water infiltrated about 300 m up-gradient would pass 0.1 µg/L in Well 1 after about 650 days if it travelled like water; with sorption (R = 1.5) and a one-year half-life it stays below 0.04 µg/L.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/river_map-night.png">
  <img src="docs/river_map.png" width="430" alt="Bank-filtration wells beside a river: river water (teal) and infiltrated water (amber) reaching the wells">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/river_outputs-night.png">
  <img src="docs/river_outputs.png" alt="Leaky pumping test, recovery, and breakthrough with and without sorption and breakdown">
</picture>

## Author

Parisa Abbasalizadehrezaei · [risarezaei.github.io](https://risarezaei.github.io) · MIT licence

## Contributing

Bug reports, questions and pull requests are welcome through the Issues and Pull requests tabs.
