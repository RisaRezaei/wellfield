# Changelog

## 0.2.0 — 2026-11-30

Added
- **Rivers and barriers.** One straight boundary by the method of images: `[boundary] type = "river"` (constant head) or `"barrier"` (no flow). Particles stop at a river and stay on the aquifer side of a barrier; the boundary is drawn on the map and written to `zones.geojson`.
- **River water in the wells** (`river_share`): the share of each well's water that comes from the river, the first and median travel times from the river, the share younger than `young_days`, and the rate π q₀ d above which a lone well starts to draw river water.
- **Leaky aquifers.** Hantush–Jacob well function and fit (T, S, leakage factor B, aquitard leakance); `[pumping_test] model = "auto"` chooses between Theis and Hantush–Jacob by AICc.
- **Recovery tests.** `recovery_file` and `pumping_duration`: Theis recovery line and a superposition fit for T and S, compared with the pumping test.
- **Sorption and breakdown** in breakthrough curves: `retardation` and `half_life_days` per connection (van Genuchten and Alves 1982), with the curve for a conservative solute alongside for comparison.
- **Figures in two looks**: `day` (light, the default) and `night` (dark), chosen with `--theme` or `[figures] theme`; new colours and fonts for both. The README shows the night figures to visitors who use GitHub in dark mode; `docs/make_figures.py` rebuilds them.
- `examples/river_case` and 32 new tests against textbook results, including an end-to-end run of both examples.

Changed
- Particle steps are also shortened near stagnation points, so paths that run into one stop there quickly instead of circling it.
- The field sums wells and their images from a cache, so runs without a boundary take as long as before and give the same results.

## 0.1.0

First release: Theis and Cooper–Jacob pumping-test analysis, regional flow from observation wells, time-of-travel zones, injection-to-supply connections with Ogata–Banks breakthrough, and well-siting scans.
