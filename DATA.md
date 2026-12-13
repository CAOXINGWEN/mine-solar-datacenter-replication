# Data and calculation boundaries

Run commands at the repository root. All default stages use local inputs. Parquet columns retain their original names and units. CSV is UTF-8. Geographic coordinates use longitude/latitude in decimal degrees (WGS84). A missing measurement and a measured value of zero are distinct.

| Path | Unit of observation and key | How the calculation uses it |
| --- | --- | --- |
| `data/screening/global_inventory.parquet` | 81,614 mine areas, one row per `cheng_site_id` | Inventory IDs, representative positions, year, land areas (ha) and shrinkage indicators. |
| `data/screening/screening_evidence.parquet` | 10,752 spatially linked areas, same ID | Closure-evidence class, high-voltage and network distances (km), closest operating polygon (km), available area (ha). |
| `data/screening/slope_30m.csv` | 1,523 corridor sites | Pixel counts, coverage, terrain quality and hectares retained below 5°, 10° and 15°. The model-ready terrain areas and the coverage flag are in the mine input. |
| `data/screening/terrain_example.geojson` | One footprint with gross and clipped land masks | Run `python analysis/terrain_from_geometry.py` for a native-resolution spot check. It downloads the required byte ranges and compares hectares against the stored reference. |
| `models/mine/inputs/` | Mine and coal site records, regional engineering/economic profiles, PV sizing ratios, unit IT load, and hourly weather | `matched_grid_id` joins the site to an NPZ of 8,760 values per variable for 2025. `temperature_c` is air temperature (°C) and `cf_pv` is PV capacity factor. The IT series is demand per unit of nameplate IT. |
| `models/coal/inputs/` | One row per coal site or comparison mine | Yard and ash areas by slope, terrain verification status, common access and distance assumptions. Join to weather by grid ID. |
| `models/thermal/inputs/weather/` | Eight prototype time series, 2005–2023 (UTC) | Hourly air and dew-point temperature (°C), PV capacity factor, wind (m/s), shortwave radiation (W/m²). Each source JSON stores the original PVGIS query and database selection. |
| `models/thermal/inputs/precip/` | Daily station-date precipitation (mm), station coordinates and elevation (m) | Station inventory includes alternative stations for gap tests. Hydrology selects station and missing-observation treatments for each run. |
| `models/thermal/inputs/` | Prototype geometry, thermal parameters, commodity assumptions and IT load profiles | Leap years use 8,784 hours. The lake comparisons use four pit-lake prototypes. Underground cases use distinct model parameters. |
| `data/gold/corridor_measurements.parquet` | 2,226 sites keyed by `kind`, `site_id` | Nearest expanded power, substation and compute peering distance in km. The station key groups concurrent grid imports. |
| `data/gold/parcel_areas.parquet` | 2,506 mine, yard and ash parcels keyed by `kind`, `site_id`, `part` | Unmasked and net hectares by slope, designation group and 0, 1 and 5 km buffer. The data contain derived parcel statistics. |
| `data/gold/coal_evidence.parquet`, `mine_factors.parquet` | `project_id` and `cheng_site_id` respectively | Coal retirement and evidence fields, mine coordinates and national grid emission factors. |
| `data/gold/weather/` | 253 mine grid IDs for 2023 and 2024 | `index.csv` assigns each grid to a numbered block. Each NPZ entry contains temperature and PV capacity factor as two rows in UTC order. A leap year has 8,784 hours. The 2025 archive covers 445 grids in `models/mine/inputs/weather/`. |
| `data/gold/holdout/` | 27 sites, 2005–2023 | The model sizes on 2005–2019 and checks 2020–2023 without changing the design. The two objectives have separate records. |
| `data/gold/standard_lake_climate.csv` | 1,242 cells × 3 hydrological states | Prepared hourly screening diagnostics for a standard lake with a 45 MW load. See the optional rebuild in [UPSTREAM.md](UPSTREAM.md). |
| `data/gold/wp5_luc_*` | 1,523 site densities and associated ecological zone weights | Carbon density in tonnes of carbon per hectare and the CO₂-equivalent conversion for the 10–30 km annulus. |
| `data/gold/glasgow_tests.csv` | Nine boreholes | BGS field observations used by S7. Blank fields represent unavailable values. |
| `data/figures/` | Cartographic, schematic and display inputs | Natural Earth basemap, terrain insets, system diagrams and two archived display series. |
| `data/diagnostics/` | Historical diagnostic archives | Gold v2 uses the closure histogram, land-class areas, grid-only coal evidence and fixed-duration 50 MW land benchmark. Other archived files support the previous pipeline. |
| `reference/gold/` | Compact numerical snapshot | Contains the fields used by the figures and the cross-checks. The symmetric site-level table is a baseline slice. The full calculation generates all dimensions. |

## Scenario keys and outputs

Use `outputs/gold/` for every result below. Preserve `site_id` as a string across source tables. All capacity fields are IT nameplate MW unless an explicit GW suffix is present.

| File | Interpretation |
| --- | --- |
| `wp1_wdpa_audit_sites.parquet` | Grouped land area after eligible-pixel clipping. The baseline applies η = 0.65 once to the net hectares. |
| `wp2_archetypes_thermal_full.parquet`, `wp2_continuous_hydrology_19yr.csv` | Thermal alternatives and 76 lake site-years, of which 73 are feasible for both designs. A blank cost indicates an infeasible or inapplicable comparison. |
| `wp3_mines_60grid_gold.parquet` | 94,426 expanded-corridor site cases. The key includes `site_id`, `alpha`, `supply_c`, `slope_deg` and `eta`. The central case has two additional packing fractions. |
| `wp3_mines_60grid_summary.csv`, `wp3_anova_variance.csv` | Balanced 60-cell results per mine cohort and variance fractions. The two extra packing fractions are excluded from variance decomposition. |
| `wp3_physical_greenfield_pair.csv` | Independent equal-scale greenfield comparison at physical maximum, used for the secondary `Emax` metric. |
| `wp4_coal_vs_mines_symmetric.parquet` | 416,640 site cases covering both technologies, both corridors and the coal yard, ash and reuse alternatives. Retain `kind`, `land_case` and `corridor` when grouping. Never sum alternative scenarios. |
| `wp5_site_years.parquet` | 34,050 rows keyed by cohort, site, basis and year. The first year accounts for solar generation, imports, curtailment, battery losses, cooling/auxiliaries and IT demand. |
| `wp5_carbon_scenarios.csv` | Horizon, PV degradation and grid decarbonisation by cohort, design basis and comparator. `all_positive` contains all positive designs, `it_le60` restricts nameplate IT to 60 MW, and `grid_only_peak_le60` tests the stricter all-grid facility peak. |
| `tables_v2/S15.csv`, `tables_v2/S16.csv` | Structural cases and percentage change from the baseline, followed by a long table of section, scope, metric, value and unit. The robust-weather and shared-node tests occupy separate rows. |

## Recompute the headline metrics

```python
from pathlib import Path
import pandas as pd

root = Path("outputs/gold")
sites = pd.read_parquet(root / "wp3_mines_60grid_gold.parquet")
base = sites.query("cohort == 'clean' and alpha == 0.7 and supply_c == 35 and slope_deg == 15 and eta == 0.65")
print(base[["kmax", "e_cost"]].sum() / 1000)
carbon = pd.read_csv(root / "wp5_carbon_scenarios.csv")
subset = carbon.query("cohort == 'clean' and scope == 'it_le60' and horizon == 25 and pv_degradation == 0.005 and grid_decarb == 0.03")
print(subset[["basis", "n_sites", "gw", "land_km2", "net_annual_mt"]])
```

`kmax` is the largest feasible IT capacity. `kcost` minimises levelised infrastructure cost. `e_cost` equals `kcost` where the site is cheaper than the greenfield comparator evaluated at that same IT scale and is zero otherwise. Conditional 50 MW medians use only feasible 50 MW sites. The grid-only coal comparison in `grid_only_coal.csv` reproduces the separate historical step-control calculation on the 703-site catalogue. Its two endpoints use net yard alone and gross yard plus allocated ash.

## Verification

`checksums.sha256` covers versioned files other than itself. `gold/check.py` independently evaluates scenario totals, two energy balances, site-year coverage, the carbon ledger and scalar hourly storage dispatch. The full comparison checks CSV and Parquet values in `reference/gold/` with absolute tolerance 10⁻⁶ and relative tolerance 10⁻⁹. The solver uses `-ffp-contract=off` to prevent compiler-dependent decisions between effectively tied PV designs. PDF and PNG encodings are outside this numerical test.
