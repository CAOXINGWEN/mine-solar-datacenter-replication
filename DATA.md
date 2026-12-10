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
| `data/economics/` | Positive-capacity site ledger and 50 MW cost sensitivity cases | The quick check aggregates the archived site ledger. The full run rebuilds site capacities, usable energy, land, competitive status and the grid-only feasibility flag, then applies the country emissions factors. |
| `reference/` and `data/diagnostics/` | Archived numerical result tables | Reference values for verification and display-level diagnostics. `data/display_data_index.csv` maps each display to its source tables. Some supplementary sensitivity layers start at archived numerical outputs. |
| `models/*/results/` and `outputs/` | Generated tables and verification records | Created by the run. The large site-by-scenario Parquets can be rebuilt locally. |

## Population and comparison keys

The main candidate screen has 1,104 documented corridor sites without an operating-mine conflict within 1 km. An additional 419 form the mixed-site group. Of the 1,104, 1,067 have positive IT capacity in the 70% on-site, 35 °C, 15°, 8 h baseline. Reported GW are the sum of site IT capacity divided by 1,000. A 30 m DEM pixel size and a terrain slope cutoff in degrees are separate fields.

Each mine design is keyed by site, on-site electricity share (`alpha`), supply temperature (`supply_c`), slope limit (`slope_deg`) and storage mode. `fixed8` fixes duration at 8 h. `flex48` searches the discrete hours in `config.json` up to 48 h. The coal comparison also distinguishes facility type, parcel definition and connection assumption. Added ash area can carry PV under the relevant land case. Economic competitiveness is evaluated against the corresponding matched greenfield design; LCOC is expressed in USD per MWh of IT consumption.

In the carbon calculation, `competitive` includes every cost-competitive positive-capacity site. `competitive_same60` additionally requires the all-grid counterfactual to meet the original 60 MW connection limit at that site's hourly peak. `annual_net_25yr_mt` is annual-average net Mt CO₂e over 25 years. The two groups have separate land, capacity and carbon outputs. Connection eligibility in the 50 MW waiting-cost case uses the separate 5 km distance threshold.

## Verification

The site scenario comparison performed when packaging matched all 182,760 mine rows (60 columns) and all 638,640 coal-comparator rows (77 columns) to the study calculation archive after sorting by scenario keys. Numerical tolerances were 1e−7 absolute and 1e−10 relative. The portable full-run check compares ten bundled tables by key and tests both site-level row counts. It writes the counts and a sample hourly-design result to `outputs/full_verification.json`.
