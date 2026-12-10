# Solar and storage at former mine sites

Reproducible Python and C models, prepared inputs and numerical reference tables for the global former-mine data-centre study. Calculations cover mine screening, photovoltaic and battery dispatch, retired coal-plant comparisons, heat rejection, lake water balances, land, costs and carbon. Model outputs are written locally.

## Quick start

Use Linux or WSL, Python 3.12 and a C compiler available as `cc`. The default calculations run offline. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
```

The quick check verifies SHA-256 hashes, recreates the site screen and economic/environmental aggregates, compiles the C dispatch kernel and solves one real weather grid from hourly data. To recalculate the two-year interconnection and fixed O&M comparisons at all 38 qualifying sites, run `python reproduce.py queue`.

## Full run

```sh
python reproduce.py all
```

The full run includes these stages. An individual stage can be selected as an argument to `reproduce.py`.

| Stage | Computation | Principal output |
| --- | --- | --- |
| `screen` | Filter the linked site evidence by network/power distances, closure evidence and active-mine proximity. Reconcile slope-specific areas with the grid inputs. | `outputs/screening.json` |
| `mine` | Solve all sites for 5 on-site targets, 4 supply temperatures and 3 slope limits, for fixed 8 h and variable storage. Compute factorial contributions and a separate coal footprint comparator. | `models/mine/results/global_site_scenarios.parquet`, `experiment_summary_60.csv` |
| `coal` | Solve the coal parcels and the matched mine comparator across common access, land and connection cases. Run after `mine`. | `models/coal/results/coal_mine_joint60_site_results.parquet` |
| `thermal` | Recalculate 19-year lake and underground heat balances, temperature/target comparisons, 210/837-point refinement, cooling controls and redundancy. | `models/mine/results/thermal_lake_160.csv`, `models/mine/qa/thermal90_pv_grid_refinement.csv`, `models/thermal/results/route1_thermal_redundancy_audit.csv` |
| `hydrology` | Recalculate station-based precipitation scenarios with independently reset and continuous 2005–2023 water balances. | `models/thermal/results/s4_lake_dry_med_wet_m2_vs_m1_cost.csv` |
| `queue` | Reoptimise mine and comparator design costs and condition the waiting-time benefit on the high-voltage distance. | `outputs/interconnection_reoptimized.csv` |
| `impact` | Aggregate site-level land, capacity and 25-year carbon and tabulate each interconnection assumption. | `outputs/impacts.json`, `outputs/interconnection_summary.csv` |

The code uses up to three workers in each scenario pool. Use the same Python environment for all stages. A full run requires several GB of free disk space. Calculation checkpoints in the model cache/results directories are reusable for identical inputs. For sensitivity experiments with different inputs or altered equations, start a new checkout to avoid mixing checkpoints.

## Verification and data

The full run compares ten freshly calculated tables against archived numerical results by scenario or site, with checks for grid and land limits, cost ordering and conservation. `outputs/full_verification.json` records matched row counts. The prepared inputs start at site evidence and hourly model forcing. The full imagery mosaics, primary registries and commercial source products are obtained from their providers. Field provenance and upstream retrieval routes are in [SOURCES.md](SOURCES.md). The geospatial example reruns the original Horn-slope method against public 30 m DEM tiles for a supplied footprint.

- [Data guide](DATA.md)
- [Input and reference checksums](checksums.sha256)
- [Tabular diagnostics for 5 main, 10 extended and 6 supplementary displays](data/display_data_index.csv)
- [Software versions used for verification](environment.json)

To generate five diagnostic plots directly from the tabular data, run `python analysis/plot_results.py`. The files are written to `outputs/plots/`. To verify a native-resolution terrain example, run `python analysis/terrain_from_geometry.py` with network access. An alternative GeoJSON input can use the same schema as `data/screening/terrain_example.geojson`.

## 中文使用说明

先运行 `python reproduce.py check` 核对数据、样本站点的逐时调度和主要结果，再运行 `python reproduce.py all` 完成全场址重算。站点表包含 1,104 处无在产干扰矿区和 419 处混合矿区。减排统计分别给出全部经济可行场址，以及通过单站 60 MW 纯电网对照条件的子集。图表索引中的 M、E、S 分别对应主图、扩展数据图和补充图。原始影像、第三方登记档案的获取方式及数据使用条件见 SOURCES.md。
