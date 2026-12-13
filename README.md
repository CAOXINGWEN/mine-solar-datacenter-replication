# Solar and storage at former mines for data centres

**Gold v2** is the default calculation. This repository contains Python and C source, hourly forcing, derived site measurements, numerical reference tables and plotting code. The pipeline runs locally without a network connection after dependency installation.

## Run the analysis

Use 64-bit Linux or WSL, Python 3.12 and GCC with OpenMP SIMD support. The tested library versions are recorded in [environment.json](environment.json). From the repository root run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py figures
python reproduce.py all --workers 4
```

The quick check verifies the file manifest, rebuilds the site screen, compiles the dispatch kernel, compares 35 designs with a separate hourly state-of-charge solver and checks the reference ledgers. The figures command rebuilds 5 main, 10 Extended Data and 7 Supplementary figures in PDF, PNG and SVG using the numerical snapshot.

The full command recomputes the power, thermal, cost, water, land and carbon results from prepared inputs, runs the comparisons, writes the 16 supplementary source tables and generates all plots from the new run. `./run_all.sh --workers 4` is equivalent. Allow several GB of free disk space. Each model process has an 8 GiB virtual memory ceiling. The default is four workers with single-threaded numerical libraries. The permitted range is one to eight.

| Command after `python reproduce.py` | Purpose | Output |
| --- | --- | --- |
| `screen` | Rebuild inventory, corridor and protected-area screens | `outputs/screening.json`, `outputs/gold/wp1_*` |
| `check` | Validate the inputs, scenario totals, dispatch and carbon accounting | `outputs/gold/scalar_hourly_replay_check.csv` |
| `compute` | Run and validate all numerical experiments without rendering | `outputs/gold/` |
| `tables` | Refresh tables and the consistency report after computation | `outputs/gold/tables_v2/S1.csv` through `S16.csv` |
| `verify` | Recheck a completed run against the packaged tables | `outputs/gold/consistency_audit.md` and `master_numbers.json` |
| `figures` | Draw using `reference/gold/` | `outputs/figures/` |
| `figures --from-run` | Draw using the completed local calculation | `outputs/figures/` |
| `figures --from-run --model-series` | Compare selected Extended Data panels against hourly output and measured parcel areas | `outputs/figures_model_series/` |
| `all` | Run the complete sequence | `outputs/gold/` and `outputs/figures/` |

## Numerical checks

The default [configuration](gold/config_gold_v2.yaml) uses the expanded power and peering corridor, 30 m terrain, a 15° slope limit, direct protected-area clipping, an equal 0.65 land packing fraction, a 60 MW grid import limit, 35 °C coolant supply, a 6 K cooling transition, a 70% annual on-site electricity target, 837 PV ratios and 12 storage durations from 0 to 48 hours. The wider grid contains 5 electricity shares × 4 temperatures × 3 slope limits. Eight-hour storage is a sensitivity case.

| Population | Sites | IT capacity | Avoided greenfield area | Annual net abatement |
| --- | ---: | ---: | ---: | ---: |
| Isolated mine candidates | 1,104 | | | |
| Positive physical designs | 951 | 5.007 GW | 377.5 km² | |
| Competitive designs at the cost optimum | 84 | 2.413 GW | 163.4 km² | |
| Physical designs with IT nameplate at most 60 MW | 930 | 3.478 GW | 253.1 km² | 3.625 MtCO₂e |
| Competitive designs with IT nameplate at most 60 MW | 68 | 1.239 GW | 88.0 km² | 1.307 MtCO₂e |

Land is measured against an equal-size greenfield solar and storage campus. Net abatement uses the grid-only comparator over 25 years with 0.5% annual PV degradation and 3% annual grid decarbonisation. The model keeps operational abatement and land carbon separate. The 419 mixed complexes and 703 retired coal sites have separate ledgers. Of the coal sites, 671 pass the primary corridor.

## Find the code and data

- [Data dictionary and result keys](DATA.md) describes the analysis unit, scenario keys and validation tolerances.
- [Figure index](data/gold/display_data_index.csv) maps each display to a script, a numerical snapshot and the corresponding recalculated inputs.
- [Input provenance](SOURCES.md) lists upstream data, access conditions and the optional [spatial preprocessing workflow](UPSTREAM.md).
- [Supplementary table code](gold/tables.py) writes machine-readable source values. [Additional calculations](gold/supplement.py) generate the structural comparisons and the cross-table ledger. S14 records reference keys and model metrics. Narrative comparisons remain outside the repository.

The plotting scripts preserve the supplied design, including fixed schematic artwork, panel labels, case-study annotations and display series. Extended Data 1c scales the combined coal parcel area by 0.65 for the displayed yard proxy. Extended Data 1d and 2a use archived display points. The `--model-series` option substitutes measured yard parcels, the directly integrated 2023 PUE series and the underlying land-class measurements in those panels. These display choices do not enter the capacity, cost or emissions calculations. Font metrics can vary with the rendering platform.

## Version scope

All current commands use `gold/` and `reference/gold/`. The earlier pipeline is isolated behind `python legacy.py`. Its historical outputs, `data/economics/` and `data/display_data_index.csv` belong to the preceding baseline. The [prior revision](https://github.com/CAOXINGWEN/mine-solar-datacenter-replication/tree/540ea13c843505099d61f1b74c23e4a8bafe478c) retains its documentation.

## 中文使用说明

安装依赖后运行 `python reproduce.py check` 可快速核对基准结果。`python reproduce.py figures` 直接使用随库提供的数值表生成 22 幅图。`python reproduce.py all --workers 4` 从已处理的输入重新计算，输出至 `outputs/gold/` 和 `outputs/figures/`。补充表的源数据位于 `outputs/gold/tables_v2/`。保护地原始数据按许可由使用者自行获取，默认计算使用已汇总到地块的面积数据。
