"""Read the manifest, replay one hourly mine design, and compare full calculation outputs."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MINE=ROOT/'models/mine'
COAL=ROOT/'models/coal'
THERMAL=ROOT/'models/thermal'
REF=ROOT/'reference'
sys.path.insert(0,str(MINE/'src'))
import solver_core as solver

def compare(actual,expected,keys):
    a=pd.read_csv(actual)
    b=pd.read_csv(expected) if expected.suffix=='.csv' else pd.read_parquet(expected)
    common=[c for c in b.columns if c in a.columns]
    if set(b.columns)-set(a.columns):
        raise ValueError(f'Missing columns in {actual.name}: {sorted(set(b.columns)-set(a.columns))}')
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any(), (actual,keys)
    a=a[common].sort_values(keys).reset_index(drop=True)
    b=b[common].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-6,rtol=1e-9)
    return len(a)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    full=parser.parse_args().full
    for line in (ROOT/'checksums.sha256').read_text().splitlines():
        digest,rel=line.split('  ',1)
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    mines=pd.read_parquet(MINE/'inputs/mines_1523.parquet').set_index('cheng_site_id')
    site=mines.loc[mines.area_s15_ha.idxmax()]
    curves=solver.get_curves(site.matched_grid_id,35)
    result=solver.solve_site(site.area_s15_ha,.70,curves,solver.PROFILES[site.econ_region],site.hv_corridor_km,site.backbone_compute_km,'fixed8')
    base=pd.read_parquet(ROOT/'data/diagnostics/v11_global_dry_scenarios.parquet')
    reference=base.loc[(base.scenario=='dry35_central')&(base.cheng_site_id==site.name)]
    assert len(reference)==1 and result['physical_green_share']>=.70
    np.testing.assert_allclose(result['it_capacity_mw'],reference.it_capacity_mw.iloc[0],atol=2e-5)
    assert np.abs(curves['curves'][:,:,4]).max()<1e-6
    result_log={'hourly_site':int(site.name),'hourly_hours':len(curves['load']),'it_capacity_mw':result['it_capacity_mw']}
    if full:
        design=['alpha','supply_c','slope_deg']
        coal=['kind','land_case','connection','mode',*design,'cohort']
        lake=['site_code','supply_c','alpha','mode']
        cases=[
            (MINE/'results/experiment_summary_60.csv',REF/'experiment_summary_60.csv',design),
            (MINE/'results/factorial_decomposition.csv',REF/'factorial_decomposition.csv',['mode','metric','term']),
            *[(COAL/'results'/name,REF/('coal_'+name),coal) for name in ('main_flex48_common_access.csv','baseline70_T35_s15.csv')],
            (MINE/'results/thermal_lake_160.csv',REF/'thermal_lake_160.csv',lake),
            (MINE/'results/thermal_underground_16.csv',REF/'thermal_underground_16.csv',['site_code','supply_c']),
            (MINE/'qa/thermal90_pv_grid_refinement.csv',REF/'thermal90_pv_grid_refinement.csv',lake),
            (MINE/'results/thermal_alpha_transition_336.csv',REF/'thermal_alpha_transition_336.csv',['site_code','supply_c','alpha']),
            (THERMAL/'results/route1_thermal_redundancy_audit.csv',REF/'route1_thermal_redundancy_audit.csv',['site_code','variant','grid','mode','alpha','redundancy']),
            (THERMAL/'results/s4_lake_dry_med_wet_m2_vs_m1_cost.csv',ROOT/'data/diagnostics/s4_lake_dry_med_wet_m2_vs_m1_cost.parquet',['site_code','station_id','year','scale_mw','missing_scenario','chemistry','backup_basis']),
        ]
        result_log['matched_rows']={a.name:compare(a,b,k) for a,b,k in cases}
        for name in ('g','c'):
            if name=='g': file,rows=MINE/'results/global_site_scenarios.parquet',182760
            else: file,rows=COAL/'results/coal_mine_joint60_site_results.parquet',638640
            import pyarrow.parquet as pq
            assert pq.ParquetFile(file).metadata.num_rows==rows
    (ROOT/'outputs').mkdir(exist_ok=True)
    (ROOT/'outputs'/('full_verification.json' if full else 'quick_verification.json')).write_text(json.dumps(result_log,indent=2)+'\n')
    print(json.dumps(result_log,indent=2))
if __name__=='__main__':
    main()
