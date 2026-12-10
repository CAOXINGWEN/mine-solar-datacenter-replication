"""Aggregate independently enumerated site capacities, land and cradle-to-operation carbon."""
from pathlib import Path
import json
import argparse
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/economics'
OUT = ROOT / 'outputs'

def scenario_impact(rows):
    comparable = rows
    first_year = (comparable.green_mwh * comparable.country_carbon_gco2_kwh.fillna(0)).sum() / 1e9
    embodied = (800 * comparable.pv_mwp + 2 * 100 * comparable.bess_mwh).sum() / 1e6
    return {
        'sites': len(rows), 'it_gw': rows.it_capacity_mw.sum() / 1000,
        'land_km2': rows.used_land_ha.sum() / 100,
        'first_year_displaced_mt': first_year,
        'annual_net_25yr_mt': first_year * np.mean(0.97 ** np.arange(25)) - embodied / 25,
    }

def load_recalculated_sites(archived):
    mine = ROOT / 'models/mine'
    sys.path.insert(0, str(mine / 'src'))
    from solver_core import CFG, dry_load

    filters = [('mode', '==', 'fixed8'), ('alpha', '==', .70),
               ('supply_c', '==', 35), ('slope_deg', '==', 15), ('positive', '==', True)]
    cols = ['cheng_site_id', 'cohort', 'matched_grid_id', 'it_capacity_mw', 'it_mwh', 'used_land_ha',
            'green_mwh', 'physical_pv_mwp', 'physical_bess_mwh', 'win_base']
    sites = pd.read_parquet(mine / 'results/global_site_scenarios.parquet', columns=cols,
                            filters=filters).set_index('cheng_site_id').sort_index()
    pd.testing.assert_index_equal(sites.index, archived.index.sort_values())
    sites = sites.rename(columns={'physical_pv_mwp': 'pv_mwp', 'physical_bess_mwh': 'bess_mwh',
                                  'win_base': 'win_base_1p0x'})
    sites['active_conflict_1km'] = sites.cohort.eq('mixed')
    peak_load = {}
    for grid_id in sites.matched_grid_id.unique():
        with np.load(mine / 'inputs/weather' / f'{grid_id}.npz') as weather:
            peak_load[grid_id] = dry_load(weather['temperature_c'], 35).max()
    peak = sites.it_capacity_mw * sites.matched_grid_id.map(peak_load)
    sites['grid_only_same60_feasible'] = peak <= CFG['grid_cap_mw'] + 1e-9
    for col in ('it_capacity_mw', 'green_mwh', 'used_land_ha', 'pv_mwp', 'bess_mwh',
                'win_base_1p0x', 'grid_only_same60_feasible'):
        np.testing.assert_allclose(sites[col], archived.loc[sites.index, col], rtol=1e-9, atol=1e-7)
    static = archived[['country_carbon_gco2_kwh', 'hv_corridor_km']]
    return sites.join(static, validate='one_to_one')

def main(recalculated=False):
    sites = pd.read_csv(DATA / 'v16_all_sites_economic_cascade.csv').set_index('cheng_site_id')
    assert sites.index.is_unique
    if recalculated:
        sites = load_recalculated_sites(sites)
    clean = sites.loc[~sites.active_conflict_1km]
    costs = pd.read_csv(DATA / 's5_50mw_econ_tornado_site_level.csv')
    costs = costs.loc[~costs.active_conflict_1km & costs.feasible]
    curves = costs.pivot(index='cheng_site_id',columns='scenario',values='delta_mine_minus_b0')
    eligible = clean.loc[curves.index,'hv_corridor_km'] <= 5
    curves['queue_eligible_only'] = curves.queue_2yr.where(eligible,curves.base)
    groups={'base':curves.base,'eligible_17_only':curves.loc[eligible,'queue_2yr'],
            'eligible_vs_all_38':curves.queue_eligible_only,'upper_all_38':curves.queue_2yr,
            'fixed_om_plus20pct':curves.fixed_om_plus20pct}
    summary=pd.DataFrame([{'case':k,'n':int(x.count()),'less_costly':int((x<0).sum()),
                          'median_usd_mwh':x.median()} for k,x in groups.items()])
    out = {'positive_sites':len(clean),'physical':scenario_impact(clean),
           'competitive':scenario_impact(clean.loc[clean.win_base_1p0x])}
    for name, group in (('physical_same60', clean), ('competitive_same60', clean.loc[clean.win_base_1p0x])):
        out[name] = scenario_impact(group.loc[group.grid_only_same60_feasible])
    assert round(out['competitive_same60']['annual_net_25yr_mt'],2)==2.68
    OUT.mkdir(exist_ok=True)
    (OUT/'impacts.json').write_text(json.dumps(out,indent=2,default=float)+'\n')
    summary.to_csv(OUT/'interconnection_summary.csv',index=False)
    curves.assign(eligible=eligible).to_csv(OUT/'interconnection_by_site.csv')
    assert len(clean)==1067 and len(curves)==38 and eligible.sum()==17
    for key,expected in [('it_gw',3.99),('land_km2',322.9),('annual_net_25yr_mt',4.32)]:
        assert round(out['competitive'][key],1 if key=='land_km2' else 2)==expected,(key,out['competitive'][key])
    assert round(out['physical']['it_gw'],2)==7.25 and round(curves.queue_eligible_only.median(),2)==-4.05
    print(json.dumps(out,indent=2,default=float))
    print(summary.to_string(index=False))

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--recalculated', action='store_true', help='Read the full run’s rebuilt site designs.')
    main(parser.parse_args().recalculated)
