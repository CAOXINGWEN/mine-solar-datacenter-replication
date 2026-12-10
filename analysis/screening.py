"""Reconstruct the corridor and operating-mine split from the spatial evidence table."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/screening'

def main():
    inventory=pd.read_parquet(DATA/'global_inventory.parquet').set_index('cheng_site_id')
    evidence=pd.read_parquet(DATA/'screening_evidence.parquet').set_index('cheng_site_id')
    assert inventory.index.is_unique and evidence.index.is_unique
    assert evidence.index.isin(inventory.index).all()
    corridor=(evidence.hv_corridor_km<=30)&(evidence.backbone_compute_km<=300)
    assert corridor.equals(evidence.strict_hv30_bb300)
    documented=evidence.layer.isin(['registered_core','registered_china_coal_archive'])
    sites=evidence.loc[corridor&documented].copy()
    sites['active_conflict_1km']=sites.min_active_polygon_km.le(1)
    mines=pd.read_parquet(ROOT/'models/mine/inputs/mines_1523.parquet').set_index('cheng_site_id')
    assert sites.index.sort_values().equals(mines.index.sort_values())
    d=pd.read_csv(DATA/'slope_30m.csv').set_index('cheng_site_id').reindex(mines.index)
    np.testing.assert_array_equal(sites.loc[mines.index,'active_conflict_1km'],mines.active_conflict_1km)
    for deg in (5,10,15):
        field=f'retained_buffer1_dem{deg}_ha'
        measured=d.terrain_status.eq('ok')
        np.testing.assert_allclose(d.loc[measured,field],mines.loc[measured,f'area_s{deg}_ha'])
    counts={'inventory':len(inventory),'linked_evidence':len(evidence),'documented':int(documented.sum()),
            'documented_in_corridor':len(sites),'clean':int((~sites.active_conflict_1km).sum()),
            'mixed':int(sites.active_conflict_1km.sum()),'valid_terrain':int((d.terrain_status=='ok').sum())}
    assert [counts[k] for k in ('inventory','documented_in_corridor','clean','mixed','valid_terrain')]==[81614,1523,1104,419,1461]
    (ROOT/'outputs').mkdir(exist_ok=True)
    (ROOT/'outputs/screening.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(counts)

if __name__=='__main__':main()
