"""Reoptimise 50 MW site costs with fixed O&M and conditional grid waiting costs."""
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models/mine/src'))
from solver_core import RATIOS,H,PROFILES,get_curves
import numpy as np
import pandas as pd

def costs(area,scale,meta,prof,hv,fiber,rho=.5,h=8,route=1,mine_extra=0,green_mult=1,fiber_factor=1,om_fraction=0,adder_mwh=0,export_credit=None):
    """Reoptimise each comparator. OM uplift applies only identifiable fixed OM, excludes energy purchases."""
    ann=prof.annualized;c=meta['curve'];r=RATIOS;it=scale*float(meta['it_sum'])
    foot=.35+.02*float(meta['load_max'])+.01*h;land=scale*(foot+r/rho)
    civil=scale*1000*950*prof.civil_cost_multiplier;plant=scale*float(meta['load_max'])*1000*250*prof.civil_cost_multiplier
    bat=scale*1000*(prof.bess_power_capex_usd_kw+h*prof.bess_energy_capex_usd_kwh) if h else 0
    internal=420000+260000*np.maximum(.8,np.sqrt(scale*r/rho/100)+.75)
    common=scale*r*ann['pv_usd_mw_yr']+(scale*(ann['bess_p_usd_mw_yr']+h*ann['bess_e_usd_mwh_yr']) if h else 0)
    common=common+scale*c[:,1]*prof.industrial_tariff_usd_mwh+scale*c[:,2]*prof.demand_charge_usd_mw_yr+(civil+plant)*ann['civil_ann']+internal*ann['line_ann']
    physical=(c[:,0]>=.7-1e-10)&(scale*c[:,2]<=60+1e-9)
    ans={}
    for label,price,limit,xhv,xfib in [('mine',prof.brownfield_grading_usd_ha+mine_extra,area,hv*route,fiber*route*fiber_factor),('greenfield',prof.greenfield_land_usd_ha*green_mult,np.inf,2,2)]:
        ext=850000+380000*xhv+84000*xfib
        om=scale*r*13000+.015*bat+.02*(civil+plant)+.015*(internal+ext)
        total=common+land*price*ann['land_ann']+ext*ann['line_ann']
        if label=='mine':total=total+om_fraction*om+adder_mwh*it
        if export_credit is not None:total=total-export_credit*scale
        ok=physical&(land<=limit+1e-9)
        if not ok.any():ans[label]=None;continue
        j=int(np.argmin(np.where(ok,total,np.inf)))
        ans[label]=dict(lcoc=float(total[j]/it),annual_cost=float(total[j]),pv_ratio=float(r[j]),land_ha=float(land[j]),it_mwh=it,grid_mwh=float(scale*c[j,1]),green_share=float(c[j,0]),index=j,fixed_om_usd_year=float(om[j]),land_ann_factor=float(ann['land_ann']),land_grid_principal_usd=float(land[j]*price+internal[j]+ext),all_principal_usd=float(land[j]*price+internal[j]+ext+civil+plant+bat+scale*r[j]*1000*prof.pv_capex_usd_kwp))
    return ans

def run():
    src=ROOT/'data/economics'
    costs_ref=pd.read_csv(src/'s5_50mw_econ_tornado_site_level.csv')
    ids=costs_ref[(costs_ref.scenario=='base')&costs_ref.feasible&~costs_ref.active_conflict_1km].cheng_site_id
    sites=pd.read_parquet(ROOT/'models/mine/inputs/mines_1523.parquet').set_index('cheng_site_id')
    rows=[]
    for site_id in ids:
        site=sites.loc[site_id]
        z=get_curves(site.matched_grid_id,35)
        meta={**z,'curve':z['curves'][list(H).index(8)]}
        prof=SimpleNamespace(**PROFILES[site.econ_region])
        def cost_scenario(extra_om):
            return costs(site.area_s15_ha,50,meta,prof,site.hv_corridor_km,site.backbone_compute_km,om_fraction=extra_om)
        ref=cost_scenario(0)
        om=cost_scenario(.2)
        green=ref['greenfield']
        base=ref['mine']['lcoc']-green['lcoc']
        waiting=green['land_grid_principal_usd']*prof.annualized['land_ann']*((1+prof.real_wacc)**2-1)/green['it_mwh']
        rows.append({'cheng_site_id':site_id,'base':base,'queue_2yr':base-waiting,
                     'eligible':site.hv_corridor_km<=5,'queue_eligible_only':base-waiting if site.hv_corridor_km<=5 else base,
                     'fixed_om_plus20pct':om['mine']['lcoc']-om['greenfield']['lcoc']})
    out=pd.DataFrame(rows).set_index('cheng_site_id').sort_index()
    ref=costs_ref[costs_ref.cheng_site_id.isin(ids)].pivot(index='cheng_site_id',columns='scenario',values='delta_mine_minus_b0').reindex(out.index)
    for col in ('base','queue_2yr','fixed_om_plus20pct'):
        np.testing.assert_allclose(out[col],ref[col],atol=.001,rtol=0)
    assert out.eligible.sum()==17 and (out.queue_eligible_only<0).sum()==29
    (ROOT/'outputs').mkdir(exist_ok=True)
    out.to_csv(ROOT/'outputs/interconnection_reoptimized.csv')
    print(out.median(numeric_only=True).to_string())

if __name__=='__main__':run()
