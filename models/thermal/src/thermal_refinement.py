import thermal_support as rc
import thermal_support as rt
from solver_core import *
import pandas as pd
from run_thermal import best_power
def best_dense(fac,cf,area,prof,alpha,mode,rs):
 ann=prof['annualized'];out=[]
 for h in ([8] if mode=='fixed8' else H):
  c=dispatch_curve(fac/10,cf,h,rs);land=10*(.35+.02*fac.max()/10+.01*h+rs/.5);ok=(c[:,0]>=alpha-1e-10)&(10*c[:,2]<=60+1e-8)&(land<=area+1e-8)
  if not ok.any():continue
  cost=10*(rs*ann['pv_usd_mw_yr']+(ann['bess_p_usd_mw_yr']+h*ann['bess_e_usd_mwh_yr'] if h else 0)+c[:,1]*prof['industrial_tariff_usd_mwh']+c[:,2]*prof['demand_charge_usd_mw_yr'])+land*prof['brownfield_grading_usd_ha']*ann['land_ann']+(420000+260000*np.maximum(.8,np.sqrt(10*rs/.5/100)+.75))*ann['line_ann'];j=int(np.argmin(np.where(ok,cost,np.inf)));out.append((cost[j],h,rs[j],c[j,0]))
 return min(out) if out else None

def main():
 rows=[];cross=[];dense=np.unique(np.r_[RATIOS,*[RATIOS[:-1]+f*np.diff(RATIOS) for f in [.25,.5,.75]]])
 for code in ['US-MET','ES-NIC','BR-PIT','AU-COL']:
  site=rt.ARCHETYPE_BY_CODE[code];w=pd.read_parquet(rt.WEATHER/f'{code}.parquet');ys=w.time_utc.dt.year.to_numpy();it=rc.unit_it(ys)*10;ta=w.temperature_c.to_numpy();td=w.dew_point_c.to_numpy();m=ys==2023;cf=w.cf_pv.to_numpy();base=it+rc.evaluate_surface_cooling(it,10,ta,td)['other_mw']+0.04*it;q=base/(1-.022)
  prof=PROFILES[rc.assign_econ_region(site.country,'')]
  for temp in CFG['supply_temperatures_c']:
   with np.load(RUN/'cache'/f'thermal_{code}_T{temp}.npz') as pack:z={k:pack[k].copy() for k in pack.files}
   tw,tn,qs,trim,makeup,natural,err,merr=rt.lake_kernel(base,ta,td,w.wind_speed_10m_ms.to_numpy(),w.sw_down_wm2.to_numpy(),site.water_body_ha*1e4,12,.015,float(np.clip(ta.mean()+1,6,26)),temp-4,3.,.022)
   f1=q+air_electric_single4(q,ta,temp);f2=q+air_electric_single4(np.maximum(q-qs,0.0),ta,temp)
   for mode in ['fixed8','flex48']:
    v1=best_dense(f1[m],cf[m],site.candidate_pv_ha,prof,.9,mode,dense);v2=best_dense(f2[m],cf[m],site.candidate_pv_ha,prof,.9,mode,dense)
    rows.append(dict(site_code=code,supply_c=temp,alpha=.9,mode=mode,refined_delta=((v2[0]-v1[0]+float(z['m2extra']))/float(z['it_sum'])) if v1 and v2 else np.nan,m1_h=v1[1] if v1 else np.nan,m2_h=v2[1] if v2 else np.nan,ratio_candidates=len(dense)))
   for alpha in np.round(np.arange(.8,.9001,.005),3):
    z1={'curves':z['curves1'],'load_max':float(z['loadmax1'])};z2={'curves':z['curves2'],'load_max':float(z['loadmax2'])}
    v1=best_power(z1,float(z['area']),prof,float(alpha),'flex48');v2=best_power(z2,float(z['area']),prof,float(alpha),'flex48')
    cross.append(dict(site_code=code,supply_c=temp,alpha=alpha,delta_m2_m1=(v2['core']-v1['core']+float(z['m2extra']))/float(z['it_sum']) if v1 and v2 else np.nan))
  print('THERMAL DENSE',code,flush=True)
 pd.DataFrame(rows).to_csv(RUN/'qa/thermal90_pv_grid_refinement.csv',index=False);pd.DataFrame(cross).to_csv(RUN/'results/thermal_alpha_transition_336.csv',index=False)
 coarse=pd.read_csv(RUN/'results/thermal_lake_160.csv');base=coarse[(coarse.alpha==.7)&(coarse.supply_c==35)&(coarse['mode']=='fixed8')];g1l=pd.read_csv(RUN.parents[1]/'reference/g1_lake_fair_architectures.csv');g1l=g1l[(g1l.model=='single4')&(g1l['mode']=='fixed8')&(np.isclose(g1l.alpha,.7))&(np.isclose(g1l.backup_multiplier,1.0))&(g1l.water_liability=='incremental')];m=base.merge(g1l,on='site_code');err=float((m.delta_m2_m1-m.delta_lcoc).abs().max());assert err<1e-3,err
 comparison=pd.DataFrame(rows).merge(coarse[coarse.alpha==.9][['site_code','supply_c','mode','delta_m2_m1']],on=['site_code','supply_c','mode']);valid=comparison.dropna(subset=['refined_delta','delta_m2_m1']);checks={'g1_single4_lake_delta_error_usd_mwh':err,'n_refined_valid_pairs':len(valid),'sign_reversals_after_refinement':int(((valid.refined_delta<0)!=(valid.delta_m2_m1<0)).sum()),'max_delta_difference_usd_mwh':float((valid.refined_delta-valid.delta_m2_m1).abs().max()),'refined_negative_pairs':int((valid.refined_delta<0).sum())};(RUN/'qa/thermal_checks.json').write_text(json.dumps(checks,indent=2));print(checks)
if __name__=='__main__':main()
