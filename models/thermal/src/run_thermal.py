"""Supporting thermal checks: 4 temperatures x 5 solar shares on four lake archetypes.
Slope is not replicated here: these prototypes have no three-threshold land audit.
Underground physical heat acceptance depends on T at fixed workload, not on alpha.
"""
import thermal_support as rc
import thermal_support as rt
from solver_core import *
import pandas as pd,time
def prepare_power(fac,cf):
 cs=np.stack([dispatch_curve(fac/10,cf,h) for h in H])
 return {'curves':cs,'load_sum':fac.sum()/10,'load_max':fac.max()/10,'it_sum':IT.sum(),'cf_sum':cf.sum()}

def best_power(z,area,prof,alpha,mode):
 c,r,h,lu=design_arrays(z,mode);ann=prof['annualized'];land=10*lu
 ok=(c[:,0]>=alpha-1e-10)&(10*c[:,2]<=60+1e-9)&(land<=area+1e-9)
 if not ok.any():return None
 cost=10*(r*ann['pv_usd_mw_yr']+np.where(h>0,ann['bess_p_usd_mw_yr']+h*ann['bess_e_usd_mwh_yr'],0)+c[:,1]*prof['industrial_tariff_usd_mwh']+c[:,2]*prof['demand_charge_usd_mw_yr'])
 cost+=land*prof['brownfield_grading_usd_ha']*ann['land_ann']+(420000+260000*np.maximum(.8,np.sqrt(10*r/.5/100)+.75))*ann['line_ann']
 j=int(np.argmin(np.where(ok,cost,np.inf)))
 return dict(core=float(cost[j]),h=float(h[j]),pv_mwp=float(10*r[j]),green_share=float(c[j,0]))

def main():
 t=time.time();rows=[];therms=[];manifest=[]
 for code in ['US-MET','ES-NIC','BR-PIT','AU-COL','UK-GLA','CN-LNC','PL-KWK','US-LIM']:
  site=rt.ARCHETYPE_BY_CODE[code];p=rt.WEATHER/f'{code}.parquet'
  w=pd.read_parquet(p);ys=w.time_utc.dt.year.to_numpy();it=rc.unit_it(ys)*10;ta=w.temperature_c.to_numpy();td=w.dew_point_c.to_numpy();m=ys==2023
  if code in ['UK-GLA','CN-LNC','PL-KWK','US-LIM']:
   for temp in CFG['supply_temperatures_c']:
    v=rt.ground_explicit(it,10,ta,td,site.commodity_group,site.working_depth_m,rt.ground_params('central'),temp,11.95 if code=='UK-GLA' else None)
    therms.append({'site_code':code,'supply_c':temp,'series_years':19,**v})
   continue
  cf=w.cf_pv.to_numpy();wind=w.wind_speed_10m_ms.to_numpy();sw=w.sw_down_wm2.to_numpy()
  base=it+rc.evaluate_surface_cooling(it,10,ta,td)['other_mw']+0.04*it;qtotal=base/(1-.022);it_sum=it[m].sum()
  prof=PROFILES[rc.assign_econ_region(site.country,'')];ann=prof['annualized'];comm=rt.COMMODITY_ENGINEERING_PRIORS[site.commodity_group]
  for temp in CFG['supply_temperatures_c']:
   tw,tn,qs,trim,makeup,natural,err,merr=rt.lake_kernel(base,ta,td,wind,sw,site.water_body_ha*1e4,12,.015,float(np.clip(ta.mean()+1,6,26)),temp-4,3.,.022)
   fac1=qtotal+air_electric_single4(qtotal,ta,temp);fac2=qtotal+air_electric_single4(np.maximum(qtotal-qs,0.0),ta,temp)
   z1=prepare_power(fac1[m],cf[m]);z2=prepare_power(fac2[m],cf[m]);shared=10000*950*prof['civil_cost_multiplier']*ann['civil_ann']+(850000+380000*18+84000*site.peering_km)*ann['line_ann']+float(fac1[m].max())*1000*250*prof['civil_cost_multiplier']*ann['civil_ann']
   m2extra=10000*comm['m2_hex_intake_capex_usd_kw_it'][1]*ann['civil_ann']+(.025*qs[m]*3600/(4.186*6)).sum()*comm['water_treatment_usd_m3'][1]+float((makeup-natural)[m].sum())
   np.savez_compressed(RUN/'cache'/f'thermal_{code}_T{temp}.npz', curves1=z1['curves'],curves2=z2['curves'],loadmax1=z1['load_max'],loadmax2=z2['load_max'],shared=shared,m2extra=m2extra,it_sum=it_sum,area=site.candidate_pv_ha,profile=rc.assign_econ_region(site.country,''))
   for alpha in CFG['alphas']:
    for mode in ['fixed8','flex48']:
     v1=best_power(z1,site.candidate_pv_ha,prof,alpha,mode);v2=best_power(z2,site.candidate_pv_ha,prof,alpha,mode)
     c1=(v1['core']+shared)/it_sum if v1 else np.nan;c2=(v2['core']+shared+m2extra)/it_sum if v2 else np.nan
     rows.append(dict(site_code=code,supply_c=temp,alpha=alpha,mode=mode,candidate_area_ha=site.candidate_pv_ha,m1_feasible=v1 is not None,m2_feasible=v2 is not None,m1_lcoc=c1,m2_lcoc=c2,delta_m2_m1=c2-c1,m1_pue=fac1[m].sum()/it_sum,m2_pue=fac2[m].sum()/it_sum,m1_h=v1['h'] if v1 else np.nan,m2_h=v2['h'] if v2 else np.nan,m1_pv_mwp=v1['pv_mwp'] if v1 else np.nan,m2_pv_mwp=v2['pv_mwp'] if v2 else np.nan,incremental_evaporation_m3=float((makeup-natural)[m].sum()),thermal_residual_mw=float(np.max(np.abs(err))),water_residual_m3=float(np.max(np.abs(merr))),backup='full independent dry backup (1.00x); central chemistry; incremental water at 1 USD/m3',thermal_model='2005-2023 continuous lake; 2023 energy/economics; unified 4% single loop COP<=7.5'))
  print('THERMAL',code,'elapsed',round(time.time()-t,1),flush=True)
 pd.DataFrame(rows).to_csv(RUN/'results/thermal_lake_160.csv',index=False);pd.DataFrame(therms).to_csv(RUN/'results/thermal_underground_16.csv',index=False)
 print('THERMAL COMPLETE',len(rows),len(therms),flush=True)
if __name__=='__main__':main()
