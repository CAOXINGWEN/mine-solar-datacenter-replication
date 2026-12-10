"""Continuous and independently reset lake water balances under station-based precipitation."""
from thermal_support import (BASE, WEATHER, ARCHETYPE_BY_CODE, COMMODITY_ENGINEERING_PRIORS,
    evaluate_surface_cooling, assign_econ_region, unit_it, P)
from solver_core import RATIOS, dispatch_curve
from physical_kernels import lake_flux
from types import SimpleNamespace
from numba import njit
import numpy as np
import pandas as pd
import itertools
import json
RAIN=BASE/'inputs/precip'
REGIONAL_PROFILES={key:SimpleNamespace(**values) for key,values in P.items()}
def annualized_terms(profile):
    return profile.annualized
def save(name,data):
    frame=pd.DataFrame(data)
    frame.to_csv(BASE/'results'/f'{name}.csv',index=False)
    return frame

def air_electric(q,temp,supply=35.,fan=.03,eta=.45,cop_cap=7.5):
    tc=temp+8+273.15;te=supply-3+273.15
    cop=np.clip(eta*te/np.maximum(tc-te,1.),2.,cop_cap)
    comp=np.where(temp>supply-4,q/cop,0.)
    return comp+fan*(q+comp)

def power_cost(load,cf,it_sum,area,prof,cap=10.):
    ann=annualized_terms(prof);cur=dispatch_curve(load/cap,cf,8.);foot=.35+.02*load.max()/cap+.08;land=cap*(foot+RATIOS/.5)
    ok=(cur[:,0]>=.7-1e-10)&(cap*cur[:,2]<=60+1e-9)&(land<=area+1e-9)
    if not ok.any():return None
    total=cap*RATIOS*ann['pv_usd_mw_yr']+cap*(ann['bess_p_usd_mw_yr']+8*ann['bess_e_usd_mwh_yr'])+cap*cur[:,1]*prof.industrial_tariff_usd_mwh+cap*cur[:,2]*prof.demand_charge_usd_mw_yr
    total+=land*prof.brownfield_grading_usd_ha*ann['land_ann']+(420000+260000*np.maximum(.8,np.sqrt(cap*RATIOS/.5/100)+.75))*ann['line_ann']
    j=int(np.argmin(np.where(ok,total,np.inf)))
    return dict(core_usd_yr=float(total[j]),pv_mwp=float(cap*RATIOS[j]),grid_mwh=float(cap*cur[j,1]),green_share=float(cur[j,0]))

@njit(cache=True)
def water_budget_kernel(base,ta,td,wind,sw,rain,area,depth,flow,tgw,limit,delta,pumpfrac,catch_ratio,runoff_coeff,net_ls,drawdown_m,makeup_enabled=True):
    """Two coupled ponds with finite inventory and explicit rain/runoff/makeup/overflow.
    Net groundwater is a scenario. Storm heat uses air temperature. Well-mixed,
    no ice or stratification; dry-air trim available without limit.
    """
    n=len(base);cp=4.186/3600;v0=area*depth;vmin=area*(depth-drawdown_m)
    stateT=np.array([tgw,tgw]);stateV=np.array([v0,v0]);out=np.zeros((n,16))
    for k in range(n):
        rainfall=rain[k]/1000*area;runoff=rainfall*catch_ratio*runoff_coeff;incoming=rainfall+runoff
        natural_next=0.
        for branch in range(2):
            t=stateT[branch];v=stateV[branch]
            net,e=lake_flux(t,ta[k],td[k],wind[k],sw[k],area,0.,tgw)
            # Remove the old instantaneous evaporative replacement enthalpy.
            atm=net-e*cp*(tgw-t)
            gnet=net_ls*3.6;rawv=v+incoming+gnet-e
            makeup=max(0.,vmin-rawv) if makeup_enabled else 0.;spill=max(0.,rawv-v0);vn=rawv+makeup-spill
            if vn<=area*.05:
                out[k:,:]=np.nan
                return out
            h=v*cp*t+atm+incoming*cp*ta[k]+max(0.,gnet)*cp*tgw+min(0.,gnet)*cp*t+makeup*cp*tgw-(spill+e)*cp*t+flow*3600*cp*(tgw-t)
            passive=h/(vn*cp)
            q=0.
            if branch==0:natural_next=passive
            else:q=min(base[k]/(1-pumpfrac),max(0.,(min(limit,natural_next+delta)-passive)*vn*cp))
            tn=(h+q)/(vn*cp);stateT[branch]=tn;stateV[branch]=vn
            off=branch*6;out[k,off]=tn;out[k,off+1]=vn;out[k,off+2]=e;out[k,off+3]=makeup;out[k,off+4]=spill;out[k,off+5]=q
            out[k,12+branch]=vn-v-incoming-gnet+e-makeup+spill
            out[k,14+branch]=vn*cp*tn-h-q
    return out

STATIONS={'AU-COL':'ASN00061387','US-MET':'USC00023668','ES-NIC':'SPE00120512','BR-PIT':'BRM00083566'}
ES=['SP000004452','SP000008410','SPE00119936','SPE00119945','SPE00119954','SPE00120143','SPE00120152','SPE00120503','SPE00120512','SPW00013024','PO000008562']
def precip(sid):
    daily=pd.read_csv(RAIN/f'{sid}.csv',index_col='date',parse_dates=['date']).precipitation_mm
    monthly=daily.groupby(daily.index.month).mean()
    filled=daily.copy()
    for mon in range(1,13):filled.loc[filled.index.month==mon]=filled.loc[filled.index.month==mon].fillna(monthly.get(mon,np.nan))
    assert filled.notna().all(),f'No monthly climatology for {sid}'
    return daily,{'zero_missing':daily.fillna(0),'monthly_observed_mean':filled}
def summarize(o,area):
    valid=np.isfinite(o).all(axis=1);v=o[valid]
    return dict(natural_evaporation_m3=v[:,2].sum(),heated_evaporation_m3=v[:,8].sum(),natural_makeup_m3=v[:,3].sum(),heated_makeup_m3=v[:,9].sum(),incremental_makeup_m3=(v[:,9]-v[:,3]).sum(),incremental_fraction=(v[:,9]-v[:,3]).sum()/v[:,9].sum() if v[:,9].sum()>0 else np.nan,minimum_heated_depth_m=v[:,7].min()/area,terminal_heated_depth_m=v[-1,7]/area,overflow_heated_m3=v[:,10].sum(),accepted_heat_mwh=v[:,11].sum(),max_mass_residual_m3=abs(v[:,12:14]).max(),max_heat_residual_mwh=abs(v[:,14:16]).max(),out_of_domain_hours=int(((v[:,0]<1)|(v[:,6]>48)).sum()),valid_hours=len(v),stopped_at_dryout=bool(not valid.all()))
def station_info():
    return json.loads((RAIN/'stations.json').read_text())

def distance(lat,lon,la,lo):
    from pyproj import Geod
    return Geod(ellps='WGS84').inv(lon, lat, lo, la)[2]/1000
def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--zero-throughflow",action="store_true");args=parser.parse_args()
    flow=0. if args.zero_throughflow else .015
    suffix="_zero_throughflow" if args.zero_throughflow else ""
    stage="S4"+suffix
    ssave=lambda name,data:save(name+suffix,data)
    annual=[];continuous=[];costrows=[];cross=[];meta=station_info();forcing=[]
    # Rank Spanish stations by actual valid annual coverage, then distance; never count an imputed day as observed.
    ss=SimpleNamespace(**json.loads((RAIN/'es_site.json').read_text()));rank=[]
    mine_elevation=ss.elevation
    for sid in ES:
        obs,rains=precip(sid);coverage=obs.groupby(obs.index.year).count();la,lo,elev=meta[sid];dist=distance(ss.lat,ss.lon,la,lo)
        rank.append((sid,int((coverage>=330).sum()),dist))
        for y in range(2005,2024):
            mask=obs.index.year==y;cross.append(dict(station_id=sid,year=y,station_lat=la,station_lon=lo,station_elevation_m=elev,mine_elevation_m=mine_elevation,elevation_difference_m=elev-mine_elevation,elevation_status='mine location494m from frozen PVGIS DEM metadata; not surveyed elevation',distance_km=dist,distance_method='WGS84 ellipsoidal geodesic, GeographicLib2.1',observed_days=int(mask.sum()-obs[mask].isna().sum()),observed_precip_mm=obs[mask].sum(),monthly_filled_precip_mm=rains['monthly_observed_mean'][mask].sum(),complete_year_threshold_days=330))
    selected=[x[0] for x in sorted(rank,key=lambda t:t[2]) if x[1]>=18][:4]
    for code,sid0 in STATIONS.items():
        s=ARCHETYPE_BY_CODE[code];w=pd.read_parquet(WEATHER/f'{code}.parquet');ys=w.time_utc.dt.year.to_numpy();assert len(w)==166536
        it=unit_it(ys);ta=w.temperature_c.to_numpy();td=w.dew_point_c.to_numpy();wind=w.wind_speed_10m_ms.to_numpy();sw=w.sw_down_wm2.to_numpy();cf=w.cf_pv.to_numpy();area=s.water_body_ha*1e4;tgw=float(np.clip(ta.mean()+1,6,26));prof=REGIONAL_PROFILES[assign_econ_region(s.country,'')];ann=annualized_terms(prof);comm=COMMODITY_ENGINEERING_PRIORS[s.commodity_group]
        stations=list(dict.fromkeys([sid0]+(selected if code=='ES-NIC' else [])))
        for sid in stations:
            obs,rains=precip(sid);sums=obs.groupby(obs.index.year).sum();coverage=obs.groupby(obs.index.year).count();validyears=coverage[coverage>=330].index;vs=sums.loc[validyears]
            selectedyears={'driest':int(vs.idxmin()),'P10':int((vs-vs.quantile(.1)).abs().idxmin()),'P50':int((vs-vs.quantile(.5)).abs().idxmin()),'P90':int((vs-vs.quantile(.9)).abs().idxmin()),'wettest':int(vs.idxmax()),'baseline2023':2023}
            for mode,daily in rains.items():
                rain=np.repeat(daily.to_numpy()/24,24);assert len(rain)==len(w)
                for scale in [10.,45.]:
                    base=it*scale+evaluate_surface_cooling(it*scale,scale,ta,td)['other_mw']+0.04*it*scale;qtotal=base/(1-.022)
                    for draw in [0.,.5]:
                        # 19 independent years start from common full volume and the same long-run mean source temperature.
                        for y in range(2005,2024):
                            mask=ys==y;args=[x[mask] for x in [base,ta,td,wind,sw,rain]]
                            o=water_budget_kernel(*args,area,12.,flow,tgw,31.,3.,.022,0.,0.,0.,draw)
                            row=dict(balanced_throughflow_ls=flow*1000,site_code=code,station_id=sid,primary_station=sid==sid0,scale_mw=scale,year=y,missing_scenario=mode,drawdown_m=draw,observed_days=int(coverage[y]),imputed_days=int((obs.index.year==y).sum()-coverage[y]),valid_observation_year=bool(coverage[y]>=330),rain_mm=rain[mask].sum(),**summarize(o,area));annual.append(row)
                            labels=[k for k,v in selectedyears.items() if v==y]
                            if draw!=.5:continue
                            fac1=qtotal[mask]+air_electric(qtotal[mask],ta[mask],35);fac2=qtotal[mask]+air_electric(qtotal[mask]-o[:,11],ta[mask],35)
                            c1=power_cost(fac1,cf[mask],(it[mask]*scale).sum(),s.candidate_pv_ha,prof,cap=scale);c2=power_cost(fac2,cf[mask],(it[mask]*scale).sum(),s.candidate_pv_ha,prof,cap=scale)
                            itsum=it[mask].sum()*scale
                            for chemidx,chem in [(0,'low'),(1,'central')]:
                              for backup in ['historical_trim_only','full_air_backup']:
                                feasible=c1 is not None and c2 is not None;delta=np.nan
                                if feasible:
                                    shared=scale*1000*950*prof.civil_cost_multiplier*ann['civil_ann']+(850000+380000*18+84000*s.peering_km)*ann['line_ann']
                                    cost1=c1['core_usd_yr']+shared+fac1.max()*1000*250*prof.civil_cost_multiplier*ann['civil_ann']
                                    trimpeak=float((qtotal[mask]-o[:,11]+air_electric(qtotal[mask]-o[:,11],ta[mask],35)).max())
                                    cost2=c2['core_usd_yr']+shared+(fac1.max() if backup=='full_air_backup' else trimpeak)*1000*250*prof.civil_cost_multiplier*ann['civil_ann']+scale*1000*comm['m2_hex_intake_capex_usd_kw_it'][chemidx]*ann['civil_ann']+(.025*o[:,11]*3600/(4.186*6)).sum()*comm['water_treatment_usd_m3'][chemidx]+row['incremental_makeup_m3']
                                    delta=(cost2-cost1)/itsum
                                costrows.append(dict(balanced_throughflow_ls=flow*1000,site_code=code,station_id=sid,primary_station=sid==sid0,year=y,year_labels=';'.join(labels) if labels else 'other_year',designated_dry_med_wet_year=bool(labels),scale_mw=scale,supply_c=35,missing_scenario=mode,chemistry=chem,backup_basis=backup,feasible_both=feasible,delta_m2_minus_m1_usd_mwh=delta,water_price_usd_m3=1.,incremental_makeup_m3=row['incremental_makeup_m3'],valid_observation_year=bool(coverage[y]>=330)))
                        if sid!=sid0:continue
                        for catch,coef,net in [(0.,0.,0.),(5.,.1,0.),(5.,.3,0.),(0.,0.,-15.),(0.,0.,15.)]:
                            o=water_budget_kernel(base,ta,td,wind,sw,rain,area,12.,flow,tgw,31.,3.,.022,catch,coef,net,draw)
                            continuous.append(dict(balanced_throughflow_ls=flow*1000,site_code=code,station_id=sid,scale_mw=scale,missing_scenario=mode,drawdown_m=draw,makeup_enabled=True,catchment_ratio=catch,runoff_coeff=coef,net_groundwater_ls=net,years=19,**summarize(o,area)))
                            # Annual slices retain the true carried state and enable direct comparison with independent-year resets.
                            if catch==0 and net==0:
                              for y in range(2005,2024):continuous.append(dict(balanced_throughflow_ls=flow*1000,site_code=code,station_id=sid,scale_mw=scale,missing_scenario=mode,drawdown_m=draw,makeup_enabled=True,catchment_ratio=catch,runoff_coeff=coef,net_groundwater_ls=net,years=1,year=y,**summarize(o[ys==y],area)))
                        if draw==.5:
                            o=water_budget_kernel(base,ta,td,wind,sw,rain,area,12.,flow,tgw,31.,3.,.022,0.,0.,0.,draw,False)
                            z=summarize(o,area);z['hours_below_permitted_minimum']=int((o[:,7]<area*11.5).sum());continuous.append(dict(balanced_throughflow_ls=flow*1000,site_code=code,station_id=sid,scale_mw=scale,missing_scenario=mode,drawdown_m=draw,makeup_enabled=False,catchment_ratio=0,runoff_coeff=0,net_groundwater_ls=0,years=19,**z))
            forcing.append(dict(site_code=code,station_id=sid,selected_years=selectedyears,years_at_least330days=int((coverage>=330).sum())))
            print('S4',code,sid,'annual',len(annual),'cost',len(costrows),flush=True)
            ssave('s4_lake_19yr_yearly_water_balance',annual);ssave('s4_lake_19yr_continuous_summary',continuous);ssave('s4_lake_dry_med_wet_m2_vs_m1_cost',costrows)
    a=pd.DataFrame(annual);idx=['site_code','station_id','scale_mw','year','missing_scenario'];rigid=a[a.drawdown_m.eq(0)][idx+['heated_makeup_m3']].rename(columns={'heated_makeup_m3':'rigid_makeup_m3'});a=a.merge(rigid,on=idx);a['buffer_reduction_fraction']=np.where(a.rigid_makeup_m3>0,1-a.heated_makeup_m3/a.rigid_makeup_m3,np.nan);ssave('s4_lake_19yr_yearly_water_balance',a)
    ssave('s4_esnic_station_cross_validation',cross);(BASE/'results'/('station_forcing'+suffix+'.json')).write_text(json.dumps(forcing,indent=2))
    assert a.max_mass_residual_m3.max()<=1e-8 and pd.DataFrame(continuous).max_mass_residual_m3.max()<=1e-8
    assert a.max_heat_residual_mwh.max()<=1e-9
    print('Completed', len(a), 'annual water-balance records')
if __name__=='__main__':main()
