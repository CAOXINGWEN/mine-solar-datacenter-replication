"""Portable interface to the calibrated load and thermal kernels."""
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import calendar
import json
import sys
import numpy as np
BASE=Path(__file__).resolve().parents[1]
WEATHER=BASE/'inputs/weather'
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE.parent/'mine/src'))
import solver_core as old
from solver_core import CFG,H,RATIOS,PROFILES as P
from physical_kernels import ground_kernel,lake_kernel
ARCH=json.loads((BASE/'inputs/archetypes.json').read_text())
ARCHETYPE_BY_CODE={k:SimpleNamespace(**v) for k,v in ARCH.items()}
COMM=COMMODITY_ENGINEERING_PRIORS=json.loads((BASE/'inputs/commodity.json').read_text())
PRIORS=json.loads((BASE/'inputs/thermal_priors.json').read_text())
@lru_cache(maxsize=2)
def profile(n):
    return np.load(BASE/'inputs'/f'it_{n}.npy')
def unit_it(year):
    if np.isscalar(year):
        return profile(8784 if calendar.isleap(int(year)) else 8760)
    series=np.empty(len(year))
    for y in np.unique(year):
        mask=year==y
        series[mask]=profile(int(mask.sum()))
    return series
def assign_econ_region(country,unused):
    return {'Australia':'Australia_NZ','Brazil':'Latin_America','Spain':'Europe_West_North','United States':'United_States'}[country]
def evaluate_surface_cooling(it,cap,ta,td):
    return {'other_mw':cap*other_load(ta)}

def other_load(ta):
    return np.maximum(0,CFG['aux_constant']+CFG['aux_cold_slope']*np.maximum(CFG['aux_cold_threshold']-ta,0))

def air(q,ta,supply,cap,transition=False):
    cop=np.clip(.45*(supply-3+273.15)/np.maximum(ta+8-(supply-3),1),2,cap)
    f=np.clip((ta-(supply-4))/6,0,1) if transition else (ta>supply-4)
    comp=f*q/cop
    return comp+.03*(q+comp)  # All architectures include compressor heat in the air-side fan basis.

def curves_from(load,cf,it):
    c=np.stack([old.dispatch_curve(load,cf,h) for h in H])
    assert np.isfinite(c).all() and c[:,:,4].max()<1e-6
    norm=8760/len(load)
    c[:,:,1]*=norm;c[:,:,3]*=norm
    return dict(curves=c,load_sum=load.sum()*norm,load_max=load.max(),it_sum=it.sum()*norm,cf_sum=cf.sum()*norm,mean_green=c[:,:,0]*load.sum()*norm,n_hours=len(load))

def aggregate(zs):
    c=np.stack([z['curves'] for z in zs]);o=np.mean(c,axis=0)
    o[:,:,0]=c[:,:,:,0].min(axis=0);o[:,:,2]=c[:,:,:,2].max(axis=0);o[:,:,4]=c[:,:,:,4].max(axis=0)
    # Contracted peak demand is charged in all years: conservative and explicit.
    return dict(curves=o,load_sum=np.mean([z['load_sum'] for z in zs]),load_max=max(z['load_max'] for z in zs),it_sum=np.mean([z['it_sum'] for z in zs]),cf_sum=np.mean([z['cf_sum'] for z in zs]),mean_green=np.mean([z['mean_green'] for z in zs],axis=0),n_hours=sum(z['n_hours'] for z in zs))

def air_electric(q,temp,supply=35.,fan=.03,eta=.45):
    tc=temp+8+273.15;te=supply-3+273.15
    cop=np.clip(eta*te/np.maximum(tc-te,1.),2.,15.)
    return fan*q+np.where(temp>supply-4,q/cop,0.)

def ground_params(hydro):
    i={'low':0,'central':1,'high':2}[hydro]
    return (PRIORS['flooded_void_volume_m3_bounds'][i]*4.186/3600.,
            PRIORS['near_rock_heat_capacity_mwh_th_per_k_bounds'][i],
            PRIORS['regional_throughflow_l_s_bounds'][i]*.001*4.186,
            PRIORS['void_to_rock_conductance_mw_per_k_bounds'][i],
            PRIORS['rock_to_farfield_conductance_mw_per_k_bounds'][i])

def ground_explicit(it,cap,ta,td,commodity,depth,params,supply=35.,initial=None):
    other=evaluate_surface_cooling(it,cap,ta,td)['other_mw']
    comm=COMMODITY_ENGINEERING_PRIORS[commodity]
    aux=cap*comm['m3_vent_dehum_aux_mw_per_mw_it'][1]
    dewater=.008*(cap/10)*1000*9.81*max(30.,depth)/(1e6*.72)
    base=it+other+aux+dewater;tgeo=max(8.,float(ta.mean())+1+28*max(0,depth-25)/1000) if initial is None else initial
    pump=float(PRIORS['closed_loop_pump_parasitic_mw_per_mw_th'])+.012
    tw,tr,qs,trim,err=ground_kernel(base,np.zeros(len(it)),params,tgeo,supply-4,pump,np.zeros(len(it),dtype=np.bool_))
    air=air_electric(trim,ta,supply);fac=base+pump*qs+air
    cw,cr,ga,uw,uf=params;water=cw*(tw[-1]-tgeo);rock=cr*(tr[-1]-tgeo);adv=ga*np.sum(tw-tgeo);far=uf*np.sum(tr-tgeo);q=qs.sum()
    sat=np.flatnonzero(trim>1e-6)
    return dict(initial_c=tgeo,supply_c=supply,accepted_heat_mwh=float(q),water_storage_mwh=float(water),rock_storage_mwh=float(rock),advection_mwh=float(adv),farfield_mwh=float(far),closure_error_mwh=float(q-water-rock-adv-far),max_state_residual_mw=float(abs(err).max()),advection_fraction=float(adv/q) if q else np.nan,storage_fraction=float((water+rock)/q) if q else np.nan,pue=float(fac.sum()/it.sum()),steady_sink_mw_th=max(0.,(supply-4-tgeo)*(ga+uw*uf/(uw+uf))),trim_hours=int(len(sat)),first_trim_hour=int(sat[0]) if len(sat) else -1,mean_it_mw=float(it.mean()),max_electric_heat_residual_mw=float(abs(fac-qs-trim-air).max()))
