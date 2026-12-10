"""Common coal/mine LCOC model with yard-only infrastructure and distinct ash liability.
Uses the previous joint60 frozen hourly physics. No new price calibration.
"""
from pathlib import Path
import sys,os,resource
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
resource.setrlimit(resource.RLIMIT_AS,(12*1024**3,12*1024**3))
RUN=Path(__file__).resolve().parents[1];JOINT=RUN.parent/'mine'
sys.path.insert(0,str(JOINT/'src'))
import solver_core as old
import numpy as np
CFG=old.CFG;PROFILES=old.PROFILES

def layout(z,mode):
    c,r,h,lu=old.design_arrays(z,mode);foot=lu-r/.5
    return c,r,h,lu,foot

def caps_for(yard,ash,alpha,z,mode,allow_infra_on_ash=False):
    c,r,h,lu,foot=layout(z,mode)
    caps=np.minimum((yard+ash)/lu,60/np.maximum(c[:,2],1e-9))
    if not allow_infra_on_ash:caps=np.minimum(caps,yard/foot)
    caps=np.where(c[:,0]>=alpha-1e-10,caps,0)
    return c,r,h,lu,foot,caps

def cost_terms(k,c,r,h,lu,z,prof,yard,baseprice,ashprice,ext):
    ann=prof['annualized'];land=k*lu;ashused=np.maximum(land-yard,0);yardused=land-ashused
    terms={
      'pv':k*r*ann['pv_usd_mw_yr'],
      'bess':k*np.where(h>0,ann['bess_p_usd_mw_yr']+h*ann['bess_e_usd_mwh_yr'],0),
      'grid_energy':k*c[:,1]*prof['industrial_tariff_usd_mwh'],
      'grid_demand':k*c[:,2]*prof['demand_charge_usd_mw_yr'],
      'civil_cooling':np.broadcast_to(k*(950+250*float(z['load_max']))*1000*prof['civil_cost_multiplier']*ann['civil_ann'],r.shape),
      'collection':(420000+260000*np.maximum(.8,np.sqrt(k*r/.5/100)+.75))*ann['line_ann'],
      'yard_remediation':yardused*baseprice*ann['land_ann'],
      'ash_treatment':ashused*ashprice*ann['land_ann'],
      'external_connection':np.broadcast_to(ext,r.shape)}
    return sum(terms.values()),terms,land,ashused

def solve(yard,ash,alpha,z,prof,sub_km,network_km,mode,kind,connection,allow_infra_on_ash=False):
    c,r,h,lu,foot,caps=caps_for(yard,ash,alpha,z,mode,allow_infra_on_ash);ann=prof['annualized'];j=int(caps.argmax());k=float(caps[j]);its=float(z['it_sum'])
    baseprice=prof['coal_plant_remediation_usd_ha'] if kind=='coal' else prof['brownfield_grading_usd_ha'];ashprice=prof['ash_impoundment_cap_usd_ha'];ext=(850000+380000*sub_km+84000*network_km)*ann['line_ann']
    if connection=='reuse_connection':ext=(150000+380000*.5+84000*network_km)*ann['line_ann']
    extg=(850000+380000*2+84000*2)*ann['line_ann']
    ans={'it_capacity_mw':k,'positive':k>1e-9,'area_yard_ha':yard,'area_ash_ha':ash,'pue':float(z['load_sum'])/its}
    if k<=1e-9:
        ans.update(physical_h=0.,physical_pv_mwp=0.,physical_bess_mwh=0.,used_land_ha=0.,used_ash_ha=0.,physical_green_share=np.nan,physical_grid_peak_mw=0.,it_mwh=0.,grid_mwh=0.,green_mwh=0.,mincost_scale_mw=0.,physical_hits_h_upper=False)
        for key in ['base','urban','mid','rural','rural20k']:ans['win_'+key]=False;ans['delta_'+key]=np.nan
        for scale in [10,50]:ans[f'feasible{scale}']=False;ans[f'win{scale}_base']=False
        return ans
    ans.update(physical_h=float(h[j]),physical_ratio=float(r[j]),physical_pv_mwp=k*r[j],physical_bess_mwh=k*h[j],used_land_ha=k*lu[j],used_ash_ha=max(0,k*lu[j]-yard),physical_green_share=float(c[j,0]),physical_grid_peak_mw=k*c[j,2],it_mwh=k*its,grid_mwh=k*c[j,1],green_mwh=k*c[j,0]*float(z['load_sum']),physical_hits_h_upper=bool(mode=='flex48' and h[j]==48))
    def feasible(scale,site=True):
        ok=(c[:,0]>=alpha-1e-10)&(scale*c[:,2]<=60+1e-7)
        if site:
            ok &= scale*lu<=yard+ash+1e-7
            if not allow_infra_on_ash:ok &= scale*foot<=yard+1e-7
        return ok
    def green_costs(scale,reg='base'):
        mult={'base':1,'urban':2,'mid':.5,'rural':.25,'rural20k':20000/prof['greenfield_land_usd_ha']}[reg]
        co,land=old.annual_costs(scale,c,r,h,lu,z,prof)
        return co+land*prof['greenfield_land_usd_ha']*mult*ann['land_ann']+extg
    cost,parts,land,ashused=cost_terms(k,c,r,h,lu,z,prof,yard,baseprice,ashprice,ext);jm=int(np.argmin(np.where(feasible(k),cost,np.inf)));lc=float(cost[jm]/(k*its))
    ans.update(site_lcoc_at_physical=lc,cost_h_at_physical=float(h[jm]),cost_pv_ratio_at_physical=float(r[jm]),cost_land_at_physical_ha=float(land[jm]),cost_ash_at_physical_ha=float(ashused[jm]))
    for key,values in parts.items():ans['lcoc_'+key]=float(values[jm]/(k*its))
    for reg in ['base','urban','mid','rural','rural20k']:
        gc=green_costs(k,reg);jg=int(np.argmin(np.where(feasible(k,False),gc,np.inf)));gl=float(gc[jg]/(k*its));ans['greenfield_lcoc_'+reg]=gl;ans['delta_'+reg]=lc-gl;ans['win_'+reg]=bool(lc<gl)
    # Ash is more costly than yard: a potential LCOC minimum occurs at the
    # yard-fill breakpoint, in addition to each design's maximum feasible K.
    # Within each branch, C/K has constant + F/K + b/sqrt(K), with no interior
    # minimum; hence both endpoints cover the discrete design's scale minimum.
    ks=np.maximum(caps,1e-12);breaks=np.minimum(ks,yard/lu);bestlc=np.full(caps.shape,np.inf);bestk=ks.copy()
    for kk in [ks,breaks]:
        cc,_,_,_=cost_terms(kk,c,r,h,lu,z,prof,yard,baseprice,ashprice,ext);vals=np.where((caps>1e-9)&(kk>1e-9),cc/(np.maximum(kk,1e-12)*its),np.inf);good=vals<bestlc;bestlc[good]=vals[good];bestk[good]=kk[good]
    je=int(bestlc.argmin());ke=float(bestk[je]);gc=green_costs(ke);gl=float(np.min(np.where(feasible(ke,False),gc,np.inf))/(ke*its))
    ans.update(mincost_scale_mw=ke,mincost_lcoc=float(bestlc[je]),mincost_h=float(h[je]),mincost_ratio=float(r[je]),mincost_delta_base=float(bestlc[je]-gl),mincost_scale_at_yard_break=bool(abs(ke-yard/lu[je])<1e-7 and ke<caps[je]-1e-7))
    for scale in [10,50]:
        ans[f'feasible{scale}']=bool(k>=scale-1e-7);ans[f'win{scale}_base']=False
        if ans[f'feasible{scale}']:
            co,_,_,_=cost_terms(scale,c,r,h,lu,z,prof,yard,baseprice,ashprice,ext);ml=float(np.min(np.where(feasible(scale),co,np.inf))/(scale*its));gl=float(np.min(np.where(feasible(scale,False),green_costs(scale),np.inf))/(scale*its))
            ans[f'site{scale}_lcoc']=ml;ans[f'greenfield{scale}_lcoc']=gl;ans[f'delta{scale}_base']=ml-gl;ans[f'win{scale}_base']=bool(ml<gl)
    return ans
