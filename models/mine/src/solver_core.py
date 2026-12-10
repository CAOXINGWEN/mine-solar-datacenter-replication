"""Paired global design enumeration. Frozen 2025 hourly inputs and v17 equations.
Physical capacity maximizes feasible IT; economic scale minimizes mine LCOC
on the same discrete (PV/IT, BESS-hours) design grid. These are different objectives.
"""
from pathlib import Path
import os,resource,json,ctypes
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
resource.setrlimit(resource.RLIMIT_AS,(12*1024**3,12*1024**3))
import numpy as np
RUN=Path(__file__).resolve().parents[1]
CFG=json.loads((RUN/'inputs/config.json').read_text());PROFILES=json.loads((RUN/'inputs/profiles.json').read_text())
RATIOS=np.load(RUN/'inputs/ratios.npy');IT=np.load(RUN/'inputs/unit_it.npy');H=np.array(CFG['hours'],dtype=float)
LIB=ctypes.CDLL(str(RUN/'cache/libdispatch.so'));PTR=ctypes.POINTER(ctypes.c_double)
LIB.dispatch_curve_c.argtypes=[PTR,PTR,PTR,ctypes.c_int,ctypes.c_int,ctypes.c_double,PTR];LIB.dispatch_curve_c.restype=None

def dispatch_curve(load,cf,h,ratios=RATIOS):
 load=np.ascontiguousarray(load,dtype='float64');cf=np.ascontiguousarray(cf,dtype='float64');r=np.ascontiguousarray(ratios,dtype='float64');out=np.empty((len(r),5))
 LIB.dispatch_curve_c(load.ctypes.data_as(PTR),cf.ctypes.data_as(PTR),r.ctypes.data_as(PTR),len(load),len(r),float(h),out.ctypes.data_as(PTR))
 return out

def air_electric_single4(q,temp,supply,fan_frac=.03,carnot=.45,cop_cap=7.5,transition=False):
 cop=np.clip(carnot*(supply-3+273.15)/np.maximum(temp+8+273.15-(supply-3+273.15),1),2.,cop_cap)
 frac=np.clip((temp-(supply-4))/6.,0.,1.) if transition else (temp>supply-4).astype(float)
 comp=frac*q/cop
 return comp+fan_frac*(q+comp)

def dry_load(temp,supply,it=IT):
 other=np.maximum(0,CFG['aux_constant']+CFG['aux_cold_slope']*np.maximum(CFG['aux_cold_threshold']-temp,0))
 heat=(it+other+0.04*it)/(1-.022)
 return heat+air_electric_single4(heat,temp,supply)

def get_curves(gid,supply):
 path=RUN/'cache'/f'{gid}_T{supply}_single4.npz'
 if path.exists():
  with np.load(path) as z:return {k:z[k].copy() for k in z.files}
 with np.load(RUN/'inputs/weather'/f'{gid}.npz') as w:
  cf=w['cf_pv'].copy();load=dry_load(w['temperature_c'],supply)
 curves=np.stack([dispatch_curve(load,cf,h) for h in H])
 assert np.isfinite(curves).all() and np.min(curves[:,:,0])>=-1e-9 and np.max(curves[:,:,0])<=1+1e-8
 assert np.max(curves[:,:,4])<1e-6,'SOC not cyclic'
 vals={'curves':curves,'load':load,'cf':cf,'load_sum':load.sum(),'load_max':load.max(),'it_sum':IT.sum(),'cf_sum':cf.sum()}
 np.savez_compressed(path,**vals)
 return vals

def design_arrays(z,mode):
 hs=np.array([8.]) if mode=='fixed8' else H
 idx=[list(H).index(h) for h in hs]
 c=z['curves'][idx].reshape(-1,5);r=np.tile(RATIOS,len(hs));h=np.repeat(hs,len(RATIOS))
 landunit=.35+.02*float(z['load_max'])+.01*h+r/.5
 return c,r,h,landunit

def annual_costs(k,c,r,h,landunit,z,prof):
 ann=prof['annualized'];land=k*landunit
 cost=k*(r*ann['pv_usd_mw_yr']+np.where(h>0,ann['bess_p_usd_mw_yr']+h*ann['bess_e_usd_mwh_yr'],0)+c[:,1]*prof['industrial_tariff_usd_mwh']+c[:,2]*prof['demand_charge_usd_mw_yr']+(950+250*float(z['load_max']))*1000*prof['civil_cost_multiplier']*ann['civil_ann'])
 cost+=(420000+260000*np.maximum(.8,np.sqrt(k*r/.5/100)+.75))*ann['line_ann']
 return cost,land

def solve_site(area,alpha,z,prof,hv,fiber,mode):
 c,r,h,lu=design_arrays(z,mode);positive=c[:,0]>=alpha-1e-10
 caps=np.minimum(area/lu,60/np.maximum(c[:,2],1e-9));caps=np.where(positive,caps,0)
 j=int(np.argmax(caps));k=float(caps[j]);ann=prof['annualized']
 ans={'it_capacity_mw':k,'positive':k>1e-9,'pue':float(z['load_sum']/z['it_sum'])}
 if k<=1e-9:
  ans.update(physical_pv_mwp=0.,physical_bess_mwh=0.,physical_h=0.,physical_pv_ratio=0.,it_mwh=0.,facility_mwh=0.,green_mwh=0.,grid_mwh=0.,used_land_ha=0.,physical_grid_peak_mw=0.,physical_green_share=np.nan,physical_curtailment_mwh=0.,physical_storage_loss_mwh=0.,mincost_scale_mw=0.,physical_hits_h_upper=False,physical_hits_ratio_upper=False,feasible50=False)
  for key in ['base','urban','mid','rural','rural20k']:ans[f'win_{key}']=False;ans[f'delta_{key}']=np.nan
  ans['win50_base']=False
  return ans
 gen=k*r[j]*float(z['cf_sum']);green=k*c[j,0]*float(z['load_sum']);curt=k*c[j,3]
 ans.update(physical_pv_mwp=k*r[j],physical_bess_mwh=k*h[j],physical_h=h[j],physical_pv_ratio=r[j],it_mwh=k*float(z['it_sum']),facility_mwh=k*float(z['load_sum']),green_mwh=green,grid_mwh=k*c[j,1],used_land_ha=k*lu[j],physical_grid_peak_mw=k*c[j,2],physical_green_share=c[j,0],physical_curtailment_mwh=curt,physical_storage_loss_mwh=max(0,gen-green-curt),physical_hits_h_upper=bool(mode=='flex48' and h[j]==H.max()),physical_hits_ratio_upper=bool(r[j]==RATIOS.max()))
 ext_m=(850000+380000*hv+84000*fiber)*ann['line_ann'];ext_g=(850000+380000*2+84000*2)*ann['line_ann']
 cost,land=annual_costs(k,c,r,h,lu,z,prof)
 ok=positive&(k*c[:,2]<=60+1e-7);okm=ok&(land<=area+1e-7)
 mc=cost+land*prof['brownfield_grading_usd_ha']*ann['land_ann']+ext_m
 jm=int(np.argmin(np.where(okm,mc,np.inf)));assert okm[jm]
 m_lcoc=mc[jm]/ans['it_mwh'];ans.update(mine_lcoc_at_physical=m_lcoc,mine_h_at_physical=h[jm],mine_pv_ratio_at_physical=r[jm])
 for key,mult in [('base',1),('urban',2),('mid',.5),('rural',.25),('rural20k',20000/prof['greenfield_land_usd_ha'])]:
  gc=cost+land*prof['greenfield_land_usd_ha']*mult*ann['land_ann']+ext_g
  jg=int(np.argmin(np.where(ok,gc,np.inf)));gl=gc[jg]/ans['it_mwh'];ans[f'greenfield_lcoc_{key}']=gl;ans[f'delta_{key}']=m_lcoc-gl;ans[f'win_{key}']=bool(m_lcoc<gl)
  if key=='base':ans.update(greenfield_h_base=h[jg],greenfield_ratio_base=r[jg])
 # Optimize mine scale as well: LCOC for a fixed (r,h) is non-increasing in K
 # because positive fixed/sqrt collection and external infrastructure costs are diluted.
 # Thus evaluating each feasible design at its own maximum K suffices on this grid.
 candidate_k=np.maximum(caps,1e-12);co,la=annual_costs(candidate_k,c,r,h,lu,z,prof)
 costs=(co+la*prof['brownfield_grading_usd_ha']*ann['land_ann']+ext_m)/(candidate_k*float(z['it_sum']))
 je=int(np.argmin(np.where(caps>1e-9,costs,np.inf)));ke=float(caps[je])
 co_g,la_g=annual_costs(ke,c,r,h,lu,z,prof);okg=positive&(ke*c[:,2]<=60+1e-7)
 gg=co_g+la_g*prof['greenfield_land_usd_ha']*ann['land_ann']+ext_g;jeg=int(np.argmin(np.where(okg,gg,np.inf)))
 ans.update(mincost_scale_mw=ke,mincost_mine_lcoc=float(costs[je]),mincost_h=h[je],mincost_ratio=r[je],mincost_matched_greenfield_lcoc=float(gg[jeg]/(ke*float(z['it_sum']))),mincost_delta_base=float(costs[je]-gg[jeg]/(ke*float(z['it_sum']))))
 ans['feasible50']=bool(k>=50-1e-7);ans['win50_base']=False
 if ans['feasible50']:
  cost50,land50=annual_costs(50,c,r,h,lu,z,prof);ok50=positive&(50*c[:,2]<=60+1e-7)
  m50=cost50+land50*prof['brownfield_grading_usd_ha']*ann['land_ann']+ext_m;g50=cost50+land50*prof['greenfield_land_usd_ha']*ann['land_ann']+ext_g
  ml=float(np.min(np.where(ok50&(land50<=area+1e-7),m50,np.inf)))/(50*float(z['it_sum']));gl=float(np.min(np.where(ok50,g50,np.inf)))/(50*float(z['it_sum']))
  ans.update(mine50_lcoc=ml,greenfield50_lcoc=gl,delta50_base=ml-gl,win50_base=bool(ml<gl))
 return ans
