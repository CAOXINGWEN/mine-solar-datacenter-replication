from solver_core import *
import pandas as pd,time

def main():
 d=pd.read_parquet(RUN/'inputs/coal_703.parquet');rows=[];t=time.time()
 for n,(gid,sub) in enumerate(d.groupby('matched_grid_id'),1):
  for temp in CFG['supply_temperatures_c']:
   z=get_curves(gid,temp)
   for mode in ['fixed8','flex48']:
    c,r,h,lu=design_arrays(z,mode)
    for s in sub.itertuples(index=False):
     for area_type,area in [('net_yard',s.net_yard_65pct_ha),('gross_plus_ash',s.gross_parcel_v6_ha+s.unique_nearest_uncapped_ash_ha)]:
      caps=np.minimum(area/lu,60/np.maximum(c[:,2],1e-9))
      for alpha in CFG['alphas']:
       cc=np.where(c[:,0]>=alpha-1e-10,caps,0);j=int(np.argmax(cc));k=float(cc[j])
       rows.append(dict(project_id=s.project_id,country=s.country,area_type=area_type,area_ha=area,alpha=alpha,supply_c=temp,mode=mode,capacity_mw=k,h=h[j],pv_ratio=r[j],feasible50=k>=50-1e-7))
  if n%30==0:print('COAL grids',n,'elapsed',round(time.time()-t,1),flush=True)
 pd.DataFrame(rows).to_parquet(RUN/'results/coal_703_scenarios.parquet',index=False)
 print('COAL COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
