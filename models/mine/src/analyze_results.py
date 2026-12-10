from solver_core import *
import pandas as pd,itertools,hashlib

def summarize(d,label):
 rows=[]
 for keys,x in d.groupby(['mode','alpha','supply_c','slope_deg']):
  k=x.it_capacity_mw;pos=x.positive.astype(bool);p=x[pos];gw=k.sum()/1000
  row=dict(zip(['mode','alpha','supply_c','slope_deg'],keys));row.update(cohort=label,n_sites=len(x),n_positive=int(pos.sum()),physical_gw=gw,it_twh=x.it_mwh.sum()/1e6,facility_twh=x.facility_mwh.sum()/1e6,green_twh=x.green_mwh.sum()/1e6,grid_twh=x.grid_mwh.sum()/1e6,pv_gwp=x.physical_pv_mwp.sum()/1000,bess_gwh=x.physical_bess_mwh.sum()/1000,used_land_km2=x.used_land_ha.sum()/100,physical_h_weighted=float(np.sum(p.physical_h*p.it_capacity_mw)/p.it_capacity_mw.sum()),n50=int(x.feasible50.sum()),n50_win=int(x.win50_base.sum()),mincost_total_gw=x.mincost_scale_mw.sum()/1000,mincost_competitive_gw=x.loc[x.mincost_delta_base<0,'mincost_scale_mw'].sum()/1000,physical_h_upper_n=int(x.physical_hits_h_upper.sum()),physical_ratio_upper_n=int(x.physical_hits_ratio_upper.sum()),mine_lcoc_it_weighted=float(np.sum(p.mine_lcoc_at_physical*p.it_mwh)/p.it_mwh.sum()),delta_base_median=float(p.delta_base.median()),physical_ge30_gw=x.loc[k>=30-1e-7,'it_capacity_mw'].sum()/1000)
  for reg in ['base','urban','mid','rural','rural20k']:
   win=x[f'win_{reg}'].fillna(False).astype(bool);row[f'econ_{reg}_gw']=x.loc[win,'it_capacity_mw'].sum()/1000;row[f'econ_{reg}_n']=int(win.sum())
  rows.append(row)
 return pd.DataFrame(rows)

def decompose(df,metric,mode):
 x=df[df['mode']==mode].set_index(['alpha','supply_c','slope_deg'])[metric].reindex(pd.MultiIndex.from_product([CFG['alphas'],CFG['supply_temperatures_c'],CFG['slope_degrees']])).to_numpy().reshape(5,4,3)
 mu=x.mean();a=x.mean(axis=(1,2))-mu;b=x.mean(axis=(0,2))-mu;c=x.mean(axis=(0,1))-mu
 ab=x.mean(axis=2)-mu-a[:,None]-b[None,:];ac=x.mean(axis=1)-mu-a[:,None]-c[None,:];bc=x.mean(axis=0)-mu-b[:,None]-c[None,:]
 abc=x-mu-a[:,None,None]-b[None,:,None]-c[None,None,:]-ab[:,:,None]-ac[:,None,:]-bc[None,:,:]
 terms={'green_share':a,'supply_temperature':b,'slope_threshold':c,'green_x_temperature':ab,'green_x_slope':ac,'temperature_x_slope':bc,'three_way':abc};v=float(np.var(x));vs={k:float(np.mean(t*t)) for k,t in terms.items()}
 assert abs(sum(vs.values())-v)<1e-8*max(1,v)
 return [dict(mode=mode,metric=metric,term=k,variance_component=v0,fraction_pct=100*v0/v if v else 0,weighting='equal weight on 60 specified deterministic combinations; not a probability sensitivity index') for k,v0 in vs.items()]

def main():
 d=pd.read_parquet(RUN/'results/global_site_scenarios.parquet');c=d[d.cohort=='clean'];summary=pd.concat([summarize(c,'clean_1104'),summarize(d[d.cohort=='mixed'],'mixed_419'),summarize(d,'inclusive_1523')],ignore_index=True);summary.to_csv(RUN/'results/global_summary_360.csv',index=False)
 s=summary[summary.cohort=='clean_1104'];s.to_csv(RUN/'results/primary_summary_120.csv',index=False)
 fixed=s[s['mode']=='fixed8'].set_index(['alpha','supply_c','slope_deg']);flex=s[s['mode']=='flex48'].set_index(['alpha','supply_c','slope_deg']);tab=fixed.add_prefix('fixed8_').join(flex.add_prefix('flex48_'));tab['storage_adaptation_gain_gw']=tab.flex48_physical_gw-tab.fixed8_physical_gw;tab['storage_adaptation_gain_pct']=100*tab.storage_adaptation_gain_gw/tab.fixed8_physical_gw;tab.reset_index().to_csv(RUN/'results/experiment_summary_60.csv',index=False)
 parts=[]
 for mode in ['fixed8','flex48']:
  for metric in ['physical_gw','econ_base_gw','econ_rural20k_gw']:parts+=decompose(s,metric,mode)
 pd.DataFrame(parts).to_csv(RUN/'results/factorial_decomposition.csv',index=False)
 rr=[];ranks=[]
 for mode,g in c.groupby('mode'):
  baseline=g[(g.alpha==.7)&(g.supply_c==35)&(g.slope_deg==15)].set_index('cheng_site_id');top=set(baseline.nlargest(100,'it_capacity_mw').index)
  for cid,x in g.groupby('cheng_site_id'):
   assert len(x)==60
   rr.append(dict(mode=mode,cheng_site_id=cid,country=x.country.iloc[0],n_scenarios=60,positive_scenarios=int(x.positive.sum()),base_advantage_scenarios=int(x.win_base.sum()),urban_advantage_scenarios=int(x.win_urban.sum()),rural20k_advantage_scenarios=int(x.win_rural20k.sum()),min_capacity_mw=x.it_capacity_mw.min(),max_capacity_mw=x.it_capacity_mw.max(),baseline_capacity_mw=float(baseline.loc[cid,'it_capacity_mw'])))
  for keys,x in g.groupby(['alpha','supply_c','slope_deg']):
   tt=set(x.nlargest(100,'it_capacity_mw').cheng_site_id);row=dict(zip(['alpha','supply_c','slope_deg'],keys));row.update(mode=mode,jaccard_top100=len(tt&top)/len(tt|top),retained_top100_n=len(tt&top));ranks.append(row)
 pd.DataFrame(rr).to_csv(RUN/'results/site_robustness_2208.csv',index=False);pd.DataFrame(ranks).to_csv(RUN/'results/ranking_stability_120.csv',index=False)
 country=c.assign(competitive_mw=np.where(c.win_base,c.it_capacity_mw,0)).groupby(['mode','alpha','supply_c','slope_deg','country'],as_index=False).agg(physical_mw=('it_capacity_mw','sum'),competitive_mw=('competitive_mw','sum'),sites=('cheng_site_id','size'));country.to_csv(RUN/'results/country_scenarios.csv',index=False)
 # Numerical invariants and exact reference reproduction.
 checks={};checks['n_rows']=len(d);checks['n_combinations']=len(tab);checks['resolution_m']=30
 for col,lo,hi in [('physical_green_share',.5,1.0000001),('physical_grid_peak_mw',0,60.000001)]:assert d.loc[d.positive,col].between(lo-1e-8,hi).all(),col
 assert ((d.physical_green_share+1e-8>=d.alpha)|(~d.positive)).all();assert (d.used_land_ha<=d.area_ha+1e-6).all();assert (d.mincost_scale_mw<=d.it_capacity_mw+1e-6).all()
 assert (d.loc[d.positive,'mincost_mine_lcoc']<=d.loc[d.positive,'mine_lcoc_at_physical']+1e-6).all()
 for col,direction in [('alpha',-1),('supply_c',1),('slope_deg',1)]:
  other=[x for x in ['cheng_site_id','mode','alpha','supply_c','slope_deg'] if x!=col]
  pivot=d.pivot(index=other,columns=col,values='it_capacity_mw');md=np.min(direction*np.diff(pivot.to_numpy(),axis=1));checks[f'monotonic_{col}_min_difference_mw']=float(md)
  if col!='supply_c':assert md>=-1e-6
  else:checks['temperature_nonmonotonic_site_pairs']=int((np.diff(pivot.to_numpy(),axis=1)<-1e-6).sum())
 pair=d.pivot(index=['cheng_site_id','alpha','supply_c','slope_deg'],columns='mode',values='it_capacity_mw');checks['flex_minus_fixed_min_mw']=float((pair.flex48-pair.fixed8).min());assert checks['flex_minus_fixed_min_mw']>=-1e-6
 g1ref=pd.read_csv(RUN.parents[1]/'reference/g1_global_cooling_summary.csv')
 for m_mode in ['fixed8','flex48']:
  r_new=s[(s['mode']==m_mode)&(s.alpha==.7)&(s.supply_c==35)&(s.slope_deg==15)].iloc[0]
  r_g1=g1ref[(g1ref.model=='single4')&(g1ref['mode']==m_mode)&(np.isclose(g1ref.alpha,.7))&(g1ref.slope_deg==15)].iloc[0]
  err_cap=abs(float(r_new.physical_gw)-float(r_g1.capacity_gw))
  err_ec=abs(float(r_new.mincost_competitive_gw)-float(r_g1.ecost_gw))
  assert err_cap<1e-5 and err_ec<1e-5,(m_mode,err_cap,err_ec)
  checks[f'g1_single4_{m_mode}_cap_diff_gw']=err_cap;checks[f'g1_single4_{m_mode}_ecost_diff_gw']=err_ec
 b=s[(s['mode']=='fixed8')&(s.alpha==.7)&(s.supply_c==35)&(s.slope_deg==15)].iloc[0];checks['baseline_physical_gw']=float(b.physical_gw);checks['baseline_economic_gw']=float(b.econ_base_gw)
 checks['all_invariants_pass']=True;(RUN/'qa/global_checks.json').write_text(json.dumps(checks,indent=2))
 print('CHECKS',json.dumps(checks,indent=2));print(s.groupby('mode')[['physical_gw','econ_base_gw','econ_rural20k_gw']].agg(['min','max']).to_string())
 print('HITS UPPER',s.groupby('mode')[['physical_h_upper_n','physical_ratio_upper_n']].max().to_dict())
 print('BASELINES',s[(s.alpha==.7)&(s.supply_c==35)&(s.slope_deg==15)].to_string(index=False))
if __name__=='__main__':main()
