from coal_solver import *
import pandas as pd,json
KEYS=['kind','land_case','connection','mode','alpha','supply_c','slope_deg']

def summarize(df,label):
    rows=[]
    for key,g in df.groupby(KEYS):
        r=dict(zip(KEYS,key));r.update(cohort=label,n_sites=len(g),n_positive=int(g.positive.sum()),physical_gw=g.it_capacity_mw.sum()/1000,mincost_total_gw=g.mincost_scale_mw.sum()/1000,mincost_competitive_gw=g.loc[g.mincost_delta_base<0,'mincost_scale_mw'].sum()/1000,n10=int(g.feasible10.sum()),n50=int(g.feasible50.sum()),n10_win=int(g.win10_base.sum()),n50_win=int(g.win50_base.sum()),pv_gwp=g.physical_pv_mwp.sum()/1000,bess_gwh=g.physical_bess_mwh.sum()/1000,used_land_km2=g.used_land_ha.sum()/100,used_ash_km2=g.used_ash_ha.sum()/100,weighted_lcoc_at_physical=float((g.site_lcoc_at_physical.fillna(0)*g.it_mwh).sum()/g.it_mwh.sum()) if g.it_mwh.sum()>0 else np.nan,median_lcoc10=float(g.loc[g.feasible10,'site10_lcoc'].median()),median_delta10=float(g.loc[g.feasible10,'delta10_base'].median()),mincost_yard_break_n=int(g.mincost_scale_at_yard_break.fillna(False).sum()))
        for reg in ['base','urban','mid','rural','rural20k']:r[f'econ_{reg}_gw']=g.loc[g[f'win_{reg}'],'it_capacity_mw'].sum()/1000;r[f'econ_{reg}_n']=int(g[f'win_{reg}'].sum())
        r['n_physical_h48']=int((g.positive&(g.physical_h==48)).sum());r['n_mincost_h48']=int((g.positive&(g.mincost_h==48)).sum())
        r['n_physical_ratio_upper']=int((g.positive&(g.physical_ratio==old.RATIOS.max())).sum());r['n_mincost_ratio_upper']=int((g.positive&(g.mincost_ratio==old.RATIOS.max())).sum())
        r['feasible10_pct']=100*r['n10']/len(g);r['feasible50_pct']=100*r['n50']/len(g);rows.append(r)
    return pd.DataFrame(rows)

def main():
    d=pd.read_parquet(RUN/'results/coal_mine_joint60_site_results.parquet');s=pd.concat([summarize(d,'inventory'),summarize(d[d.common_access_gate],'common_access'),summarize(d[d.boundary_dem_evidence],'boundary_dem'),summarize(d[d.common_access_gate&d.boundary_dem_evidence],'boundary_dem_common')],ignore_index=True)
    s.to_csv(RUN/'results/joint60_summary_all_cohorts.csv',index=False)
    s[(s['mode']=='flex48')&(s.cohort=='common_access')].to_csv(RUN/'results/main_flex48_common_access.csv',index=False)
    s[(s.alpha==.7)&(s.supply_c==35)&(s.slope_deg==15)].to_csv(RUN/'results/baseline70_T35_s15.csv',index=False)
    storage=[]
    base=d[(d.kind=='coal')&(d.connection=='new_connection')&d.common_access_gate&d.positive]
    for obj,hcol,kcol in [('physical','physical_h','it_capacity_mw'),('mincost','mincost_h','mincost_scale_mw')]:
        tab=base.groupby(['land_case','mode','alpha','supply_c','slope_deg',hcol],as_index=False).agg(n_sites=('site_id','count'),capacity_mw=(kcol,'sum')).rename(columns={hcol:'selected_hours'});tab['objective']=obj;storage.append(tab)
    pd.concat(storage,ignore_index=True).to_csv(RUN/'results/coal_storage_design_counts.csv',index=False)
    # Paired summary tables: cohort sizes remain explicit, not matched causal effects.
    keys=['cohort','mode','alpha','supply_c','slope_deg'];mine=s[s.kind=='mine'].set_index(keys);out=[]
    for (land,connection),g in s[s.kind=='coal'].groupby(['land_case','connection']):
        tab=g.set_index(keys).add_prefix('coal_').join(mine.add_prefix('mine_'));tab['coal_land_case']=land;tab['coal_connection']=connection;out.append(tab.reset_index())
    pd.concat(out,ignore_index=True).to_csv(RUN/'results/coal_mine_paired_catalogue_summary.csv',index=False)
    # Difference from older, no-slope coal area assumptions at the same alpha/T/mode.
    legacy=pd.read_parquet(JOINT/'results/coal_703_scenarios.parquet').rename(columns={'project_id':'site_id','area_type':'land_case','capacity_mw':'legacy_capacity_mw'})
    ref=d[(d.kind=='coal')&(d.connection=='new_connection')&d.land_case.isin(['net_yard','gross_plus_ash'])]
    cross=ref.merge(legacy[['site_id','land_case','alpha','supply_c','mode','legacy_capacity_mw']],on=['site_id','land_case','alpha','supply_c','mode'],validate='many_to_one')
    cross['capacity_change_mw']=cross.it_capacity_mw-cross.legacy_capacity_mw
    cross[['site_id','land_case','mode','alpha','supply_c','slope_deg','legacy_capacity_mw','it_capacity_mw','capacity_change_mw','geometry_grade','terrain_status']].to_parquet(RUN/'results/legacy_to_audited_coal_site_changes.parquet',index=False)
    counts=cross.groupby(['land_case','mode','alpha','supply_c','slope_deg'],as_index=False).agg(legacy_capacity_mw=('legacy_capacity_mw','sum'),audited_capacity_mw=('it_capacity_mw','sum'));counts['change_pct']=100*(counts.audited_capacity_mw/counts.legacy_capacity_mw-1);counts.to_csv(RUN/'results/legacy_to_audited_coal_summary.csv',index=False)
    # Invariants and matched-cost decomposition.
    checks={'rows':len(d),'coal_rows':int((d.kind=='coal').sum()),'mine_rows':int((d.kind=='mine').sum()),'scenario_combinations':d[['alpha','supply_c','slope_deg']].drop_duplicates().shape[0]}
    assert checks['coal_rows']==506160 and checks['mine_rows']==132480
    assert not d.duplicated(['site_id',*KEYS]).any()
    pos=d[d.positive];assert (pos.physical_green_share+1e-8>=pos.alpha).all();assert (pos.physical_grid_peak_mw<=60+1e-6).all();assert (pos.used_land_ha<=pos.area_yard_ha+pos.area_ash_ha+1e-6).all()
    physical_foot=pos.used_land_ha-pos.physical_pv_mwp/.5
    assert (physical_foot<=pos.area_yard_ha+1e-6).all()
    cost_foot=physical_foot+pos.it_capacity_mw*.01*(pos.cost_h_at_physical-pos.physical_h)
    assert (cost_foot<=pos.area_yard_ha+1e-6).all()
    assert (pos.cost_land_at_physical_ha<=pos.area_yard_ha+pos.area_ash_ha+1e-6).all()
    mincost_foot=pos.mincost_scale_mw*(physical_foot/pos.it_capacity_mw+.01*(pos.mincost_h-pos.physical_h))
    mincost_land=mincost_foot+pos.mincost_scale_mw*pos.mincost_ratio/.5
    assert (mincost_foot<=pos.area_yard_ha+1e-6).all()
    assert (mincost_land<=pos.area_yard_ha+pos.area_ash_ha+1e-6).all()
    assert np.isfinite(pos[['site_lcoc_at_physical','mincost_lcoc','greenfield_lcoc_base']].to_numpy()).all()
    checks['non_pv_facilities_within_yard_all_scales']=True
    for key,direction in [('alpha',-1),('slope_deg',1)]:
        idx=['site_id']+[x for x in KEYS if x!=key];pv=d.pivot(index=idx,columns=key,values='it_capacity_mw');minimum=float((direction*np.diff(pv.to_numpy(),axis=1)).min());checks['monotonic_'+key+'_min_mw']=minimum;assert minimum>=-1e-6
    p=d.pivot(index=['site_id','kind','land_case','connection','alpha','supply_c','slope_deg'],columns='mode',values='it_capacity_mw');assert (p.flex48-p.fixed8>=-1e-6).all()
    coal=d[d.kind=='coal'];cp=coal.pivot(index=['site_id','land_case','mode','alpha','supply_c','slope_deg'],columns='connection',values='it_capacity_mw');assert (cp.new_connection-cp.reuse_connection).abs().max()<1e-8
    cc=coal.pivot(index=['site_id','land_case','mode','alpha','supply_c','slope_deg'],columns='connection',values='site_lcoc_at_physical');assert (cc.new_connection-cc.reuse_connection).dropna().min()>-1e-6
    fields=[x for x in d.columns if x.startswith('lcoc_')];err=(pos[fields].sum(axis=1)-pos.site_lcoc_at_physical).abs().max();checks['max_lcoc_component_error']=float(err);assert err<1e-7
    assert (pos.mincost_lcoc<=pos.site_lcoc_at_physical+1e-7).all();assert (d.mincost_scale_mw<=d.it_capacity_mw+1e-7).all()
    # Mine physical envelope must remain identical: only its access-cost basis changed.
    oldm=pd.read_parquet(JOINT/'results/global_site_scenarios.parquet');oldm=oldm[oldm.cohort=='clean'];oldm['site_id']='CHENG:'+oldm.cheng_site_id.astype(str)
    cmp=d[d.kind=='mine'].merge(oldm[['site_id','mode','alpha','supply_c','slope_deg','it_capacity_mw']],on=['site_id','mode','alpha','supply_c','slope_deg'],suffixes=('_new','_old'),validate='one_to_one');err=float((cmp.it_capacity_mw_new-cmp.it_capacity_mw_old).abs().max());assert err<1e-8;checks['mine_physical_reproduction_error_mw']=err
    checks['all_pass']=True;(RUN/'qa/scenario_checks.json').write_text(json.dumps(checks,indent=2));print('CHECKS',checks,flush=True)
    print('BASELINE COMMON ACCESS FLEX',s[(s.cohort=='common_access')&(s['mode']=='flex48')&(s.alpha==.7)&(s.supply_c==35)&(s.slope_deg==15)][['kind','land_case','connection','n_sites','physical_gw','econ_base_gw','mincost_competitive_gw','n10','n50','median_lcoc10']].to_string(index=False),flush=True)
if __name__=='__main__':main()
