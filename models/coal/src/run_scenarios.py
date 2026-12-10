from coal_solver import *
import pandas as pd,concurrent.futures,time,threading,psutil,json

def worker(gid,coal,mines):
    dest=RUN/'results/chunks';dest.mkdir(exist_ok=True);p=dest/f'{gid}.parquet'
    if p.exists():return gid,'cached'
    rows=[]
    for temp in CFG['supply_temperatures_c']:
        z=old.get_curves(gid,temp)
        for mode in ['fixed8','flex48']:
            for s in coal:
                for slope in [5,10,15]:
                    gross=float(s[f'yard_s{slope}_ha']);ash=float(s[f'ash_s{slope}_ha'])
                    for landcase,yard,extra in [('net_yard',.65*gross,0.),('net_yard_plus_ash',.65*gross,ash),('gross_plus_ash',gross,ash)]:
                        evidence=bool(s['yard_terrain_verified'] and (landcase=='net_yard' or s['all_ash_terrain_verified']))
                        for alpha in CFG['alphas']:
                            for connection in ['new_connection','reuse_connection']:
                                ans=solve(yard,extra,alpha,z,PROFILES[s['econ_region']],s['common_substation_km'],s['common_network_km'],mode,'coal',connection)
                                ans.update(site_id=s['project_id'],kind='coal',country=s['country'],econ_region=s['econ_region'],mode=mode,land_case=landcase,connection=connection,alpha=alpha,supply_c=temp,slope_deg=slope,geometry_grade=s['geometry_grade'],terrain_status=s['terrain_status'],boundary_dem_evidence=evidence,common_access_gate=s['common_access_gate'],matched_grid_id=gid)
                                rows.append(ans)
            for s in mines:
                for slope in [5,10,15]:
                    for alpha in CFG['alphas']:
                        ans=solve(s[f'area_s{slope}_ha'],0.,alpha,z,PROFILES[s['econ_region']],s['common_substation_km'],s['common_network_km'],mode,'mine','new_connection')
                        ans.update(site_id='CHENG:'+str(s['cheng_site_id']),kind='mine',country=s['country'],econ_region=s['econ_region'],mode=mode,land_case='mine_land',connection='new_connection',alpha=alpha,supply_c=temp,slope_deg=slope,geometry_grade='mine_frozen_30m',terrain_status=s['terrain_status'],boundary_dem_evidence=s['terrain_status']=='ok',common_access_gate=s['common_access_gate'],matched_grid_id=gid)
                        rows.append(ans)
    d=pd.DataFrame(rows);tmp=p.with_suffix('.tmp.parquet');d.to_parquet(tmp,index=False);tmp.replace(p);return gid,len(d)

def monitor(stop):
    peak=0.;p=psutil.Process()
    while not stop.wait(2):
        total=0
        for q in [p]+p.children(recursive=True):
            try:total+=q.memory_info().rss
            except psutil.Error:pass
        peak=max(peak,total/1024**3)
        (RUN/'logs/memory.json').write_text(json.dumps({'peak_tree_rss_gib':peak,'rss_gib':total/1024**3,'workers':3,'per_process_address_limit_gib':12,'aggregate_configured_address_limit_gib':48,'user_limit_gb':80}))

def main():
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    start=time.time();coal=pd.read_parquet(RUN/'inputs/coal_terrain_access.parquet');mines=pd.read_parquet(RUN/'inputs/mine_common_access.parquet');gids=sorted(set(coal.matched_grid_id)|set(mines.matched_grid_id));stop=threading.Event();mon=threading.Thread(target=monitor,args=(stop,),daemon=True);mon.start()
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        fs=[ex.submit(worker,g,coal[coal.matched_grid_id==g].to_dict('records'),mines[mines.matched_grid_id==g].to_dict('records')) for g in gids]
        for n,f in enumerate(concurrent.futures.as_completed(fs),1):
            out=f.result()
            if n%20==0 or n==len(fs):print('SCENARIOS',n,'/',len(fs),out,'elapsed',round(time.time()-start,1),flush=True)
    d=pd.concat([pd.read_parquet(p) for p in sorted((RUN/'results/chunks').glob('*.parquet'))],ignore_index=True)
    assert len(d)==703*60*2*3*2+1104*60*2
    d.to_parquet(RUN/'results/coal_mine_joint60_site_results.parquet',index=False);d.to_csv(RUN/'results/coal_mine_joint60_site_results.csv.gz',index=False,compression='gzip')
    stop.set();mon.join();print('COMPLETE',len(d),'elapsed',time.time()-start,flush=True)
if __name__=='__main__':main()
