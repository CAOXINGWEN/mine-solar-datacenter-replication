from solver_core import *
import pandas as pd,time,concurrent.futures,threading,psutil,argparse,os

def solve_grid(gid,records):
 t=time.time();dest=RUN/'results/chunks_v2';dest.mkdir(exist_ok=True)
 p=dest/f'{gid}.parquet'
 if p.exists():return gid,'cached',0
 out=[]
 for supply in CFG['supply_temperatures_c']:
  z=get_curves(gid,supply)
  for site in records:
   for slope in CFG['slope_degrees']:
    area=float(site[f'area_s{slope}_ha'])
    for alpha in CFG['alphas']:
     for mode in ['fixed8','flex48']:
      ans=solve_site(area,alpha,z,PROFILES[site['econ_region']],float(site['hv_corridor_km']),float(site['backbone_compute_km']),mode)
      ans.update(cheng_site_id=site['cheng_site_id'],country=site['country'],econ_region=site['econ_region'],cohort='mixed' if site['active_conflict_1km'] else 'clean',terrain_status=site['terrain_status'],area_ha=area,matched_grid_id=gid,slope_deg=slope,supply_c=supply,alpha=alpha,mode=mode)
      out.append(ans)
 df=pd.DataFrame(out);tmp=p.with_suffix('.tmp.parquet');df.to_parquet(tmp,index=False);tmp.replace(p)
 return gid,len(out),round(time.time()-t,2)

def memory_monitor(stop):
 peak=0;proc=psutil.Process();last=0
 while not stop.wait(2):
  rss=0
  for p in [proc]+proc.children(recursive=True):
   try:rss+=p.memory_info().rss
   except psutil.Error:pass
  peak=max(peak,rss);(RUN/'logs/memory.json').write_text(json.dumps({'parent_pid':os.getpid(),'rss_gib':rss/1024**3,'peak_tree_rss_gib':peak/1024**3,'worker_AS_limit_gib':12,'workers':3,'aggregate_AS_bound_gib':48,'user_limit_gb':80}))
  if rss>70*10**9:raise RuntimeError('Task RSS unexpectedly exceeded internal 70 GB guard')

def main():
 import pyarrow as pa;pa.set_cpu_count(1);pa.set_io_thread_count(1)
 df=pd.read_parquet(RUN/'inputs/mines_1523.parquet');stop=threading.Event();mon=threading.Thread(target=memory_monitor,args=(stop,),daemon=True);mon.start();t=time.time()
 groups=[(str(g),x.to_dict('records')) for g,x in df.groupby('matched_grid_id')]
 with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
  fs=[ex.submit(solve_grid,*g) for g in groups]
  for n,f in enumerate(concurrent.futures.as_completed(fs),1):
   result=f.result()
   if n%25==0 or n==len(fs):print('GLOBAL',n,'/',len(fs),result,'elapsed_s',round(time.time()-t,1),flush=True)
 paths=sorted((RUN/'results/chunks_v2').glob('*.parquet'));all_df=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
 assert len(all_df)==1523*60*2 and not all_df.duplicated(['cheng_site_id','slope_deg','supply_c','alpha','mode']).any()
 all_df.to_parquet(RUN/'results/global_site_scenarios.parquet',index=False);all_df.to_csv(RUN/'results/global_site_scenarios.csv.gz',index=False,compression='gzip')
 stop.set();mon.join();print('COMPLETE',len(all_df),'elapsed',time.time()-t,flush=True)
if __name__=='__main__':main()
