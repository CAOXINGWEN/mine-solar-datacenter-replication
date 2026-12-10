"""Render independent diagnostic plots from the numeric source data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
OUT.mkdir(exist_ok=True)
figures=OUT/'plots'
figures.mkdir(exist_ok=True)
def export(fig,name):
    fig.tight_layout()
    fig.savefig(figures/f'{name}.png',dpi=200)
    plt.close(fig)
def main():
    mines=pd.read_parquet(ROOT/'models/mine/inputs/mines_1523.parquet').merge(
        pd.read_parquet(ROOT/'data/screening/global_inventory.parquet',columns=['cheng_site_id','rep_lon','rep_lat']),
        on='cheng_site_id',validate='one_to_one')
    fig,ax=plt.subplots(figsize=(8,4))
    for flag,color,name in [(True,'#c47a35','Mixed'),(False,'#14655b','No active conflict')]:
        d=mines[mines.active_conflict_1km==flag]
        ax.scatter(d.rep_lon,d.rep_lat,s=7,c=color,alpha=.5,label=name,linewidths=0)
    ax.set(xlim=(-180,180),ylim=(-65,83),xlabel='Longitude (degrees)',ylabel='Latitude (degrees)')
    ax.legend();export(fig,'mine_locations')
    data=pd.read_csv(ROOT/'reference/experiment_summary_60.csv')
    fig,ax=plt.subplots()
    for deg,g in data[data.supply_c.eq(35)].groupby('slope_deg'):
        g=g.sort_values('alpha')
        ax.plot(g.alpha*100,g.fixed8_physical_gw,label=f'{deg}°, 8 h')
        ax.plot(g.alpha*100,g.flex48_physical_gw,ls='--',color=ax.lines[-1].get_color(),label=f'{deg}°, variable')
    ax.set(xlabel='On-site supply target (%)',ylabel='IT capacity (GW)');ax.legend(ncol=2);export(fig,'power_land')
    data=pd.read_csv(ROOT/'reference/thermal_alpha_transition_336.csv')
    fig,ax=plt.subplots()
    for code,g in data[data.supply_c.eq(35)].groupby('site_code'):
        ax.plot(g.alpha*100,g.delta_m2_m1,label=code)
    ax.axhline(0,color='0.5',lw=.8);ax.set(xlabel='On-site supply target (%)',ylabel='Lake minus dry cost (USD / MWh IT)')
    ax.legend();export(fig,'thermal_threshold')
    from impacts import main as impacts
    impacts()
    costs=pd.read_csv(OUT/'interconnection_by_site.csv')
    fig,ax=plt.subplots()
    for col,label in [('base','Base'),('queue_eligible_only','Eligible connections'),('fixed_om_plus20pct','Fixed O&M +20%')]:
        x=np.sort(costs[col].dropna())
        ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=label)
    ax.set(xlabel='Mine minus greenfield cost (USD / MWh IT)',ylabel='Cumulative fraction of sites')
    ax.legend();export(fig,'economic_comparison')
    import json
    values=json.loads((OUT/'impacts.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(8,3.8))
    for ax,key,unit in zip(axes,['land_km2','annual_net_25yr_mt'],['Land (km²)','25-year mean net CO₂e (Mt / yr)']):
        names=['physical','competitive','competitive_same60']
        ax.bar(range(len(names)),[values[n][key] for n in names],color=['#305c82','#14655b','#c47a35'])
        ax.set_xticks(range(3),['Physical','Economic','Economic\n≤60 MW'])
        ax.set_ylabel(unit)
    export(fig,'land_carbon')
if __name__=='__main__':main()
