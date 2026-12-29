import pandas as pd, numpy as np, sys
sys.path.insert(0,'work'); from feat import break_metrics, stop_metrics
D='data/nfl-big-data-bowl-2027/'
pp=pd.read_parquet('work/pp.parquet'); g=pd.read_csv(D+'games.csv'); p=pd.read_csv(D+'players.csv')
pp=pp.merge(g[['game_id','season_type','week','season']],on='game_id').merge(p[['nfl_id','nfl_position']],on='nfl_id')
w=pp[(pp.nfl_position=='WR')&(pp.season_type=='REG')&pp.separation_at_pass_forward.notna()&(pp.play_nullified_by_penalty!='Y')]
w=w[w.route_ran.isin(['SLANT','IN','OUT','POST','CORNER','CROSS','HITCH','GO'])]
keys=w[['game_id','play_id','nfl_id']]
rows=[]
for yr in (2023,2024,2025):
    gt=pd.read_parquet(f'work/gt_{yr}.parquet',columns=['game_id','play_id','nfl_id','time','x','y','s','event'])
    gt=gt.merge(keys,on=['game_id','play_id','nfl_id'])
    gt=gt.sort_values(['game_id','play_id','nfl_id','time'])
    for (gi,pi,ni),d in gt.groupby(['game_id','play_id','nfl_id'],sort=False):
        ev=d.event.values
        sn=np.flatnonzero(ev=='ball_snap'); pf=np.flatnonzero(ev=='pass_forward')
        if not len(sn) or not len(pf) or pf[0]<=sn[0]+5: continue
        seg=d.iloc[sn[0]:sn[0]+41]
        r=dict(game_id=gi,play_id=pi,nfl_id=ni,route_s=len(seg)/10)
        b=break_metrics(seg.x.values,seg.y.values,seg.s.values)
        if b: r.update(b)
        st=stop_metrics(seg.s.values)
        if st: r.update(st)
        rows.append(r)
    print(yr,len(rows),flush=True)
G=pd.DataFrame(rows).merge(w,on=['game_id','play_id','nfl_id'])
G.to_parquet('work/wr_game_routes.parquet',index=False)
print(G.groupby('route_ran').agg(n=('nfl_id','size'),cut=('retention',lambda v:v.notna().mean()),ret=('retention','median'),brake=('brake_time','median')).round(2))
