import pandas as pd, numpy as np
import statsmodels.formula.api as smf
D='data/nfl-big-data-bowl-2027/'
pp=pd.read_parquet('work/pp.parquet'); g=pd.read_csv(D+'games.csv'); p=pd.read_csv(D+'players.csv')
pp=pp.merge(g[['game_id','season_type','season']],on='game_id').merge(p[['nfl_id','nfl_position']],on='nfl_id')
ol=pp[pp.nfl_position.isin(['T','G','C'])&(pp.season_type=='REG')&pp.peak_pressure_probability_allowed.notna()&(pp.play_nullified_by_penalty!='Y')].copy()
print('OL pass-block snaps',len(ol),'players',ol.nfl_id.nunique())
# outcome reliability
ol['half']=ol.game_id%2
h=ol.groupby(['nfl_id','half']).peak_pressure_probability_allowed.agg(['mean','size']).unstack(); ok=(h['size']>=40).all(1)
r=h['mean'][ok].corr().iloc[0,1]; print(f'pressure prob split-half: n={ok.sum()} r={r:.2f} SB={2*r/(1+r):.2f}')
h=ol.groupby(['nfl_id','half']).pressure_allowed.agg(['mean','size']).unstack(); r=h['mean'][ok].corr().iloc[0,1]; print(f'pressure rate split-half r={r:.2f}')
keys=ol[['game_id','play_id','nfl_id','play_direction','lined_up_position']]
rows=[]
for yr in (2023,2024,2025):
    gt=pd.read_parquet(f'work/gt_{yr}.parquet',columns=['game_id','play_id','nfl_id','time','x','y','s','a','o','event'])
    gt=gt.merge(keys,on=['game_id','play_id','nfl_id']).sort_values(['game_id','play_id','nfl_id','time'])
    for (gi,pi,ni),d in gt.groupby(['game_id','play_id','nfl_id'],sort=False):
        ev=d.event.values; sn=np.flatnonzero(ev=='ball_snap')
        if not len(sn) or sn[0]+15>len(d): continue
        seg=d.iloc[sn[0]:sn[0]+16]; x=seg.x.values; y=seg.y.values; s=seg.s.values
        sign=-1 if seg.play_direction.iloc[0]=='right' else 1   # backward = away from LOS
        back=(x-x[0])*sign
        lat=np.abs(y-y[0])
        mv=np.flatnonzero(s>0.5)
        rows.append(dict(game_id=gi,play_id=pi,nfl_id=ni,
            set_depth_10=back[10], set_lat_10=lat[10], set_dist_10=np.hypot(back[10],lat[10]),
            peak_s_15=s.max(), onset=(mv[0]/10 if len(mv) else np.nan), peak_a_10=seg.a.values[:11].max()))
    print(yr,len(rows),flush=True)
F=pd.DataFrame(rows).merge(ol,on=['game_id','play_id','nfl_id'])
F.to_parquet('work/ol_game_sets.parquet',index=False)
F['half']=F.game_id%2
for m in ['set_depth_10','set_lat_10','set_dist_10','peak_s_15','onset','peak_a_10']:
    F[m+'_adj']=F[m]-F.groupby('lined_up_position')[m].transform('mean')
    h=F.groupby(['nfl_id','half'])[m+'_adj'].agg(['mean','size']).unstack(); ok=(h['size']>=40).all(1)
    r=h['mean'][ok].corr().iloc[0,1]
    pl=F.groupby('nfl_id')[[m+'_adj','peak_pressure_probability_allowed']].mean()
    print(f'{m:14s} n={ok.sum()} split-half r={r:.2f} SB={2*r/(1+r):.2f} | corr with player pressure prob {pl.corr().iloc[0,1]:+.2f}')
