import pandas as pd, numpy as np
import statsmodels.formula.api as smf
D='data/nfl-big-data-bowl-2027/'
pp=pd.read_parquet('work/pp.parquet'); g=pd.read_csv(D+'games.csv'); p=pd.read_csv(D+'players.csv')
pp=pp.merge(g[['game_id','season_type','season']],on='game_id').merge(p[['nfl_id','nfl_position','draft_overall_pick']],on='nfl_id')
ol=pp[pp.nfl_position.isin(['T','G','C'])&(pp.season_type=='REG')&pp.peak_pressure_probability_allowed.notna()&(pp.play_nullified_by_penalty!='Y')].copy()
ol['screen']=ol.play_description.str.contains('screen',case=False,na=False)|(ol.pass_length<0)
keys=ol[['game_id','play_id','nfl_id','play_direction']]
H=[5,6,7,10]; rows=[]
for yr in (2023,2024,2025):
    gt=pd.read_parquet(f'work/gt_{yr}.parquet',columns=['game_id','play_id','nfl_id','time','x','y','event'])
    gt=gt.merge(keys,on=['game_id','play_id','nfl_id']).sort_values(['game_id','play_id','nfl_id','time'])
    for (gi,pi,ni),d in gt.groupby(['game_id','play_id','nfl_id'],sort=False):
        ev=d.event.values; sn=np.flatnonzero(ev=='ball_snap')
        if not len(sn) or sn[0]+10>=len(d): continue
        x=d.x.values[sn[0]:]; y=d.y.values[sn[0]:]
        sign=-1 if d.play_direction.iloc[0]=='right' else 1
        r=dict(game_id=gi,play_id=pi,nfl_id=ni,pa=bool((ev=='play_action').any()))
        for h in H:
            r[f'depth_{h}']=(x[h]-x[0])*sign; r[f'width_{h}']=abs(y[h]-y[0])
        rows.append(r)
F=pd.DataFrame(rows).merge(ol,on=['game_id','play_id','nfl_id'])
F=F[~F.pa & ~F.screen].copy()
F['grp']=np.where(F.lined_up_position.isin(['T']),'T',np.where(F.lined_up_position.isin(['G','C']),'INT','OTHER'))
F=F[F.grp!='OTHER']
F.to_parquet('work/ol_sets_h.parquet',index=False)
print('snaps',len(F),'players',F.nfl_id.nunique(), F.grp.value_counts().to_dict())
# snap-level model: pressure ~ set metrics + controls + team FE, by group
for grp in ['T','INT']:
    d=F[F.grp==grp].copy()
    for h in H:
        for m in ['depth','width']:
            d[f'{m}_{h}z']=(d[f'{m}_{h}']-d[f'{m}_{h}'].mean())/d[f'{m}_{h}'].std()
    out=[]
    for h in H:
        f=f'peak_pressure_probability_allowed ~ depth_{h}z + width_{h}z + dropback_duration + C(down) + yards_to_go + C(team_abbr) + C(season)'
        m=smf.ols(f,d.dropna(subset=['dropback_duration'])).fit(cov_type='cluster',cov_kwds={'groups':d.dropna(subset=['dropback_duration'])['nfl_id']})
        out.append(f"h={h/10:.1f}s depth {m.params[f'depth_{h}z']:+.4f} (t {m.tvalues[f'depth_{h}z']:+.1f})  width {m.params[f'width_{h}z']:+.4f} (t {m.tvalues[f'width_{h}z']:+.1f})")
    print(f'== {grp} snap-level ({len(d)} snaps, {d.nfl_id.nunique()} players), clustered by player'); print('\n'.join(out))
# player-level out-of-sample: odd-game set shape -> even-game pressure (residualised for context)
F['res']=smf.ols('peak_pressure_probability_allowed ~ dropback_duration + C(down) + yards_to_go + C(team_abbr) + C(season) + C(grp)',F.dropna(subset=['dropback_duration'])).fit().resid
F['half']=F.game_id%2
for grp in ['T','INT']:
    d=F[F.grp==grp]
    for h in [6,10]:
        a=d.groupby(['nfl_id','half']).agg(n=('res','size'),res=('res','mean'),depth=(f'depth_{h}','mean'),width=(f'width_{h}','mean')).unstack()
        a=a[(a['n']>=30).all(1)]
        r1=np.corrcoef(a['depth'][0],a['res'][1])[0,1]; r2=np.corrcoef(a['depth'][1],a['res'][0])[0,1]
        w1=np.corrcoef(a['width'][0],a['res'][1])[0,1]; w2=np.corrcoef(a['width'][1],a['res'][0])[0,1]
        print(f'{grp} h={h/10}s n={len(a)}  depth(odd)->pressure(even) {r1:+.2f}, reverse {r2:+.2f} | width {w1:+.2f}, {w2:+.2f}')
