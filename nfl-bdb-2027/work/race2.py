import pandas as pd, numpy as np
import statsmodels.formula.api as smf
D='data/nfl-big-data-bowl-2027/'
F=pd.read_parquet('work/ol_sets_h.parquet')
g=pd.read_csv(D+'games.csv')[['game_id','week']]; F=F.merge(g,on='game_id',how='left',suffixes=('','_g'))
cr=pd.read_csv(D+'combine_results.csv').set_index('nfl_id'); p=pd.read_csv(D+'players.csv').set_index('nfl_id')
F=F.dropna(subset=['dropback_duration'])
F['res']=smf.ols('peak_pressure_probability_allowed ~ dropback_duration + C(down) + yards_to_go + C(grp)',F).fit().resid
F=F.sort_values(['nfl_id','season','week','game_id','play_id']); F['k']=F.groupby('nfl_id').cumcount()
tot=F.groupby('nfl_id').size()
ol=pd.read_csv('work/ol_player_table.csv',index_col=0)
comb=cr[['combine_weight','arm_length','ten_yd_split','forty','short_shuttle','three_cone']].join(p['draft_overall_pick']).join(ol[['cmb_path_1s_z','cmb_peak_a_1s_z']])
HOLD=150
for N in [0,25,50,100,150,200,300]:
    ids=tot[tot>=N+HOLD].index; rows=[]
    for nid in ids:
        d=F[F.nfl_id==nid]; f=d[d.k<N]; r=d[d.k>=N]
        rows.append(dict(nfl_id=nid,y=r.res.mean(),obs=f.res.mean() if N else np.nan,depth=f.depth_6.mean() if N else np.nan,width=f.width_6.mean() if N else np.nan,grp=d.grp.iloc[0]))
    T=pd.DataFrame(rows).set_index('nfl_id').join(comb)
    # within position-group centring
    for c in ['obs','depth','width','draft_overall_pick','short_shuttle','cmb_path_1s_z','cmb_peak_a_1s_z','combine_weight']:
        T[c]=T[c]-T.groupby('grp')[c].transform('mean')
    cs={c:T[[c,'y']].dropna().corr().iloc[0,1] for c in ['draft_overall_pick','combine_weight','short_shuttle','cmb_path_1s_z','cmb_peak_a_1s_z','obs','depth','width']}
    print(f'N={N:3d} n={len(T)} '+' '.join(f'{k[:10]}={v:+.2f}' for k,v in cs.items()))
