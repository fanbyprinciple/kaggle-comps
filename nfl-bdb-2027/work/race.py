import pandas as pd, numpy as np
import statsmodels.formula.api as smf
from sklearn.linear_model import RidgeCV
D='data/nfl-big-data-bowl-2027/'
F=pd.read_parquet('work/ol_sets_h.parquet')
g=pd.read_csv(D+'games.csv')[['game_id','week']]; F=F.merge(g,on='game_id',how='left',suffixes=('','_g'))
cr=pd.read_csv(D+'combine_results.csv').set_index('nfl_id'); p=pd.read_csv(D+'players.csv').set_index('nfl_id')
F=F.dropna(subset=['dropback_duration'])
F['res']=smf.ols('peak_pressure_probability_allowed ~ dropback_duration + C(down) + yards_to_go + C(team_abbr) + C(season) + C(grp)',F).fit().resid
F=F.sort_values(['nfl_id','season','week','game_id','play_id'])
F['k']=F.groupby('nfl_id').cumcount()
tot=F.groupby('nfl_id').size()
# combine package: draft slot, size, official times, combine-tracking drill metrics
ol=pd.read_csv('work/ol_player_table.csv',index_col=0)
comb=cr[['combine_weight','arm_length','ten_yd_split','forty','short_shuttle','three_cone']].join(p['draft_overall_pick'].fillna(300))
comb=comb.join(ol[['cmb_dist_1s_z','cmb_path_1s_z','cmb_peak_s_1s_z','cmb_peak_a_1s_z']])
HOLD=150
res=[]
for N in [0,25,50,100,150,200,300]:
    ids=tot[tot>=N+HOLD].index
    rows=[]
    for nid in ids:
        d=F[F.nfl_id==nid]; first=d[d.k<N]; rest=d[d.k>=N]
        rows.append(dict(nfl_id=nid,y=rest.res.mean(),
                         depth=first.depth_6.mean() if N else np.nan, width=first.width_6.mean() if N else np.nan,
                         obs=first.res.mean() if N else np.nan, grp=d.grp.iloc[0]))
    T=pd.DataFrame(rows).set_index('nfl_id').join(comb)
    T['tackle']=(T.grp=='T').astype(int)
    def loo(cols):
        X=T[cols].copy(); X=X.fillna(X.median()); yv=T.y.values; pred=np.zeros(len(T))
        for i in range(len(T)):
            m=np.ones(len(T),bool); m[i]=False
            mu,sd=X[m].mean(),X[m].std().replace(0,1)
            r=RidgeCV(alphas=np.logspace(-2,3,20)).fit(((X[m]-mu)/sd).values,yv[m])
            pred[i]=r.predict(((X.iloc[[i]]-mu)/sd).values)[0]
        return np.corrcoef(pred,yv)[0,1]
    C_ALL=['draft_overall_pick','combine_weight','arm_length','ten_yd_split','forty','short_shuttle','three_cone','tackle']
    C_TRK=['cmb_dist_1s_z','cmb_path_1s_z','cmb_peak_s_1s_z','cmb_peak_a_1s_z','tackle']
    out=dict(N=N,players=len(T),combine_trk=loo(C_TRK),combine_all=loo(C_ALL+C_TRK[:-1]))
    if N:
        out.update(game_shape=loo(['depth','width','tackle']),game_obs=loo(['obs','tackle']),game_all=loo(['depth','width','obs','tackle']),
                   both=loo(C_ALL+['depth','width','obs']))
    res.append(out); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in out.items()},flush=True)
pd.DataFrame(res).to_csv('work/race.csv',index=False)
