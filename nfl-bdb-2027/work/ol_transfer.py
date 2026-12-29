import pandas as pd, numpy as np
ct=pd.read_parquet('work/ct.parquet'); D='data/nfl-big-data-bowl-2027/'
cr=pd.read_csv(D+'combine_results.csv').set_index('nfl_id'); p=pd.read_csv(D+'players.csv').set_index('nfl_id')
o=ct[(ct.drill_type=='SKILL_DRILLS_OL')&(ct.entity_type=='PLAYER')].sort_values(['event_id','time'])
rows=[]
for (eid,dn,nid),d in o.groupby(['event_id','drill_name','nfl_id']):
    s=d.s.values; x=d.x.values; y=d.y.values
    mv=np.flatnonzero(s>0.5)
    if not len(mv) or mv[0]+10>=len(s): continue
    i=mv[0]; j=i+10
    rows.append(dict(nfl_id=nid,drill=dn,eid=eid,dist_1s=np.hypot(x[j]-x[i],y[j]-y[i]),peak_s_1s=s[i:j+1].max(),peak_a_1s=d.a.values[i:j+1].max(),
                     path_1s=np.hypot(np.diff(x[i:j+1]),np.diff(y[i:j+1])).sum()))
C=pd.DataFrame(rows)
print(C.groupby('drill').agg(reps=('eid','size'),players=('nfl_id','nunique'),dist=('dist_1s','median')).round(2))
for m in ['dist_1s','path_1s','peak_s_1s','peak_a_1s']:
    C[m+'_z']=C.groupby('drill')[m].transform(lambda v:(v-v.mean())/v.std())
# reliability within PASS_RUSH_DROP (2 reps) and across drills
pr=C[C.drill=='PASS_RUSH_DROP'].copy(); pr['k']=pr.groupby('nfl_id').cumcount()
for m in ['dist_1s','path_1s','peak_s_1s','peak_a_1s']:
    h=pr.pivot_table(index='nfl_id',columns='k',values=m).dropna(subset=[0,1]); print(f'PASS_RUSH_DROP rep1 vs rep2 {m}: n={len(h)} r={h[0].corr(h[1]):.2f}')
C['k']=C.groupby('nfl_id').cumcount()%2
for m in ['path_1s_z','peak_s_1s_z','peak_a_1s_z']:
    h=C.groupby(['nfl_id','k'])[m].mean().unstack().dropna(); r=h.corr().iloc[0,1]; print(f'across drills {m}: n={len(h)} r={r:.2f} SB={2*r/(1+r):.2f}')
F=pd.read_parquet('work/ol_game_sets.parquet')
for m in ['set_dist_10','set_lat_10','set_depth_10','peak_s_15','peak_a_10']:
    F[m+'_adj']=F[m]-F.groupby('lined_up_position')[m].transform('mean')
F['pp_adj']=F.peak_pressure_probability_allowed-F.groupby('lined_up_position').peak_pressure_probability_allowed.transform('mean')
Gp=F.groupby('nfl_id').agg(n=('pp_adj','size'),**{c:(c,'mean') for c in ['set_dist_10_adj','set_lat_10_adj','set_depth_10_adj','peak_s_15_adj','peak_a_10_adj','pp_adj']})
Gp=Gp[Gp.n>=80]
Cp=C.groupby('nfl_id')[['dist_1s_z','path_1s_z','peak_s_1s_z','peak_a_1s_z']].mean().add_prefix('cmb_')
Cd=C[C.drill=='PASS_RUSH_DROP'].groupby('nfl_id')[['dist_1s','path_1s','peak_s_1s','peak_a_1s']].mean().add_prefix('drop_')
X=Gp.join(Cp,how='inner').join(Cd).join(cr[['ten_yd_split','forty','short_shuttle','three_cone','combine_weight','arm_length']]).join(p['draft_overall_pick'])
print('n players',len(X))
cols=['set_dist_10_adj','set_lat_10_adj','peak_s_15_adj','peak_a_10_adj','pp_adj']
print(X.corr(min_periods=25)[cols].drop(index=cols).round(2).to_string())
print(X[cols].corr().round(2))
X.to_csv('work/ol_player_table.csv')
