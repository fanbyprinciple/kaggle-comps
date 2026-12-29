import pandas as pd, numpy as np, sys
sys.path.insert(0,'work'); from feat import break_metrics
import statsmodels.formula.api as smf
ct=pd.read_parquet('work/ct.parquet'); D='data/nfl-big-data-bowl-2027/'
cr=pd.read_csv(D+'combine_results.csv'); p=pd.read_csv(D+'players.csv')
CUT=['SLANT_ROUTE_LEFT','DAGGER_ROUTE_LEFT','SPEED_OUT_ROUTE_LEFT','POST_CORNER_ROUTE_RIGHT','POST_CORNER_ROUTE_LEFT','SLOT_STRIKE_ROUTE_LEFT','SLOT_SAIL_ROUTE_RIGHT','COMEBACK_ROUTE_RIGHT','CURL_ROUTE_RIGHT']
w=ct[(ct.drill_type=='SKILL_DRILLS_WR')&(ct.entity_type=='PLAYER')&ct.drill_name.isin(CUT)].sort_values(['event_id','time'])
rows=[]
for (eid,dn,nid),d in w.groupby(['event_id','drill_name','nfl_id']):
    b=break_metrics(d.x.values,d.y.values,d.s.values)
    if b: rows.append(dict(nfl_id=nid,drill=dn,event_id=eid,**b))
CB=pd.DataFrame(rows); print("combine reps with a cut", len(CB), "players", CB.nfl_id.nunique())
print(CB.groupby('drill')[['retention','reaccel','entry_speed']].median().round(2))
for m in ['retention','reaccel','entry_speed']:
    CB[m+'_z']=CB.groupby('drill')[m].transform(lambda v:(v-v.mean())/v.std())
# reliability across drills: odd/even drill split per player
CB['k']=CB.groupby('nfl_id').cumcount()%2
for m in ['retention_z','reaccel_z','entry_speed_z']:
    h=CB.groupby(['nfl_id','k'])[m].mean().unstack().dropna(); r=h.corr().iloc[0,1]; print(f'combine {m}: n={len(h)} split r={r:.2f} SB={2*r/(1+r):.2f}')
Cp=CB.groupby('nfl_id')[['retention_z','reaccel_z','entry_speed_z']].mean().add_prefix('cmb_')
# game side, player level, route adjusted
G=pd.read_parquet('work/wr_game_routes.parquet')
G=G[G.route_ran.isin(['SLANT','IN','OUT','POST','CORNER','CROSS'])]
for m in ['retention','reaccel','entry_speed']:
    G[m+'_z']=G.groupby('route_ran')[m].transform(lambda v:(v-v.mean())/v.std())
Gp=G.groupby('nfl_id').agg(gm_retention_z=('retention_z','mean'),gm_reaccel_z=('reaccel_z','mean'),gm_entry_speed_z=('entry_speed_z','mean'),n_cuts=('retention_z','count'))
# separation: player effect from mixed model over ALL routes with context
S=pd.read_parquet('work/wr_game_routes.parquet')
S=S.dropna(subset=['cushion']); S['man']=(S.team_coverage_man_zone=='MAN_COVERAGE').astype(int)
md=smf.mixedlm('separation_at_pass_forward ~ C(route_ran) + cushion + man + C(down) + route_s', S, groups=S['nfl_id']).fit()
re=pd.Series({k:v.iloc[0] for k,v in md.random_effects.items()},name='sep_effect')
print('separation player SD', np.sqrt(md.cov_re.iloc[0,0]).round(3), 'resid SD', np.sqrt(md.scale).round(3))
X=Cp.join(Gp,how='inner').join(re,how='inner').join(cr.set_index('nfl_id')[['forty','ten_yd_split','three_cone','short_shuttle','combine_weight']]).join(p.set_index('nfl_id')['draft_overall_pick'])
X=X[X.n_cuts>=15]
print('players with combine+game:',len(X))
print(X[['cmb_retention_z','cmb_reaccel_z','cmb_entry_speed_z','gm_retention_z','gm_reaccel_z','gm_entry_speed_z','sep_effect','forty','three_cone','short_shuttle']].corr(min_periods=20).round(2).iloc[:7].to_string())
X.to_csv('work/wr_player_table.csv')
