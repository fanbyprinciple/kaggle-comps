import pandas as pd, numpy as np
import statsmodels.formula.api as smf
rng=np.random.default_rng(7)
D='data/nfl-big-data-bowl-2027/'
F=pd.read_parquet('work/ol_sets_h.parquet'); g=pd.read_csv(D+'games.csv')[['game_id','week']]; F=F.merge(g,on='game_id',how='left',suffixes=('','_g'))
cr=pd.read_csv(D+'combine_results.csv').set_index('nfl_id'); p=pd.read_csv(D+'players.csv').set_index('nfl_id')
F=F.dropna(subset=['dropback_duration'])
F['res']=smf.ols('peak_pressure_probability_allowed ~ dropback_duration + C(down) + yards_to_go + C(grp)',F).fit().resid
F=F.sort_values(['nfl_id','season','week','game_id','play_id']); F['k']=F.groupby('nfl_id').cumcount()
# ---- item 4: Combine drop drill from sustained onset, centred by draft year and side
ct=pd.read_parquet('work/ct.parquet')
o=ct[(ct.drill_name=='PASS_RUSH_DROP')&(ct.entity_type=='PLAYER')].sort_values(['event_id','time'])
rows=[]
for (eid,nid),d in o.groupby(['event_id','nfl_id']):
    x=d.x.values; y=d.y.values; s=d.s.values
    on=[i for i in range(len(s)-3) if (s[i:i+3]>1.0).all()]
    if not on: continue
    i=on[0]; j=i+6
    if j>=len(x): continue
    ax=np.array([x[-1]-x[0],y[-1]-y[0]]); ax/=np.linalg.norm(ax); lat=np.array([-ax[1],ax[0]])
    v=np.array([x[j]-x[i],y[j]-y[i]])
    rows.append(dict(nfl_id=nid,eid=eid,yr=d.draft_year.iloc[0],side=np.sign(y[-1]-y[0]),onset=i/10,depth=float(v@ax),width=abs(float(v@lat)),
                     depth0=float(np.array([x[6]-x[0],y[6]-y[0]])@ax)))
Dr=pd.DataFrame(rows)
for m in ['depth','width','depth0','onset']:
    Dr[m+'_c']=Dr[m]-Dr.groupby(['yr','side'])[m].transform('mean')
Dr['rep']=Dr.groupby('nfl_id').cumcount()
two=Dr[Dr.rep<2]
for m in ['depth_c','width_c','depth0_c','onset_c']:
    h=two.pivot_table(index='nfl_id',columns='rep',values=m).dropna(); r1=h[0].corr(h[1])
    need=np.ceil(.7*(1-r1)/(r1*.3)) if r1>0 else np.inf
    print(f'drill {m:9s} rep r={r1:.2f} (n={len(h)}) reps for .7: {need}')
# NFL single-snap reliability & game equivalence
def sb(r1,k): return k*r1/(1+(k-1)*r1)
# ---- items 2 & 3: fixed cohort race
tot=F.groupby('nfl_id').size(); coh=tot[tot>=225].index
T=pd.DataFrame(index=coh)
T['grp']=F.groupby('nfl_id').grp.first()
T['y']=F[F.k>=75].groupby('nfl_id').res.mean()
for N in [10,25,50,75]:
    T[f'obs{N}']=F[F.k<N].groupby('nfl_id').res.mean()
    T[f'dep{N}']=F[F.k<N].groupby('nfl_id').depth_6.mean()
T=T.join(p['draft_overall_pick']).join(cr[['combine_weight','arm_length','ten_yd_split','short_shuttle','three_cone']]).join(Dr.groupby('nfl_id').depth_c.mean().rename('drill_depth'))
T['drafted']=T.draft_overall_pick.notna()
T['pick_all']=T.draft_overall_pick.fillna(300)
num=[c for c in T.columns if c not in ('grp','drafted')]
for c in num: T[c]=T[c]-T.groupby('grp')[c].transform('mean')
print('cohort',len(T),'drafted',T.drafted.sum())
def r(a,b): m=a.notna()&b.notna(); return np.corrcoef(a[m],b[m])[0,1], m.sum()
def boot_diff(ca,sa,cb,sb_,B=4000,sub=None):
    d=T if sub is None else T[sub]; d=d[[ca,cb,'y']].dropna(); n=len(d); out=[]
    for _ in range(B):
        i=rng.integers(0,n,n); q=d.iloc[i]
        out.append(np.corrcoef(sa*q[ca],q.y)[0,1]-np.corrcoef(sb_*q[cb],q.y)[0,1])
    base=np.corrcoef(sa*d[ca],d.y)[0,1]-np.corrcoef(sb_*d[cb],d.y)[0,1]
    return base,*np.quantile(out,[.025,.975]),n
def boot_r(c,s,sub=None,B=4000):
    d=(T if sub is None else T[sub])[[c,'y']].dropna(); n=len(d)
    bs=[np.corrcoef(s*d[c].values[i],d.y.values[i])[0,1] for i in (rng.integers(0,n,n) for _ in range(B))]
    return np.corrcoef(s*d[c],d.y)[0,1],*np.quantile(bs,[.025,.975]),n
rows=[]
for name,c,s,sub in [('draft slot (drafted only)','draft_overall_pick',1,T.drafted),('draft slot (all, UDFA=300)','pick_all',1,None),
                     ('weight','combine_weight',-1,None),('10-yd split','ten_yd_split',1,None),('short shuttle','short_shuttle',1,None),
                     ('Combine drop depth (onset)','drill_depth',-1,None)]+[(f'NFL pressure first {N}',f'obs{N}',1,None) for N in [10,25,50,75]]+[(f'NFL set depth first {N}',f'dep{N}',-1,None) for N in [10,25,50,75]]:
    rows.append((name,*boot_r(c,s,sub)))
R=pd.DataFrame(rows,columns=['predictor','r','lo','hi','n']); print(R.round(2).to_string())
for N in [25,50,75]:
    b=boot_diff(f'obs{N}',1,'draft_overall_pick',1,sub=T.drafted); print(f'paired diff pressure{N} - draft slot (drafted): {b[0]:+.2f} [{b[1]:+.2f},{b[2]:+.2f}] n={b[3]}')
    b=boot_diff(f'obs{N}',1,'pick_all',1); print(f'paired diff pressure{N} - draft slot (all): {b[0]:+.2f} [{b[1]:+.2f},{b[2]:+.2f}] n={b[3]}')
# draft+pressure combined (does pressure add to draft?)
d=T[T.drafted].dropna(subset=['obs75','y'])
m1=smf.ols('y ~ draft_overall_pick',d).fit(); m2=smf.ols('y ~ draft_overall_pick + obs75',d).fit()
print(f'drafted n={len(d)}: R2 draft {m1.rsquared:.2f} -> +pressure75 {m2.rsquared:.2f}; obs75 t={m2.tvalues["obs75"]:.1f}, draft t={m2.tvalues["draft_overall_pick"]:.1f}')
# horizons robustness for set depth (player level vs later pressure)
for h in [5,6,7,10]:
    a=F[F.k<25].groupby('nfl_id')[f'depth_{h}'].mean().rename('d'); q=T[['grp','y']].join(a)
    q['d']=q.d-q.groupby('grp').d.transform('mean'); print(f'horizon {h/10}s: set depth first 25 vs later pressure r={-np.corrcoef(q.d,q.y)[0,1]:+.2f}')
pg=F.groupby(['nfl_id','game_id']).size(); print('snaps/game median',pg.median())
