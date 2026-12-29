import pandas as pd, numpy as np
import statsmodels.formula.api as smf
rng=np.random.default_rng(0)
D='data/nfl-big-data-bowl-2027/'
F=pd.read_parquet('work/ol_sets_h.parquet'); g=pd.read_csv(D+'games.csv')[['game_id','week']]; F=F.merge(g,on='game_id',how='left',suffixes=('','_g'))
cr=pd.read_csv(D+'combine_results.csv').set_index('nfl_id'); p=pd.read_csv(D+'players.csv').set_index('nfl_id')
F=F.dropna(subset=['dropback_duration'])
F['res']=smf.ols('peak_pressure_probability_allowed ~ dropback_duration + C(down) + yards_to_go + C(grp)',F).fit().resid
F=F.sort_values(['nfl_id','season','week','game_id','play_id']); F['k']=F.groupby('nfl_id').cumcount()
# (a) directional combine drill depth/width at 0.6 s, same definition as game
ct=pd.read_parquet('work/ct.parquet')
o=ct[(ct.drill_name=='PASS_RUSH_DROP')&(ct.entity_type=='PLAYER')].sort_values(['event_id','time'])
rows=[]
for (eid,nid),d in o.groupby(['event_id','nfl_id']):
    x=d.x.values; y=d.y.values
    if len(x)<12: continue
    ax=np.array([x[-1]-x[0],y[-1]-y[0]]); ax/=np.linalg.norm(ax); lat=np.array([-ax[1],ax[0]])
    v=np.array([x[6]-x[0],y[6]-y[0]])
    rows.append(dict(nfl_id=nid,eid=eid,drill_depth=float(v@ax),drill_width=abs(float(v@lat))))
Dr=pd.DataFrame(rows); Dr['k']=Dr.groupby('nfl_id').cumcount()
for m in ['drill_depth','drill_width']:
    h=Dr.pivot_table(index='nfl_id',columns='k',values=m).dropna(subset=[0,1]); print(f'{m} rep1 vs rep2 r={h[0].corr(h[1]):.2f} n={len(h)}')
Dp=Dr.groupby('nfl_id')[['drill_depth','drill_width']].mean()
Gp=F.groupby('nfl_id').agg(n=('res','size'),grp=('grp','first'),gdepth=('depth_6','mean'),gwidth=('width_6','mean'),pres=('res','mean'))
Gp=Gp[Gp.n>=80].join(Dp,how='inner')
for c in ['gdepth','gwidth','drill_depth','drill_width','pres']: Gp[c]=Gp[c]-Gp.groupby('grp')[c].transform('mean')
def boot(a,b,B=2000):
    a=np.asarray(a);b=np.asarray(b); r=np.corrcoef(a,b)[0,1]; bs=[]
    for _ in range(B):
        i=rng.integers(0,len(a),len(a)); bs.append(np.corrcoef(a[i],b[i])[0,1])
    return r,np.quantile(bs,.025),np.quantile(bs,.975)
print('n',len(Gp))
for a,b in [('drill_depth','gdepth'),('drill_width','gwidth'),('drill_depth','pres'),('gdepth','pres'),('gwidth','pres')]:
    r,l,h=boot(Gp[a],Gp[b]); print(f'{a:12s} vs {b:7s} r={r:+.2f} [{l:+.2f},{h:+.2f}]')
# (b) race with bootstrap CIs
tot=F.groupby('nfl_id').size(); out=[]
for N in [0,10,25,50,75,100,150,200]:
    ids=tot[tot>=N+150].index; rows=[]
    for nid in ids:
        d=F[F.nfl_id==nid]; f=d[d.k<N]; r=d[d.k>=N]
        rows.append(dict(nfl_id=nid,y=r.res.mean(),obs=f.res.mean() if N else np.nan,depth=f.depth_6.mean() if N else np.nan,grp=d.grp.iloc[0]))
    T=pd.DataFrame(rows).set_index('nfl_id').join(p['draft_overall_pick'].fillna(300)).join(Dp)
    for c in ['obs','depth','draft_overall_pick','drill_depth','y']: T[c]=T[c]-T.groupby('grp')[c].transform('mean')
    for name,c,sgn in [('draft slot','draft_overall_pick',1),('Combine drop-drill depth','drill_depth',-1),('NFL set depth, first N','depth',-1),('NFL pressure, first N','obs',1)]:
        t=T[[c,'y']].dropna()
        if len(t)<15: continue
        r,l,h=boot(sgn*t[c],t.y); out.append(dict(N=N,n=len(t),predictor=name,r=r,lo=l,hi=h))
R=pd.DataFrame(out); R.to_csv('work/race_ci.csv',index=False); print(R.round(2).to_string())
# (c) reliability vs snaps (Spearman-Brown from a 100-snap split)
for m in ['depth_6','width_6','res']:
    rs=[]
    for n in [10,25,50,100]:
        vals=[]
        for nid,d in F.groupby('nfl_id'):
            if len(d)<2*n: continue
            idx=rng.permutation(len(d))
            vals.append((d[m].values[idx[:n]].mean(), d[m].values[idx[n:2*n]].mean(), d.grp.iloc[0]))
        V=pd.DataFrame(vals,columns=['a','b','grp']); V[['a','b']]=V[['a','b']]-V.groupby('grp')[['a','b']].transform('mean')
        rs.append(f'n={n}:{V.a.corr(V.b):.2f}({len(V)})')
    print(m,' '.join(rs))
