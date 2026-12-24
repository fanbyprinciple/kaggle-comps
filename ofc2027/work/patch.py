import pickle,numpy as np,pandas as pd
from pathlib import Path
SECOND=10**6
D=pickle.load(open('das_native.pkl','rb'))
ROOT=Path('../data/Competition_Data')
def patches(name,step_cols=10,n_steps=40,bw=10,bg=(15,60),feat='rms'):
    d=D[name]; q=pd.read_csv(ROOT/name/'query_index.csv').sort_values('query_time_us'); t=q.query_time_us.values
    a=d['rms'] if feat=='rms' else np.log(np.abs(np.angle(np.exp(1j*np.diff(d['ph'],axis=0,prepend=d['ph'][:1]))))+1e-4)
    B=np.arange(450,850,bw); bi=np.digitize(d['dist'],B)-1
    ab=np.stack([np.nanmean(a[:,bi==k],1) for k in range(len(B))],1)
    c=np.vstack([np.zeros((1,ab.shape[1])),np.cumsum(ab,0)])
    R=d['R']; hi=np.searchsorted(R,t,'right')
    # causality check: every used column right edge <= t
    assert np.all(R[hi-1]<=t)
    st=hi[:,None]-np.arange(n_steps+1)*step_cols  # boundaries
    st=np.maximum(st,0)
    P=(c[st[:,:-1]]-c[st[:,1:]])/step_cols    # (Q, n_steps, bands) most recent first
    # background: median of 1 s means from bg window
    b0=hi[:,None]-np.arange(bg[0],bg[1])*20
    b0=np.maximum(b0,20)
    bgm=np.median((c[b0]-c[b0-20])/20,axis=1)
    return q.query_id.values, t, P-bgm[:,None,:]
if __name__=='__main__':
    out={}
    for n in ['train','public_test','private_test']:
        out[n]=patches(n); print(n,out[n][2].shape)
    pickle.dump(out,open('patch.pkl','wb'))
