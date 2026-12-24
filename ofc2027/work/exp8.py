from harness import *
import pickle
import patch as PM
fine={}
for n in splits:
    fine[n]=PM.patches(n,step_cols=5,n_steps=16,bw=5)[2]
Xf=np.concatenate([fine[n] for n in splits])   # 16 steps x 80 bands (5m from 450)
pickle.dump(Xf,open('fine.pkl','wb'))
B=np.arange(450,850,5)
def zfit(x,f):
    m=x[f].mean(0); s=x[f].std(0)+1e-6; return np.clip((x-m)/s,-4,4)
def fine_lr(C,half=6,steps=12,diff=True):
    def fn(f,v):
        _,loc,_=locate(data,y,f); centre=edges[loc]+5
        k=np.searchsorted(B,centre); sl=slice(max(k-half,0),k+half)
        x=Xf[:,:steps,sl]
        x=x-np.median(Xf[:,:steps,:],2,keepdims=True)
        feats=[x.reshape(len(x),-1)]
        if diff: feats.append(np.diff(x,axis=1).reshape(len(x),-1))
        z=zfit(np.hstack(feats),f)
        return LogisticRegression(C=C,max_iter=3000).fit(z[f],y[f]).decision_function(z[v])
    return fn
def base_das(f,v):
    _,loc,_=locate(data,y,f); return das_score(data,y,f,v,loc)
def blend(fns,ws):
    def fn(f,v):
        allr=np.arange(len(times)); out=0
        for g,w in zip(fns,ws):
            s=g(f,allr); out=out+w*(s-s[f].mean())/s[f].std()
        return out[v]
    return fn
run(base_das,True,'base')
for C in [3e-4,1e-3,3e-3]:
    for h in [4,8]:
        run(fine_lr(C,h),True,f'fine C{C} h{h}')
run(blend([base_das,fine_lr(1e-3,8)],[0.5,0.5]),True,'base+fine')
