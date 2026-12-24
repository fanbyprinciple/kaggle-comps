from harness import *
exec(open('exp6.py').read().split("def base_das")[0].split("from harness import *")[1])
allrows=np.arange(len(times))
def causal_smooth(s_all,v,k,mode):
    out=[]
    for i in v:
        j=np.arange(i-k+1,i+1); j=j[(j>=0)&(np.abs(times[i]-times[j])<=k*SECOND)]
        w=s_all[j]
        out.append(w.max() if mode=='max' else (w*np.linspace(0.5,1,len(w))).sum()/np.linspace(0.5,1,len(w)).sum())
    return np.array(out)
def base_all(f):
    _,loc,_=locate(data,y,f); s=das_score(data,y,f,allrows,loc); return (s-s[f].mean())/s[f].std()
def sm(k,mode,extra=None,w=0.5):
    def fn(f,v):
        s=base_all(f)
        if extra is not None:
            e=extra(f,allrows); e=(e-e[f].mean())/e[f].std(); s=(1-w)*s+w*e
        return causal_smooth(s,v,k,mode) if k>1 else s[v]
    return fn
def mf_all(steps,smed):
    g=mf(steps,spatial_med=smed)
    return lambda f,v: g(f,v)
run(sm(1,'mean'),True,'base')
for k in [2,3,5]:
    run(sm(k,'max'),True,f'base max{k}'); run(sm(k,'mean'),True,f'base wmean{k}')
for w in [0.3,0.5]:
    run(sm(1,'mean',mf_all(10,True),w),True,f'base+mf10 w{w}')
    run(sm(1,'mean',lr(30,0.01,True),w),True,f'base+lr30 w{w}')
