from harness import *
allr=np.arange(len(times))
split_id=np.concatenate([[k]*len(grids[n]) for k,n in enumerate(splits)])
def base_all(f):
    _,loc,_=locate(data,y,f); s=das_score(data,y,f,allr,loc); return (s-s[f].mean())/s[f].std()
def cyc_feat(s,P,half):
    out=np.zeros(len(s))
    for i in range(len(s)):
        lo,hi=i-P-half,i-P+half
        j=np.arange(max(lo,0),max(hi+1,0)); j=j[split_id[j]==split_id[i]] if len(j) else j
        j=j[times[i]-times[j]>=(P-half)*SECOND] if len(j) else j
        if len(j): 
            w=s[j]; out[i]=np.sort(w)[-3:].mean()
    return out
def mk(w,half,use_clock_period=True,Pfix=None):
    def fn(f,v):
        s=base_all(f)
        P=train_clock(f)['period_s'] if Pfix is None else Pfix
        c=cyc_feat(s,P,half); c=(c-c[f].mean())/(c[f].std()+1e-9)
        return (s+w*c)[v]
    return fn
run(mk(0,5),True,'base')
for w in [0.2,0.4,0.7]:
    for half in [5,10]:
        run(mk(w,half),True,f'cyc w{w} half{half}')
        run(mk(w,half),False,f'cyc w{w} half{half} noclock')
