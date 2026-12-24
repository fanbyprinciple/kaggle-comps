from harness import *
bands=list(zip(edges[:-1],edges[1:]))
SER={}
for k,name in enumerate(splits):
    left,right,counts,energy=load_bins(root/name,bands)
    t=grids[name].query_time_us.to_numpy()
    secs=np.arange(t[0]-120*SECOND,t[-1]+1,SECOND)   # second grid, right edges
    ser=np.full((len(secs),energy.shape[1]),np.nan)
    for i,s in enumerate(secs):
        lo,hi=window_bounds(left,right,s-SECOND,s)
        if hi>lo:
            w=counts[lo:hi,None]; e=energy[lo:hi]
            ser[i]=np.log(np.maximum(np.nansum(e*w,0)/np.maximum((np.isfinite(e)*w).sum(0),1),1e-12))
    SER[name]=(secs,ser)
split_of=np.concatenate([[k]*len(grids[s]) for k,s in enumerate(splits)])
def memory(loc,P,half=5,width=1,agg='top3',spatial=True):
    out=np.full(len(times),np.nan)
    assert P+half<=120
    for k,name in enumerate(splits):
        secs,ser=SER[name]; b=ser[:,max(loc-width,0):loc+width+1]
        if spatial: b=b-np.nanmedian(ser[:,5:45],1,keepdims=True)
        b=np.nanmean(b,1)
        rows=np.flatnonzero(split_of==k)
        for i in rows:
            j=np.searchsorted(secs,times[i])          # secs[j]==t
            hist=b[j-120:j+1]                          # [t-120,t]
            if np.isfinite(hist).sum()<60: continue
            bg=np.nanmedian(hist)
            seg=b[j-P-half:j-P+half+1]-bg
            seg=seg[np.isfinite(seg)]
            if len(seg)<3: continue
            out[i]=np.sort(seg)[-3:].mean() if agg=='top3' else seg.max() if agg=='max' else seg.mean()
    return out
def mk(w,**kw):
    def fn(f,v):
        _,loc,_=locate(data,y,f); P=train_clock(f)['period_s']
        s=das_score(data,y,f,v,loc)
        if w==0: return s
        m=memory(loc,min(P,114),**kw)
        mu,sd=np.nanmean(m[f]),np.nanstd(m[f]); c=np.nan_to_num((m-mu)/sd)
        s_all=das_score(data,y,f,f,loc); return s+w*s_all.std()*c[v]
    return fn
run(mk(0),True,'base')
for w in [0.2,0.3,0.5]:
    run(mk(w),True,f'mem w{w}')
run(mk(0.3,agg='mean'),True,'mem mean w0.3')
run(mk(0.3,spatial=False),True,'mem nospatial w0.3')
run(mk(0.3,width=0),True,'mem width0 w0.3')
run(mk(0.3,half=8),True,'mem half8 w0.3')
