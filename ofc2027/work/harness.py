from lib import *
def protocols():
    out=[]
    for fold,val in enumerate(np.array_split(train,3),1):
        fit=train[(times[train]<times[val[0]]-PURGE)|(times[train]>times[val[-1]]+PURGE)]
        out.append((f'F{fold}',fit,val))
    for o in (300,405,510,615):
        out.append((f'R{o}',train[:o],train[o+120:o+225]))
    out.append(('Fix',train[:300],train[420:]))
    return out
P=protocols()
def run(fn,use_clock=True,name=''):
    res={}
    roll_s,roll_y=[],[]
    for k,fit,val in P:
        s=fn(fit,val)
        if use_clock: s=s+offset(times[val],train_clock(fit))
        if k.startswith('R'): roll_s.append(s); roll_y.append(y[val])
        else: res[k]=average_precision_score(y[val],s)
    res['Roll']=average_precision_score(np.concatenate(roll_y),np.concatenate(roll_s))
    res['mean']=np.mean(list(res.values()))
    print(f'{name:28s}',' '.join(f'{k}={v:.3f}' for k,v in res.items()))
    return res
