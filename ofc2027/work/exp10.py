from harness import *
exec(open('exp9.py').read().split("def mk")[0].split("from harness import *")[1])
def z(s,f): return (s-s[f].mean())/(s[f].std()+1e-9)
def pm_all(f): return z(pm_score(data['spec'],y,f,allr),f)
def coh_all(f): return z(coherent_score(data['innovations'],y,f,allr),f)
def fus_all(f): return z(matched(data['pm_shape'],y,f,allr)+matched(data['coh_shape'],y,f,allr),f)
def fus_avg(f): return z(pm_all(f)+coh_all(f),f)
def mkg(g,w,half,scale=1.0):
    def fn(f,v):
        s=g(f); P=train_clock(f)['period_s']
        c=z(cyc_feat(s,P,half),f) if w else 0
        return (scale*s+w*c)[v]
    return fn
for nm,g,sc in [('pm',pm_all,1),('coh',coh_all,1),('fusion tpl x0.1',fus_all,0.1),('fusion tpl x1',fus_all,1),('fusion avg x0.3',fus_avg,0.3)]:
    run(mkg(g,0,5,sc),True,nm)
    for w in [0.1,0.3]:
        run(mkg(g,w,5,sc),True,f'{nm} cyc{w}')
