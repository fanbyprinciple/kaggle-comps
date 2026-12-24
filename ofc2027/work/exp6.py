from harness import *
import pickle
from sklearn.decomposition import PCA
PT=pickle.load(open('patch.pkl','rb'))
assert (PT['train'][0]==ids[train]).all()
X=np.concatenate([PT[n][2] for n in splits])  # (N,40 steps,40 bands)
def zfit(x,f):
    m=x[f].mean(0); s=x[f].std(0)+1e-6; return np.clip((x-m)/s,-4,4)
def mf(steps=40,b0=0,b1=40,spatial_med=False):
    def fn(f,v):
        x=X[:,:steps,b0:b1]
        if spatial_med: x=x-np.median(x,2,keepdims=True)
        x=x.reshape(len(x),-1); z=zfit(x,f)
        tpl=z[f][y[f]==1].mean(0)-z[f][y[f]==0].mean(0)
        s=z@tpl/(np.linalg.norm(z,axis=1)+1e-6)
        return ((s-s[f].mean())/s[f].std())[v]
    return fn
def lr(steps=40,C=0.001,spatial_med=False,pca=None):
    def fn(f,v):
        x=X[:,:steps]
        if spatial_med: x=x-np.median(x,2,keepdims=True)
        x=x.reshape(len(x),-1); z=zfit(x,f)
        if pca: p=PCA(pca,random_state=0).fit(z[f]); z=p.transform(z)
        m=LogisticRegression(C=C,max_iter=2000).fit(z[f],y[f]); return m.decision_function(z[v])
    return fn
def base_das(f,v):
    _,loc,_=locate(data,y,f); return das_score(data,y,f,v,loc)
run(base_das,True,'base das')
for st in [10,20,30,40]:
    run(mf(st),True,f'mf steps{st}')
    run(mf(st,spatial_med=True),True,f'mf steps{st} smed')
for C in [1e-4,1e-3,1e-2]:
    run(lr(30,C),True,f'lr30 C{C}')
    run(lr(30,C,True),True,f'lr30 smed C{C}')
run(lr(30,0.01,pca=20),True,'lr pca20')
