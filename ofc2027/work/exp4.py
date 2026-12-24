import pickle,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score as AP
D=pickle.load(open('das_native.pkl','rb'))['train']
q=pd.read_csv('../data/Competition_Data/train/train_query_labels.csv'); t=q.query_time_us.values; y=q.p_vehicle.values
R=D['R']; hi=np.searchsorted(R,t,'right')
rms=D['rms']; ph=D['ph']; dist=D['dist']
dph=np.angle(np.exp(1j*np.diff(ph,axis=0))); dph=np.vstack([np.zeros((1,ph.shape[1])),dph]).astype(np.float32)
adph=np.abs(dph)
B=np.arange(450,850,5); bi=np.digitize(dist,B)-1
def band(a): return np.stack([np.nanmean(a[:,bi==k],1) for k in range(len(B))],1)
rb,ab,pb=band(rms),band(np.log(adph+1e-4)),band(ph)
cs=lambda a: np.vstack([np.zeros((1,a.shape[1])),np.cumsum(a,0)])
def win(a,w0,w1):  # mean over cols [hi-w1, hi-w0)
    c=cs(a); return (c[hi-w0]-c[hi-w1])/(w1-w0)
for nm,a in [('rms',rb),('|dphi|',ab)]:
    bg=win(a,300,1200)
    for w in [(0,5),(0,10),(0,20),(0,40),(20,40)]:
        f=win(a,*w)-bg
        f=f-np.median(f,1,keepdims=True)
        aps=np.array([AP(y,f[:,k]) for k in range(len(B))]); k=aps.argmax()
        print(nm,w,'best',B[k],round(aps[k],3),'top5',[(B[j],round(aps[j],3)) for j in np.argsort(-aps)[:5]])
# quasi-static phase change
for w in [(0,10),(0,20)]:
    f=np.abs(np.angle(np.exp(1j*(win(pb,*w)-win(pb,100,200)))))
    aps=np.array([AP(y,f[:,k]) for k in range(len(B))]); print('phase drift',w,[(B[j],round(aps[j],3)) for j in np.argsort(-aps)[:5]])
