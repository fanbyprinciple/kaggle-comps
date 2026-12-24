import pickle,numpy as np,pandas as pd,json
from pathlib import Path
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT=Path('../data/Competition_Data/train/DAS')
L,R,E=[],[],[]
for mp in sorted(ROOT.glob('UTC_*/metadata.json')):
    m=json.loads(mp.read_text()); e=np.asarray(m['column_edges_us'],np.int64); dist=np.asarray(m['location_row_m'])
    pr=np.asarray(Image.open(mp.parent/m['images']['phase_rms']['filename'])).astype(float)
    sc=np.log1p(m['rms_max_rad']/m['rms_floor_rad'])/65534
    r=np.log(m['rms_floor_rad']*np.expm1((pr-1)*sc)+1e-6); r[pr==0]=np.nan
    R.append(e[1:]); E.append(r.T)
R=np.concatenate(R); E=np.concatenate(E); o=np.argsort(R); R=R[o]; E=E[o]
bins=np.arange(250,1000,5); bi=np.digitize(dist,bins)-1
Eb=np.stack([np.nanmean(E[:,bi==k],1) for k in range(len(bins))],1)
Eb=Eb-np.nanmedian(Eb,0)
q=pd.read_csv('../data/Competition_Data/train/train_query_labels.csv')
pos=q.query_time_us.values[q.p_vehicle.values==1]
off=np.arange(-30*20,15*20)
acc=[]
for t in pos:
    i=np.searchsorted(R,t,'right')
    if i+off.min()>=0 and i+off.max()<len(R): acc.append(Eb[i+off])
A=np.nanmean(acc,0)
# smooth time to 0.25s
A=A.reshape(-1,5,A.shape[1]).mean(1)
fig,ax=plt.subplots(figsize=(12,6))
ax.imshow(A.T,aspect='auto',extent=(off.min()/20,off.max()/20,bins[-1],bins[0]),cmap='magma',vmin=np.percentile(A,5),vmax=np.percentile(A,99.5))
ax.axvline(0,color='c'); ax.set_xlabel('s relative to label'); ax.set_ylabel('m'); plt.savefig('eta.png',dpi=80)
