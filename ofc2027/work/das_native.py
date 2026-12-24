import json,numpy as np,pickle,os
from pathlib import Path
from PIL import Image
ROOT=Path(os.environ.get('OFC_ROOT','/home/debian/codeplay/kaggle-comps/ofc2027/data/Competition_Data'))
LO,HI=450,850
def load_split(name):
    L,R,RMS,PH=[],[],[],[]
    for mp in sorted((ROOT/name/'DAS').glob('UTC_*/metadata.json')):
        m=json.loads(mp.read_text()); e=np.asarray(m['column_edges_us'],np.int64)
        cnt=np.asarray(m['column_native_sample_counts']); dist=np.asarray(m['location_row_m'])
        rows=(dist>=LO)&(dist<HI)
        pr=np.asarray(Image.open(mp.parent/m['images']['phase_rms']['filename']))[rows].astype(np.float64)
        pm=np.asarray(Image.open(mp.parent/m['images']['phase_mean']['filename']))[rows].astype(np.float64)
        valid=pr!=0
        sc=np.log1p(m['rms_max_rad']/m['rms_floor_rad'])/65534
        rms=np.log(m['rms_floor_rad']*np.expm1((pr-1)*sc)+1e-6); rms[~valid]=np.nan
        ph=pm*m['native_scale_rad_per_count']+m['native_offset_rad']; ph[pm==0]=np.nan
        keep=cnt>0
        L.append(e[:-1][keep]);R.append(e[1:][keep]);RMS.append(rms[:,keep].T);PH.append(ph[:,keep].T)
    L,R,RMS,PH=[np.concatenate(a) for a in (L,R,RMS,PH)]
    o=np.argsort(R,kind='stable'); L,R,RMS,PH=L[o],R[o],RMS[o],PH[o]
    # drop overlaps
    keep=[0]
    for i in range(1,len(L)):
        if L[i]>=R[keep[-1]]: keep.append(i)
    keep=np.array(keep)
    return dict(L=L[keep],R=R[keep],rms=RMS[keep].astype(np.float32),ph=PH[keep].astype(np.float32),dist=dist[rows])
if __name__=='__main__':
    out={n:load_split(n) for n in ['train','public_test','private_test']}
    for n,d in out.items(): print(n,d['rms'].shape, np.isnan(d['rms']).mean())
    pickle.dump(out,open('das_native.pkl','wb'))
