import pandas as pd, numpy as np, sys
D='data/nfl-big-data-bowl-2027/'
for yr in (2023,2024,2025):
    parts=[]
    for ch in pd.read_csv(D+f'game_tracking_{yr}.csv', chunksize=3_000_000,
                          dtype={'game_id':'int64','play_id':'int32','nfl_id':'int32','x':'float32','y':'float32','s':'float32','a':'float32','dis':'float32','o':'float32','dir':'float32','event':'category'}):
        ch['time']=pd.to_datetime(ch['time'])
        parts.append(ch)
    df=pd.concat(parts,ignore_index=True); df['event']=df['event'].astype('category')
    df.to_parquet(f'work/gt_{yr}.parquet',index=False); print(yr,df.shape,flush=True)
ct=pd.read_csv(D+'combine_tracking.csv'); ct['time']=pd.to_datetime(ct['time']); ct.to_parquet('work/ct.parquet',index=False)
pp=pd.read_csv(D+'player_play.csv',low_memory=False); pp.to_parquet('work/pp.parquet',index=False); print('done')
