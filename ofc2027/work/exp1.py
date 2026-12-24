from lib import *
# DAS energy profile around events
c=data['contrast'][train]  # (840,12 lags, 75 bands)
r=data['recent'][train]
for lagk in range(4):
    e=c[:,lagk,:]
    eff=(e[y==1].mean(0)-e.mean(0))/e.std(0)
    top=np.argsort(-eff)[:5]
    print('lag',lagk,[(int(edges[k]),round(float(eff[k]),2)) for k in top])
# AP of single feature contrast at best band, lag0
for k in [36,37,38,39,40]:
    print(edges[k],[round(average_precision_score(y,c[:,l,k]),3) for l in range(4)])
