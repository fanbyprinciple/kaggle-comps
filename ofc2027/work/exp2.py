from lib import *
c=data['contrast'][train]
for k in [36,37,38,39,40,41]:
    row=[]
    for sh in range(-4,8):  # signal at t+sh
        if sh<=0: f=c[:,-sh,k]; yy=y
        else: f=c[sh:,0,k]; yy=y[:-sh]
        row.append(round(average_precision_score(yy,f),3))
    print(edges[k],row)
