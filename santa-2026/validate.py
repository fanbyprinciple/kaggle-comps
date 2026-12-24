import csv,json,sys
csv.field_size_limit(10**9)
P={r['id']:r for r in csv.DictReader(open(sys.argv[1]))}
tot=0;bad=0;seen=set()
for r in csv.DictReader(open(sys.argv[2])):
    pid=r['id']; seen.add(pid); p=P[pid]; prog=json.loads(r['program'])
    reg=[None]*48; sv=json.loads(p['starting_values']); lim=int(p['value_limit'])
    for i,v in enumerate(sv): reg[i]=v
    need=set(json.loads(p['targets']))-set(sv); ok=len(prog)<=4096 and len(r['program'].encode())<=131072
    for op,i,j,d in prog:
        a,b=reg[i],reg[j]
        if a is None or b is None: ok=False;break
        if op=='+': v=a+b
        elif op=='-': v=a-b
        elif op=='*': v=a*b
        elif op=='/':
            if a%b: ok=False;break
            v=a//b
        else: ok=False;break
        if v<1 or v>lim: ok=False;break
        reg[d]=v; need.discard(v)
    if need or not ok: bad+=1
    tot+=len(prog)
print(f"score={tot} invalid={bad} missing={len(set(P)-seen)}")
