import csv,json,sys,glob
csv.field_size_limit(10**9)
best={}
for f in sys.argv[2:]:
    for r in csv.DictReader(open(f)):
        n=len(json.loads(r['program']))
        if r['id'] not in best or n<best[r['id']][0]: best[r['id']]=(n,r['program'])
w=csv.writer(open(sys.argv[1],'w',newline='')); w.writerow(['id','program'])
for k in sorted(best): w.writerow([k,best[k][1]])
print(sum(v[0] for v in best.values()))
