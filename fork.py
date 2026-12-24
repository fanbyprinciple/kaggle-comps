import json,sys,os,shutil,re
src,dst,title=sys.argv[1],sys.argv[2],sys.argv[3]
m=json.load(open(f'{src}/kernel-metadata.json'))
os.makedirs(dst,exist_ok=True)
slug=re.sub(r'[^a-z0-9]+','-',title.lower()).strip('-')
assert len(slug)<=50
code=f'{slug}.ipynb' if m['code_file'].endswith('.ipynb') else f'{slug}.py'
shutil.copy(f"{src}/{m['code_file']}",f'{dst}/{code}')
m.pop('id_no',None); m['id']='fanbyprinciple/'+slug; m['title']=title; m['code_file']=code; m['is_private']=True
json.dump(m,open(f'{dst}/kernel-metadata.json','w'),indent=2); print(m['id'])
