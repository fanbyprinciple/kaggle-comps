from harness import *
run(lambda f,v: np.zeros(len(v)),True,'clock only')
def base_das(f,v):
    _,loc,_=locate(data,y,f); return das_score(data,y,f,v,loc)
run(base_das,False,'das no clock')
run(base_das,True,'das + clock')
