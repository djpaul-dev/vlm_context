import json,collections,sys
for m in ["qwen3-vl-4b-instruct","qwen3-vl-8b-instruct","gemma-4-12b-it"]:
    import glob
    L={}
    for p in glob.glob(f"/insomnia001/depts/free/users/dp3449/vlm_context/outputs/{m}/erase*.jsonl"):
        if "." in p.split("/")[-1].replace(".jsonl","").replace(".shard0","").replace(".shard1",""): continue
        for l in open(p):
            r=json.loads(l)
            if r.get("wording","exist")!="exist": continue
            L[(r["item"],r["cond"],r["variant"])]=r["logodds"]
    c=collections.Counter(); n=collections.Counter()
    for (it,cond,v),x in L.items():
        if cond=="none": continue
        x0=L.get((it,"none",v))
        if x0 is None: continue
        kind="P" if it.endswith("_P") else "A"
        n[(kind,v,cond)]+=1
        if x0>0 and x<0: c[(kind,v,cond,"yes->no")]+=1
        if x0<0 and x>0: c[(kind,v,cond,"no->yes")]+=1
    print("==",m)
    for k in sorted(n):
        print(" ",k,n[k],"yes->no",c[k+("yes->no",)],"no->yes",c[k+("no->yes",)])
