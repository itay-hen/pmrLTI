"""Equal-time comparison on the yeast polarization model: walks weighted by divided differences
against the same sampler with explicit event times.  Usage: bench_yeast.py BINDIR OUT.json"""
import subprocess, json, sys
BIN, OUT = sys.argv[1], sys.argv[2]
out={}
for name,(T,thr,smax) in {"t5_thr33":(5,33,2.5),"t20_thr50":(20,50,3),"t5_thr40":(5,40,3)}.items():
    for mode in ("walk","time"):
        rs=[]
        for sd in range(11,16):
            cmd=[BIN + "/crn","yeast",str(T),str(thr),str(smax),"14","60",str(sd)]+(["time"] if mode=="time" else [])
            rs.append(json.loads(subprocess.run(cmd,capture_output=True,text=True).stdout))
        out.setdefault(name,{})[mode]=rs; print(name,mode,[round(r["lnP"],3) for r in rs],flush=True)
        json.dump(out,open(OUT,"w"),indent=1)
