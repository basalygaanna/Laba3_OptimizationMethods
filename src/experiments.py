import time
import numpy as np
import pandas as pd
from .model import solve_model, unpack_solution
from .validation import validate
from .heuristic import greedy_heuristic
from .data_loader import generate_scale_data

def run_scenario(base, name):
    data={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in base.items()}
    if name == "deficit":
        data["budget"] *= 0.80
    elif name == "stress":
        data["budget"] *= 0.65
        data["capacity"] *= 0.90
    t=time.perf_counter()
    res,sizes,_=solve_model(data,integer=True)
    elapsed=time.perf_counter()-t
    if res.x is None:
        return {"scenario":name,"status":res.message,"objective":None,"closed_ids":[],"time_sec":elapsed}
    sol=unpack_solution(res.x,sizes,len(data["demand"]))
    return {"scenario":name,"status":res.message,"objective":float(data["revenue"]@sol["unserved"]),
            "closed_ids":data["ids"][np.where(sol["close"]>0.5)[0]].astype(int).tolist(),
            "time_sec":elapsed}

def run_scale_experiment(seed):
    rows=[]
    for n in (10,20,40):
        data=generate_scale_data(n,seed)
        t=time.perf_counter()
        lp, sizes, _=solve_model(data,integer=False)
        lp_time=time.perf_counter()-t
        t=time.perf_counter()
        mip, sizes, _=solve_model(data,integer=True)
        mip_time=time.perf_counter()-t
        if lp.x is not None and mip.x is not None:
            gap=(mip.fun-lp.fun)/max(1.0,abs(mip.fun))*100
        else: gap=None
        rows.append({"points":n,"lp_objective":lp.fun if lp.x is not None else None,
                     "milp_objective":mip.fun if mip.x is not None else None,
                     "integrality_gap_percent":gap,"lp_time_sec":lp_time,
                     "milp_time_sec":mip_time,"milp_status":mip.message})
    return pd.DataFrame(rows)

def compare_heuristic(data, mip_objective, mip_time):
    t=time.perf_counter()
    h=greedy_heuristic(data)
    ht=time.perf_counter()-t
    if h["objective"] is None:
        gap=None
    else:
        gap=(h["objective"]-mip_objective)/max(1.0,abs(mip_objective))*100
    return {"heuristic_status":h["status"],"heuristic_objective":h["objective"],
            "milp_objective":mip_objective,"objective_gap_percent":gap,
            "heuristic_time_sec":ht,"milp_time_sec":mip_time,
            "closed_ids":h.get("closed_ids",[])}
