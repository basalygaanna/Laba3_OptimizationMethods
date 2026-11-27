from pathlib import Path
import time
import numpy as np
import pandas as pd
from src.data_loader import load_data
from src.model import solve_model, unpack_solution
from src.validation import validate
from src.experiments import run_scenario, run_scale_experiment, compare_heuristic
from src.reporting import save_report

ROOT=Path(__file__).resolve().parent

def main():
    data=load_data(ROOT/"data"/"variant18.json")

    t=time.perf_counter()
    lp_res,sizes,_=solve_model(data,integer=False,big_m_mode="tight")
    lp_time=time.perf_counter()-t

    (ROOT / "results").mkdir(parents=True, exist_ok=True)

    t = time.perf_counter()
    mip_res, mip_sizes, _ = solve_model(
        data,
        integer=True,
        big_m_mode="tight",
        log_file=ROOT / "results" / "highs_milp.log"
    )
    mip_time = time.perf_counter() - t

    if lp_res.x is None or mip_res.x is None:
        raise RuntimeError(f"Базовая модель не решена: LP={lp_res.message}; MILP={mip_res.message}")

    lp_sol=unpack_solution(lp_res.x,sizes,len(data["demand"]))
    mip_sol=unpack_solution(mip_res.x,mip_sizes,len(data["demand"]))
    checks,objective_check=validate(data,mip_sol)

    scenarios=[run_scenario(data,name) for name in ("base","deficit","stress")]
    scale_df=run_scale_experiment(data["seed"])
    heuristic=compare_heuristic(data,float(mip_res.fun),mip_time)

    t=time.perf_counter()
    big_res,_,_=solve_model(data,integer=True,big_m_mode="large")
    big_time=time.perf_counter()-t
    bigm={"tight_M_time_sec":mip_time,"large_M_time_sec":big_time,
          "tight_M_objective":float(mip_res.fun),
          "large_M_objective":float(big_res.fun) if big_res.x is not None else None,
          "large_M_status":big_res.message,"large_M_value":1000000}

    save_report(ROOT/"results",ROOT/"report",data,lp_res,mip_res,lp_sol,mip_sol,
                checks,objective_check,scenarios,scale_df,heuristic,bigm)

    print("Лабораторная работа № 3, вариант 18")
    print("LP:",lp_res.message,"целевая функция =",lp_res.fun)
    print("MILP:",mip_res.message,"целевая функция =",mip_res.fun)
    print("Закрытые точки:",data["ids"][mip_sol["close"]>0.5].tolist())
    print("Независимая проверка:",checks)
    print("Результаты сохранены в results/ и report/.")

if __name__=="__main__":
    main()
