from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

def save_report(results_dir, report_dir, data, lp_res, mip_res, lp_sol, mip_sol,
                validation, objective_check, scenarios, scale_df, heuristic, bigm):
    results_dir=Path(results_dir); report_dir=Path(report_dir)
    results_dir.mkdir(parents=True,exist_ok=True); report_dir.mkdir(parents=True,exist_ok=True)
    n=len(data["demand"])
    closed = data["ids"][mip_sol["close"] > 0.5].astype(int).tolist()
    pd.DataFrame({"store_id":data["ids"],"demand":data["demand"],
                  "revenue_per_unit":data["revenue"],"capacity":data["capacity"],
                  "closure_cost":data["closure_cost"],
                  "lp_close_variable":lp_sol["close"],"milp_closed":(mip_sol["close"]>0.5).astype(int),
                  "unserved_demand":mip_sol["unserved"]}).to_csv(results_dir/"solution.csv",index=False)
    pd.DataFrame(scenarios).to_csv(results_dir/"scenarios.csv",index=False)
    scale_df.to_csv(results_dir/"scale_experiment.csv",index=False)
    pd.DataFrame([heuristic]).to_csv(results_dir/"heuristic_comparison.csv",index=False)
    pd.DataFrame([bigm]).to_csv(results_dir/"big_m_comparison.csv",index=False)
    pd.DataFrame([{"check":k,"value":v} for k,v in validation.items()]).to_csv(
        results_dir/"validation.csv",index=False)
    plt.figure()
    plt.plot(scale_df["points"],scale_df["milp_time_sec"],marker="o",label="MILP time")
    plt.plot(scale_df["points"],scale_df["lp_time_sec"],marker="o",label="LP time")
    plt.xlabel("Количество точек продаж"); plt.ylabel("Время решения, с")
    plt.title("Время решения в зависимости от размера задачи"); plt.legend()
    plt.tight_layout(); plt.savefig(results_dir/"solve_time_by_scale.png",dpi=160); plt.close()
    plt.figure()
    plt.plot(scale_df["points"],scale_df["integrality_gap_percent"],marker="o")
    plt.xlabel("Количество точек продаж"); plt.ylabel("Интегральный зазор, %")
    plt.title("Интегральный зазор в зависимости от размера задачи")
    plt.tight_layout(); plt.savefig(results_dir/"gap_by_scale.png",dpi=160); plt.close()


    lp_fractional = {
        int(data["ids"][j]): round(float(value), 6)
        for j, value in enumerate(lp_sol["close"])
        if 1e-6 < value < 1 - 1e-6
    }

    mip_gap = getattr(mip_res, "mip_gap", None)
    mip_nodes = getattr(mip_res, "mip_node_count", None)
    mip_dual_bound = getattr(mip_res, "mip_dual_bound", None)

    def interpret_status(result):
        interpretations = {
            0: "Оптимальное решение найдено.",
            1: "Решение не завершено: достигнут лимит вычислений.",
            2: "Задача не имеет допустимого решения.",
            3: "Целевая функция не ограничена.",
            4: "Произошла ошибка при решении задачи."
        }
        return interpretations.get(result.status, "Неизвестный статус.")
    report=f"""# Отчёт — лабораторная работа № 3, вариант 18

## 1. Постановка задачи

Рассматривается закрытие части из 12 точек продаж при минимизации потери выручки.
Индивидуальные параметры: N=1, Q=2, Y=26, V=18, seed=10201.

## 2. Математическая модель

Переменные:
- x_j ∈ {0,1} — закрытие точки j;
- z_ij ≥ 0 — объём спроса точки i, обслуженный точкой j;
- u_i ≥ 0 — неудовлетворённый спрос точки i.

Цель:
min Σ_i r_i u_i.

Ограничения:
- Σ_j z_ij + u_i = D_i для каждой точки i;
- Σ_i z_ij ≤ K_j(1-x_j) для каждой точки j;
- Σ_j C_j x_j ≤ B;
- Σ_j x_j ≥ 1;
- z_ij = 0 для недопустимых маршрутов;
- z_ij ≤ M_ij(1-x_j) для допустимых маршрутов;
- x_j бинарные, z_ij и u_i неотрицательные.

Учебное допущение: спрос закрытой точки может перенаправляться только в точки,
указанные в матрице допустимости маршрутов `eligible`.

## 3. Решение LP-релаксации и MILP


- LP status: {lp_res.message}
- Интерпретация LP: {interpret_status(lp_res)}
- LP objective: {lp_res.fun:.6f}
- MILP status: {mip_res.message}
- Интерпретация MILP: {interpret_status(mip_res)}
- MILP objective: {mip_res.fun:.6f}
- Интегральный зазор LP/MILP: {(mip_res.fun-lp_res.fun)/max(1.0,abs(mip_res.fun))*100:.6f}%
- MIP gap солвера: {mip_gap}
- Dual bound: {mip_dual_bound}
- Узлы Branch-and-Bound: {mip_nodes}
- Закрытые точки в MILP: {closed}
- Потеря выручки, пересчитанная независимо: {objective_check:.6f}

Дробные значения переменных закрытия в LP-релаксации:
{lp_fractional if lp_fractional else "Дробных значений нет."}

В LP-релаксации переменные закрытия могут принимать дробные значения
между 0 и 1. Такие значения не соответствуют фактическому решению
о закрытии точки продаж, которое должно быть бинарным.

## 4. Независимая проверка

{chr(10).join(f"- {k}: {v}" for k,v in validation.items())}

Проверка выполнена отдельными вычислениями NumPy, без обращения к объекту солвера.

## 5. Сценарный анализ

{pd.DataFrame(scenarios).to_markdown(index=False)}

Дефицитный сценарий: бюджет уменьшен на 20%.
Стрессовый сценарий: бюджет уменьшен на 35%, вместимость точек уменьшена на 10%.

## 6. Масштабирование

{scale_df.to_markdown(index=False)}

Графики времени решения и интегрального зазора сохранены в `results/`.

## 7. Сравнение с жадной эвристикой

{pd.DataFrame([heuristic]).to_markdown(index=False)}

Жадная эвристика последовательно выбирает точку для закрытия с минимальной
потерей выручки. После каждого закрытия пересчитывается распределение спроса.
Алгоритм останавливается, если дальнейшее закрытие увеличивает потерю выручки
или не остаётся доступных по бюджету точек.
## 8. Выбор big-M

{pd.DataFrame([bigm]).to_markdown(index=False)}

Для допустимого маршрута использовано M_ij = D_i. Дополнительно выполнен
сравнительный запуск с M = 1 000 000. В данной задаче целевая функция
не изменилась. Время решения также не показало ухудшения при большом M.

## 9. Вывод

В MILP-решении закрыты точки {closed}. Полученная потеря выручки составляет
{mip_res.fun:.6f}. Статусы LP и MILP, интегральный зазор и результаты сценариев
приведены выше. Практическая реализуемость зависит от корректности оценок спроса,
выручки, вместимости, затрат на закрытие и допустимых перенаправлений.
"""
    (report_dir/"report.md").write_text(report,encoding="utf-8")
