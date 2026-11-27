
import numpy as np
from scipy.optimize import linprog


def greedy_heuristic(data):
    n = len(data["demand"])

    closed = []
    total_cost = 0.0
    best_assignment = None
    current_objective = None

    while True:
        candidates = []

        for j in range(n):
            if j in closed:
                continue

            new_cost = total_cost + data["closure_cost"][j]

            if new_cost > data["budget"] + 1e-9:
                continue

            x = np.zeros(n)
            x[closed] = 1
            x[j] = 1

            z, u = _best_assignment(data, x)

            if z is None:
                continue

            objective = float(data["revenue"] @ u)

            candidates.append({
                "index": j,
                "cost": new_cost,
                "objective": objective,
                "flow": z,
                "unserved": u,
                "close": x
            })

        if not candidates:
            break

        chosen = min(candidates, key=lambda item: item["objective"])

        # Не закрываем следующую точку, если это ухудшает результат.
        if current_objective is not None and chosen[
            "objective"] >= current_objective:
            break

        closed.append(chosen["index"])
        total_cost = chosen["cost"]
        current_objective = chosen["objective"]
        best_assignment = chosen

    if best_assignment is None:
        return {
            "status": "no feasible closure within budget",
            "objective": None,
            "closed_ids": []
        }

    return {
        "status": "greedy feasible",
        "close": best_assignment["close"],
        "flow": best_assignment["flow"],
        "unserved": best_assignment["unserved"],
        "objective": current_objective,
        "closed_ids": [
            int(data["ids"][j]) for j in closed
        ],
        "total_closure_cost": total_cost
    }


def _best_assignment(data, x):
    d, cap, rev, elig = (
        data[k] for k in
        ("demand", "capacity", "revenue", "eligible")
    )

    n = len(d)
    nz = n * n
    nu = n
    nv = nz + nu

    c = np.r_[np.zeros(nz), rev]

    Aeq = []
    beq = []

    for i in range(n):
        row = np.zeros(nv)
        row[i * n:(i + 1) * n] = 1
        row[nz + i] = 1

        Aeq.append(row)
        beq.append(d[i])

    Aub = []
    bub = []

    for j in range(n):
        row = np.zeros(nv)

        for i in range(n):
            row[i * n + j] = 1

        Aub.append(row)
        bub.append(cap[j] * (1 - x[j]))

    bounds = []

    for i in range(n):
        for j in range(n):
            if elig[i, j] and x[j] < 0.5:
                bounds.append((0, None))
            else:
                bounds.append((0, 0))

    bounds += [(0, None)] * n

    res = linprog(
        c,
        A_ub=np.array(Aub),
        b_ub=np.array(bub),
        A_eq=np.array(Aeq),
        b_eq=np.array(beq),
        bounds=bounds,
        method="highs"
    )

    if not res.success:
        return None, None

    return (
        res.x[:nz].reshape(n, n),
        res.x[nz:]
    )
