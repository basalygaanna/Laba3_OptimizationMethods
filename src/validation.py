
import numpy as np


def validate(data, solution, tol=1e-7):
    x = np.asarray(solution["close"], dtype=float)
    z = np.asarray(solution["flow"], dtype=float)
    u = np.asarray(solution["unserved"], dtype=float)

    d = np.asarray(data["demand"], dtype=float)
    cap = np.asarray(data["capacity"], dtype=float)
    cost = np.asarray(data["closure_cost"], dtype=float)
    eligible = np.asarray(data["eligible"], dtype=bool)
    revenue = np.asarray(data["revenue"], dtype=float)
    budget = float(data["budget"])

    n = len(d)

    if x.shape != (n,) or u.shape != (n,) or z.shape != (n, n):
        raise ValueError("Размеры переменных решения не соответствуют данным.")

    # В модели tight M_ij = demand_i для разрешённых маршрутов.
    M = np.where(eligible, d[:, None], 0.0)

    checks = {}

    checks["binary"] = bool(
        np.all(np.minimum(np.abs(x), np.abs(x - 1)) <= tol)
    )
    checks["at_least_one_closed"] = bool(np.sum(x) >= 1 - tol)
    checks["budget"] = bool(cost @ x <= budget + tol)

    checks["demand_balance"] = bool(
        np.all(np.abs(z.sum(axis=1) + u - d) <= tol)
    )
    checks["capacity"] = bool(
        np.all(z.sum(axis=0) <= cap * (1 - x) + tol)
    )
    checks["nonnegative"] = bool(
        np.all(z >= -tol) and np.all(u >= -tol) and np.all(x >= -tol)
    )
    checks["eligible_routes"] = bool(
        np.all(np.abs(z[~eligible]) <= tol)
    )
    checks["closed_destination_link"] = bool(
        np.all(z <= M * (1 - x)[None, :] + tol)
    )

    objective = float(revenue @ u)

    checks["objective_recalculated"] = objective
    checks["all_constraints_pass"] = all(
        value
        for key, value in checks.items()
        if key != "objective_recalculated"
    )

    return checks, objective
