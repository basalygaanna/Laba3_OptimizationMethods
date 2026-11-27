import numpy as np
from pathlib import Path
from scipy.optimize import milp, linprog, Bounds, LinearConstraint
from scipy.sparse import csr_matrix


def build_matrices(data, big_m_mode="tight"):
    d, r, cap, cost, eligible = (
        data[k] for k in
        ("demand", "revenue", "capacity", "closure_cost", "eligible")
    )
    n = len(d)

    # Variable order: x[0:n], z[0:n*n], u[0:n]
    nx, nz, nu = n, n * n, n
    nv = nx + nz + nu

    def ix(i):
        return i

    def iz(i, j):
        return nx + i * n + j

    def iu(i):
        return nx + nz + i

    c = np.zeros(nv)
    c[nx + nz:] = r

    rows, lb, ub = [], [], []

    # Budget
    row = np.zeros(nv)
    row[:n] = cost
    rows.append(row)
    lb.append(-np.inf)
    ub.append(data["budget"])

    # At least one closed point
    row = np.zeros(nv)
    row[:n] = 1
    rows.append(row)
    lb.append(1)
    ub.append(np.inf)

    # Demand balance
    for i in range(n):
        row = np.zeros(nv)
        for j in range(n):
            row[iz(i, j)] = 1
        row[iu(i)] = 1
        rows.append(row)
        lb.append(d[i])
        ub.append(d[i])

    # Capacity constraints
    for j in range(n):
        row = np.zeros(nv)
        for i in range(n):
            row[iz(i, j)] = 1
        row[ix(j)] = cap[j]
        rows.append(row)
        lb.append(-np.inf)
        ub.append(cap[j])

    # Route eligibility and big-M link
    M = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if eligible[i, j]:
                M[i, j] = (
                    d[i] if big_m_mode == "tight"
                    else 1_000_000.0
                )

                row = np.zeros(nv)
                row[iz(i, j)] = 1
                row[ix(j)] = M[i, j]
                rows.append(row)
                lb.append(-np.inf)
                ub.append(M[i, j])
            else:
                row = np.zeros(nv)
                row[iz(i, j)] = 1
                rows.append(row)
                lb.append(0)
                ub.append(0)

    A = csr_matrix(np.vstack(rows))

    return c, A, np.array(lb), np.array(ub), (nx, nz, nu), M


def solve_model(data, integer=True, big_m_mode="tight", log_file=None):
    c, A, lb, ub, sizes, M = build_matrices(data, big_m_mode)

    n = len(data["demand"])
    nx, nz, nu = sizes

    lower = np.zeros(len(c))
    upper = np.full(len(c), np.inf)
    upper[:nx] = 1

    integrality = np.zeros(len(c), dtype=int)

    if integer:
        integrality[:nx] = 1

    bounds = Bounds(lower, upper)
    constraint = LinearConstraint(A, lb, ub)

    if integer:

        result = milp(
            c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraint,
            options={"disp": False}
        )

        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)

            log_lines = [
                "HiGHS — отчет о решении MILP",
                f"Status: {result.status}",
                f"Message: {result.message}",
                f"Objective: {result.fun}",
                f"Dual bound: {getattr(result, 'mip_dual_bound', 'N/A')}",
                f"MIP gap: {getattr(result, 'mip_gap', 'N/A')}",
                f"Branch-and-bound nodes: {getattr(result, 'mip_node_count', 'N/A')}",
            ]

            log_path.write_text(
                "\n".join(log_lines),
                encoding="utf-8"
            )

    else:
        A_dense = A.toarray()
        A_ub, b_ub, A_eq, b_eq = [], [], [], []

        for k in range(A_dense.shape[0]):
            if (
                    np.isfinite(lb[k])
                    and np.isfinite(ub[k])
                    and abs(lb[k] - ub[k]) < 1e-10
            ):
                A_eq.append(A_dense[k])
                b_eq.append(lb[k])
            else:
                if np.isfinite(ub[k]):
                    A_ub.append(A_dense[k])
                    b_ub.append(ub[k])
                if np.isfinite(lb[k]):
                    A_ub.append(-A_dense[k])
                    b_ub.append(-lb[k])

        result = linprog(
            c,
            A_ub=np.asarray(A_ub) if A_ub else None,
            b_ub=np.asarray(b_ub) if b_ub else None,
            A_eq=np.asarray(A_eq) if A_eq else None,
            b_eq=np.asarray(b_eq) if b_eq else None,
            bounds=[(0, 1)] * nx + [(0, None)] * (len(c) - nx),
            method="highs"
        )

    return result, sizes, M


def unpack_solution(x, sizes, n):
    nx, nz, nu = sizes

    return {
        "close": np.asarray(x[:nx]),
        "flow": np.asarray(x[nx:nx + nz]).reshape(n, n),
        "unserved": np.asarray(x[nx + nz:nx + nz + nu])
    }
