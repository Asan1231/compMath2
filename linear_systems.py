# Assignment 2 - Solving Linear Systems, Set B
# Pair: Cramer's rule / Gaussian elimination
import csv
import numpy as np
import matplotlib.pyplot as plt

TOL = 1e-9          # stop when the step is smaller than this
MAX_ITER = 1000     # limit for iterative methods
BIG = 1e12          # above this the run is called diverged
OMEGA = 1.2         # standard relaxation parameter
OMEGA_EXTRA = 1.5   # extra omega for Set B

# ---------- Problems of Set B ----------
A1 = np.array([[8, 2, -1], [1, 9, 3], [-2, 1, 7]], dtype=float)
b1 = np.array([13, -4, 2], dtype=float)

A2 = np.array([[4, 2, -3, 16], [3, -5, 19, 2], [14, 3, -4, 2], [-2, 17, 4, 5]], dtype=float)
b2 = np.array([27, -11, 34, -3], dtype=float)

m = 1
A3 = np.array([[1/(i + j + m - 1) for j in range(1, 5)] for i in range(1, 5)])
x3 = np.ones(4)
b3 = A3 @ x3

delta = 10.0**(-15)
A4 = np.array([[delta, 2, 1], [1, 1, 1], [2, 1, 3]], dtype=float)
b4 = np.array([3, 3, 6], dtype=float)
x4 = np.linalg.solve(A4, b4)      # library solver: reference only

# name: (A, b, reference solution or None)
problems = {
    "P1": (A1, b1, None),
    "P2": (A2, b2, None),
    "P3": (A3, b3, x3),
    "P4": (A4, b4, x4),
}

def norm(v):
    return np.max(np.abs(v))      # infinity norm

# ---------- Direct methods: return x, row swaps, status ----------
def det(M):
    # determinant by cofactor expansion along the first row
    n = len(M)
    if n == 1:
        return M[0, 0]
    total = 0.0
    for j in range(n):
        minor = np.delete(M[1:], j, axis=1)
        total += (-1)**j * M[0, j] * det(minor)
    return total

def cramer(A, b):
    D = det(A)
    if D == 0:
        return None, 0, "singular"
    x = np.zeros(len(b))
    for j in range(len(b)):
        Aj = A.copy()
        Aj[:, j] = b              # replace column j by b
        x[j] = det(Aj) / D
    return x, 0, "solved"

def gauss(A, b, pivoting=True, trace=False):
    n = len(b)
    M = np.column_stack([A, b])   # augmented matrix [A | b]
    swaps = 0
    for k in range(n):
        if pivoting:
            p = k + np.argmax(np.abs(M[k:, k]))    # largest entry in column k
            if M[p, k] == 0:
                return None, swaps, "singular"
            if p != k:
                M[[k, p]] = M[[p, k]]
                swaps += 1
                if trace: print(f"swap R{k+1} <-> R{p+1}")
        elif M[k, k] == 0:
            return None, swaps, "failed"
        for i in range(k + 1, n):
            l = M[i, k] / M[k, k]                  # multiplier
            M[i, k:] = M[i, k:] - l * M[k, k:]
            M[i, k] = 0.0
            if trace: print(f"l{i+1}{k+1} = {l:.6g},  R{i+1} = R{i+1} - l*R{k+1} = {M[i]}")
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):                 # back substitution
        x[i] = (M[i, n] - M[i, i+1:n] @ x[i+1:]) / M[i, i]
    return x, swaps, "solved"

def gauss_jordan(A, b):
    n = len(b)
    M = np.column_stack([A, b])
    swaps = 0
    for k in range(n):
        p = k + np.argmax(np.abs(M[k:, k]))
        if M[p, k] == 0:
            return None, swaps, "singular"
        if p != k:
            M[[k, p]] = M[[p, k]]
            swaps += 1
        M[k] = M[k] / M[k, k]                      # make the pivot 1
        for i in range(n):
            if i != k:
                M[i] = M[i] - M[i, k] * M[k]       # clear column k above and below
    return M[:, n].copy(), swaps, "solved"

# ---------- Iterative methods: return list of iterates, list of steps, status ----------
def iterate(A, b, sweep):
    x = np.zeros(len(b))
    xs, steps = [x], []
    if np.any(np.diag(A) == 0):
        return xs, steps, "failed"
    for k in range(MAX_ITER):
        x_new = sweep(A, b, x)
        xs.append(x_new)
        steps.append(norm(x_new - x))
        if not np.all(np.isfinite(x_new)) or norm(x_new) > BIG:
            return xs, steps, "diverged"
        if steps[-1] < TOL:
            return xs, steps, "converged"
        x = x_new
    return xs, steps, "max_iter"

def jacobi_sweep(A, b, x):
    x_new = np.zeros(len(b))
    for i in range(len(b)):
        s = sum(A[i, j] * x[j] for j in range(len(b)) if j != i)   # only old values
        x_new[i] = (b[i] - s) / A[i, i]
    return x_new

def sor_sweep(w):
    # w = 1 gives Gauss-Seidel
    def sweep(A, b, x):
        x = x.copy()
        for i in range(len(b)):
            s = sum(A[i, j] * x[j] for j in range(len(b)) if j != i)   # new values at once
            x[i] = (1 - w) * x[i] + w * (b[i] - s) / A[i, i]
        return x
    return sweep

direct = {
    "Cramer": cramer,
    "Gauss": gauss,
    "Gauss-Jordan": gauss_jordan,
}
iterative = {
    "Jacobi": jacobi_sweep,
    "Gauss-Seidel": sor_sweep(1.0),
    f"SOR w={OMEGA}": sor_sweep(OMEGA),
}

# ---------- Run everything ----------
rows, runs = [], {}

def save(problem, method, x, count, step, status):
    A, b, ref = problems[problem]
    res = err = "-"
    sol = "-"
    if x is not None:
        sol = "[" + " ".join(f"{v:.10g}" for v in x) + "]"
        res = f"{norm(b - A @ x):.3e}"
        if ref is not None:
            err = f"{norm(x - ref):.3e}"
    step = "-" if step is None else f"{step:.3e}"
    rows.append([problem, method, sol, count, step, res, err, status])

def run_direct(problem, method, func):
    A, b, _ = problems[problem]
    x, swaps, status = func(A, b)
    save(problem, method, x, swaps, None, status)

def run_iterative(problem, method, sweep):
    A, b, _ = problems[problem]
    xs, steps, status = iterate(A, b, sweep)
    runs[problem, method] = (xs, steps)
    save(problem, method, xs[-1], len(steps), steps[-1] if steps else None, status)

for p in problems:
    for name, func in direct.items():
        run_direct(p, name, func)
    for name, sweep in iterative.items():
        run_iterative(p, name, sweep)
run_iterative("P1", f"SOR w={OMEGA_EXTRA}", sor_sweep(OMEGA_EXTRA))                     # extra run 1
run_direct("P4", "Gauss no pivoting", lambda A, b: gauss(A, b, pivoting=False))        # extra run 2

header = ["problem", "method", "solution", "count", "final_step", "residual", "error", "status"]
with open("results.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(header)
    writer.writerows(rows)
for r in rows:
    print(f"{r[0]} {r[1]:18} n={r[3]:<5} step={r[4]:10} res={r[5]:10} err={r[6]:10} {r[7]:10} {r[2]}")
print("runs:", len(rows))

# ---------- Verification with numpy ----------
print("\nVerification")
for p, (A, b, _) in problems.items():
    print(p, "x =", np.linalg.solve(A, b), " det =", np.linalg.det(A), " own det =", det(A), " cond =", np.linalg.cond(A))

# ---------- Trace of elimination (for the defence) ----------
for p in ["P1", "P2", "P4"]:
    print(f"\nGaussian elimination step by step, {p}")
    gauss(problems[p][0], problems[p][1], trace=True)
print("\nP4 without pivoting")
gauss(A4, b4, pivoting=False, trace=True)

# ---------- Plots ----------
def plot(filename, title, ylabel, curves):
    plt.figure(figsize=(7, 4.5))
    for label, values in curves.items():
        values = np.array(values, dtype=float)
        k = np.arange(1, len(values) + 1)
        ok = np.isfinite(values) & (values > 0)    # omit zeros on the log scale
        plt.semilogy(k[ok], values[ok], label=label, marker="o" if len(values) < 60 else None, ms=3)
    plt.xlabel("iteration k"); plt.ylabel(ylabel); plt.title(title)
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(filename, dpi=150); plt.close()

step_label = "step size (infinity norm)"
for number, p in enumerate(["P1", "P2", "P3"], start=1):
    curves = {name: steps for (q, name), (xs, steps) in runs.items() if q == p}
    plot(f"plot{number}_{p}_steps.png", f"{p}: step size", step_label, curves)
xs, _ = runs["P3", "Gauss-Seidel"]
plot("plot4_P3_residual_error.png", "P3, Gauss-Seidel: residual and error", "infinity norm", {
    "residual": [norm(b3 - A3 @ x) for x in xs[1:]],
    "error": [norm(x - x3) for x in xs[1:]],
})
