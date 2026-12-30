# # Three ways to solve one Poisson problem: FFT/DST, hybrid, and quantum

# Claude wrote this code. Read it before you run it.
#
# - Made with `Python 3.13.18`, `matplotlib 3.11.2`, `numpy 2.5.3`, `pandas 3.0.5`, `qiskit 2.6.3`, `qiskit-ibm-runtime 0.53.0`, `scipy 1.18.1`

# All three solvers do the same thing: sine transform, divide, transform back. They differ in what runs where.
#
# 1. **FFT/DST:** everything on a normal computer.
# 2. **Quantum:** the same steps as one quantum circuit, run on a Qiskit simulator.
# 3. **Hybrid:** FFT/DST on a small grid first. The quantum circuit then only solves for what is left over.
#
# Each solver has to deliver one number, the mean of `u`.
#
# **To run it:** `python poisson_three_solvers.py`. It needs no other files, and it installs Qiskit if it is missing. It takes one to two minutes.

# ## 1. The test problems, and solver 1 (FFT/DST)

# 1. Setup, the test problems, and solver 1 (FFT/DST, all classical)
import importlib.util, subprocess, sys
if importlib.util.find_spec("qiskit") is None:                                    # for example on Google Colab
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qiskit"], check=True)
import time, numpy as np, pandas as pd
from math import ceil, log2
from scipy.fft import dstn, idstn
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

def grid(n):
    """Interior points of the unit square: n per side, spacing 1/(n+1)."""
    x = np.arange(1, n+1)/(n+1); return np.meshgrid(x, x)
def f_paper(x, y): return np.exp(x+y)*(x*(x+3)*y*(1-y) + x*(1-x)*y*(y+3))          # its exact answer is u = x(1-x) y(1-y) e^(x+y)
def f_one(x, y): return np.ones_like(x)                                            # the test used by Hossain et al. (2026)
a = np.pi*np.arange(1, 200001, 2)
PROBLEMS = {"paper's problem": (f_paper, (3-np.e)**2),                             # name: (f, exact mean of u)
            "f = 1": (f_one, float(np.sum(8/a**4*(1 - np.tanh(a/2)/(a/2)))))}

def eigenvalues(n):
    lam = 4*(n+1)**2*np.sin(np.pi*np.arange(1, n+1)/(2*(n+1)))**2
    return lam[:, None] + lam[None, :]
def fft_solver(b):
    """Solver 1: sine transform, divide by the eigenvalues, transform back."""
    b_hat = dstn(b, type=1, norm="ortho")
    u_hat = b_hat/eigenvalues(b.shape[0])
    return idstn(u_hat, type=1, norm="ortho")
def mean(u):
    """Average of u over the square. This is the one number that every solver has to deliver."""
    return float(u.sum())/(u.shape[0]+1)**2

for name, (f, exact) in PROBLEMS.items():
    print(f"{name}: mean of u from FFT/DST", {n: round(mean(fft_solver(f(*grid(n)))), 6) for n in (7, 31, 127, 511)}, "| exact", round(exact, 6))

# ## 2. Solver 2: the quantum circuit
#
# The exact simulator gives the whole answer, so it can be compared with FFT/DST point by point.
#
# On these small grids the divide step stores one angle per wave. That is exact but doesn't scale, so Section 5 counts gates for a cheaper divide step. That cheaper circuit is built and tested in `poisson_quantum_check.ipynb`.

# 2. Solver 2: the same three steps as a quantum circuit
import qiskit; print("Qiskit", qiskit.__version__)
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import StatePreparation, QFTGate, UCRYGate
from qiskit.quantum_info import Statevector

def box(gate, label):
    """Wrap a gate as one named box, so the drawing below stays readable."""
    c = QuantumCircuit(gate.num_qubits); c.append(gate, range(gate.num_qubits)); return c.to_gate(label=label)
def reflect(q):
    """|j> -> (|j> - |2N-j>)/sqrt(2), with one extra qubit (the last one). It turns a sine transform into a Fourier transform."""
    c = QuantumCircuit(q+1); extra = q
    c.x(extra); c.h(extra)
    for j in range(q): c.cx(extra, j)
    for j in reversed(range(q)): c.mcx([extra, *range(j)], j)
    return c
def sine_transform(q):
    """Reflect, quantum Fourier transform, undo the reflection."""
    c = QuantumCircuit(q+1)
    c.compose(reflect(q), inplace=True); c.append(QFTGate(q+1), range(q+1)); c.compose(reflect(q).inverse(), inplace=True)
    return c.to_gate()
def quantum_circuit(b):
    """Load b, sine transform, divide, transform back. Then u = scale * (the amplitudes with flag = 1 and both extra qubits 0)."""
    N = b.shape[0]+1; q = int(log2(N)); lam = eigenvalues(N-1); size = np.linalg.norm(b)
    start = np.zeros((N, N)); start[1:, 1:] = b/size
    keep = np.zeros((N, N)); keep[1:, 1:] = lam[0, 0]/lam                             # dividing by lam means keeping this share of each wave
    x, y, ex, ey, flag = (QuantumRegister(k, nm) for k, nm in ((q, "x"), (q, "y"), (1, "extra_x"), (1, "extra_y"), (1, "flag")))
    c = QuantumCircuit(x, y, ex, ey, flag); S = sine_transform(q)
    c.append(box(StatePreparation(start.ravel()), "Load b"), [*x, *y])
    c.append(box(S, "Sine"), [*x, *ex]); c.append(box(S, "Sine"), [*y, *ey])                                  # b_hat = dstn(b)
    c.append(box(UCRYGate(list(2*np.arcsin(keep.ravel()))), "Divide"), [*flag, *x, *y])                       # u_hat = b_hat/lam
    c.append(box(S.inverse(), "Sine back"), [*x, *ex]); c.append(box(S.inverse(), "Sine back"), [*y, *ey])    # u = idstn(u_hat)
    return c, size/lam[0, 0]
def quantum_solver(b):
    """Solver 2 on Qiskit's exact simulator. Returns the whole answer u."""
    c, scale = quantum_circuit(b); N = b.shape[0]+1
    amplitudes = Statevector(c).data.reshape(2, 2, 2, N, N)                           # order: flag, extra_y, extra_x, y, x
    return scale*amplitudes[1, 0, 0, 1:, 1:].real

print("The circuit for n = 3:"); print(quantum_circuit(f_paper(*grid(3)))[0].draw("text", fold=160))

# ## 3. Solver 3: hybrid, and a check that all three agree
#
# `small grid only` is what the hybrid has before its quantum step. `largest gap in u` compares the quantum and hybrid answers with FFT/DST at every grid point, and should be close to zero.

# 3. Solver 3: hybrid. FFT/DST on a small grid first, then the quantum circuit on what is left over
from scipy.interpolate import make_interp_spline
def to_big_grid(u_small, n):
    """Interpolate a small-grid answer onto the grid with n points per side (u is 0 on the walls)."""
    m = u_small.shape[0]; v = np.pad(u_small, 1)
    for axis in (0, 1): v = make_interp_spline(np.arange(m+2)/(m+1), v, k=min(5, m+1), axis=axis)(np.arange(1, n+1)/(n+1))
    return v
def apply_A(v):
    """A times v: the five-point stencil."""
    w = np.pad(v, 1); return (4*v - w[:-2, 1:-1] - w[2:, 1:-1] - w[1:-1, :-2] - w[1:-1, 2:])*(v.shape[0]+1)**2
def head_start(f, n_small, n):
    """The classical part. Returns v, the small-grid answer stretched to the big grid, and the leftover r = b - A v."""
    v = to_big_grid(fft_solver(f(*grid(n_small))), n); return v, f(*grid(n)) - apply_A(v)
def hybrid_solver(f, n_small, n):
    """Solver 3. The quantum circuit is the same as in solver 2. Only its input changes, from b to the leftover r."""
    v, r = head_start(f, n_small, n)
    return v + quantum_solver(r)

# Do all three give the same answer? This uses the exact simulator, so there is no measurement noise yet.
rows = []
for name, (f, exact) in PROBLEMS.items():
    for n_small, n in ((1, 3), (3, 7), (7, 15), (7, 31)):
        b = f(*grid(n)); u1, u2, u3 = fft_solver(b), quantum_solver(b), hybrid_solver(f, n_small, n)
        rows.append({"problem": name, "n": n, "small n": n_small, "qubits": quantum_circuit(b)[0].num_qubits, "FFT/DST": mean(u1), "quantum": mean(u2), "hybrid": mean(u3),
                     "small grid only": mean(head_start(f, n_small, n)[0]), "largest gap in u": max(np.abs(u2-u1).max(), np.abs(u3-u1).max())/np.abs(u1).max()})
AGREE = pd.DataFrame(rows); print(AGREE.to_string(index=False, float_format=lambda v: f"{v:.6g}"))

# ## 4. Reading the answer out by measuring
#
# A real quantum computer doesn't show its answer. You run the circuit many times (shots) and count how often one result appears. More shots give a better mean.
#
# The hybrid needs far fewer shots, because it only has to read out the small leftover.

# 4. Read the mean out by measuring, the way a real quantum computer has to
from qiskit.primitives import StatevectorSampler
def mean_circuit(b):
    """Solver 2, then a Hadamard on every grid qubit. The chance of measuring flag = 1 and 0 everywhere else is (mean/weight)^2."""
    c, scale = quantum_circuit(b); N = b.shape[0]+1
    c.h(range(2*int(log2(N)))); c.measure_all(); return c, scale/N
def signed_parts(b):
    """A measurement can't see a minus sign, so the positive and the negative part of b run as separate circuits."""
    return [(sign, np.maximum(sign*b, 0)) for sign in (1, -1) if (sign*b > 0).any()]
def good_shots(bits):
    """True for every shot that gave flag = 1 and 0 on all other qubits."""
    value = bits.array.astype(np.int64) @ (256**np.arange(bits.array.shape[1])[::-1]); return value == 1 << (bits.num_bits-1)
def measure(b, sampler, shots):
    """Run the circuits for b. Returns one (weight, good shots) pair per circuit."""
    jobs = [(sign, *mean_circuit(part)) for sign, part in signed_parts(b)]
    results = sampler.run([c for _, c, _ in jobs], shots=shots).result()
    return [(sign*weight, good_shots(res.data.meas)) for (sign, _, weight), res in zip(jobs, results)]
def estimate(runs, shots=None):
    """Turn good shots into an estimate of the mean. With `shots`, split the run into many smaller experiments of that size."""
    if shots is None: return sum(w*np.sqrt(hit.mean()) for w, hit in runs)
    return sum(w*np.sqrt(hit[:len(hit)//shots*shots].reshape(-1, shots).mean(axis=1)) for w, hit in runs)

n, n_small = 31, 7; f, exact = PROBLEMS["paper's problem"]; b = f(*grid(n)); v, r = head_start(f, n_small, n)
target = mean(fft_solver(b)); GRID_ERROR = abs(target-exact)                          # what the grid itself gets wrong, so the readout should be about this good
sampler = StatevectorSampler(seed=1); runs_q, runs_h = measure(b, sampler, 2**21), measure(r, sampler, 2**21)
rows = []
for shots in (16, 64, 256, 1024, 4096, 16384, 65536, 131072):
    err = lambda est: float(np.sqrt(np.mean((est-target)**2)))
    rows.append({"shots per circuit": shots, "quantum, error": err(estimate(runs_q, shots)), "hybrid, error": err(mean(v)+estimate(runs_h, shots)), "repeats": 2**21//shots})
SHOTS = pd.DataFrame(rows); print(SHOTS.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
need = lambda runs: sum((w/(2*GRID_ERROR))**2*(1-hit.mean()) for w, hit in runs)       # from the rule: error = weight * sqrt((1-chance)/shots) / 2
print(f"error of the grid itself: {GRID_ERROR:.1e}. Shots per circuit to read out that well: quantum {need(runs_q):,.0f} ({len(runs_q)} circuit), hybrid {need(runs_h):.1f} ({len(runs_h)} circuit)")
print(f"one run with 1,000 shots: quantum {estimate([(w, h[:1000]) for w, h in runs_q]):.6f}, hybrid {mean(v)+estimate([(w, h[:1000]) for w, h in runs_h]):.6f}, FFT/DST {target:.6f}")

# ## 5. Big grids: FFT/DST timed, quantum and hybrid estimated
#
# At these sizes the quantum runs are far too long for a simulator, so their times are estimates for a future error-corrected machine. They count Toffoli gates at one microsecond each. This is a best case for quantum: the usual readout method needs about five times more uses.
#
# **Keep the two-small-grids column in the paper.** The hybrid gets close to FFT/DST on one full grid, and would pass it on bigger grids. But two small classical grids give the same accuracy in under a millisecond.

# 5. Big grids. FFT/DST is timed on this computer. The quantum times are estimates: Toffoli gates at one microsecond each, one after another
def product_cost(a, b): return 2*max(a, b)*min(a, b) - max(a, b)                                  # multiply two numbers: Su et al. 2021, Lemma 10
def lookup_cost(d, m): return min(ceil(d/2**s) + m*(2**s-1) for s in range(14))                   # read one of d table entries of m bits: Berry et al. 2019
def erase_cost(d): return min(ceil(d/2**s) + 2**s for s in range(14))                             # and erase it again
def smallest_eigenvalue(n): return 8*(n+1)**2*np.sin(np.pi/(2*(n+1)))**2
def solver_gates(n, uses):
    """One use of solver 2. On big grids the divide step compares numbers instead of storing one angle per wave. Rounding stays below a tenth of the readout error."""
    q = int(log2(n+1)); bt = ceil(log2(10*uses)); bx = ceil(log2(10*uses/(2*np.sin(np.pi/(2*(n+1)))**2)))
    transforms = 4*q*(q+1) + 8*(q-1)
    divide = 2*(lookup_cost(n+1, bx)+erase_cost(n+1)) + (bx-1) + 2*product_cost(bx+1, bt) + (bt+bx)
    return transforms + divide
def loading_gates(entries, uses):
    """Load a table of numbers as amplitudes. One rotation per index bit: look its angle up, add it to a phase gradient, erase it."""
    levels = ceil(log2(entries)); bits = ceil(log2(5*np.pi*levels*uses))
    return sum(lookup_cost(2**i, bits) + bits + erase_cost(2**i) for i in range(levels))
def uses_needed(b, error):
    """How many times the circuit has to run (amplitude estimation) to get the mean this well. A small input needs few uses."""
    return max(float(np.linalg.norm(b))/(b.shape[0]+1)/(smallest_eigenvalue(b.shape[0])*error), 1.0)
def four_per_cell(r, n_small):
    """The leftover as the hybrid loads it: 4 numbers per small-grid cell (average, two slopes, twist)."""
    c = n_small+1; m = (r.shape[0]+1)//c; t = np.arange(m)-(m-1)/2; P = np.stack([np.ones(m)/np.sqrt(m), t/np.linalg.norm(t)])
    T = np.einsum("pi,qj,aibj->apbq", P, P, np.pad(r, ((1, 0), (1, 0)), mode="edge").reshape(c, m, c, m))
    return np.einsum("pi,qj,apbq->aibj", P, P, T).reshape(c*m, c*m)[1:, 1:]
def seconds(job, repeats=5):
    times = []
    for _ in range(repeats): t = time.perf_counter(); job(); times.append(time.perf_counter()-t)
    return float(np.median(times))
def two_grids(b_fine, b_coarse):
    """The classical shortcut: combine the means from two small grids as (4 fine - coarse)/3, which cancels most of the grid error."""
    return (4*mean(fft_solver(b_fine)) - mean(fft_solver(b_coarse)))/3

rows = []
for name, (f, exact) in PROBLEMS.items():
    for n in (127, 255, 511, 1023, 2047, 4095):
        b = f(*grid(n)); allowed = abs(mean(fft_solver(b)) - exact); n_small = (n+1)//16 - 1      # every method may be as wrong as the full grid is
        for m in (7, 15, 31, 63, 127, 255):                                                       # the smallest pair of grids that is good enough
            pair = f(*grid(m)), f(*grid(m//2))
            if abs(two_grids(*pair) - exact) <= allowed: break
        r = head_start(f, n_small, n)[1]; u_q, u_h = uses_needed(b, allowed), uses_needed(r, allowed); b_small = f(*grid(n_small))
        rows.append({"problem": name, "n": n, "small n": n_small, "uses, quantum": u_q, "uses, hybrid": u_h, "quantum": u_q*solver_gates(n, u_q)*1e-6,
                     "hybrid": 5*seconds(lambda: fft_solver(b_small)) + u_h*(solver_gates(n, u_h) + loading_gates(4*(n_small+1)**2, u_h))*1e-6,      # 5x: the small solve, plus 4 table entries per cell
                     "FFT/DST": seconds(lambda: fft_solver(b)), "FFT/DST, two small grids": seconds(lambda: two_grids(*pair), 21), "which two": f"{m//2} and {m}"})
    shift = abs(mean(fft_solver(r - four_per_cell(r, n_small))))
    print(f"{name}, n = {n}: loading the leftover as {4*(n_small+1)**2:,} numbers changes the mean by {shift:.0e} (allowed: {allowed:.0e})")
TIMES = pd.DataFrame(rows); print("seconds to get the mean"); print(TIMES.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

# ## 6. Figures

# 6. Two figures: what measuring costs, and how long each solver takes
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
plt.rcdefaults()
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "axes.titlelocation": "left", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
ORANGE, PURPLE, TEAL, GREY = "#A8380A", "#5E4B9C", "#17665B", "#5A5A5A"

# Figure 1: error of the readout against the number of shots
fig1, ax = plt.subplots(figsize=(3.36, 2.6)); fig1.subplots_adjust(0.17, 0.165, 0.985, 0.975)
x = SHOTS["shots per circuit"].values
for col, lab, colour, mark in (("quantum, error", "Quantum", ORANGE, "o"), ("hybrid, error", "Hybrid", PURPLE, "s")):
    y = SHOTS[col].values; ax.errorbar(x, y, yerr=y/np.sqrt(2*SHOTS.repeats.values), color=colour, marker=mark, ms=3.6, lw=1.4, elinewidth=0.9, capsize=0)
    ax.annotate(lab, (x[3], y[3]), xytext=(4, 5), textcoords="offset points", color=colour)
ax.axhline(GRID_ERROR, color=GREY, lw=1.2, ls=(0, (5, 2)), zorder=1); ax.annotate("Error of the grid", (12, GRID_ERROR), xytext=(0, 4), textcoords="offset points", color=GREY)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(10, 2.2e5); ax.set_ylim(2e-7, 4e-2)
ax.set_xticks([1e1, 1e2, 1e3, 1e4, 1e5]); ax.set_xticklabels(["10", "100", "1k", "10k", "100k"]); ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator()); ax.grid(axis="y", color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
ax.set_xlabel("Shots (runs of the circuit)"); ax.set_ylabel("Readout error of the mean")
# Shows: three_solvers_shots.png: Readout error of the mean at n = 31: line plot, shots across, error up, quantum and hybrid, with the grid's own error as a flat line. With 1,024 shots the error is 1.61e-03 for quantum and 9.53e-06 for hybrid.
# Changed: three_solvers_shots.png: the dashed line is named for what it is, the grid's own error, which all three solvers share.
# Methods: three_solvers_shots.png
# 1. Each circuit ran 2,097,152 shots on Qiskit's sampler, for the paper's problem at n = 31. The hybrid starts from n = 7.
# 2. The shots were split into many smaller experiments, and each one gave an estimate of the mean.
# 3. Each point is the typical (root mean square) distance from the FFT/DST answer on the same grid. Bars show its standard error.
# 4. The dashed line is how far the FFT/DST answer on this grid is from the exact mean. Both axes are logarithmic.
fig1.savefig("three_solvers_shots.png")

# Figure 2: time to get the mean
fig2, axes = plt.subplots(1, 2, figsize=(6.85, 2.9), sharey=True); fig2.subplots_adjust(0.085, 0.15, 0.80, 0.92, wspace=0.07)
lines = [("quantum", "Quantum (estimated)", ORANGE, "o", "-", True), ("hybrid", "Hybrid (estimated)", PURPLE, "s", "-", True), ("FFT/DST", "FFT/DST, full grid", TEAL, "^", "-", True),
         ("FFT/DST, two small grids", "FFT/DST,\ntwo small grids", TEAL, "v", (0, (3, 1.6)), False)]
for ax, (name, title) in zip(axes, (("paper's problem", "The paper's test problem"), ("f = 1", "$f$ = 1"))):
    t = TIMES[TIMES.problem == name].set_index("n")
    for col, lab, colour, mark, dash, full in lines:
        ax.plot(t.index, t[col], color=colour, marker=mark, ms=3.8, lw=1.4, ls=dash, mfc=colour if full else "white")
        if ax is axes[1]: ax.annotate(lab, (t.index[-1], t[col].iloc[-1]), xytext=(9, 0), textcoords="offset points", va="center", color=colour, annotation_clip=False, linespacing=1.1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(105, 5000); ax.set_ylim(1.5e-5, 4e5); ax.set_title(title)
    ax.set_xticks(t.index); ax.set_xticklabels([str(k) for k in t.index]); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlabel("Grid points per side, $n$")
    ax.set_yticks([1e-4, 1e-2, 1, 60, 3600, 86400]); ax.set_yticklabels(["0.1 ms", "10 ms", "1 s", "1 min", "1 h", "1 day"]); ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("Time for the mean")
# Shows: three_solvers_times.png: Time to get the mean: two line plots, grid points per side across, time up, for quantum, hybrid, FFT/DST and FFT/DST on two small grids. At n = 4095, paper's problem: 84,400 s, 1.12 s, 0.549 s and 0.000295 s.
# Changed: three_solvers_times.png: same picture, drawn with plain Matplotlib settings.
# Methods: three_solvers_times.png
# 1. Every method gets the mean at least as well as FFT/DST does on the full grid.
# 2. FFT/DST times are medians of repeated runs on one computer. The solve is timed, not the setup of f.
# 3. Quantum and hybrid are estimates: uses of the circuit times Toffoli gates per use, one microsecond per gate, one gate after another.
# 4. The hybrid starts from a grid 16 times coarser and pays for loading the leftover. Quantum alone doesn't pay for loading f.
# 5. Two small grids are combined as (4 fine - coarse)/3. Both axes are logarithmic.
fig2.savefig("three_solvers_times.png")
print("saved three_solvers_shots.png and three_solvers_times.png")
plt.close("all")

# ## 7. Today's hardware: IBM noise, or a real IBM machine
#
# With `RUN_ON_IBM = False` this uses Qiskit's saved copy of ibm_fez, with its error rates. `small grid alone` is the hybrid's error before the quantum step.
#
# Set `RUN_ON_IBM = True` to send the same circuits to the real machine. It uses the IBM account saved on your computer, so don't put your API key in this file. That setting has only been tested with a stand-in, not on the real machine.

# 7. Today's hardware: the same measurement with the noise of ibm_fez added to the simulator
RUN_ON_IBM, MACHINE = False, "ibm_fez"     # True sends the circuits to the real machine. It uses the IBM account saved on your computer, so don't type your key here.
for package in ("qiskit_aer", "qiskit_ibm_runtime"):
    if importlib.util.find_spec(package) is None: subprocess.run([sys.executable, "-m", "pip", "install", "-q", package.replace("_", "-")], check=True)
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeFez
backend = QiskitRuntimeService().backend(MACHINE) if RUN_ON_IBM else FakeFez()      # FakeFez is a copy of ibm_fez with its error rates, run on Qiskit Aer
sampler = SamplerV2(mode=backend)
if not RUN_ON_IBM: sampler.options.simulator.seed_simulator = 1

f, exact = PROBLEMS["paper's problem"]; jobs = []
for n_small, n in ((1, 3), (3, 7)):
    v, r = head_start(f, n_small, n); full = mean(fft_solver(f(*grid(n))))
    for solver, start, data in (("quantum", 0.0, f(*grid(n))), ("hybrid", mean(v), r)):
        for sign, part in signed_parts(data):
            c, weight = mean_circuit(part)
            tries = [transpile(c, backend, optimization_level=3, seed_transpiler=s) for s in range(5)]        # fit the circuit to the machine, keep the shortest
            jobs.append(dict(n=n, solver=solver, start=start, full=full, weight=sign*weight, circuit=min(tries, key=lambda t: t.num_nonlocal_gates())))
job = sampler.run([j["circuit"] for j in jobs], shots=10_000)
if RUN_ON_IBM: print("job id (write this down, it lets you load the results again):", job.job_id())
for j, res in zip(jobs, job.result()): j["part"] = j["weight"]*np.sqrt(good_shots(res.data.meas).mean())

rows = []
for n in (3, 7):
    for solver in ("quantum", "hybrid"):
        js = [j for j in jobs if j["n"] == n and j["solver"] == solver]; got = js[0]["start"] + sum(j["part"] for j in js); full = js[0]["full"]
        rows.append({"n": n, "solver": solver, "circuits": len(js), "two-qubit gates": max(j["circuit"].num_nonlocal_gates() for j in js), "depth": max(j["circuit"].depth() for j in js),
                     "FFT/DST": full, "measured": got, "error": f"{got/full-1:+.1%}", "small grid alone": f"{js[0]['start']/full-1:+.1%}" if solver == "hybrid" else ""})
NOISY = pd.DataFrame(rows); print("machine:", MACHINE if RUN_ON_IBM else "simulated ibm_fez"); print(NOISY.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

# ## 8. Extra: the same race at 4 to 14 digits, in 2D and 3D
#
# This checks that the result in Section 5 doesn't depend on the accuracy you ask for. The hybrid may pick its best small grid each time. FFT/DST may use one, two or three grids. Large cases follow the trends measured on smaller grids.

# 8. Extra: the same race at 4 to 14 digits, in 2D and 3D. Beyond the grids run here, errors and leftovers follow their measured trends
from functools import reduce
g, minus_g2 = (lambda x: x*(1-x)*np.exp(x)), (lambda x: (x*x+3*x)*np.exp(x))                     # the paper's problem is u = g(x) g(y) [g(z)]; minus_g2 is -g''
k = np.arange(1, 4002, 2.0); s2 = k[:, None]**2 + k**2; s = np.sqrt(s2)
EXACT = {("paper's problem", 2): PROBLEMS["paper's problem"][1], ("f = 1", 2): PROBLEMS["f = 1"][1], ("paper's problem", 3): (3-np.e)**3,
         ("f = 1", 3): float(512/np.pi**8*np.sum((np.pi**2/8 - np.pi/(4*s)*np.tanh(np.pi*s/2))/s2/(k[:, None]*k)**2))}
def f_on(x, d, name):
    if name == "f = 1": return np.ones((len(x),)*d)
    return sum(reduce(np.multiply.outer, [minus_g2(x) if i == j else g(x) for j in range(d)]) for i in range(d))
def fft_solver_d(b):
    """Solver 1 in any number of dimensions."""
    n = b.shape[0]; lam = 4*(n+1)**2*np.sin(np.pi*np.arange(1, n+1)/(2*(n+1)))**2
    return idstn(dstn(b, type=1)/reduce(np.add.outer, [lam]*b.ndim), type=1)
def solve_on(n, d, name): return fft_solver_d(f_on(np.arange(1, n+1)/(n+1), d, name))
def leftover_over_f(n, d, name, grids):
    """Size of the leftover f + Laplace(v) over the size of f. The head start v comes from grid n, or (grids = 2) from n and the next smaller grid combined."""
    spline = lambda xs, v, x, axis, order=0: make_interp_spline(xs, v, k=7, axis=axis)(x, nu=order)
    N = n+1; xs = np.arange(N+1)/N; v = np.pad(solve_on(n, d, name), 1)
    if grids == 2:
        c = (v[(slice(None, None, 2),)*d] - np.pad(solve_on(N//2-1, d, name), 1))/3
        for i in range(d): c = spline(xs[::2], c, xs, i)
        v = v + c
    x = ((np.arange(N)[:, None] + 0.5 + np.array([-1, 1])/np.sqrt(12))/N).ravel(); lap = 0       # two sample points per cell along each axis
    for i in range(d):
        w = v
        for j in range(d): w = spline(xs, w, x, j, 2 if i == j else 0)
        lap = lap + w
    f = f_on(x, d, name); return np.sqrt(np.mean((f+lap)**2)/np.mean(f**2)), np.sqrt(np.mean(f**2))
def solver_gates_d(n, uses, d):
    """solver_gates in d dimensions (the same number in 2D). The sine table is one big lookup, or two small ones joined by the angle-sum formula."""
    q = int(log2(n+1)); bt = ceil(log2(10*uses)); bx = ceil(log2(10*uses/(d*np.sin(np.pi/(2*(n+1)))**2)))
    table = min(lookup_cost(n+1, bx) + erase_cost(n+1), 4*lookup_cost(2**((q+1)//2), bx) + 4*product_cost(bx, bx))
    return 2*d*q*(q+1) + 4*d*(q-1) + d*table + sum(bx-1+i for i in range(d-1)) + 2*product_cost(bx+d-1, bt) + bt+bx+d-2
last = TIMES[(TIMES.problem == "paper's problem") & (TIMES.n == 4095)].iloc[0]
assert solver_gates_d(4095, last["uses, quantum"], 2) == solver_gates(4095, last["uses, quantum"])
b3 = f_on(np.arange(1, 256)/256, 3, "paper's problem"); PER_UNKNOWN = {2: last["FFT/DST"]/4095**2, 3: seconds(lambda: fft_solver_d(b3), 3)/255**3}      # seconds of FFT/DST per unknown, timed here

rows = []
for d, starts, sizes in ((2, (15, 31, 63, 127, 255), (15, 31, 63, 127, 255, 511, 1023)), (3, (15, 31, 63, 127), (15, 31, 63, 127, 255))):
    for name in PROBLEMS:
        exact = EXACT[name, d]; m1 = {n: float(solve_on(n, d, name).sum())/(n+1)**d for n in (7, *sizes)}
        m2 = {n: (4*m1[n]-m1[n//2])/3 for n in sizes}; m3 = {n: (16*m2[n]-m2[n//2])/15 for n in sizes[1:]}                    # two and three grids combined
        err = {j: {n: abs(v-exact) for n, v in m.items() if abs(v/exact-1) > 1e-14} for j, m in ((1, m1), (2, m2), (3, m3))}  # leave out pure rounding error
        left = {j: {n: leftover_over_f(n, d, name, j) for n in starts} for j in (1, 2)}; size_f = left[1][starts[-1]][1]
        def trend(v): a, b = sorted(v)[-2:]; return b, v[b]/v[a]                                 # the last grid, and how much its value shrinks when n doubles
        def leftover(j, n):
            v = {i: x[0] for i, x in left[j].items()}; b, ratio = trend(v); return v[n] if n in v else v[b]*ratio**log2((n+1)/(b+1))
        def classical(j, target):                                                                # seconds with j grids
            b, ratio = trend(err[j]); N = (b+1)*2**(log2(target/err[j][b])/log2(ratio)); return PER_UNKNOWN[d]*N**d*sum(2.0**(-d*i) for i in range(j))
        for digits in (4, 6, 8, 10, 12, 14):
            target = 10.0**-digits*exact; b = max(err[1])
            q = ceil(log2(2*err[1][b]*(b+1)**2/target)/2); n = 2**q-1; lam = d*4.0**(q+1)*np.sin(np.pi/2**(q+1))**2       # quantum grid: half the error from the grid, half from the readout
            u0 = size_f/(lam*target/2); alone = u0*solver_gates_d(n, u0, d)*1e-6; best = np.inf
            for qs in range(4, q):                                                               # hybrid: try every small grid, with one or two grids as the head start
                for j in (1, 2):
                    u = max(leftover(j, 2**qs-1)*size_f/(lam*target/2), 1.0)
                    best = min(best, PER_UNKNOWN[d]*2.0**(d*qs)*(2**d + 1 + (j-1)*2.0**-d) + u*(solver_gates_d(n, u, d) + loading_gates(2**(d*(qs+1)), u))*1e-6)
            rows.append({"problem": name, "dim": d, "digits": digits, "quantum": alone, "best hybrid": best, "FFT/DST, 1 grid": classical(1, target), "2 grids": classical(2, target), "3 grids": classical(3, target)})
DIGITS = pd.DataFrame(rows); DIGITS["best hybrid / best FFT/DST"] = DIGITS["best hybrid"]/DIGITS[["FFT/DST, 1 grid", "2 grids", "3 grids"]].min(axis=1)
print("seconds to get the mean"); print(DIGITS.to_string(index=False, float_format=lambda v: f"{v:.2g}"))
print(f"the best hybrid is at least {DIGITS['best hybrid / best FFT/DST'].min():.0f} times slower than the best FFT/DST choice")
