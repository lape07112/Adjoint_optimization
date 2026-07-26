import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # без GUI — работает в контейнере
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def read_from_hst(fname="OptView.hst"):

    try:
        from pyoptsparse import History
        hist = History(fname, flag="r")
        dvNames  = hist.getDVNames()
        conNames = hist.getConNames()
        objNames = hist.getObjNames()
        print(f"[HST] Найдено: objectives={objNames}, constraints={conNames}")

        data = hist.getValues(names=objNames + conNames, major=True, scale=False)
        iters = np.arange(1, len(list(data.values())[0]) + 1)

        CD_hist, CL_hist = None, None
        for key in data:
            arr = np.array(data[key]).flatten()
            if "CD" in key.upper() and CD_hist is None:
                CD_hist = arr
            if "CL" in key.upper() and CL_hist is None:
                CL_hist = arr

        return iters, CD_hist, CL_hist, True

    except Exception as e:
        print(f"[HST] Не удалось прочитать {fname}: {e}")
        return None, None, None, False


def read_from_log(fname="log_opt.txt"):
    CD_hist, CL_hist = [], []
    try:
        with open(fname) as f:
            for line in f:
                # Формат DAFoam: "CD-part1-force: 0.5718..."
                if "CD-part1-force:" in line:
                    try:
                        CD_hist.append(float(line.split(":")[-1].strip()))
                    except:
                        pass
                if "CL-part1-force:" in line:
                    try:
                        CL_hist.append(float(line.split(":")[-1].strip()))
                    except:
                        pass

        if not CD_hist:
            return None, None, None, False

        iters = np.arange(1, len(CD_hist) + 1)
        CD_arr = np.array(CD_hist)
        CL_arr = np.array(CL_hist) if CL_hist else None
        return iters, CD_arr, CL_arr, True

    except Exception as e:
        print(f"[LOG] Не удалось прочитать {fname}: {e}")
        return None, None, None, False


def read_from_cd_history(fname="CD_history.txt"):
        try:
        data = np.loadtxt(fname, comments="#")
        iters = np.arange(1, len(data) + 1)
        return iters, data, None, True
    except Exception as e:
        print(f"[TXT] Не удалось прочитать {fname}: {e}")
        return None, None, None, False


iters, CD_hist, CL_hist, ok = read_from_hst("OptView.hst")

if not ok:
    print("[*] Пробуем log_opt.txt...")
    iters, CD_hist, CL_hist, ok = read_from_log("log_opt.txt")

if not ok:
    print("[*] Пробуем CD_history.txt...")
    iters, CD_hist, CL_hist, ok = read_from_cd_history("CD_history.txt")

if not ok or CD_hist is None or len(CD_hist) == 0:
    print("[!] Данные не найдены. Убедись что запущена оптимизация и есть OptView.hst / log_opt.txt")
    exit(1)

print(f"[*] Загружено {len(CD_hist)} точек")
print(f"    CD: min={CD_hist.min():.4f}, max={CD_hist.max():.4f}, "
      f"initial={CD_hist[0]:.4f}, final={CD_hist[-1]:.4f}")


has_CL = CL_hist is not None and len(CL_hist) == len(CD_hist)
n_plots = 2 if has_CL else 1

fig = plt.figure(figsize=(14, 5 * n_plots))
gs  = gridspec.GridSpec(n_plots, 1, hspace=0.4)

# ── График CD ────────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0])
ax1.plot(iters, CD_hist, "b-o", markersize=3, linewidth=1.5, label="$C_D$ per iteration")
ax1.axhline(CD_hist[0],  color="gray",  linestyle="--", alpha=0.7, label=f"Initial $C_D$ = {CD_hist[0]:.4f}")
ax1.axhline(CD_hist[-1], color="green", linestyle="--", alpha=0.7, label=f"Final $C_D$   = {CD_hist[-1]:.4f}")

reduction = (CD_hist[0] - CD_hist[-1]) / CD_hist[0] * 100
ax1.set_title(f"Drag Coefficient History  |  Reduction: {reduction:.1f}%", fontsize=13, fontweight="bold")
ax1.set_xlabel("CFD Evaluation #", fontsize=11)
ax1.set_ylabel("$C_D$", fontsize=12)
ax1.legend(fontsize=10)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.set_xlim(left=1)

# Аннотация минимума
idx_min = np.argmin(CD_hist)
ax1.annotate(f"min={CD_hist[idx_min]:.4f}",
             xy=(iters[idx_min], CD_hist[idx_min]),
             xytext=(iters[idx_min] + max(1, len(iters)*0.05), CD_hist[idx_min] + 0.01),
             arrowprops=dict(arrowstyle="->", color="red"),
             color="red", fontsize=9)

# ── График CL ────────────────────────────────────────────────────────────────
if has_CL:
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(iters, CL_hist, "r-o", markersize=3, linewidth=1.5, label="$C_L$ per iteration")
    ax2.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax2.set_title("Lift Coefficient History", fontsize=13, fontweight="bold")
    ax2.set_xlabel("CFD Evaluation #", fontsize=11)
    ax2.set_ylabel("$C_L$", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.set_xlim(left=1)

plt.savefig("coefficients_history.png", dpi=150, bbox_inches="tight")
print("[*] График сохранён: coefficients_history.png")

print("\n" + "="*50)
print("     ИТОГИ ОПТИМИЗАЦИИ")
print("="*50)
print(f"  Начальный CD:    {CD_hist[0]:.6f}")
print(f"  Финальный CD:    {CD_hist[-1]:.6f}")
print(f"  Минимальный CD:  {CD_hist.min():.6f}  (итерация {idx_min+1})")
print(f"  Снижение CD:     {reduction:.2f}%")
print(f"  Всего итераций:  {len(CD_hist)}")
if has_CL:
    print(f"  Начальный CL:    {CL_hist[0]:.6f}")
    print(f"  Финальный CL:    {CL_hist[-1]:.6f}")
print("="*50)
