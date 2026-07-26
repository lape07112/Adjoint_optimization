import os, sys, re, gzip
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def open_of(path):
    for p in [path, path + ".gz"]:
        if os.path.exists(p):
            if p.endswith(".gz"):
                return gzip.open(p, "rt", encoding="latin-1")
            return open(p, "r", encoding="latin-1")
    raise FileNotFoundError(f"Файл не найден: {path}")

def strip_header(txt):
    txt = re.sub(r'/\*.*?\*/', '', txt, flags=re.DOTALL)
    txt = re.sub(r'//[^\n]*', '', txt)
    txt = re.sub(r'FoamFile\s*\{[^}]*\}', '', txt, flags=re.DOTALL)
    return txt

def read_points(path):
    """Читает points файл → numpy (N,3)."""
    with open_of(path) as f:
        txt = strip_header(f.read())
    found = re.findall(r'\(([^()]+)\)', txt)
    pts = []
    for p in found:
        v = p.split()
        if len(v) == 3:
            try:
                pts.append([float(x) for x in v])
            except:
                pass
    if not pts:
        raise ValueError(f"Не прочитаны точки из {path}")
    return np.array(pts)

def read_faces(path):
    """Читает faces файл → list of lists."""
    with open_of(path) as f:
        txt = strip_header(f.read())
    faces = []
    for m in re.finditer(r'\d+\(([^)]+)\)', txt):
        faces.append([int(x) for x in m.group(1).split()])
    return faces

def read_boundary(path):
    """Читает boundary → dict {name: {nFaces, startFace}}."""
    with open_of(path) as f:
        txt = strip_header(f.read())
    patches = {}
    for m in re.finditer(r'(\w+)\s*\{([^}]*)\}', txt, re.DOTALL):
        name, body = m.group(1), m.group(2)
        nf = re.search(r'nFaces\s+(\d+)', body)
        sf = re.search(r'startFace\s+(\d+)', body)
        if nf and sf:
            patches[name] = {'nFaces': int(nf.group(1)),
                             'startFace': int(sf.group(1))}
    return patches

def get_wing_xy(points_path, const_mesh="constant/polyMesh"):
    """
    points_path — путь к файлу points (начальному или финальному)
    const_mesh  — папка с faces и boundary (всегда constant/polyMesh)
    """
    pts = read_points(points_path)
    faces = read_faces(os.path.join(const_mesh, "faces"))
    bnd   = read_boundary(os.path.join(const_mesh, "boundary"))

    if "wing" not in bnd:
        raise ValueError(f"Патч 'wing' не найден. Есть: {list(bnd.keys())}")

    sf = bnd["wing"]["startFace"]
    nf = bnd["wing"]["nFaces"]

    # Собрать индексы точек патча wing
    ids = set()
    for fi in range(sf, sf + nf):
        if fi < len(faces):
            ids.update(faces[fi])

    wing_pts = pts[sorted(ids)]

    # Взять только z_min плоскость
    z_min = wing_pts[:, 2].min()
    mask  = np.abs(wing_pts[:, 2] - z_min) < 1e-6
    xy    = wing_pts[mask, :2]
    xy    = np.unique(np.round(xy, 8), axis=0)
    print(f"  wing: {nf} граней, {len(xy)} уникальных точек на z={z_min:.4f}")
    return xy

def sort_contour(xy):

    from scipy.spatial import KDTree
    pts = xy.copy()
    n = len(pts)
    visited = np.zeros(n, dtype=bool)

    start = np.argmin(pts[:, 0])
    order = [start]
    visited[start] = True

    tree = KDTree(pts)
    current = start
    for _ in range(n - 1):
        dists, idxs = tree.query(pts[current], k=min(10, n))
        for idx in idxs[1:]:  # пропустить себя
            if not visited[idx]:
                order.append(idx)
                visited[idx] = True
                current = idx
                break

    s = pts[order]
    return np.vstack([s, s[0]])

def find_last_points():
    dirs = []
    for d in os.listdir("."):
        if re.match(r'^0\.\d+$', d) and os.path.isdir(d):
            pm = os.path.join(d, "polyMesh")
            pts = os.path.join(pm, "points")
            if os.path.exists(pts) or os.path.exists(pts + ".gz"):
                dirs.append(d)
    if not dirs:
        raise FileNotFoundError("Папки итераций 0.XXXXX/polyMesh/points не найдены")
    dirs.sort(key=float)
    last = dirs[-1]
    print(f"[*] Последняя итерация: {last}")
    pts = os.path.join(last, "polyMesh", "points")
    return pts  # open_of сам добавит .gz если нужно

def read_cd():
    if os.path.exists("OptView.hst"):
        try:
            from pyoptsparse import History
            hist = History("OptView.hst", flag="r")
            data = hist.getValues(names=hist.getObjNames(),
                                  major=True, scale=False)
            for k, v in data.items():
                if "CD" in k.upper():
                    arr = np.array(v).flatten()
                    return arr[0], arr[-1]
        except:
            pass
    if os.path.exists("log_opt.txt"):
        cd = []
        with open("log_opt.txt") as f:
            for line in f:
                if "CD-part1-force:" in line:
                    try:
                        cd.append(float(line.split(":")[-1].strip()))
                    except:
                        pass
        if cd:
            return cd[0], cd[-1]
    return None, None


def main():
    print("=" * 55)
    print("  СРАВНЕНИЕ ФОРМ ДО И ПОСЛЕ ОПТИМИЗАЦИИ")
    print("=" * 55)

    CONST = "constant/polyMesh"

    # Исходная форма
    print("\n[1] Исходная форма (constant/polyMesh/points):")
    try:
        xy_i = get_wing_xy(os.path.join(CONST, "points"), CONST)
    except Exception as e:
        print(f"  [!] {e}"); sys.exit(1)

    # Финальная форма
    print("\n[2] Финальная форма (0.XXXXX/polyMesh/points.gz):")
    try:
        final_pts_path = find_last_points()
        # faces и boundary берём из constant — топология не меняется!
        xy_f = get_wing_xy(final_pts_path, CONST)
    except Exception as e:
        print(f"  [!] {e}"); sys.exit(1)

    c_i = sort_contour(xy_i)
    c_f = sort_contour(xy_f)
    CD0, CDf = read_cd()

    # Сдвигаем оба контура так чтобы передние точки совпадали
    x_front_i = c_i[:, 0].min()
    x_front_f = c_f[:, 0].min()
    shift = x_front_i - x_front_f   
    c_f = c_f.copy()
    c_f[:, 0] += shift
    xy_f = xy_f.copy()
    xy_f[:, 0] += shift
    print(f"[*] Сдвиг финальной формы по X: {shift:+.4f} м (выравнивание передней точки)")

    fig, ax = plt.subplots(figsize=(9, 8))

    ax.fill(c_i[:, 0], c_i[:, 1], color="#AED6F1", alpha=0.35, zorder=1)
    ax.fill(c_f[:, 0], c_f[:, 1], color="#F1948A", alpha=0.35, zorder=2)

    ax.plot(c_i[:, 0], c_i[:, 1], "b-",  lw=2.5,
            label="Исходный цилиндр", zorder=3)
    ax.plot(c_f[:, 0], c_f[:, 1], "r-",  lw=2.5,
            label="Оптимизированная форма", zorder=4)

    ax.annotate("", xy=(0.78, 0), xytext=(-0.78, 0),
                arrowprops=dict(arrowstyle="-|>", color="#666",
                                lw=1.5, mutation_scale=14))
    ax.text(-0.76, 0.04, "$U_\\infty$", color="#666", fontsize=11)

    # Блок CD
    if CD0 and CDf:
        red = (CD0 - CDf) / CD0 * 100
        txt = (f"$C_D^{{\\rm нач}}$ = {CD0:.4f}\n"
               f"$C_D^{{\\rm фин}}$ = {CDf:.4f}\n"
               f"Снижение = {red:.1f}%")
        ax.text(0.02, 0.98, txt, transform=ax.transAxes,
                fontsize=11, va="top",
                bbox=dict(boxstyle="round,pad=0.4",
                          facecolor="lightyellow",
                          edgecolor="gray", alpha=0.9))

    # Размеры финальной формы
    xs = xy_f[:, 0].max() - xy_f[:, 0].min()
    ys = xy_f[:, 1].max() - xy_f[:, 1].min()
    ax.text(0.98, 0.02,
            f"X = {xs:.3f} м,  Y = {ys:.3f} м\nX/Y = {xs/ys:.3f}",
            transform=ax.transAxes, fontsize=9,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor="lightcyan",
                      edgecolor="gray", alpha=0.9))

    ax.set_aspect("equal")
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.80, 0.80)
    ax.set_xlabel("x, м", fontsize=12)
    ax.set_ylabel("y, м", fontsize=12)
    ax.set_title("Форма обтекаемого тела: до и после оптимизации",
                 fontsize=13, fontweight="bold", pad=15)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("shape_comparison.png", dpi=150, bbox_inches="tight")
    print("\n[*] Сохранено: shape_comparison.png")

    print("\n" + "=" * 55)
    r_i = np.sqrt(xy_i[:,0]**2 + xy_i[:,1]**2)
    r_f = np.sqrt(xy_f[:,0]**2 + xy_f[:,1]**2)
    print(f"  Исходный:  R = {r_i.mean():.4f} ± {r_i.std():.5f} м")
    print(f"  Финальный: R_min={r_f.min():.4f}  R_max={r_f.max():.4f} м")
    print(f"  Размер X×Y: {xs:.4f} × {ys:.4f} м  (X/Y = {xs/ys:.3f})")
    if CD0 and CDf:
        print(f"  CD: {CD0:.4f} → {CDf:.4f}  (-{(CD0-CDf)/CD0*100:.1f}%)")
    print("=" * 55)

if __name__ == "__main__":
    main()
