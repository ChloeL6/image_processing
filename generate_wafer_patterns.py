"""
Generate synthetic wafer maps for 9 defect patterns (WM-811K style):
    Center, Donut, Edge-Local, Edge-Ring, Local, Scratch, Random, Near-full, none

Pixel values:
    0 = outside the wafer (dark blue)
    1 = passing die       (green)
    2 = defective die     (yellow)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ---------------- settings ----------------
N_PER_CLASS = 100
OUT_DIR = "wafer_dataset"
SIZE_RANGE = (40, 64)        # wafer map is SIZE x SIZE dies (random per image)
SEED = 42
# ------------------------------------------

CMAP = ListedColormap(["#2b0a6b", "#3f9f8a", "#f4e842"])  # bg, pass, fail


# =============== helpers ===============
class Wafer:
    """Holds the grid, geometry and the wafer mask for one wafer map."""

    def __init__(self, rng):
        self.rng = rng
        self.size = int(rng.integers(*SIZE_RANGE))
        s = self.size
        self.yy, self.xx = np.mgrid[0:s, 0:s]
        self.c = (s - 1) / 2
        self.R = s / 2
        self.dist = np.hypot(self.xx - self.c, self.yy - self.c)
        self.mask = self.dist <= self.R - 0.5
        self.wm = np.zeros((s, s), dtype=np.uint8)
        self.wm[self.mask] = 1

    def add_noise(self, lo=0.01, hi=0.05):
        """Sparse random defective dies over the whole wafer."""
        d = self.rng.uniform(lo, hi)
        self.wm[self.mask & (self.rng.random(self.wm.shape) < d)] = 2

    def fill(self, region, density=(0.93, 1.0)):
        """Mark dies in `region` as defective with a given (ragged) density."""
        d = self.rng.uniform(*density)
        keep = self.rng.random(self.wm.shape) < d
        self.wm[self.mask & region & keep] = 2

    def ellipse(self, cx, cy, ax, ay, theta=0.0):
        """Boolean mask of a rotated ellipse."""
        x, y = self.xx - cx, self.yy - cy
        ct, st = np.cos(theta), np.sin(theta)
        xr = x * ct + y * st
        yr = -x * st + y * ct
        return (xr / ax) ** 2 + (yr / ay) ** 2 <= 1


# =============== patterns ===============
def center(rng):
    w = Wafer(rng)
    w.add_noise()
    r = rng.uniform(0.18, 0.32) * w.R
    j = 0.06 * w.R
    blob = w.ellipse(w.c + rng.uniform(-j, j), w.c + rng.uniform(-j, j),
                     r * rng.uniform(0.85, 1.15), r * rng.uniform(0.85, 1.15))
    w.fill(blob)
    return w.wm


def donut(rng):
    w = Wafer(rng)
    w.add_noise()
    j = 0.05 * w.R
    cx, cy = w.c + rng.uniform(-j, j), w.c + rng.uniform(-j, j)
    d = np.hypot(w.xx - cx, w.yy - cy)
    r_in = rng.uniform(0.10, 0.20) * w.R
    r_out = rng.uniform(0.35, 0.50) * w.R
    w.fill((d >= r_in) & (d <= r_out))
    return w.wm


def edge_local(rng):
    w = Wafer(rng)
    w.add_noise()
    ang = rng.uniform(0, 2 * np.pi)
    rad = rng.uniform(0.85, 0.97) * w.R
    cx, cy = w.c + rad * np.cos(ang), w.c + rad * np.sin(ang)
    blob = w.ellipse(cx, cy, rng.uniform(0.15, 0.28) * w.R,
                     rng.uniform(0.08, 0.14) * w.R, theta=ang + np.pi / 2)
    w.fill(blob)
    return w.wm


def edge_ring(rng):
    w = Wafer(rng)
    w.add_noise()
    width = rng.uniform(0.03, 0.08) * w.R * 2
    w.fill(w.dist >= (w.R - 0.5 - width), density=(0.85, 1.0))
    return w.wm


def local(rng):
    w = Wafer(rng)
    w.add_noise()
    ang = rng.uniform(0, 2 * np.pi)
    rad = rng.uniform(0.25, 0.55) * w.R
    cx, cy = w.c + rad * np.cos(ang), w.c + rad * np.sin(ang)
    a = rng.uniform(0.15, 0.28) * w.R
    b = rng.uniform(0.10, 0.20) * w.R
    theta = rng.uniform(0, np.pi)
    blob = w.ellipse(cx, cy, a, b, theta)
    if rng.random() < 0.6:   # crescent: cut a shifted ellipse out of the blob
        sh = rng.uniform(0.3, 0.6) * b
        blob &= ~w.ellipse(cx + sh * np.cos(theta + np.pi / 2),
                           cy + sh * np.sin(theta + np.pi / 2), a, b, theta)
    w.fill(blob, density=(0.92, 1.0))
    return w.wm


def scratch(rng):
    w = Wafer(rng)
    w.add_noise()
    s = w.size
    t = np.linspace(0, 1, 600)[:, None]
    for _ in range(int(rng.integers(1, 4))):
        # two end points on the wafer boundary + a random control point -> curve
        a0, a1 = rng.uniform(0, 2 * np.pi, 2)
        p0 = np.array([w.c + w.R * np.cos(a0), w.c + w.R * np.sin(a0)])
        p2 = np.array([w.c + w.R * np.cos(a1), w.c + w.R * np.sin(a1)])
        p1 = (p0 + p2) / 2 + rng.normal(0, 0.35 * w.R, 2)
        pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        ix = np.clip(np.round(pts[:, 0]).astype(int), 0, s - 1)
        iy = np.clip(np.round(pts[:, 1]).astype(int), 0, s - 1)
        line = np.zeros((s, s), dtype=bool)
        line[iy, ix] = True
        w.wm[w.mask & line] = 2
    return w.wm


def random_(rng):
    w = Wafer(rng)
    w.add_noise(0.25, 0.50)
    return w.wm


def near_full(rng):
    w = Wafer(rng)
    w.add_noise(0.90, 0.98)
    return w.wm


def none(rng):
    w = Wafer(rng)
    w.add_noise(0.005, 0.04)
    return w.wm


PATTERNS = {
    "Center": center,
    "Donut": donut,
    "Edge-Local": edge_local,
    "Edge-Ring": edge_ring,
    "Local": local,
    "Scratch": scratch,
    "Random": random_,
    "Near-full": near_full,
    "none": none,
}


# =============== saving ===============
def save_png(wm, path):
    fig = plt.figure(figsize=(2.3, 2.3), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(wm, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def save_montage(examples, path):
    fig, axes = plt.subplots(3, 3, figsize=(8, 8.5))
    for ax, (name, wm) in zip(axes.ravel(), examples.items()):
        ax.imshow(wm, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(name, fontsize=13, fontweight="bold", y=-0.12)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    all_maps, all_labels, examples = [], [], {}
    for name, fn in PATTERNS.items():
        cls_dir = os.path.join(OUT_DIR, name)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(N_PER_CLASS):
            wm = fn(rng)
            save_png(wm, os.path.join(cls_dir, f"{name}_{i:03d}.png"))
            all_maps.append(wm)
            all_labels.append(name)
            if i == 0:
                examples[name] = wm
        print(f"{name:<11} -> {N_PER_CLASS} images")

    # raw arrays (sizes differ per wafer, so store as an object array)
    np.save(os.path.join(OUT_DIR, "maps.npy"),
            np.array(all_maps, dtype=object), allow_pickle=True)
    np.save(os.path.join(OUT_DIR, "labels.npy"), np.array(all_labels))
    save_montage(examples, os.path.join(OUT_DIR, "montage.png"))
    print(f"Done. Output in '{OUT_DIR}/'")


if __name__ == "__main__":
    main()