"""Run python plot.py with Matplotlib 3.10.7 to render the included measurements.
To refresh them, pass the H100 results ZIP and the directory containing the
golden4 and host40 exports as the two arguments. No model execution is involved.
"""
import json
import sys
import zipfile
from hashlib import sha256
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parent
data = root / "measurements.json"
edges = {
    "HC inputs": ["hc_attention", "hc_moe"],
    "GDN": ["gdn"],
    "QSA": ["qsa"],
    "K/V edges": ["qsa.k_in", "qsa.k_out", "qsa.v_in", "qsa.v_out"],
    "MoE": ["moe"],
    "PLE": ["ple"],
}


def extract(results, refs):
    rows = []
    with zipfile.ZipFile(results) as archive:
        for d, folder in [(4, "golden4"), (40, "host40")]:
            raw = archive.read(f"result{d}.json")
            manifest = (Path(refs) / folder / "manifest.json").read_bytes()
            t, m = json.loads(raw), json.loads(manifest)
            assert t["weight_hash"] == m["weight_hash"]
            assert t["depth"] == m["depth"] == d and t["tokens"] == 11
            assert t["passed"] and t["gpu"] == "NVIDIA H100 NVL" and len(t["runs"]) == 2
            g = m["gradients"]
            for run in t["runs"]:
                assert run["passed"] and not run["mismatched_gradients"]
                assert run["gradient_count"] == t["gradients"] == len(g)
                assert not any(run["violations"].values())
            grid = {name: [sum(f"layers.{i}.{k}" in g for k in keys)
                           for i in range(d)] for name, keys in edges.items()}
            params = sum(n.startswith("param.") for n in g)
            activations = sum(map(sum, grid.values()))
            assert params + activations == len(g)
            rows.append(dict(depth=d, parameters=params, activations=activations,
                             peak_allocated_bytes=t["peak_allocated_bytes"], grid=grid,
                             result_sha256=sha256(raw).hexdigest(),
                             manifest_sha256=sha256(manifest).hexdigest()))
    data.write_text(json.dumps(rows, indent=2) + "\n")


if len(sys.argv) == 3:
    extract(*sys.argv[1:])
rows = json.loads(data.read_text())
ink, grey, line = "#142941", "#42566e", "#d7e0ea"
blue, teal, violet = "#2257bc", "#0f8077", "#7244ad"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})


def canvas(height, title):
    fig = plt.figure(figsize=(12, height / 100), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(height, 0))
    ax.axis("off")
    def label(x, y, text, size=12, bold=False, color=ink, align="left"):
        ax.text(x, y, text, color=color, fontsize=size, ha=align, va="center",
                weight="bold" if bold else "normal")
    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none"))
    label(36, 39, title, 19, True)
    return fig, label, box


fig, label, box = canvas(360, "Gradient checks and peak GPU memory by decoder depth")
label(36, 78, "H100 NVL   /   11 tokens   /   Counts per backward pass", 13, color=grey)
label(156, 127, "Gradient tensors", 14, True)
label(806, 127, "Peak allocation (GiB)", 14, True)
box(761, 113, 1, 161, line)
for j, row in enumerate(rows):
    y = 181 + 68 * j
    label(36, y, f"{row['depth']} layers", 13, True)
    x = 156
    for key, color in [("parameters", blue), ("activations", teal)]:
        width = row[key] * 0.395
        box(x, y - 17, width, 34, color)
        x += width
    total = row["parameters"] + row["activations"]
    label(x + 11, y, f"{total:,}", 14, True)
    gib = row["peak_allocated_bytes"] / 2**30
    box(806, y - 17, 3.82 * gib, 34, violet)
    label(817 + 3.82 * gib, y, f"{gib:.2f}", 14, True)
for x, desc, color in [(156, "Parameter", blue), (400, "Activation", teal), (806, "Candidate GPU memory", violet)]:
    box(x, 302, 17, 17, color)
    label(x + 26, 310, desc, 12, color=grey)
fig.savefig(root / "depth.png", dpi=160)
plt.close(fig)

grid = rows[-1]["grid"]
fig, label, box = canvas(455, f"{sum(map(sum,grid.values()))} activation gradients across the decoder")
label(36, 78, "Each column is one layer. Each group contains three GDN layers followed by one QSA layer.", 13, color=grey)
label(36, 125, "Layer index", 12, True, grey)
label(1160, 125, "Total", 12, True, grey, "right")
def col(i):
    return 175 + i * 21 + (i // 4) * 7
for i in range(0, 40, 4):
    label(col(i) + 40, 125, f"{i}–{i+3}", 11, True, grey, "center")
colors = {0: "#eaf0f5", 1: "#b5dbed", 2: "#3476a8", 4: "#153f82"}
for j, (name, ns) in enumerate(grid.items()):
    y = 166 + 39*j
    label(36, y, name, 13)
    for i, count in enumerate(ns):
        box(col(i), y-14, 18, 28, colors[count])
        if count:
            label(col(i)+9, y, str(count), 10, True, ink if count == 1 else "white", "center")
    label(1160, y, str(sum(ns)), 13, True, ink, "right")
label(36, 412, "Gradients per layer", 12, True, grey)
for x, n in zip([315, 570, 730, 890], colors):
    box(x, 401, 20, 20, colors[n])
    label(x+29, 412, "Absent" if not n else str(n), 12, color=grey)
fig.savefig(root / "boundaries.png", dpi=160)
