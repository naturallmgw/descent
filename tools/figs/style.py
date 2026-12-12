"""Shared style for the lesson figures.

Run a figure script from the site folder, e.g.  python tools/figs/m1.py
Each script saves SVGs into src/figs/. Text and axes are drawn in a placeholder
colour that save() swaps for currentColor, so the page's theme colours them.
"""
import io, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, GRID = "#010203", "#020304"
# Track colours that read on both the light and the dark page.
BLUE, ORANGE, PURPLE, TEAL, PINK, GOLD, GREY = "#3b82f6", "#f97316", "#8b5cf6", "#14b8a6", "#ec4899", "#d4a017", "#94a3b8"
CYCLE = [BLUE, ORANGE, TEAL, PURPLE, PINK, GOLD]

plt.rcParams.update({
    "svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.facecolor": "none", "figure.facecolor": "none", "savefig.facecolor": "none",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
    "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2.2,
})

def save(fig, name):
    import os
    if os.environ.get("FIG_PREVIEW"):  # a PNG copy to look at while writing
        os.makedirs("/tmp/figpng", exist_ok=True)
        fig.savefig(f"/tmp/figpng/{name}.png", dpi=70, bbox_inches="tight", facecolor="white")
    plt.rcParams["svg.hashsalt"] = name
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    s = buf.getvalue()
    s = s.replace(INK, "currentColor").replace(GRID, "var(--line)")
    s = s.replace("'DejaVu Sans'", "'Atkinson Hyperlegible', system-ui, sans-serif").replace("DejaVu Sans", "Atkinson Hyperlegible")
    s = re.sub(r'<svg ([^>]*?)width="[\d.]+pt" height="[\d.]+pt"', r'<svg \1', s, count=1)
    open(f"src/figs/{name}.svg", "w").write(s)
    print("saved", name)
