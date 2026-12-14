from style import *
# Lesson P14 figure: overlapping waits; threads under the GIL versus processes; the asyncio event loop.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.05, 1.05, 0.9]})

def bars(a, rows, title, xmax, legend):
    """rows: list of (label, [(start, end, kind), ...]); kind picks the colour."""
    colours = {"wait": GREY, "cpu": BLUE, "cpu2": ORANGE, "idle": None}
    for i, (label, spans) in enumerate(rows):
        y = len(rows) - 1 - i
        for s, e, kind in spans:
            if kind == "gap":
                continue
            a.barh(y, e - s, left=s, height=0.55, color=colours[kind],
                   alpha=0.45 if kind == "wait" else 0.9, edgecolor="none")
        a.text(-0.08 * xmax, y, label, ha="right", va="center", fontsize=8.8, color=INK)
    a.set_xlim(0, xmax); a.set_ylim(-0.8, len(rows) + 0.45)
    a.set_yticks([]); a.grid(axis="y", visible=False)
    a.spines["left"].set_visible(False)
    a.set_xlabel("time (s)", fontsize=9)
    a.set_title(title, fontsize=10.5)
    for j, (text, color, alpha) in enumerate(legend):
        a.add_patch(FancyBboxPatch((0.02 * xmax + j * 0.34 * xmax, len(rows) - 0.05), 0.04 * xmax, 0.22,
                                   boxstyle="square,pad=0", color=color, alpha=alpha, clip_on=False))
        a.text(0.07 * xmax + j * 0.34 * xmax, len(rows) + 0.06, text, fontsize=8.2, va="center", color=INK)

# ---- 1: I/O-bound, sequential versus concurrent
a = axes[0]
waits = [0.5, 0.3, 0.4]
seq, t = [], 0.0
for i, w in enumerate(waits):
    seq.append((f"one after another: file {i + 1}", [(t, t + 0.04, "cpu"), (t + 0.04, t + w, "wait")]))
    t += w
conc = [(f"concurrently: file {i + 1}", [(0.02 * i, 0.02 * i + 0.04, "cpu"), (0.02 * i + 0.04, 0.02 * i + w, "wait")])
        for i, w in enumerate(waits)]
bars(a, seq + conc, "I/O-bound: overlapping the waits", 1.3,
     [("computing", BLUE, 0.9), ("waiting for the network", GREY, 0.45)])
a.axhline(2.5, color=GREY, lw=0.8, ls=":")
a.text(1.22, 4.0, "1.2 s", fontsize=9, ha="center", color=INK)
a.text(0.62, 1.0, "0.5 s", fontsize=9, ha="center", color=INK)

# ---- 2: CPU-bound, two threads under the GIL versus two processes
a = axes[1]
q = 0.1
t1, t2 = [], []
for k in range(12):
    (t1 if k % 2 == 0 else t2).append((k * q, (k + 1) * q, "cpu" if k % 2 == 0 else "cpu2"))
rows = [("thread 1", t1), ("thread 2", t2),
        ("process 1", [(0, 0.6, "cpu")]), ("process 2", [(0, 0.6, "cpu2")])]
bars(a, rows, "CPU-bound: threads take turns, processes run in parallel", 1.6,
     [("work of task 1", BLUE, 0.9), ("work of task 2", ORANGE, 0.9)])
a.axhline(1.5, color=GREY, lw=0.8, ls=":")
a.text(1.42, 2.5, "one GIL:\nonly one\nthread runs", fontsize=8.2, ha="center", va="center", color=INK)
a.text(0.95, 0.5, "own GIL each:\ntwo cores", fontsize=8.2, ha="center", va="center", color=INK)

# ---- 3: the event loop
a = axes[2]
a.axis("off"); a.set_xlim(-0.2, 10.2); a.set_ylim(0, 10)

def box(x, y, w, h, text, color):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                               facecolor=color, alpha=0.15, edgecolor=color, lw=1.3))
    a.text(x, y, text, fontsize=8.8, ha="center", va="center", color=INK)

def arrow(p, q, rad=0.0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.4,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4))

box(5, 8.6, 6.6, 1.3, "run the next ready task\nuntil it reaches an await", BLUE)
box(8.3, 5.0, 3.4, 1.7, "it waits: park it with\nwhat it waits for\n(timer, socket, task)", ORANGE)
box(5, 1.4, 6.6, 1.3, "nothing ready? ask the OS which\nsockets have data; check the timers", TEAL)
box(1.7, 5.0, 3.4, 1.7, "their wait is over:\nput those tasks back\nin the ready queue", PURPLE)
arrow((7.6, 7.9), (8.2, 5.9), -0.2)
arrow((8.2, 4.1), (6.8, 2.1), -0.2)
arrow((3.2, 2.1), (1.8, 4.1), -0.2)
arrow((1.8, 5.9), (2.4, 7.9), -0.2)
a.text(5, 5.0, "one thread,\nswitching\nonly at\nawait", fontsize=8.6, ha="center", va="center", color=INK, weight="bold")
a.set_title("the asyncio event loop", fontsize=10.5)

save(fig, "p14-concurrency")
