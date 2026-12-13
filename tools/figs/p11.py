from style import *
# Lesson P11 figure: the iteration protocol and a generator's life; a lazy pipeline versus eager lists.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
for a in axes: a.axis("off")

def box(a, x, y, w, h, text, color, size=9.0, mono=False, alpha=0.14):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                               facecolor=color, alpha=alpha, edgecolor=color, lw=1.3))
    a.text(x, y, text, fontsize=size, ha="center", va="center", color=INK, family="monospace" if mono else None)

def arrow(a, p, q, color, label=None, lx=0, ly=0, ha="center", rad=0.0, size=8.6):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3,
                                shrinkA=2, shrinkB=2, connectionstyle=f"arc3,rad={rad}"))
    if label:
        a.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=size, color=color, ha=ha, va="center")

# ---- left: protocol and generator states
a = axes[0]; a.set_xlim(0, 10.4); a.set_ylim(0, 10)
box(a, 1.8, 8.6, 3.0, 1.1, "iterable\nlist, str, dict, file", BLUE)
box(a, 5.6, 8.6, 2.6, 1.1, "iterator\nremembers its place", TEAL)
box(a, 9.0, 8.6, 2.2, 1.1, "one value", GOLD)
arrow(a, (3.35, 8.6), (4.25, 8.6), BLUE, "iter()", 0, 0.35)
arrow(a, (6.95, 8.6), (7.85, 8.6), TEAL, "next()", 0, 0.35)
arrow(a, (9.0, 8.0), (6.2, 7.95), TEAL, "next() again ...", 0.3, -0.75, rad=-0.35)
box(a, 5.6, 6.35, 5.6, 0.8, "... until it raises StopIteration: the for loop stops", PINK, size=8.8)
a.text(5.2, 5.25, "A generator function is an easy way to write an iterator:", fontsize=9.3, ha="center",
       color=INK, fontweight="bold")
states = [(1.3, "created", "g = countdown(3)\nnothing has run", GREY),
          (3.95, "running", "next(g) runs the\nbody to a yield", TEAL),
          (6.6, "suspended", "paused at yield,\nlocal variables kept", GOLD),
          (9.2, "closed", "body ended:\nStopIteration", PINK)]
for x, name, note, c in states:
    box(a, x, 3.8, 2.2, 0.75, name, c, size=9.4)
    a.text(x, 2.85, note, fontsize=8.2, ha="center", va="center", color=INK)
arrow(a, (2.45, 3.8), (2.8, 3.8), TEAL)
arrow(a, (5.1, 3.95), (5.45, 3.95), GOLD)
arrow(a, (5.45, 3.6), (5.1, 3.6), TEAL)
a.text(5.25, 4.45, "yield / next()", fontsize=8.0, ha="center", color=GOLD)
arrow(a, (7.75, 3.8), (8.05, 3.8), PINK)
a.text(5.2, 1.4, "Each yield hands back one value and pauses. The next next() resumes from that line,\n"
       "with every local variable as it was, so the function keeps its state between values.",
       fontsize=8.7, ha="center", va="center", color=INK)
a.set_title("the iteration protocol and a generator's life", fontsize=10.5)

# ---- right: lazy pipeline vs eager lists
a = axes[1]; a.set_xlim(0, 10.4); a.set_ylim(0, 10)
stages = ["read_lines", "parse", "keep ERROR", "analyse"]
xs = [1.3, 3.9, 6.5, 9.1]
a.text(5.2, 9.35, "lazy: generators pass one item along at a time", fontsize=9.4, ha="center", color=TEAL,
       fontweight="bold")
for x, s in zip(xs, stages):
    box(a, x, 8.1, 2.1, 0.85, s, TEAL, mono=True, size=8.8)
for x0, x1 in zip(xs, xs[1:]):
    arrow(a, (x0 + 1.07, 8.1), (x1 - 1.07, 8.1), TEAL)
for x in [2.6, 5.2]:
    a.add_patch(Circle((x, 8.72), 0.13, color=GOLD))
a.text(5.2, 6.95, "memory in use: a few lines and the running counts, however big the file",
       fontsize=8.6, ha="center", color=INK, style="italic")

a.text(5.2, 5.95, "eager: each step builds a full list before the next starts", fontsize=9.4, ha="center",
       color=ORANGE, fontweight="bold")
heights = [2.5, 2.5, 0.4, 0.3]
for x, s, h in zip(xs, stages, heights):
    box(a, x, 4.75, 2.1, 0.85, s, ORANGE, mono=True, size=8.8)
    if s != "analyse":
        a.add_patch(FancyBboxPatch((x - 0.75, 4.2 - h), 1.5, h, boxstyle="round,pad=0.01,rounding_size=0.06",
                                   facecolor=ORANGE, alpha=0.22, edgecolor=ORANGE, lw=0.9))
        for k in range(int(h / 0.28)):
            a.plot([x - 0.6, x + 0.6], [4.05 - k * 0.28] * 2, color=ORANGE, lw=0.8, alpha=0.7)
for x0, x1 in zip(xs, xs[1:]):
    arrow(a, (x0 + 1.07, 4.75), (x1 - 1.07, 4.75), ORANGE)
a.text(2.6, 0.95, "every line, then every record, held at once:\nmemory grows with the file",
       fontsize=8.6, ha="center", color=INK, style="italic")
a.text(7.8, 3.0, "only the ERROR\nrecords", fontsize=8.4, ha="center", color=ORANGE)
a.set_title("a lazy pipeline versus eager lists", fontsize=10.5)
save(fig, "p11-iteration")
