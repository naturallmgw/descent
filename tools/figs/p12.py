from style import *
# Lesson P12 figure: a closure's cell; what a decorator does to a name; the order of events in a with block.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 3, figsize=(17, 5.8))
for a in axes:
    a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)

def box(a, x, y, w, h, text, color, size=9.0, mono=False, alpha=0.14, ls="-"):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                               facecolor=color, alpha=alpha, edgecolor=color, lw=1.3, linestyle=ls))
    a.text(x, y, text, fontsize=size, ha="center", va="center", color=INK, family="monospace" if mono else None)

def arrow(a, p, q, color, label=None, lx=0, ly=0, ha="center", rad=0.0, size=8.4):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3,
                                shrinkA=2, shrinkB=2, connectionstyle=f"arc3,rad={rad}"))
    if label:
        a.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=size, color=color, ha=ha, va="center")

# ---- 1: closure
a = axes[0]
a.text(5, 9.4, "triple = make_multiplier(3)", fontsize=9.6, ha="center", family="monospace", color=INK)
box(a, 5, 7.9, 6.4, 1.2, "the call of make_multiplier(3)\nlocal k = 3   (the call has returned)", GREY,
    size=8.8, ls="--", alpha=0.08)
box(a, 1.6, 5.0, 2.0, 0.9, "triple", BLUE, mono=True, size=9.4)
box(a, 5.6, 5.0, 3.6, 1.2, "function multiply\nreturn n * k", TEAL, size=8.8)
box(a, 5.6, 2.55, 3.0, 0.9, "cell:  k = 3", GOLD, mono=True, size=9.4)
arrow(a, (2.62, 5.0), (3.78, 5.0), BLUE, "name", 0, 0.32)
arrow(a, (5.6, 4.38), (5.6, 3.02), GOLD, "__closure__", 0.15, 0, ha="left")
arrow(a, (5.6, 7.28), (5.6, 5.62), GREY, "created by", 0.15, 0, ha="left")
a.text(5, 0.95, "The call is over, but the cell holding k survives\nbecause the inner function still refers to it.",
       fontsize=8.7, ha="center", va="center", color=INK)
a.set_title("a closure keeps the variables it uses", fontsize=10.5)

# ---- 2: decorator
a = axes[1]
a.text(5, 9.4, "@timed  def fib(n): ...   means   fib = timed(fib)", fontsize=8.9, ha="center",
       family="monospace", color=INK)
a.text(0.5, 8.2, "before", fontsize=9, color=GREY, fontweight="bold")
box(a, 2.4, 7.4, 1.6, 0.8, "fib", BLUE, mono=True)
box(a, 6.6, 7.4, 3.4, 0.8, "your function fib", BLUE, size=8.8)
arrow(a, (3.22, 7.4), (4.88, 7.4), BLUE)
a.text(0.5, 6.0, "after", fontsize=9, color=ORANGE, fontweight="bold")
box(a, 2.4, 5.2, 1.6, 0.8, "fib", BLUE, mono=True)
box(a, 6.6, 5.2, 3.4, 0.8, "wrapper", ORANGE, mono=True)
box(a, 7.3, 3.1, 3.2, 0.8, "your function fib", BLUE, size=8.8)
arrow(a, (3.22, 5.2), (4.88, 5.2), BLUE)
arrow(a, (7.3, 4.78), (7.3, 3.52), ORANGE, "func, in its closure", 0.15, 0, ha="left")
steps = ["1. start the clock", "2. result = func(*args)", "3. stop, record time", "4. return result"]
for i, s in enumerate(steps):
    a.text(0.4, 3.75 - i * 0.55, s, fontsize=8.3, color=ORANGE, family="monospace")
a.text(5, 0.55, "Every caller, including fib's own recursive calls, now goes through wrapper.\n"
       "functools.wraps copies the name and docstring across.", fontsize=8.5, ha="center", va="center", color=INK)
a.set_title("a decorator replaces a name with a wrapper", fontsize=10.5)

# ---- 3: with
a = axes[2]
a.text(5, 9.4, "with Timer() as t:\n    body", fontsize=9.2, ha="center", va="center", family="monospace", color=INK)
box(a, 5, 7.75, 6.2, 0.8, "__enter__() returns the value bound to t", TEAL, size=8.6)
box(a, 5, 6.25, 3.0, 0.8, "the body runs", BLUE, size=8.8)
box(a, 2.3, 4.6, 3.2, 0.8, "finishes normally", BLUE, size=8.4)
box(a, 7.7, 4.6, 3.2, 0.8, "raises an exception", PINK, size=8.4)
box(a, 5, 2.95, 5.6, 0.85, "__exit__(type, value, traceback)\nruns in both cases", GOLD, size=8.5)
arrow(a, (5, 7.33), (5, 6.67), TEAL)
arrow(a, (4.4, 5.83), (2.9, 5.02), BLUE)
arrow(a, (5.6, 5.83), (7.1, 5.02), PINK)
arrow(a, (2.3, 4.18), (3.6, 3.4), BLUE)
arrow(a, (7.7, 4.18), (6.4, 3.4), PINK)
a.text(5, 1.6, "If __exit__ returns True the exception is swallowed;\notherwise it carries on after the cleanup.",
       fontsize=8.6, ha="center", va="center", color=INK)
a.text(5, 0.3, "@contextmanager: code before yield is __enter__,\nthe code after it (in finally) is __exit__",
       fontsize=8.1, ha="center", va="center", color=TEAL)
a.set_title("with guarantees the cleanup", fontsize=10.5)
save(fig, "p12-wrapping")
