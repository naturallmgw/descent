from style import *
# Lesson P10 figure: a class and its instances with attribute lookup; inheritance (is a) versus composition (has a).
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
for a in axes: a.axis("off")

def box(a, x, y, w, h, title, body, color, size=8.8):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                               facecolor=color, alpha=0.13, edgecolor=color, lw=1.3))
    a.text(x, y + h / 2 - 0.28, title, fontsize=9.6, ha="center", va="center", color=INK, fontweight="bold")
    a.plot([x - w / 2 + 0.1, x + w / 2 - 0.1], [y + h / 2 - 0.55] * 2, color=color, lw=0.9)
    a.text(x - w / 2 + 0.22, y + h / 2 - 0.68, body, fontsize=size, ha="left", va="top", color=INK, family="monospace",
           linespacing=1.45)

def arrow(a, p, q, color, label=None, lx=0, ly=0, ha="left", style="-|>", ls="-"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, color=color, lw=1.3,
                                shrinkA=2, shrinkB=2, linestyle=ls))
    if label:
        a.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=8.6, color=color, ha=ha, va="center")

# ---- left: class, instances, lookup
a = axes[0]; a.set_xlim(0, 10.4); a.set_ylim(0, 10)
box(a, 5.2, 8.35, 5.0, 2.3, "class Student", 'school = "Dhaka College"\n__init__(self, name, marks)\naverage(self)', BLUE)
box(a, 2.3, 5.55, 3.9, 1.5, "ayesha  (an instance)", "name  = 'Ayesha'\nmarks = [88, 92, 79]", TEAL, size=8.4)
box(a, 8.1, 5.55, 3.9, 1.5, "rafi  (an instance)", "name  = 'Rafi'\nmarks = [65, 72]", TEAL, size=8.4)
arrow(a, (3.0, 6.3), (3.6, 7.2), GREY, "type", -0.15, 0, "right", ls="--")
arrow(a, (7.4, 6.3), (6.8, 7.2), GREY, "type", 0.15, 0, ls="--")
a.text(5.2, 4.25, "methods and class attributes live once, on the class;\neach instance holds only its own data",
       fontsize=8.5, ha="center", va="center", color=INK, style="italic")
a.text(0.2, 3.35, "Where Python looks for  ayesha.school :", fontsize=9.4, color=INK, fontweight="bold")
steps = [("1", "ayesha.__dict__, the instance's own attributes", TEAL),
         ("2", "Student, its class", BLUE),
         ("3", "the parent classes, in __mro__ order, up to object", PURPLE),
         ("4", "found nowhere: AttributeError", PINK)]
for i, (n, t, c) in enumerate(steps):
    y = 2.7 - i * 0.62
    a.add_patch(FancyBboxPatch((0.3, y - 0.25), 9.6, 0.5, boxstyle="round,pad=0.02,rounding_size=0.1",
                               facecolor=c, alpha=0.12, edgecolor=c, lw=0.9))
    a.text(0.5, y, f"{n})  {t}", fontsize=8.8, color=INK, va="center")
a.text(9.9, 3.35, "first match wins", fontsize=8.6, color=BLUE, ha="right", va="bottom")
a.set_title("a class and its instances", fontsize=10.5)

# ---- right: inheritance vs composition
a = axes[1]; a.set_xlim(0, 10.4); a.set_ylim(0, 10)
box(a, 3.0, 8.3, 4.4, 2.0, "Account", "balance  (property)\ndeposit(), withdraw()\nlimit() -> 0", BLUE, size=8.4)
box(a, 1.45, 4.5, 2.8, 1.75, "Savings", "rate\nadd_interest()", TEAL, size=8.4)
box(a, 4.7, 4.5, 3.1, 1.75, "Current", "overdraft\nlimit() -> overdraft", ORANGE, size=8.4)
arrow(a, (1.5, 5.4), (2.3, 7.25), INK, style="-|>")
arrow(a, (4.6, 5.4), (3.8, 7.25), INK, style="-|>")
a.text(3.05, 6.25, "is a\n(inherits)", fontsize=8.6, color=INK, ha="center", va="center")
box(a, 8.55, 8.3, 3.2, 2.0, "Bank", "accounts: dict\nopen()\ntransfer()", PURPLE, size=8.4)
a.plot([8.55, 8.55], [7.25, 3.15], color=PURPLE, lw=1.3)
a.plot([1.45, 8.55], [3.15, 3.15], color=PURPLE, lw=1.3)
arrow(a, (1.45, 3.15), (1.45, 3.6), PURPLE)
arrow(a, (4.7, 3.15), (4.7, 3.6), PURPLE)
a.plot([8.55], [7.25], marker="D", color=PURPLE, markersize=7)
a.text(8.7, 5.4, "has many\n(holds them)", fontsize=8.6, color=PURPLE, ha="left", va="center")
a.text(5.2, 1.55, "Inherit when the new class truly is a kind of the old one and can be\nused anywhere the old one is expected. "
       "Otherwise hold the other\nobject as an attribute and call it: composition.", fontsize=8.7, ha="center",
       va="center", color=INK)
a.set_title("inheritance (is a) versus composition (has a)", fontsize=10.5)
save(fig, "p10-classes")
