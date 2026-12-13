from style import *
# Lesson P6 figure: a hash table with buckets, and set algebra on two clubs.
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

def toy_hash(text):
    h = 0
    for ch in text:
        h = (h * 31 + ord(ch)) % 2**32
    return h

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
for a in axes: a.axis("off")

a = axes[0]; a.set_xlim(0, 19); a.set_ylim(-1.2, 9.6)
words = [("apple", 3), ("mango", 7), ("kiwi", 2), ("lychee", 5), ("guava", 1)]
bx, bw, bh = 10.0, 1.3, 0.95
for i in range(8):
    y = 8.0 - i * 1.05
    a.add_patch(Rectangle((bx, y - bh / 2), bw, bh, facecolor="none", edgecolor=INK, lw=1))
    a.text(bx - 0.25, y, str(i), ha="right", va="center", fontsize=9, color=GREY)
a.text(bx + bw / 2, 8.95, "buckets", ha="center", fontsize=9.5, color=INK, fontweight="bold")
chains = {}
for j, (w, v) in enumerate(words):
    h = toy_hash(w); b = h % 8
    y = 8.0 - j * 1.6
    a.text(0.1, y, f'"{w}"', fontsize=10, color=INK, family="monospace", va="center")
    a.text(2.4, y, f"→ hash {h:,}", fontsize=8.6, color=PURPLE, va="center")
    a.text(6.7, y, f"% 8 = {b}", fontsize=9, color=ORANGE, va="center", fontweight="bold")
    yb = 8.0 - b * 1.05
    a.add_patch(FancyArrowPatch((8.3, y), (bx - 0.05, yb), arrowstyle="-|>", mutation_scale=9,
                                color=ORANGE, lw=0.9, alpha=0.8))
    k = chains.get(b, 0); chains[b] = k + 1
    cx = bx + bw + 0.35 + k * 2.15
    a.add_patch(Rectangle((cx, yb - 0.38), 1.95, 0.76, facecolor=TEAL, alpha=0.2, edgecolor=TEAL, lw=1))
    a.text(cx + 0.975, yb, f"{w}: {v}", ha="center", va="center", fontsize=8.4, color=INK, family="monospace")
a.text(0.1, -0.55, 'd["mango"]: hash the key, go straight to bucket 2, and compare only the few keys there.\n'
       "The time does not depend on how many keys the dict holds. A list has to check every item.",
       fontsize=9, color=INK, va="center")
a.set_title("how a dict finds a key: hash, then jump to one bucket", fontsize=10.5)

a = axes[1]; a.set_xlim(-4.5, 4.5); a.set_ylim(-4.0, 3.6); a.set_aspect("equal")
a.add_patch(Circle((-1.1, 0.2), 2.2, facecolor=BLUE, alpha=0.18, edgecolor=BLUE, lw=1.5))
a.add_patch(Circle((1.1, 0.2), 2.2, facecolor=ORANGE, alpha=0.18, edgecolor=ORANGE, lw=1.5))
a.text(-1.9, 2.75, "python_club", ha="center", fontsize=10, color=BLUE, fontweight="bold")
a.text(1.9, 2.75, "ml_club", ha="center", fontsize=10, color=ORANGE, fontweight="bold")
for t, (x, y) in [("Ayesha", (-2.1, 0.7)), ("Nusrat", (-2.1, -0.2))]:
    a.text(x, y, t, ha="center", fontsize=9.5, color=INK)
for t, (x, y) in [("Rafi", (0, 0.7)), ("Tanvir", (0, -0.2))]:
    a.text(x, y, t, ha="center", fontsize=9.5, color=INK, fontweight="bold")
for t, (x, y) in [("Mitu", (2.1, 0.7)), ("Karim", (2.1, -0.2))]:
    a.text(x, y, t, ha="center", fontsize=9.5, color=INK)
a.text(-3.6, -2.95, "a | b   everyone\na & b   the middle\na - b   the left part only\na ^ b   everyone but the middle",
       ha="left", va="center", fontsize=9, color=INK, family="monospace")
a.set_title("set algebra", fontsize=10.5)
save(fig, "p6-hashing")
