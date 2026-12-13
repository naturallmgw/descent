from style import *
# Lesson P2 figure: a toy float format shows the gaps doubling at each power of two;
# the 64 bits of the double nearest 0.1; floor division and remainder on a number line.
import struct
from matplotlib.patches import Rectangle

fig = plt.figure(figsize=(15, 5.2))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 1], hspace=0.65, wspace=0.12)

# Panel 1: every number a toy float with a 3-bit fraction can hold, from 1/4 to 8
a = fig.add_subplot(gs[0, 0])
vals = sorted({(1 + m / 8) * 2.0 ** e for e in range(-2, 3) for m in range(8)} | {8.0})
cols = {-2: GREY, -1: TEAL, 0: BLUE, 1: PURPLE, 2: ORANGE}
for v in vals:
    e = min(int(np_e) for np_e in [__import__("math").floor(__import__("math").log2(v))]) if v < 8 else 3
    a.plot([v, v], [0, 1], color=cols.get(e, INK), lw=1.6)
for e in range(-1, 4):
    a.axvline(2.0 ** e, ymin=0, ymax=1, color=INK, lw=0.5, ls=":")
a.set_xlim(0, 8.3); a.set_ylim(0, 2.0); a.set_yticks([]); a.grid(False)
a.spines["left"].set_visible(False)
a.set_xticks([0.5, 1, 2, 4, 8]); a.set_xticklabels(["½", "1", "2", "4", "8"])
for e, txt in [(0, "gap ⅛"), (1, "gap ¼"), (2, "gap ½")]:
    a.text(2.0 ** e * 1.5, 1.15, txt, ha="center", fontsize=9, color=cols[e])
a.set_title("a toy float with 8 steps per power of two: the gaps double each time", fontsize=10.5)
a.text(0.1, 1.9, "a real double has 2⁵² steps per power of two, but the same shape", ha="left", va="top", fontsize=8.5)

# Panel 2: the bits of 0.1
a = fig.add_subplot(gs[1, 0])
bits = format(struct.unpack(">Q", struct.pack(">d", 0.1))[0], "064b")
for i, b in enumerate(bits):
    c = PINK if i == 0 else (GOLD if i < 12 else BLUE)
    a.add_patch(Rectangle((i, 0), 0.92, 1, facecolor=c, alpha=0.25 if b == "0" else 0.85, edgecolor="none"))
    a.text(i + 0.46, 0.5, b, ha="center", va="center", fontsize=6.5, color=INK)
a.set_xlim(-0.5, 64.5); a.set_ylim(-2.0, 2.2); a.axis("off")
a.text(0.46, -0.45, "sign", ha="center", fontsize=8.5, color=PINK)
a.text(6.5, 1.35, "exponent (11 bits): 2⁻⁴", ha="center", fontsize=8.5, color=GOLD)
a.text(38, 1.35, "fraction (52 bits): 1.1001 1001 1001 … 1010 in binary", ha="center", fontsize=8.5, color=BLUE)
a.text(32, -1.25, "0.1 in binary is 0.000110011001100… forever, so the last bit is rounded:\nthe stored value is 0.1000000000000000055511…, a tiny bit more than 0.1",
       ha="center", fontsize=8.8, color=INK)
a.set_title("the 64 bits Python stores for 0.1", fontsize=10.5)

# Panel 3: floor division and remainder
a = fig.add_subplot(gs[:, 1])
a.set_xlim(-22, 22); a.set_ylim(-3.2, 3.6); a.axis("off")
for y, n, col in [(1.6, 17, BLUE), (-1.6, -17, ORANGE)]:
    a.plot([-21, 21], [y, y], color=INK, lw=0.8)
    for k in range(-20, 21, 5):
        a.plot([k, k], [y - 0.18, y + 0.18], color=INK, lw=0.8)
        a.text(k, y - 0.55, str(k), ha="center", fontsize=8.5, color=INK)
    q = n // 5; base = q * 5
    a.plot([0, base], [y + 0.45, y + 0.45], color=col, lw=4, alpha=0.5, solid_capstyle="butt")
    a.plot([base, n], [y + 0.45, y + 0.45], color=PINK, lw=4, solid_capstyle="butt")
    a.plot(n, y, "o", color=col, ms=7)
    a.text(0, y + 1.0, f"{n} // 5 = {q}  (step down to {base})     {n} % 5 = {n % 5}  (what is left, pink)",
           ha="center", fontsize=9.2, color=col)
a.text(0, -3.1, "// always rounds down, towards minus infinity,\nso the remainder takes the sign of the divisor:  a == (a // b) * b + a % b",
       ha="center", fontsize=9, color=INK)
a.set_title("floor division and remainder", fontsize=10.5)
save(fig, "p2-numbers")
