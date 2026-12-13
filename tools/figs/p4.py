from style import *
# Lesson P4 figure: positive and negative indexes and a slice; text -> code points -> UTF-8 bytes.
from matplotlib.patches import Rectangle, FancyArrowPatch

fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
for a in axes: a.axis("off")

# Panel 1: indexes and a slice
a = axes[0]; a.set_xlim(-1.4, 7.4); a.set_ylim(-3.2, 3.4)
word = "Python"
for i, ch in enumerate(word):
    inside = 1 <= i < 4
    a.add_patch(Rectangle((i, 0), 1, 1.3, facecolor=BLUE if inside else "none", alpha=0.25 if inside else 1,
                          edgecolor=INK, lw=1))
    a.text(i + 0.5, 0.65, ch, ha="center", va="center", fontsize=17, color=INK, family="monospace")
    a.text(i + 0.5, 1.7, str(i), ha="center", fontsize=10, color=BLUE)
    a.text(i + 0.5, -0.45, str(i - 6), ha="center", fontsize=10, color=ORANGE)
a.text(-0.3, 1.7, "index", ha="right", fontsize=9, color=BLUE)
a.text(-0.3, -0.45, "from the end", ha="right", fontsize=9, color=ORANGE)
for k in range(7):
    a.plot([k, k], [-1.05, -1.35], color=PURPLE, lw=1)
a.text(1, -1.75, "1", ha="center", fontsize=9, color=PURPLE); a.text(4, -1.75, "4", ha="center", fontsize=9, color=PURPLE)
a.annotate("", xy=(4, -1.2), xytext=(1, -1.2), arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.2))
a.text(2.5, -2.45, 'word[1:4] == "yth"   the slice cuts between characters:\nstart is included, stop is not, and len == 4 − 1',
       ha="center", fontsize=9.2, color=PURPLE)
a.text(3, 2.65, 'word[0] == "P"     word[-1] == "n"     word[::-1] == "nohtyP"', ha="center", fontsize=9.5, color=INK, family="monospace")
a.set_title("indexes and slices", fontsize=10.5)

# Panel 2: characters, code points, bytes
a = axes[1]; a.set_xlim(0, 15.5); a.set_ylim(-0.6, 7.6)
chars = ["c", "a", "f", "é", "অ", "😀"]
x = 0.3
rows = {"char": 6.0, "cp": 4.1, "bytes": 1.9}
a.text(0.1, 7.15, "character", fontsize=9, color=INK, fontweight="bold")
a.text(0.1, 5.15, "code point (a number)", fontsize=9, color=PURPLE, fontweight="bold")
a.text(0.1, 2.95, "UTF-8 bytes", fontsize=9, color=ORANGE, fontweight="bold")
for ch in chars:
    data = ch.encode("utf-8")
    w = max(1.25, 0.82 * len(data))
    a.add_patch(Rectangle((x, rows["char"] - 0.45), w - 0.12, 0.9, facecolor="none", edgecolor=INK, lw=0.9))
    a.text(x + (w - 0.12) / 2, rows["char"], ch, ha="center", va="center", fontsize=14, color=INK)
    a.add_patch(Rectangle((x, rows["cp"] - 0.45), w - 0.12, 0.9, facecolor=PURPLE, alpha=0.15, edgecolor=PURPLE, lw=0.9))
    a.text(x + (w - 0.12) / 2, rows["cp"], f"U+{ord(ch):04X}", ha="center", va="center", fontsize=8.2, color=INK)
    for j, byte in enumerate(data):
        bx = x + j * (w - 0.12) / len(data)
        bw = (w - 0.12) / len(data)
        a.add_patch(Rectangle((bx + 0.03, rows["bytes"] - 0.45), bw - 0.06, 0.9, facecolor=ORANGE, alpha=0.2,
                              edgecolor=ORANGE, lw=0.8))
        a.text(bx + bw / 2, rows["bytes"], f"{byte:02X}", ha="center", va="center", fontsize=7.8, color=INK)
    a.add_patch(FancyArrowPatch((x + (w - 0.12) / 2, rows["char"] - 0.5), (x + (w - 0.12) / 2, rows["cp"] + 0.5),
                                arrowstyle="-|>", mutation_scale=8, color=GREY, lw=0.9))
    a.add_patch(FancyArrowPatch((x + (w - 0.12) / 2, rows["cp"] - 0.5), (x + (w - 0.12) / 2, rows["bytes"] + 0.5),
                                arrowstyle="-|>", mutation_scale=8, color=GREY, lw=0.9))
    a.text(x + (w - 0.12) / 2, rows["bytes"] - 0.95, f"{len(data)} byte" + ("s" if len(data) > 1 else ""),
           ha="center", fontsize=7.8, color=ORANGE)
    x += w + 0.35
a.text(7.75, 0.0, "len() counts code points; files and the network carry bytes",
       ha="center", va="top", fontsize=9, color=INK)
a.text(15.4, 5.05, "ord() ↓   chr() ↑", fontsize=8.5, color=PURPLE, ha="right", family="monospace")
a.text(15.4, 2.95, ".encode() ↓   .decode() ↑", fontsize=8.5, color=ORANGE, ha="right", family="monospace")
a.set_title("text is code points; UTF-8 turns each into 1 to 4 bytes", fontsize=10.5)
save(fig, "p4-strings")
