import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import *
r = np.random.default_rng(0)
days = pd.date_range("2022-01-01", "2024-12-31", freq="D"); n = len(days); t = np.arange(n)
dow = days.dayofweek.values; doy = days.dayofyear.values
weekly = np.array([0.9, 0.85, 0.9, 1.0, 1.15, 1.35, 1.0])[dow]
yearly = 1 + 0.25 * np.sin(2 * np.pi * (doy - 80) / 365.25)
trend = 200 + 0.08 * t
promo = r.random(n) < 0.05
holiday = np.isin(days.strftime("%m-%d"), ["01-01", "12-25", "12-26"])
level = trend * weekly * yearly * np.where(promo, 1.4, 1.0) * np.where(holiday, 0.3, 1.0)
e = np.zeros(n)
for i in range(1, n): e[i] = 0.6 * e[i - 1] + r.normal(0, 0.06)
sales = r.poisson(level * np.exp(e)).astype(float)
s = pd.Series(sales, index=days)

fig, axs = plt.subplots(2, 2, figsize=(11.5, 6.2), gridspec_kw={"width_ratios": [2.2, 1]})
axs[0, 0].plot(days, sales, color=GREY, lw=0.6, label="daily sales")
axs[0, 0].plot(days, s.rolling(28, center=True).mean(), color=BLUE, lw=2.2, label="28-day average")
axs[0, 0].plot(days, trend, "--", color=ORANGE, lw=1.6, label="trend")
axs[0, 0].xaxis.set_major_locator(__import__("matplotlib.dates").dates.MonthLocator(bymonth=[1, 7])); axs[0, 0].xaxis.set_major_formatter(__import__("matplotlib.dates").dates.DateFormatter("%b %Y"))
axs[0, 0].set_title("Three years of daily sales"); axs[0, 0].legend(fontsize=9.5, loc="upper left")
zoom = s["2024-05-01":"2024-06-30"]
axs[1, 0].plot(zoom.index, zoom.values, "o-", color=TEAL, ms=3, lw=1.2)
for d in zoom.index[zoom.index.dayofweek == 5]: axs[1, 0].axvline(d, color=PURPLE, lw=1.6, alpha=0.45)
pz = zoom.index[promo[(days >= "2024-05-01") & (days <= "2024-06-30")]]
axs[1, 0].plot(pz, zoom[pz], "*", color=PINK, ms=11, label="promotion day")
axs[1, 0].set_title("Two months: Saturdays (purple lines) peak every week"); axs[1, 0].legend(fontsize=9.5, loc="upper left")
import matplotlib.dates as mdates
axs[1, 0].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2)); axs[1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
axs[1, 0].set_ylim(top=530)
prof = s.groupby(s.index.dayofweek).mean() / s.mean()
axs[0, 1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], prof.values, color=PURPLE)
axs[0, 1].axhline(1, color=INK, lw=0.8); axs[0, 1].set_title("Weekly pattern\n(sales ÷ overall average)", fontsize=11)
mon = s.groupby(s.index.month).mean() / s.mean()
axs[1, 1].plot(range(1, 13), mon.values, "o-", color=GOLD); axs[1, 1].axhline(1, color=INK, lw=0.8)
axs[1, 1].set_xticks(range(1, 13), list("JFMAMJJASOND")); axs[1, 1].set_title("Yearly pattern\n(by month)", fontsize=11)
fig.tight_layout(); save(fig, "l19-decompose")
print(prof.round(2).values, mon.round(2).values)

fig, ax = plt.subplots(figsize=(10, 3.4))
for k in range(5):
    end = 20 + 6 * k
    ax.barh(k, end, color=BLUE, height=0.55); ax.barh(k, 4, left=end + 1, color=ORANGE, height=0.55)
    ax.barh(k, 1, left=end, color=GREY, height=0.55, alpha=0.5)
ax.set_yticks(range(5), [f"fold {k + 1}" for k in range(5)]); ax.invert_yaxis(); ax.set_xlabel("time →"); ax.set_xticks([])
ax.grid(False); ax.set_title("Time-aware cross-validation: train on the past (blue), skip a gap (grey), test on the next stretch (orange)", fontsize=11)
save(fig, "l19-backtest")
