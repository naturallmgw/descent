"""Make public/data/riverbend-houses.csv: MADE-UP house sales for lesson X1 (predict house prices).

The town of Riverbend, its neighbourhoods and every sale are invented. Prices follow rules chosen to
behave like a real housing market: size, neighbourhood, house type, condition and age matter, the value
of space differs by neighbourhood, old houses in Old Town carry a premium, and prices rise over the two
years. The file has deliberate problems for the lesson to find: missing years and plot sizes, a few areas
typed in square feet instead of square metres, and a handful of family transfers sold far below market.
Prices are in thousands of an unnamed currency. Run from the site folder:  python tools/data/houses.py
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(7)
n = 1600
hoods = {  # share, base log price per sqm offset, median area, year range, km from centre, type mix (flat, terraced, semi, detached)
    "Old Town":   (0.14, 0.32, 85,  (1880, 1950), (0.2, 1.5), [0.45, 0.40, 0.10, 0.05]),
    "Riverside":  (0.14, 0.38, 140, (1920, 2015), (1.0, 3.0), [0.20, 0.15, 0.25, 0.40]),
    "Hillcrest":  (0.17, 0.18, 150, (1950, 2010), (2.5, 5.0), [0.05, 0.15, 0.35, 0.45]),
    "Millbrook":  (0.20, 0.00, 110, (1940, 2000), (2.0, 4.5), [0.20, 0.40, 0.30, 0.10]),
    "Eastgate":   (0.18, -0.22, 90, (1955, 1995), (3.0, 6.0), [0.35, 0.40, 0.20, 0.05]),
    "Northfield": (0.17, 0.05, 125, (2005, 2024), (5.0, 9.0), [0.10, 0.25, 0.35, 0.30]),
}
names = list(hoods)
hood = rng.choice(names, size=n, p=[hoods[h][0] for h in names])
types = np.array(["flat", "terraced", "semi-detached", "detached"])
htype = np.array([rng.choice(types, p=hoods[h][5]) for h in hood])
type_size = {"flat": 0.72, "terraced": 0.95, "semi-detached": 1.08, "detached": 1.35}
med_area = np.array([hoods[h][2] for h in hood]) * np.array([type_size[t] for t in htype])
area = np.clip(rng.lognormal(np.log(med_area), 0.22), 32, 420).round(0)
bedrooms = np.clip(np.round(area / 32 + rng.normal(0, 0.6, n)), 1, 7).astype(int)
bathrooms = np.clip(np.round(bedrooms / 2.2 + rng.normal(0, 0.45, n)), 1, 4).astype(int)
lo = np.array([hoods[h][3][0] for h in hood]); hi = np.array([hoods[h][3][1] for h in hood])
year = rng.integers(lo, hi + 1)
condition = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.05, 0.17, 0.43, 0.25, 0.10])
condition = np.where(year >= 2015, np.maximum(condition, 4), condition)
lot = np.where(htype == "flat", 0.0,
               np.round(area * rng.uniform(1.2, 3.5, n) * np.select([htype == "detached", htype == "semi-detached"], [1.8, 1.2], 0.8), -1))
lot = np.where(hood == "Old Town", np.round(lot * 0.5, -1), lot)
garage = (rng.random(n) < np.select([htype == "flat", htype == "terraced"], [0.10, 0.25], 0.75)).astype(int)
dlo = np.array([hoods[h][4][0] for h in hood]); dhi = np.array([hoods[h][4][1] for h in hood])
dist = rng.uniform(dlo, dhi).round(1)
day = rng.integers(0, 731, n)
sale_date = pd.Timestamp("2023-01-01") + pd.to_timedelta(day, unit="D")

base = np.array([hoods[h][1] for h in hood])
space_value = np.where(hood == "Riverside", 0.95, np.where(hood == "Eastgate", 0.75, 0.85))
age = 2024 - year
old_town_premium = np.where((hood == "Old Town") & (year < 1920), 0.12, 0.0)
age_penalty = np.where(hood == "Old Town", 0.0, -0.0025 * np.minimum(age, 80))
type_eff = pd.Series({"flat": -0.08, "terraced": -0.03, "semi-detached": 0.0, "detached": 0.07})[htype].to_numpy()
logp = (np.log(220) + base + space_value * np.log(area / 100) + type_eff + 0.07 * (condition - 3)
        + 0.04 * garage + 0.015 * bathrooms + age_penalty + old_town_premium
        + 0.06 * np.log1p(lot / 100) - 0.012 * dist
        + 0.075 * day / 365 + 0.015 * np.sin(2 * np.pi * (day - 60) / 365)
        + rng.normal(0, 0.11, n))
price = np.round(np.exp(logp), 0)

sale_type = np.where(rng.random(n) < 0.012, "family transfer", np.where(rng.random(n) < 0.06, "auction", "standard"))
price = np.where(sale_type == "family transfer", np.round(price * rng.uniform(0.35, 0.6, n)), price)
price = np.where(sale_type == "auction", np.round(price * rng.uniform(0.9, 1.0, n)), price)

df = pd.DataFrame({"sale_id": np.arange(1, n + 1), "sale_date": sale_date, "neighbourhood": hood, "type": htype,
                   "area_sqm": area, "bedrooms": bedrooms, "bathrooms": bathrooms, "year_built": year.astype(float),
                   "condition": condition, "lot_sqm": lot, "garage": garage, "dist_centre_km": dist,
                   "sale_type": sale_type, "price_k": price})
df = df.sort_values("sale_date").reset_index(drop=True)
df["sale_id"] = np.arange(1, n + 1)
df.loc[rng.choice(n, 45, replace=False), "year_built"] = np.nan
non_flat = df.index[df["type"] != "flat"]
df.loc[rng.choice(non_flat, 90, replace=False), "lot_sqm"] = np.nan
typo = rng.choice(n, 6, replace=False)
df.loc[typo, "area_sqm"] = (df.loc[typo, "area_sqm"] * 10.764).round(0)
df["sale_date"] = df["sale_date"].dt.strftime("%Y-%m-%d")
df.to_csv("public/data/riverbend-houses.csv", index=False)
print(df.shape, df["price_k"].describe().round(0).to_dict())
print(df.groupby("neighbourhood")["price_k"].median())
print(df["sale_type"].value_counts())
