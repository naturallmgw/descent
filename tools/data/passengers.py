"""Make public/data/passengers.csv: a MADE-UP passenger list for lesson T8 (exploratory data analysis).

The liner Northwind and everyone on it are invented. Survival follows rules chosen to echo patterns
seen in real shipwrecks (women, children and first-class passengers more likely to survive), and the
file has deliberate problems for the lesson to find: missing ages (more in third class), duplicated
rows, a mistyped age, zero fares, and two columns recorded after the outcome (lifeboat, body_no).
Run from the site folder:  python tools/data/passengers.py
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(2024)
n = 1200
cls = rng.choice([1, 2, 3], size=n, p=[0.22, 0.24, 0.54])
sex = np.where(rng.random(n) < 0.38, "female", "male")
port = np.empty(n, dtype=object)
p_port = {1: [0.30, 0.66, 0.04], 2: [0.75, 0.15, 0.10], 3: [0.70, 0.06, 0.24]}
for c in (1, 2, 3):
    m = cls == c
    port[m] = rng.choice(["Port Ellis", "Carrow", "Queensmouth"], size=m.sum(), p=p_port[c])

mean_age = np.select([cls == 1, cls == 2], [39, 30], 25)
age = rng.normal(mean_age, 13)
kids = rng.random(n) < np.select([cls == 1, cls == 2], [0.06, 0.10], 0.14)
age[kids] = rng.uniform(0.4, 12, kids.sum())
age = np.clip(age, 0.4, 74).round(0)
age[age < 1] = 0.5
sibsp = rng.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.66, 0.24, 0.04, 0.03, 0.02, 0.01])
parch = np.where(kids, rng.choice([1, 2], size=n), rng.choice([0, 1, 2, 3, 4], size=n, p=[0.77, 0.12, 0.07, 0.02, 0.02]))
family = sibsp + parch

fare = np.exp(rng.normal(np.log(np.select([cls == 1, cls == 2], [80, 22], 9)), 0.45)).round(2)
fare[rng.choice(n, 8, replace=False)] = 0.0
deck = rng.choice(list("ABCDEFG"), size=n, p=[0.08, 0.17, 0.2, 0.18, 0.17, 0.12, 0.08])
has_cabin = rng.random(n) < np.select([cls == 1, cls == 2], [0.82, 0.15], 0.03)
cabin = np.where(has_cabin, [f"{d}{k}" for d, k in zip(deck, rng.integers(1, 120, n))], None)

fem = sex == "female"
logit = (-2.1 + 2.0 * fem + np.select([cls == 1, cls == 2], [1.3, 0.2], 0) + fem * np.select([cls == 1, cls == 2], [1.0, 1.2], 0)
         + 1.3 * (age < 13) - 0.012 * (age - 30) - 1.4 * (family >= 4) + 0.3 * ((family >= 1) & (family <= 3)))
survived = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

lifeboat = np.where((survived == 1) & (rng.random(n) < 0.92), rng.integers(1, 17, n).astype(str), None)
lifeboat = np.where((survived == 0) & (rng.random(n) < 0.012), "C", lifeboat)
body_no = np.where((survived == 0) & (rng.random(n) < 0.11), rng.integers(1, 330, n).astype(str), None)

p_missing = np.select([cls == 1, cls == 2], [0.07, 0.12], 0.30)
age_out = np.where(rng.random(n) < p_missing, np.nan, age)
emb = port.copy()
emb[rng.choice(n, 2, replace=False)] = None

df = pd.DataFrame({"passenger_id": np.arange(1, n + 1), "pclass": cls, "sex": sex, "age": age_out,
                   "sibsp": sibsp, "parch": parch, "fare": fare, "cabin": cabin, "embarked": emb,
                   "lifeboat": lifeboat, "body_no": body_no, "survived": survived})
i = df.index[df["age"].between(28, 30)][40]
df.loc[i, "age"] = 290.0                      # a mistyped age
dups = df.sample(3, random_state=1)           # three rows entered twice
df = pd.concat([df, dups]).sort_values("passenger_id", kind="stable").reset_index(drop=True)
df.to_csv("public/data/passengers.csv", index=False)
print(df.shape, "survival", round(df.survived.mean(), 3))
print(df.groupby(["pclass", "sex"]).survived.mean().round(2))
print(df.isna().mean().round(3))
