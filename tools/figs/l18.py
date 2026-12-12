import numpy as np, matplotlib.pyplot as plt
from style import *
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

# the screening data used in the lesson
r = np.random.default_rng(0); m = 20000
age = r.uniform(20, 85, m); marker_a = r.lognormal(0, 0.5, m); marker_b = r.normal(50, 10, m)
smoker = r.random(m) < 0.25; fatigue = r.random(m) < 0.3
z = -5.4 + 0.04 * (age - 50) + 2.6 * np.log(marker_a) + 0.06 * (marker_b - 50) + 0.7 * smoker + 0.5 * fatigue
y = (r.random(m) < 1 / (1 + np.exp(-z))).astype(int)
X = np.column_stack([age, marker_a, marker_b, smoker, fatigue]).astype(float)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
sc = StandardScaler().fit(Xtr); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
q = LogisticRegression().fit(Ztr, ytr).predict_proba(Zte)[:, 1]

fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))
fpr, tpr, thr = roc_curve(yte, q)
axs[0].plot(fpr, tpr, color=BLUE); axs[0].plot([0, 1], [0, 1], "--", color=GREY, lw=1.4)
axs[0].set_title(f"ROC curve: area {roc_auc_score(yte, q):.2f}"); axs[0].set_xlabel("false positive rate"); axs[0].set_ylabel("recall (true positive rate)")
P, R, T = precision_recall_curve(yte, q)
axs[1].plot(R, P, color=ORANGE); axs[1].axhline(yte.mean(), ls="--", color=GREY, lw=1.4)
axs[1].text(0.45, yte.mean() + 0.035, f"guessing: {yte.mean():.3f}", color=GREY, fontsize=10)
axs[1].set_title(f"Precision–recall curve: AP {average_precision_score(yte, q):.2f}"); axs[1].set_xlabel("recall"); axs[1].set_ylabel("precision")
for t, mk in ((0.5, "o"), (0.02, "s")):
    i = np.argmin(abs(thr - t)); axs[0].plot(fpr[i], tpr[i], mk, color=INK, ms=7)
    j = np.argmin(abs(T - t)); axs[1].plot(R[j], P[j], mk, color=INK, ms=7)
    axs[1].annotate(f"threshold {t}", (R[j], P[j]), xytext=(8, 8), textcoords="offset points", fontsize=10)
    axs[0].annotate(f"threshold {t}", (fpr[i], tpr[i]), xytext=(8, -14), textcoords="offset points", fontsize=10)
    print(t, "fpr", fpr[i].round(3), "recall", tpr[i].round(3), "precision", P[j].round(3))
axs[1].set_ylim(0, 1)
save(fig, "l18-pr")

def groups(qq, yy, k):
    o = np.argsort(qq)[-len(qq) // 10:]; parts = np.array_split(o, k)      # the riskiest tenth only
    return np.array([qq[g].mean() for g in parts]), np.array([yy[g].mean() for g in parts])
qb = LogisticRegression(class_weight="balanced").fit(Ztr, ytr).predict_proba(Zte)[:, 1]
qn = GaussianNB().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
for ax, runs, title in ((axs[0], (("plain logistic regression", q, BLUE), ("with balanced class weights", qb, ORANGE)), "Class weights inflate every probability"),
                        (axs[1], (("plain logistic regression", q, BLUE), ("naive Bayes", qn, PURPLE)), "Naive Bayes is overconfident at the top")):
    for name, qq, c in runs:
        pm, ym = groups(qq, yte, 10); ax.plot(pm, ym, "o-", color=c, ms=4, lw=1.6, label=name)
        print(title, name, pm[-3:].round(3), ym[-3:].round(3))
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1.4, label="perfectly calibrated")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("predicted probability (group average)"); ax.set_ylabel("share who have the disease"); ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9.5, loc="upper left")
save(fig, "l18-calibration")
