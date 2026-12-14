"""Make public/data/outfitters-reviews.csv and public/data/trailhead-reviews.b64: MADE-UP product reviews
for lesson X3 (sentiment analysis).

The shop, Riverbend Outfitters, its products and every review are invented. Each review is built from one
to three short clauses about one product. A clause praises or criticises an aspect (comfort, warmth, price,
delivery...) with a strength, and the grammar adds the things that make sentiment hard for a bag of words:
negation ("not comfortable", "never leaked"), contrast ("... but ...", where the part after "but" decides),
a summing-up sentence that outweighs the rest, and a little sarcasm ("great, it broke on the first trip").
The star rating follows the weighted sum of the clauses, with noise, and a few stars are typed wrong.
The shop file also holds a few exact duplicates. The Trailhead file stands for a large public review set:
30,000 reviews with stars from another (equally invented) gear shop that sells only seven of the ten kinds
of product, so head torches, water bottles and rain covers never appear in it, and whose customers do not
use the local slang that Riverbend's customers do ("cracking", "naff", "chuffed", "gutted"...). It is a gzipped CSV in
base64, so the browser can read it as text. No review appears in both files. tools/data/review-words.txt is
the word list of the tokenizer: every word the review grammar can produce.  Run from the site folder:
    python tools/data/reviews.py
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(21)

products = {  # product: aspects that make sense for it
    "tent": ["waterproof", "build", "size", "weight", "price", "delivery"],
    "boots": ["comfort", "waterproof", "build", "size", "price", "delivery"],
    "jacket": ["warmth", "waterproof", "size", "build", "price", "delivery"],
    "backpack": ["comfort", "build", "size", "weight", "price", "delivery"],
    "stove": ["build", "weight", "speed", "price", "delivery"],
    "sleeping bag": ["warmth", "comfort", "weight", "size", "price", "delivery"],
    "head torch": ["battery", "build", "weight", "price", "delivery"],
    "water bottle": ["build", "leak", "size", "price", "delivery"],
    "rain cover": ["waterproof", "build", "size", "price", "delivery"],
    "socks": ["comfort", "warmth", "build", "price", "delivery"],
}
# For each aspect: positive and negative adjective phrases ("it is ..."), and positive and negative events.
# A negated adjective is weaker than a plain one, and a negated event keeps most of its strength.
lex = {
    "comfort": (["comfortable", "really comfortable", "soft", "comfy"], ["uncomfortable", "painful", "stiff", "scratchy"],
                ["fit like a glove", "felt good all day"], ["gave me blisters", "rubbed my feet raw", "hurt after an hour"]),
    "warmth": (["warm", "toasty", "cosy", "very warm"], ["cold", "thin", "chilly", "freezing"],
               ["kept me warm", "kept the cold out"], ["left me shivering", "let the cold in"]),
    "waterproof": (["waterproof", "dry inside", "watertight"], ["leaky", "soaked through", "damp inside"],
                   ["kept me dry", "kept the rain out"], ["leaked", "let the rain in", "soaked through"]),
    "build": (["sturdy", "solid", "well made", "tough"], ["flimsy", "cheap", "badly made", "fragile"],
              ["held up well", "survived a hard trip"], ["broke", "fell apart", "ripped", "snapped"]),
    "size": (["the right size", "a good fit", "roomy"], ["too small", "too tight", "far too big", "cramped"],
             ["fitted perfectly", "fitted well"], ["did not fit me", "came up small"]),
    "weight": (["light", "really light", "easy to carry"], ["heavy", "bulky", "a pain to carry"],
               ["weighed almost nothing"], ["weighed a ton", "dragged me down"]),
    "price": (["good value", "cheap for what it is", "fairly priced", "a bargain"], ["overpriced", "too expensive", "poor value", "a rip off"],
              ["was worth every penny", "saved me money"], ["cost far too much", "was a waste of money"]),
    "delivery": (["quick to arrive", "well packed", "on time"], ["late", "badly packed", "slow to arrive"],
                 ["arrived early", "arrived on time"], ["arrived late", "arrived damaged", "never arrived"]),
    "speed": (["fast", "quick to boil", "efficient"], ["slow", "useless in wind", "weak"],
              ["boiled water fast", "lit first time"], ["took ages to boil", "would not light"]),
    "battery": (["bright", "long lasting", "great on battery"], ["dim", "weak", "short lived"],
                ["lasted all night", "stayed bright"], ["died after an hour", "flickered", "stopped working"]),
    "leak": (["leak proof", "spill proof"], ["leaky", "drippy"],
             ["never spilled a drop", "stayed sealed"], ["leaked in my bag", "dripped everywhere"]),
}
intens = ["", "", "", "really ", "very ", "quite ", "so ", "pretty "]
general_pos = ["great", "excellent", "brilliant", "lovely", "perfect", "superb", "fantastic", "good"]
general_neg = ["terrible", "awful", "poor", "rubbish", "disappointing", "useless", "bad", "dreadful"]
local_pos, local_neg = ["cracking", "ace", "smashing", "top notch"], ["naff", "dodgy", "shoddy", "pants"]  # local slang
LOCAL = True                                          # Riverbend's customers use it; Trailhead's do not
neutral = ["i bought this for a weekend in the hills", "bought it as a gift", "used it on a three day hike",
           "took it camping by the lake", "ordered the blue one", "this is my second one", "used it for a month",
           "my partner chose this one", "got it in the sale", "took it up to the ridge", "used it in the snow",
           "bought it for my son", "ordered it online", "picked it up in the shop"]

def clause(prod, sign):
    """One clause about an aspect with polarity sign; returns (text, score, tags)."""
    asp = rng.choice(products[prod]); pa, na, pe, ne = lex[asp]
    kind = rng.random(); tags = set()
    if kind < 0.42:                                      # adjective: "the boots are (not) comfortable"
        neg = rng.random() < 0.22
        words = (na if sign > 0 else pa) if neg else (pa if sign > 0 else na)
        adj = rng.choice(words)
        if neg:
            tags.add("negation"); s = 0.7 * sign
            text = f"the {prod} {'is' if prod not in ('boots', 'socks') else 'are'} {rng.choice(['not', 'not', 'never', 'not at all'])} {adj}"
            if text.endswith("not at all " + adj): text = text.replace("not at all " + adj, "not " + adj + " at all")
        else:
            it = rng.choice(intens) if " " not in adj else ""   # only one-word adjectives take "very"
            s = sign * (1.3 if it.strip() in ("really", "very", "so") else 1.0)
            text = f"the {prod} {'is' if prod not in ('boots', 'socks') else 'are'} {it}{adj}"
        return text, s, tags
    if kind < 0.74:                                      # event: "it (did not) leak"
        neg = rng.random() < 0.3
        pool = (ne if sign > 0 else pe) if neg else (pe if sign > 0 else ne)
        if prod not in ("boots", "socks"):                 # feet only for footwear
            pool = [e for e in pool if "feet" not in e and "blisters" not in e] or ["hurt after an hour"]
        ev = rng.choice(pool)
        if neg:
            tags.add("negation"); s = 0.9 * sign
            if ev.startswith("never ") or " not " in ev:  # cannot negate twice: use a plain event
                ev = rng.choice(pe if sign > 0 else ne); tags.discard("negation"); s = sign
                return f"it {ev}", s, tags
            verb, _, rest = ev.partition(" ")
            base = {"leaked": "leak", "broke": "break", "fell": "fall", "ripped": "rip", "snapped": "snap", "kept": "keep",
                    "let": "let", "gave": "give", "rubbed": "rub", "hurt": "hurt", "left": "leave", "fitted": "fit",
                    "did": "do", "came": "come", "weighed": "weigh", "dragged": "drag", "cost": "cost", "was": "be",
                    "saved": "save", "arrived": "arrive", "took": "take", "boiled": "boil", "lit": "light", "died": "die",
                    "flickered": "flicker", "stopped": "stop", "lasted": "last", "stayed": "stay", "dripped": "drip",
                    "held": "hold", "survived": "survive", "felt": "feel", "fit": "fit", "soaked": "soak"}[verb]
            if verb == "was": return f"it was not {rest}", s, tags
            if rng.random() < 0.3: return f"it never {verb} {rest}".strip(), s, tags
            return f"it did not {base} {rest}".strip(), s, tags
        return f"it {ev}", sign * 1.0, tags
    if kind < 0.9:                                       # general: "really great tent"
        it = rng.choice(["", "", "really "])
        words = general_pos if sign > 0 else general_neg
        if LOCAL and rng.random() < 0.5: words = local_pos if sign > 0 else local_neg
        return f"{it}{rng.choice(words)} {prod}", sign * 1.1, tags
    # sarcasm: a positive word in front of a negative event (always negative)
    if sign < 0 and rng.random() < 0.7:
        tags.add("sarcasm")
        return f"{rng.choice(['great', 'brilliant', 'lovely', 'perfect', 'wonderful'])}, it {rng.choice(['broke', 'fell apart', 'ripped', 'snapped', 'leaked', 'stopped working'])} on the first trip", -1.2, tags
    return f"i {'love' if sign > 0 else 'hate'} this {prod}", sign * 1.2, tags

def review():
    prod = rng.choice(list(products))
    overall = 1 if rng.random() < 0.58 else -1          # the reviewer's overall feeling
    n = rng.choice([1, 2, 2, 3, 3])
    parts, total, tags = [], 0.0, set()
    if rng.random() < 0.3: parts.append(rng.choice(neutral))
    form = rng.random()
    if n >= 2 and form < 0.38:                            # contrast: minor point, but main point (main point counts double)
        t1, s1, g1 = clause(prod, -overall if rng.random() < 0.8 else overall)
        t2, s2, g2 = clause(prod, overall)
        joiner = rng.choice([" but ", " but ", ", but ", " although ", " though "])
        if joiner.strip() in ("although", "though"):       # "main although minor": the first part decides
            parts.append(f"{t2}{joiner}{t1}"); total += 2 * s2 + s1
        else:
            parts.append(f"{t1}{joiner}{t2}"); total += s1 + 2 * s2
        tags |= g1 | g2 | ({"contrast"} if np.sign(s1) != np.sign(s2) else set())
        n -= 2
    for _ in range(n):
        sign = overall if rng.random() < 0.8 else -overall
        t, s, g = clause(prod, sign); parts.append(t); total += s; tags |= g
    if rng.random() < 0.25:                               # a summing-up that outweighs the rest
        t = rng.choice(["overall", "all in all", "in the end", "on balance"]) + " " + \
            rng.choice([f"{rng.choice(general_pos)} {prod}", "i would buy it again", "happy with it", "recommended"]
                       + (["chuffed with it", "chuffed to bits"] if LOCAL else []) if overall > 0 else
                       [f"{rng.choice(general_neg)} {prod}", "i would not buy it again", "sending it back", "avoid"]
                       + (["gutted", "a right let down"] if LOCAL else []))
        parts.append(t); total += 2.5 * overall; tags.add("summary")
    text = ". ".join(parts) + rng.choice([".", ".", ".", "!", ""])
    return prod, text, total, tags

def stars(total):
    z = total + rng.normal(0, 0.45)
    return int(np.clip(np.digitize(z, [-1.6, -0.35, 0.35, 1.6]) + 1, 1, 5))

# labelled reviews
rows = []
for i in range(2000):
    prod, text, total, tags = review()
    rows.append((f"R{i:04d}", prod, text, stars(total), "|".join(sorted(tags)), total))
df = pd.DataFrame(rows, columns=["review_id", "product", "text", "stars", "tags", "total"])
typo = rng.choice(len(df), 40, replace=False)               # stars typed wrong: 1 <-> 5, 2 <-> 4
df.loc[typo, "stars"] = 6 - df.loc[typo, "stars"]
dups = df.sample(12, random_state=3).copy(); dups["review_id"] = [f"R{2000 + k:04d}" for k in range(12)]
df = pd.concat([df, dups]).sample(frac=1, random_state=4).reset_index(drop=True)
df.drop(columns=["tags", "total"]).to_csv("public/data/outfitters-reviews.csv", index=False)
df.to_csv("/tmp/codetest/x3/reviews-with-tags.csv", index=False)  # tags kept only for checking the lesson

# the public set: another shop, seven kinds of product, no review shared with the shop file
import gzip, base64, re
shop_products = dict(products); seen = set(df.text)
for k in ["head torch", "water bottle", "rain cover"]: del products[k]
LOCAL = False
pub = []
while len(pub) < 30000:
    prod, text, total, tags = review()
    if text not in seen: pub.append((text, stars(total)))
products, LOCAL = shop_products, True
csv = pd.DataFrame(pub, columns=["text", "stars"]).to_csv(index=False).encode()
open("public/data/trailhead-reviews.b64", "w").write(base64.b64encode(gzip.compress(csv, mtime=0)).decode())
words = set()                                                    # the tokenizer's word list: all products
for i in range(50000): words |= set(re.findall(r"[a-z]+|[.,!]", review()[1]))
open("tools/data/review-words.txt", "w").write("\n".join(sorted(words)) + "\n")
print("Trailhead:", len(pub), "reviews,", len(base64.b64encode(gzip.compress(csv))) // 1024, "KB; tokenizer words:", len(words))
print(df["stars"].value_counts().sort_index().to_dict(), "typed wrong:", len(typo))
print(df.text.str.split().str.len().describe().round(1).to_dict())
for t in df.text[:12]: print(" ", t)
