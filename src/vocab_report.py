import re
import collections
import pandas as pd

df = pd.read_csv("data/manifest.csv")
df = df[df["text"].notna() & (df["text"].astype(str).str.strip() != "")]


def norm(s):
    return re.sub(r"[^a-z ]", "", str(s).lower()).strip()


df["norm"] = df["text"].map(norm)
sents = sorted(set(df["norm"]))
n_sent = collections.Counter()
for s in sents:
    for w in set(s.split()):
        n_sent[w] += 1

print("distinct sentences:", len(sents), "| distinct words:", len(n_sent))
print("words in only 1 sentence:", sum(1 for v in n_sent.values() if v == 1))
print("words in 3+ sentences:", sum(1 for v in n_sent.values() if v >= 3))
print()
print("sentences containing xxxxxxxx:")
print(df[df["norm"].str.contains("xxxxxxxx")][["text"]].drop_duplicates().to_string())
print()
print("number of sentences each word appears in:")
for w, v in n_sent.most_common():
    print(v, w)