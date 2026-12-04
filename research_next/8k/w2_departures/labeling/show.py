"""Print compact labelling views (no classifier output, no returns)."""
import re, sys
import pandas as pd
ids = pd.read_csv("labeling/label_ids.csv")
tx = pd.read_parquet("out/texts.parquet").set_index("adsh")
meta = pd.read_parquet("out/classified_raw.parquet").set_index("adsh")[["items", "accepted_et"]]
a, b = int(sys.argv[1]), int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
for r in ids[(ids.label_id >= a) & (ids.label_id <= b)].itertuples():
    t = tx.loc[r.adsh]
    s = re.sub(r"(?is)^item\s*5\.02.{0,60}?compensatory arrangements of certain officers\.?", "", t.sec502.strip())
    s = re.sub(r"\s+", " ", s)
    e = re.sub(r"\s+", " ", t.ex99 or "")
    print(f"## {r.label_id} [{meta.loc[r.adsh,'items']}] {s[:n]}")
    if e:
        print(f"   EX99: {e[:350]}")
