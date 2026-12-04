"""Score the rule-based classifier against the hand labels.

labels/hand_labels_set{1,2}.txt: "<item index>|<label>|<earnings 0/1>|<confidence>|<note>"
referring to labels/label_items{,2}.jsonl. Set 1 was sampled and labelled blind
(to returns and to predictions) against classifier v1 (out/classify_v1_frozen_at_first_labels.py);
two bugs found while scoring it were fixed (v2 = classify.py), then set 2 was drawn
fresh (excluding set 1 and the dev set) and labelled blind for an honest v2 estimate.
Writes labels_validation.csv and labels/accuracy_summary.csv (prints the confusion matrices).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_report import md

H = Path(__file__).resolve().parent
CATS = ["NEW", "INCREASE", "ASR", "MENTION", "OTHER"]
ANN = ["NEW", "INCREASE", "ASR"]


def load(setno: int) -> pd.DataFrame:
    sfx = "" if setno == 1 else "2"
    items = [json.loads(x) for x in open(H / f"labels/label_items{sfx}.jsonl")]
    rows = []
    for ln in open(H / f"labels/hand_labels_set{setno}.txt"):
        i, lab, earn, conf, note = ln.rstrip("\n").split("|", 4)
        it = items[int(i)]
        rows.append(dict(adsh=it["adsh"], company=it["company"], file_date=it["file_date"], label=lab,
                         earnings_hand=int(earn), confidence=conf, notes=note, label_set=setno))
    d = pd.DataFrame(rows)
    pred = pd.read_csv(H / f"labels/label_items{sfx}_predicted_DO_NOT_SHOW.csv").rename(
        columns={"cls": "pred_at_sampling"})
    return d.merge(pred, on="adsh")


def report(d, pcol, pop, name):
    out = [f"**{name}** (n={len(d)})\n"]
    cm = pd.crosstab(pd.Categorical(d.label, CATS), pd.Categorical(d[pcol], CATS), dropna=False)
    cm.index.name = "hand \\ predicted"
    out.append(md(cm.reset_index()) + "\n")
    w = d[pcol].map(lambda c: pop.get(c, 0) / max((d[pcol] == c).sum(), 1))
    lines = ["| class | precision | recall (in labelled set) | recall (reweighted to sample mix) |", "|---|---|---|---|"]
    for c in CATS + ["ANNOUNCE (NEW+INCREASE+ASR)"]:
        if c.startswith("ANNOUNCE"):
            h, p = d.label.isin(ANN), d[pcol].isin(ANN)
        else:
            h, p = d.label == c, d[pcol] == c
        prec = (h & p).sum() / p.sum() if p.sum() else np.nan
        rec = (h & p).sum() / h.sum() if h.sum() else np.nan
        rw = (w * (h & p)).sum() / (w * h).sum() if h.sum() else np.nan
        lines.append(f"| {c} | {prec:.2f} ({(h & p).sum()}/{p.sum()}) | {rec:.2f} ({(h & p).sum()}/{h.sum()}) | {rw:.2f} |")
    out.append("\n".join(lines) + "\n")
    wacc = (w * (d.label == d[pcol])).sum() / w.sum()
    out.append(f"Exact-class accuracy {(d.label == d[pcol]).mean():.2f} (unweighted), {wacc:.2f} "
               f"(reweighted to the predicted-class mix of the full sample).\n")
    return "\n".join(out)


def main():
    full = pd.read_parquet(H / "out/classified.parquet")
    pop = full.cls.value_counts().to_dict()
    cur = full[["adsh", "cls", "conf_earnings"]].rename(columns={"cls": "pred_v2"})
    s1 = load(1).rename(columns={"pred_at_sampling": "pred_v1"}).merge(cur, on="adsh", how="left")
    s2 = load(2).merge(cur, on="adsh", how="left")
    s2["pred_v1"] = np.nan
    allv = pd.concat([s1, s2], ignore_index=True)
    allv.to_csv(H / "labels_validation.csv", index=False)
    txt = [
        "Hand labels: by this worker, reading text excerpts (headline + all repurchase/dividend sentences), "
        "blind to returns and to the predicted class. Single labeller, same person who wrote the rules -> "
        "not independent; ambiguous cases (new program 'in addition to' remaining capacity; board date "
        "several days before filing) are noted in labels_validation.csv.\n",
        report(s1, "pred_v1", pop, "Set 1 vs classifier v1 (blind; v1 frozen when the set was drawn)"),
        report(s1, "pred_v2", pop, "Set 1 vs classifier v2 (POST-HOC: v2 fixes two bugs seen while scoring set 1 - optimistic)"),
        report(s2, "pred_v2", pop, "Set 2 vs classifier v2 (fresh filings drawn and labelled after the fix: honest v2 estimate)"),
    ]
    for nm, d in [("set 1", s1), ("set 2", s2)]:
        txt.append(f"Earnings-confound flag vs hand label ({nm}): agreement "
                   f"{(d.earnings_hand == d.conf_earnings.astype(int)).mean():.2f}.\n")
    print("\n".join(txt))
    rows = []
    for nm, d, pc in [("set1_v1_blind", s1, "pred_v1"), ("set1_v2_posthoc", s1, "pred_v2"), ("set2_v2_fresh", s2, "pred_v2")]:
        w = d[pc].map(lambda c: pop.get(c, 0) / max((d[pc] == c).sum(), 1))
        for c in CATS + ["ANNOUNCE"]:
            h, p = (d.label.isin(ANN), d[pc].isin(ANN)) if c == "ANNOUNCE" else (d.label == c, d[pc] == c)
            rows.append(dict(evaluation=nm, cls=c, n_labelled=len(d), n_pred=int(p.sum()), n_true=int(h.sum()),
                             precision=(h & p).sum() / p.sum() if p.sum() else np.nan,
                             recall=(h & p).sum() / h.sum() if h.sum() else np.nan,
                             recall_reweighted=(w * (h & p)).sum() / (w * h).sum() if h.sum() else np.nan,
                             exact_acc=(d.label == d[pc]).mean(),
                             exact_acc_reweighted=(w * (d.label == d[pc])).sum() / w.sum()))
    pd.DataFrame(rows).to_csv(H / "labels/accuracy_summary.csv", index=False)


if __name__ == "__main__":
    main()
