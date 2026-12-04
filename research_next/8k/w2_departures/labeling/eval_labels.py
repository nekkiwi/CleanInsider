"""Re-classify labelled filings with the current classify.py and compare to hand labels."""
import sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import classify as C  # noqa: E402

DEP = {"abrupt_resignation", "termination", "planned", "death_health"}


def run(label_file: str) -> pd.DataFrame:
    ids = pd.read_csv(HERE / "labeling" / "label_ids.csv")
    L = pd.read_csv(HERE / "labeling" / label_file).merge(ids, on="label_id")
    samp = pd.read_parquet(HERE / "out" / "sample_candidates.parquet").set_index("adsh")
    preds = []
    for a in L["adsh"]:
        r = samp.loc[a]
        row = type("R", (), {"adsh": a, "cik": r.cik, "ticker": r.ticker, "company": r.company,
                             "items": r["items"], "file_date": r.file_date})
        o = C.process_one(row)
        preds.append({"adsh": a, "p_role": o["role"], "p_type": o["type"],
                      "p_eff": int(o["eff_immediately"]), "p_succ": int(o["successor_named"])})
    L = L.merge(pd.DataFrame(preds), on="adsh")
    L["dep"] = L["type"].isin(DEP) & L["role"].isin(["CEO", "CFO"])
    L["p_dep"] = L["p_type"].isin(DEP) & L["p_role"].isin(["CEO", "CFO"])
    L["type4"] = L["type"].where(L["dep"], "no_departure")
    L["p_type4"] = L["p_type"].where(L["p_dep"], "no_departure")
    L["role3"] = L["role"].where(L["dep"], "none")
    L["p_role3"] = L["p_role"].where(L["p_dep"], "none")
    return L


if __name__ == "__main__":
    L = run(sys.argv[1])
    print(L[["label_id", "role3", "p_role3", "type4", "p_type4", "eff_immediately", "p_eff"]].to_string())
