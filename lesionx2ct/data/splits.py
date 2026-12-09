"""Patient-level splits and the checkpoint-selection subset.

  python -m lesionx2ct.data.splits --data-dir DATA --metadata DATA/subjects.csv [--val-fraction 0.153] \
      [--strata country infiltrate] [--n-selection 27] [--seed 42]

metadata CSV columns:
  subject   name of the HDF5 file without extension (required)
  patient   patient key: all subjects of one patient go to the same split (optional, default = subject)
  test      1 for subjects held out as the test set (optional). The paper held out every subject with a paired real
            radiograph (275), and never used them for any choice
  any strata columns named with --strata (optional), for example country and an infiltrate flag
Subjects whose conversion failed or was excluded (qc.csv status other than ok) are dropped.

Writes <data-dir>/splits/{train,val,test,selection}.txt. Validation patients are drawn per stratum in proportion
(largest remainder). The selection subset (paper: 27 validation subjects) is a systematic stratified sample: shuffle
(seed 42), give each subject its position quantile within its stratum, take the n lowest quantiles. The paper reports
validation metrics on the remaining validation subjects (val-169).
"""
import argparse
import os

import numpy as np
import pandas as pd

from lesionx2ct.utils import write_list


def quotas(counts, total):
    exact = counts / counts.sum() * total
    n = np.floor(exact).astype(int)
    n[(exact - n).sort_values(ascending=False, kind="stable").index[:total - n.sum()]] += 1
    return n


def systematic_sample(df, n, strata, seed):
    if n >= len(df):
        return df
    d = df.sample(frac=1, random_state=seed)
    if strata:
        g = d.groupby(strata)
        d = d.assign(_q=(g.cumcount() + 0.5) / g.subject.transform("size"))
        d = d.sort_values(["_q", *strata], kind="stable")
    return d.head(n).drop(columns="_q", errors="ignore")


def make_splits(meta, val_fraction, strata, n_selection, seed):
    meta = meta.copy()
    if "patient" not in meta:
        meta["patient"] = meta["subject"]
    test = meta[meta.get("test", pd.Series(0, index=meta.index)).fillna(0).astype(int) == 1]
    rest = meta.drop(test.index)
    rng = np.random.default_rng(seed)
    pat = rest.groupby("patient", sort=True).first().reset_index()
    key = pat[strata].astype(str).agg("|".join, axis=1) if strata else pd.Series("all", index=pat.index)
    counts = key.value_counts().sort_index()
    n_val = quotas(counts, int(round(val_fraction * len(pat))))
    val_pat = []
    for k in counts.index:
        ps = sorted(pat.loc[key == k, "patient"])
        rng.shuffle(ps)
        val_pat += ps[:n_val[k]]
    val = rest[rest.patient.isin(val_pat)]
    train = rest.drop(val.index)
    sel = systematic_sample(val, n_selection, strata, seed)
    return {"train": sorted(train.subject), "val": sorted(val.subject), "test": sorted(test.subject),
            "selection": sorted(sel.subject)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--metadata", help="default: <data-dir>/subjects.csv; without it every converted subject is used")
    ap.add_argument("--val-fraction", type=float, default=196 / (1087 + 196))
    ap.add_argument("--strata", nargs="*", default=[])
    ap.add_argument("--n-selection", type=int, default=27)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    path = a.metadata or os.path.join(a.data_dir, "subjects.csv")
    if os.path.exists(path):
        meta = pd.read_csv(path, dtype={"subject": str, "patient": str})
    else:
        meta = pd.DataFrame({"subject": sorted(f[:-3] for f in os.listdir(os.path.join(a.data_dir, "h5"))
                                               if f.endswith(".h5"))})
    meta = meta[[os.path.exists(os.path.join(a.data_dir, "h5", f"{s}.h5")) for s in meta.subject]]
    qc = os.path.join(a.data_dir, "qc.csv")
    if os.path.exists(qc):
        ok = set(pd.read_csv(qc, dtype={"subject": str}).query("status == 'ok'").subject)
        meta = meta[meta.subject.isin(ok)]
    splits = make_splits(meta, a.val_fraction, a.strata, a.n_selection, a.seed)
    for name, items in splits.items():
        write_list(items, os.path.join(a.data_dir, "splits", f"{name}.txt"))
    print(", ".join(f"{k} {len(v)}" for k, v in splits.items()), flush=True)


if __name__ == "__main__":
    main()
