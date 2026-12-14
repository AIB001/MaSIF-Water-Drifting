#!/usr/bin/env python3
"""100_expand_splits.py — training / validation / test lists for the models on ligand-including surfaces.

Only entries that are complete in the data tree are listed (surface in data/masif_water/surfaces_npz_lig, geodesic
sidecar, clean file): run scripts/97b first. Ids: waterbind (17k) entries keep their ids (deposited coordinates and
waters); PDB-REDO entries are <pdbid>r (PDB-REDO coordinates and waters).

Never in a training list (train_e1, train_e2):
  * the test and validation entries (test_final, val_final), under either id form;
  * the benchmark hold-out and validation entries, under either id form;
  * the temporal pool: ligand-union entries released in 2026 (lists/ligunion_2026.txt);
  * entries whose merged hetero atoms clash with protein atoms (n_clash_atoms > 0 in manifest_lig: mixed alternate
    states), unless --keep-clash; entries worse than --max-res (default 2.5 A).

Lists written to data/splits/ (suffix from --tag, default none):
  train_l1    train_prolig (waterbind training entries + protein-ligand complexes) on the ligand-including surfaces; it
              still contains benchmark hold-out / validation entries, so it must not be evaluated on those lists
  train_e1    train_l1 minus the benchmark hold-out / validation entries, plus the new benchmark training entries
  train_e2    train_e1 + the ligand-union entries (not 2026)
  val_lig     val_final on the new surfaces          test_lig   test_final on the new surfaces
  test_q4_lig every fourth of test_lig in the order of test_final
  t2026_late_lig, t2026_lig, wf_holdout_lig   benchmark sets on the new surfaces (<pdbid>r ids)
A summary (counts, drop reasons, resolution of each list) goes to work/results/splits<tag>.json.
usage: python scripts/100_expand_splits.py [--max-res 2.5] [--keep-clash] [--tag _x] [--dry]
"""
import argparse, collections, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
X = Path(os.environ.get("MW_EXPAND_DIR", "work/expand"))
D = ROOT / "data/masif_water"; SP = ROOT / "data/splits"; L = X / "lists"


def rd(f):
    f = Path(f)
    return [l.strip() for l in open(f) if l.strip()] if f.exists() else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-res", type=float, default=2.5); ap.add_argument("--keep-clash", action="store_true")
    ap.add_argument("--tag", default=""); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    surf = {f.stem for f in (D / "surfaces_npz_lig").glob("*.npz")}
    geo = {f.stem for f in (D / "surfaces_geo_lig").glob("*.npz")}
    complete = {p for p in surf & geo if (D / "clean_npz" / f"{p}.npz").exists()}
    low = lambda ids: {i.lower()[:4] for i in ids}
    tr, va, te = rd(SP / "train_prolig.txt"), rd(SP / "val_final.txt"), rd(SP / "test_final.txt")   # train_prolig = waterbind training entries + protein-ligand complexes
    wf_hold, wf_val = low(rd(L / "wf_holdout.txt")), low(rd(L / "wf_validation.txt"))
    pool26 = low(rd(L / "ligunion_2026.txt")); late26 = low(rd(L / "ligunion_2026_late.txt"))
    wf_new = low(rd(L / "wf_train_new.txt")); union = low(rd(L / "ligunion_download_order.txt")) - pool26
    prolig = low(open(ROOT / "data/prolig_usable_ids.txt").read().split())
    banned = low(te) | low(va) | wf_hold | wf_val | pool26                      # by four-character PDB id
    drop = collections.Counter(); info = {}

    def new_ok(pid4, src):
        n = pid4 + "r"
        if pid4 in banned: drop[f"{src}: banned id"] += 1; return None
        if n not in complete: drop[f"{src}: not complete yet"] += 1; return None
        m = info.get(n)
        if m is None:
            try: m = json.load(open(X / "manifest" / f"{n}.json")); ml = json.load(open(X / "manifest_lig" / f"{n}.json"))
            except FileNotFoundError: drop[f"{src}: no manifest"] += 1; return None
            m = dict(res=float(m.get("resolution") or 9.9), clash=int(ml.get("n_clash_atoms", 0) or 0), nw=int(m.get("n_water_clean", 0))); info[n] = m
        if m["res"] > a.max_res: drop[f"{src}: resolution > {a.max_res}"] += 1; return None
        if m["clash"] > 0 and not a.keep_clash: drop[f"{src}: clashing hetero atoms"] += 1; return None
        return n

    l1 = []; e1 = []
    for p in tr:
        if p not in complete: drop["ours: not complete yet"] += 1; continue
        l1.append(p)                                                             # train_l1: all complete train_prolig entries
        if p.lower()[:4] in (wf_hold | wf_val): drop["ours: in reference hold-out / validation (kept in train_l1 only)"] += 1; continue
        e1.append(p)
    seen = {p.lower()[:4] for p in l1}
    for src, ids in (("reference new", sorted(wf_new)),):           # protein-ligand complexes are already in train_prolig under their own ids, not as <id>r
        for i in ids:
            if i in seen: drop[f"{src}: already present"] += 1; continue
            n = new_ok(i, src)
            if n: e1.append(n); seen.add(i)
    e2 = list(e1)
    for i in sorted(union):
        if i in seen: drop["ligand union: already present"] += 1; continue
        n = new_ok(i, "ligand union")
        if n: e2.append(n); seen.add(i)
    val = [p for p in va if p in complete]; test = [p for p in te if p in complete]
    q4 = [p for k, p in enumerate(te) if k % 4 == 0 and p in complete]
    newc = lambda ids: sorted(i + "r" for i in ids if i + "r" in complete)
    lists = dict(train_l1=l1, train_e1=e1, train_e2=e2, val_lig=val, test_lig=test, test_q4_lig=q4,
                 t2026_late_lig=newc(late26), t2026_lig=newc(pool26), wf_holdout_lig=newc(wf_hold - low(tr) - low(va) - low(te) - prolig))
    summ = dict(max_res=a.max_res, keep_clash=a.keep_clash, complete_entries=len(complete), dropped=dict(drop), lists={})
    for name, ids in lists.items():
        assert len(ids) == len(set(ids)), name
        new = [i for i in ids if i in info]; res = [info[i]["res"] for i in new]
        s = dict(n=len(ids), n_new=sum(1 for i in ids if i.endswith("r") and len(i) == 5))
        if res: s.update(res_median=float(np.median(res)), res_le_2=int(sum(r <= 2.0 for r in res)), waters_median=float(np.median([info[i]["nw"] for i in new])))
        summ["lists"][name] = s
        if not a.dry: (SP / f"{name}{a.tag}.txt").write_text("\n".join(ids) + ("\n" if ids else ""))
        print(f"[splits] {name}{a.tag}: {s}")
    # safety: no training list may contain a banned id
    for name in ("train_e1", "train_e2"):
        bad = [i for i in lists[name] if i.lower()[:4] in banned]
        assert not bad, (name, bad[:5])
    assert not [i for i in lists["train_l1"] if i.lower()[:4] in (low(te) | low(va) | pool26)]
    print("[splits] dropped:", dict(drop))
    if not a.dry:
        (ROOT / "work/results").mkdir(parents=True, exist_ok=True)
        json.dump(summ, open(ROOT / "work/results" / f"splits{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
