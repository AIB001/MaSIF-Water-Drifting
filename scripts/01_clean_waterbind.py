#!/usr/bin/env python3
"""
01_clean_waterbind.py — QC and cleaning of the `waterbind` dataset.

Reads protein_processed.pdb and water.pdb of each PDB entry directly from
`data/waterbind.zip`, applies quality control and writes:

  * a manifest CSV (one row per PDB: stats, pass/fail, reason)
  * a per-PDB npz for passing entries: protein atoms and cleaned water oxygens
  * a failed-list JSON (pdb_id -> reason)

The protein structure is not modified (surface generation reads the original
PDB); QC only filters the water labels and decides which entries are usable.
All thresholds are command-line options.

Usage:
    python scripts/01_clean_waterbind.py --zip data/waterbind.zip --npz-dir work/clean_npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

# Elements excluded from the heavy-atom distance/clash checks (the waterbind
# protein files are heavy-atom only; hydrogens are skipped if present).
_HYDROGEN = {"H", "D"}


# ---------------------------------------------------------------------------
# PDB parsing (minimal, column-based — robust for the clean waterbind files)
# ---------------------------------------------------------------------------
def _element_from_line(line: str) -> str:
    el = line[76:78].strip()
    if el:
        # normalise e.g. "FE", "Cl" -> "Fe", "Cl"; single letter stays upper
        return el[0].upper() + el[1:].lower() if len(el) == 2 else el.upper()
    # fall back to atom name (cols 13-16)
    name = line[12:16].strip()
    return name[0].upper() if name else "X"


def parse_pdb_atoms(text: str):
    """Return a dict of parallel arrays for ATOM and HETATM records.

    Only altLoc ' ' or 'A' is kept (no occupancy-based selection).
    """
    xyz, elem, resname, resnum, chain, bfac, is_het = [], [], [], [], [], [], []
    for line in text.splitlines():
        rec = line[:6]
        if rec not in ("ATOM  ", "HETATM"):
            continue
        if len(line) < 54:
            continue
        alt = line[16]
        if alt not in (" ", "A"):  # skip secondary altlocs
            continue
        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except ValueError:
            continue
        try:
            b = float(line[60:66])
        except ValueError:
            b = 0.0
        xyz.append((x, y, z))
        elem.append(_element_from_line(line))
        resname.append(line[17:20].strip())
        try:
            resnum.append(int(line[22:26]))
        except ValueError:
            resnum.append(-1)
        chain.append(line[21])
        bfac.append(b)
        is_het.append(rec == "HETATM")
    return {
        "xyz": np.asarray(xyz, dtype=np.float32).reshape(-1, 3),
        "elem": np.asarray(elem, dtype="<U2"),
        "resname": np.asarray(resname, dtype="<U4"),
        "resnum": np.asarray(resnum, dtype=np.int32),
        "chain": np.asarray(chain, dtype="<U1"),
        "bfac": np.asarray(bfac, dtype=np.float32),
        "is_het": np.asarray(is_het, dtype=bool),
    }


def parse_water_oxygens(text: str):
    """Return (xyz [Nw,3] float32, bfac [Nw] float32) for water O atoms."""
    xyz, bfac = [], []
    for line in text.splitlines():
        if line[:6] not in ("ATOM  ", "HETATM"):
            continue
        if len(line) < 54:
            continue
        # water files are HOH O atoms; accept any O atom record
        elem = _element_from_line(line)
        if elem != "O":
            continue
        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except ValueError:
            continue
        try:
            b = float(line[60:66])
        except ValueError:
            b = 0.0
        xyz.append((x, y, z)); bfac.append(b)
    return (np.asarray(xyz, dtype=np.float32).reshape(-1, 3),
            np.asarray(bfac, dtype=np.float32))


# ---------------------------------------------------------------------------
# distance helpers (numpy, chunked to bound memory for large proteins)
# ---------------------------------------------------------------------------
def min_dist_to_set(query: np.ndarray, ref: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """min Euclidean distance from each query point to the ref set. [Nq]"""
    if len(query) == 0 or len(ref) == 0:
        return np.full(len(query), np.inf, dtype=np.float32)
    out = np.empty(len(query), dtype=np.float32)
    for i in range(0, len(query), chunk):
        q = query[i:i + chunk]
        d = np.sqrt(((q[:, None, :] - ref[None, :, :]) ** 2).sum(-1))
        out[i:i + chunk] = d.min(axis=1)
    return out


def greedy_dedup(xyz: np.ndarray, bfac: np.ndarray, radius: float):
    """Merge waters within `radius`, keeping the lowest-B representative.

    Returns (keep_idx, n_merged).
    """
    n = len(xyz)
    if n == 0:
        return np.array([], dtype=int), 0
    order = np.argsort(bfac)  # lowest B first = highest quality
    kept, kept_xyz = [], []
    for idx in order:
        p = xyz[idx]
        if kept_xyz:
            d = np.sqrt(((np.asarray(kept_xyz) - p) ** 2).sum(-1)).min()
            if d < radius:
                continue
        kept.append(int(idx)); kept_xyz.append(p)
    keep_idx = np.array(sorted(kept), dtype=int)
    return keep_idx, n - len(keep_idx)


# ---------------------------------------------------------------------------
# per-PDB QC worker
# ---------------------------------------------------------------------------
def qc_one(args):
    (pdb_id, zip_path, npz_dir, min_res, min_water,
     clash_dist, far_dist, dedup_dist, write_npz) = args
    row = {"pdb_id": pdb_id, "status": "fail", "fail_reason": ""}
    try:
        with zipfile.ZipFile(zip_path) as z:
            prot_txt = z.read(f"{pdb_id}/{pdb_id}_protein_processed.pdb").decode("utf-8", "replace")
            wat_txt = z.read(f"{pdb_id}/{pdb_id}_water.pdb").decode("utf-8", "replace")
    except KeyError as e:
        row["fail_reason"] = f"missing_file:{e}"
        return row
    except Exception as e:  # noqa: BLE001
        row["fail_reason"] = f"read_error:{type(e).__name__}"
        return row

    prot = parse_pdb_atoms(prot_txt)
    wat_xyz, wat_b = parse_water_oxygens(wat_txt)

    n_atom = int(len(prot["xyz"]))
    atom_mask = ~prot["is_het"]
    het_mask = prot["is_het"]
    # residues counted on polymer ATOM records only
    res_keys = set(zip(prot["chain"][atom_mask].tolist(),
                       prot["resnum"][atom_mask].tolist(),
                       prot["resname"][atom_mask].tolist()))
    chains = sorted(set(prot["chain"][atom_mask].tolist()))
    n_res = len(res_keys)

    row.update({
        "n_atom": n_atom,
        "n_atom_poly": int(atom_mask.sum()),
        "n_hetatm": int(het_mask.sum()),
        "n_res": n_res,
        "n_chains": len(chains),
        "chains": "".join(c for c in chains if c.strip()),
        "n_water_raw": int(len(wat_xyz)),
    })

    # heavy protein atoms for distance checks
    heavy_mask = np.array([e not in _HYDROGEN for e in prot["elem"]], dtype=bool)
    heavy_xyz = prot["xyz"][heavy_mask]

    # --- water QC: clash, far, dedup ---
    n_clash = n_far = n_dedup = 0
    keep_xyz, keep_b = wat_xyz, wat_b
    if len(wat_xyz) > 0 and len(heavy_xyz) > 0:
        d = min_dist_to_set(wat_xyz, heavy_xyz)
        clash_m = d < clash_dist
        far_m = d > far_dist
        good_m = (~clash_m) & (~far_m)
        n_clash = int(clash_m.sum()); n_far = int(far_m.sum())
        keep_xyz, keep_b = wat_xyz[good_m], wat_b[good_m]
        row["water_mindist_med"] = float(np.median(d)) if len(d) else float("nan")
        row["water_mindist_min"] = float(d.min()) if len(d) else float("nan")
    else:
        row["water_mindist_med"] = float("nan")
        row["water_mindist_min"] = float("nan")

    if len(keep_xyz) > 0:
        keep_idx, n_dedup = greedy_dedup(keep_xyz, keep_b, dedup_dist)
        keep_xyz, keep_b = keep_xyz[keep_idx], keep_b[keep_idx]

    n_water_clean = int(len(keep_xyz))
    row.update({"n_water_clash": n_clash, "n_water_far": n_far,
                "n_water_dedup": n_dedup, "n_water_clean": n_water_clean})

    # --- pass/fail decision ---
    if n_res < min_res:
        row["fail_reason"] = f"too_few_res({n_res}<{min_res})"
        return row
    if n_water_clean < min_water:
        row["fail_reason"] = f"too_few_water({n_water_clean}<{min_water})"
        return row
    if n_atom == 0:
        row["fail_reason"] = "no_atoms"
        return row

    row["status"] = "pass"

    if write_npz:
        os.makedirs(npz_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(npz_dir, f"{pdb_id}.npz"),
            prot_xyz=prot["xyz"], prot_elem=prot["elem"],
            prot_resname=prot["resname"], prot_resnum=prot["resnum"],
            prot_chain=prot["chain"], prot_bfac=prot["bfac"],
            prot_is_het=prot["is_het"],
            water_xyz=keep_xyz, water_bfac=keep_b,
            meta=np.array(json.dumps({
                "pdb_id": pdb_id, "n_res": n_res, "chains": row["chains"],
                "n_water_clean": n_water_clean}), dtype=object),
        )
    return row


# ---------------------------------------------------------------------------
def load_splits(splits_dir: str):
    """Return {pdb_id: set(split_tags)} from the split txt files."""
    tags = defaultdict(set)
    mapping = {
        "train_res15.txt": "train", "val_res15.txt": "val", "test_res15.txt": "test",
        "single_protein_test.txt": "lig_interface",
        "protein_protein_test.txt": "ppi_interface",
    }
    for fn, tag in mapping.items():
        path = os.path.join(splits_dir, fn)
        if not os.path.exists(path):
            continue
        for ln in open(path):
            pid = ln.strip()
            if pid:
                tags[pid].add(tag)
    return tags


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", default="data/waterbind.zip")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--out-manifest", default="data/clean/manifest.csv")
    ap.add_argument("--npz-dir", default="work/clean_npz")
    ap.add_argument("--no-npz", action="store_true", help="skip writing per-PDB npz")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() // 2))
    ap.add_argument("--min-res", type=int, default=10)
    ap.add_argument("--min-water", type=int, default=1)
    ap.add_argument("--clash-dist", type=float, default=2.0, help="drop waters closer than this to a heavy atom (Å)")
    ap.add_argument("--far-dist", type=float, default=5.0, help="drop waters farther than this from every heavy atom (Å)")
    ap.add_argument("--dedup-dist", type=float, default=1.0, help="merge waters within this distance (Å)")
    ap.add_argument("--limit", type=int, default=0, help="process only first N (debug)")
    ap.add_argument("--only-ids", default="", help="comma-separated subset of pdb ids")
    args = ap.parse_args()

    npz_dir = os.path.expanduser(args.npz_dir)
    os.makedirs(os.path.dirname(args.out_manifest) or ".", exist_ok=True)

    with zipfile.ZipFile(args.zip) as z:
        all_ids = sorted({n.split("/")[0] for n in z.namelist() if "/" in n and n.split("/")[0]})
    split_tags = load_splits(args.splits_dir)

    if args.only_ids:
        want = set(args.only_ids.split(","))
        all_ids = [i for i in all_ids if i in want]
    if args.limit:
        all_ids = all_ids[: args.limit]

    print(f"[clean] {len(all_ids)} PDB entries | workers={args.workers} | npz={'OFF' if args.no_npz else npz_dir}")
    print(f"[clean] filters: min_res={args.min_res} min_water={args.min_water} "
          f"clash<{args.clash_dist} far>{args.far_dist} dedup<{args.dedup_dist}")

    tasks = [(pid, args.zip, npz_dir, args.min_res, args.min_water,
              args.clash_dist, args.far_dist, args.dedup_dist, not args.no_npz)
             for pid in all_ids]

    rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(qc_one, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 500 == 0 or done == len(tasks):
                npass = sum(1 for r in rows if r["status"] == "pass")
                print(f"  [{done}/{len(tasks)}] pass={npass}", flush=True)

    # attach split tags + write manifest
    import pandas as pd
    df = pd.DataFrame(rows).set_index("pdb_id")
    for tag in ("train", "val", "test", "lig_interface", "ppi_interface"):
        df[tag] = [tag in split_tags.get(pid, set()) for pid in df.index]
    df = df.sort_index()
    df.to_csv(args.out_manifest)

    failed = {pid: r for pid, r in zip(df.index, df["fail_reason"]) if r}
    json.dump(failed, open(args.out_manifest.replace(".csv", "_failed.json"), "w"), indent=1)

    # ---- summary ----
    npass = int((df["status"] == "pass").sum())
    print("\n========== QC SUMMARY ==========")
    print(f"total={len(df)}  pass={npass} ({100*npass/len(df):.1f}%)  fail={len(df)-npass}")
    print("\nfail reasons:")
    fr = df.loc[df["status"] == "fail", "fail_reason"].str.replace(r"\(.*\)", "", regex=True)
    for reason, cnt in fr.value_counts().items():
        print(f"  {reason:24s} {cnt}")
    print("\nper-split pass counts:")
    for tag in ("train", "val", "test", "lig_interface", "ppi_interface"):
        sub = df[df[tag]]
        print(f"  {tag:14s} total={len(sub):6d}  pass={int((sub['status']=='pass').sum()):6d}")
    pass_df = df[df["status"] == "pass"]
    if len(pass_df):
        print("\npassing-entry stats (median / p10 / p90):")
        for col in ("n_res", "n_water_clean", "n_chains", "water_mindist_med"):
            v = pass_df[col].astype(float)
            print(f"  {col:18s} {v.median():8.2f} / {v.quantile(.1):8.2f} / {v.quantile(.9):8.2f}")
        print("\nwater drop totals (over passing): "
              f"clash={int(pass_df['n_water_clash'].sum())} "
              f"far={int(pass_df['n_water_far'].sum())} "
              f"dedup={int(pass_df['n_water_dedup'].sum())} "
              f"kept={int(pass_df['n_water_clean'].sum())}")
    print(f"\nmanifest -> {args.out_manifest}")
    print(f"failed   -> {args.out_manifest.replace('.csv','_failed.json')}")


if __name__ == "__main__":
    main()
