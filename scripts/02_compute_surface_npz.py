#!/usr/bin/env python3
"""
02_compute_surface_npz.py — MaSIF-neosurf surfaces for waterbind proteins.

For each PDB that passed QC (manifest from 01):
  1. Extract `<pdb>/<pdb>_protein_processed.pdb` from `data/waterbind.zip`.
  2. Collect all polymer chains (single-character ATOM chain IDs).
  3. Run MaSIF-neosurf `01-pdb_extract_and_triangulate.py` in protein-only mode
     (MSMS, APBS), giving a .ply with xyz, normals, charge, hbond, hphob.
  4. Compute per-vertex mean/Gaussian curvature and shape index from the mesh.
  5. Optional `--with-fc80`: run `04-masif_precompute` and the descriptor
     network to add the 80-d FC80 fingerprint (slow; TensorFlow).
  6. Write one compressed .npz per protein to OUT_DIR.

Runs in the MaSIF-neosurf environment (Python 3.9, numpy 1.23, trimesh,
TensorFlow 2.15); `MASIF_DIR` must point to the MaSIF-neosurf checkout.

Usage:
  export MASIF_DIR=/path/to/masif-neosurf
  python scripts/02_compute_surface_npz.py --out-dir work/surfaces_npz
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

MASIF_DIR = os.environ.get("MASIF_DIR", "")
if not MASIF_DIR:
    print("ERROR: MASIF_DIR not set (path of the MaSIF-neosurf checkout).",
          file=sys.stderr)
    sys.exit(2)

EXTRACT_SCRIPT = f"{MASIF_DIR}/masif/source/data_preparation/01-pdb_extract_and_triangulate.py"
PRECOMP_SCRIPT = f"{MASIF_DIR}/masif/source/data_preparation/04-masif_precompute.py"
DESC_SCRIPT = f"{MASIF_DIR}/masif/source/masif_ppi_search/masif_ppi_search_comp_desc.py"
NN_MODELS = f"{MASIF_DIR}/masif_seed_search/data/masif_targets/nn_models"


# ---------------------------------------------------------------------------
# PLY ASCII reader for MaSIF's surface format
# ---------------------------------------------------------------------------
def read_masif_ply(path: str):
    """Parse a MaSIF-produced ASCII .ply file.

    Returns dict with vertices [N,3], normals [N,3], charge/hbond/hphob/iface [N],
    and faces [F,3].
    """
    with open(path) as f:
        lines = f.readlines()
    i = 0
    n_vert = n_face = 0
    vert_props = []
    while True:
        ln = lines[i].strip()
        if ln.startswith("element vertex"):
            n_vert = int(ln.split()[-1])
        elif ln.startswith("element face"):
            n_face = int(ln.split()[-1])
        elif ln.startswith("property float") and n_face == 0:
            vert_props.append(ln.split()[-1])
        elif ln == "end_header":
            i += 1
            break
        i += 1
    # vertex block
    V = np.empty((n_vert, len(vert_props)), dtype=np.float32)
    for k in range(n_vert):
        V[k] = [float(x) for x in lines[i + k].split()]
    i += n_vert
    # face block (uchar n int int int...)
    F = np.empty((n_face, 3), dtype=np.int32)
    for k in range(n_face):
        toks = lines[i + k].split()
        # toks[0] = count (usually 3); take next 3 as indices
        F[k] = [int(toks[1]), int(toks[2]), int(toks[3])]

    idx = {name: pos for pos, name in enumerate(vert_props)}
    out = {
        "xyz": V[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float32),
        "normal": V[:, [idx["nx"], idx["ny"], idx["nz"]]].astype(np.float32),
        "faces": F,
    }
    for k_in, k_out in (("charge", "charge"), ("hbond", "hbond"),
                        ("vertex_hphob", "hphob"), ("vertex_iface", "iface")):
        if k_in in idx:
            out[k_out] = V[:, idx[k_in]].astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# per-vertex curvature + shape-index (trimesh-based, lightweight)
# ---------------------------------------------------------------------------
def compute_curvature(xyz, faces, radius=1.0):
    """Per-vertex (κ_mean, κ_gauss, shape_index) using trimesh discrete measures.

    Shape index s ∈ [-1, 1] is the classical Koenderink-van Doorn measure:
        s = (2/π) · arctan((κ2 + κ1) / (κ2 − κ1))    for κ2 ≥ κ1
    With H = (κ1+κ2)/2, K = κ1·κ2, the principal curvatures are
        κ1,2 = H ∓ √(max(H² − K, 0))
    """
    import trimesh
    mesh = trimesh.Trimesh(vertices=xyz, faces=faces, process=False)
    # per-vertex 1-ring area (≈ third of incident triangle area sum)
    face_area = mesh.area_faces
    v_area = np.zeros(len(xyz), dtype=np.float64)
    for k in range(3):
        np.add.at(v_area, faces[:, k], face_area / 3.0)
    v_area = np.clip(v_area, 1e-6, None)

    H_meas = trimesh.curvature.discrete_mean_curvature_measure(mesh, mesh.vertices, radius)
    K_meas = trimesh.curvature.discrete_gaussian_curvature_measure(mesh, mesh.vertices, radius)
    H = H_meas / (np.pi * radius ** 2)   # mean curvature ≈ H_meas / (π r²)
    K = K_meas / (np.pi * radius ** 2)   # gaussian curvature
    disc = np.clip(H * H - K, 0.0, None)
    sq = np.sqrt(disc)
    k1 = H - sq
    k2 = H + sq
    denom = k2 - k1
    safe = np.where(np.abs(denom) > 1e-8, denom, 1.0)
    s = (2.0 / np.pi) * np.arctan((k2 + k1) / safe)
    s = np.where(np.abs(denom) > 1e-8, s, 0.0)
    return H.astype(np.float32), K.astype(np.float32), s.astype(np.float32)


# ---------------------------------------------------------------------------
def pdb_chains_from_text(text: str):
    """Return concatenated chain string from ATOM records, e.g. 'AB' or 'A'."""
    chains = []
    seen = set()
    for ln in text.splitlines():
        if ln.startswith("ATOM"):
            c = ln[21] if len(ln) > 21 else " "
            if c and c.strip() and c not in seen:
                seen.add(c)
                chains.append(c)
    return "".join(chains)


def run_one(pdb_id, zip_path, work_dir, out_dir, with_fc80, keep_work):
    """Surface generation for one PDB. Returns (pdb_id, status, elapsed_s, msg)."""
    t0 = time.time()
    out_npz = Path(out_dir) / f"{pdb_id}.npz"
    if out_npz.exists():
        return pdb_id, "skip", 0.0, "already exists"

    # Absolute paths: MaSIF joins TMPDIR with relative names and the subprocess
    # runs with a different cwd, so a relative TMPDIR would break.
    p_work = (Path(work_dir) / pdb_id).resolve()
    raw_dir = p_work / "data_preparation" / "00-raw_pdbs"
    tmp_dir = p_work / "tmp"
    for d in (raw_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    pdb_file = raw_dir / f"{pdb_id}.pdb"
    try:
        with zipfile.ZipFile(zip_path) as z:
            text = z.read(f"{pdb_id}/{pdb_id}_protein_processed.pdb").decode("utf-8", "replace")
    except KeyError as e:
        return pdb_id, "fail", time.time() - t0, f"missing_in_zip:{e}"
    pdb_file.write_text(text)

    chains = pdb_chains_from_text(text)
    if not chains:
        return pdb_id, "fail", time.time() - t0, "no_chains"

    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_dir)  # already absolute (resolved above)

    name_chain = f"{pdb_id}_{chains}"
    # ---- 01: surface generation (required) ----
    try:
        r = subprocess.run(
            ["python", "-W", "ignore", EXTRACT_SCRIPT, name_chain],
            cwd=str(p_work), env=env,
            capture_output=True, text=True, timeout=900,
        )
    except subprocess.TimeoutExpired:
        return pdb_id, "fail", time.time() - t0, "timeout_01"
    if r.returncode != 0:
        return pdb_id, "fail", time.time() - t0, f"01_rc={r.returncode}: {r.stderr.strip().splitlines()[-1] if r.stderr else 'no stderr'}"

    ply_path = p_work / "data_preparation" / "01-benchmark_surfaces" / f"{name_chain}.ply"
    if not ply_path.exists():
        return pdb_id, "fail", time.time() - t0, "no_ply_produced"

    surf = read_masif_ply(str(ply_path))
    # curvature + shape index
    try:
        k_mean, k_gauss, shape_idx = compute_curvature(surf["xyz"], surf["faces"], radius=1.0)
    except Exception as e:  # noqa: BLE001
        k_mean = k_gauss = shape_idx = np.zeros(len(surf["xyz"]), dtype=np.float32)
        curv_err = f"curvature_err:{type(e).__name__}"
    else:
        curv_err = ""

    npz_kwargs = dict(
        surface_xyz=surf["xyz"].astype(np.float32),
        surface_normal=surf["normal"].astype(np.float32),
        faces=surf["faces"].astype(np.int32),
        feat_charge=surf.get("charge", np.zeros(len(surf["xyz"]), dtype=np.float32)),
        feat_hbond=surf.get("hbond", np.zeros(len(surf["xyz"]), dtype=np.float32)),
        feat_hphob=surf.get("hphob", np.zeros(len(surf["xyz"]), dtype=np.float32)),
        feat_iface=surf.get("iface", np.zeros(len(surf["xyz"]), dtype=np.float32)),
        feat_curv_mean=k_mean,
        feat_curv_gauss=k_gauss,
        feat_shape_idx=shape_idx,
        chains=np.array(chains, dtype="<U16"),
        pdb_id=np.array(pdb_id, dtype="<U8"),
    )

    # ---- FC80 path (optional, expensive) ----
    if with_fc80:
        if not (Path(NN_MODELS).exists() or Path(p_work / "nn_models").exists()):
            return pdb_id, "fail", time.time() - t0, "nn_models_missing"
        # symlink nn_models into the protein workdir for MaSIF scripts
        try:
            (p_work / "nn_models").symlink_to(NN_MODELS, target_is_directory=True)
        except FileExistsError:
            pass
        env_fc = env.copy()
        env_fc["PYTHONPATH"] = f"{env_fc.get('PYTHONPATH','')}:{p_work}"
        env_fc["CUDA_VISIBLE_DEVICES"] = env_fc.get("CUDA_VISIBLE_DEVICES", "")
        for app, label in (("masif_ppi_search", "04-ppi"),):
            r = subprocess.run(
                ["python", "-W", "ignore", PRECOMP_SCRIPT, app, name_chain],
                cwd=str(p_work), env=env_fc,
                capture_output=True, text=True, timeout=3600,
            )
            if r.returncode != 0:
                return pdb_id, "fail", time.time() - t0, f"{label}_rc={r.returncode}"
        r = subprocess.run(
            ["python", "-W", "ignore", DESC_SCRIPT,
             "nn_models.sc05.all_feat.custom_params", name_chain],
            cwd=str(p_work), env=env_fc,
            capture_output=True, text=True, timeout=3600,
        )
        if r.returncode != 0:
            return pdb_id, "fail", time.time() - t0, f"desc_rc={r.returncode}"
        fc80 = np.load(p_work / "descriptors" / "sc05" / "all_feat" /
                       name_chain / "p1_desc_straight.npy").astype(np.float32)
        npz_kwargs["fc80"] = fc80

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **npz_kwargs)

    if not keep_work:
        shutil.rmtree(p_work, ignore_errors=True)

    elapsed = time.time() - t0
    msg = f"N_s={len(surf['xyz'])}" + (f" {curv_err}" if curv_err else "")
    return pdb_id, "ok", elapsed, msg


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/clean/manifest.csv")
    ap.add_argument("--status", default="pass", help="manifest status filter")
    ap.add_argument("--zip", default="data/waterbind.zip")
    ap.add_argument("--work-dir", default="data/surfaces/_work")
    ap.add_argument("--out-dir", default="work/surfaces_npz")
    ap.add_argument("--pdb-ids", default="", help="comma-separated subset (overrides manifest)")
    ap.add_argument("--limit", type=int, default=0, help="cap number of PDBs")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel proteins (MSMS+APBS each use ~1-2 cores)")
    ap.add_argument("--with-fc80", action="store_true",
                    help="ALSO run the expensive 04-precompute + FC80 descriptor")
    ap.add_argument("--keep-work", action="store_true",
                    help="do not delete per-protein workdir")
    args = ap.parse_args()

    if args.pdb_ids:
        ids = [x for x in args.pdb_ids.split(",") if x]
    else:
        import pandas as pd
        df = pd.read_csv(args.manifest, dtype={"pdb_id": str})
        df = df[df["status"] == args.status]
        ids = df["pdb_id"].tolist()
    if args.limit:
        ids = ids[: args.limit]

    print(f"[surface] {len(ids)} PDBs | workers={args.workers} | with_fc80={args.with_fc80}")
    print(f"[surface] out -> {args.out_dir}")

    ok = fail = skip = 0
    times = []
    t_start = time.time()

    def _tally(pid, status, el, msg):
        nonlocal ok, fail, skip
        if status == "ok":
            ok += 1; times.append(el)
        elif status == "skip":
            skip += 1
        else:
            fail += 1
        done = ok + fail + skip
        print(f"  [{done}/{len(ids)}] {pid:>6s} {status:4s} {el:6.2f}s  {msg}", flush=True)

    if args.workers <= 1:
        # serial, in-process (no fork)
        for pid in ids:
            _tally(*run_one(pid, args.zip, args.work_dir, args.out_dir,
                            args.with_fc80, args.keep_work))
    else:
        # forkserver context: workers fork from a small server process instead of
        # this numpy/pandas parent, which avoids fork-time ENOMEM errors.
        import multiprocessing as mp
        try:
            ctx = mp.get_context("forkserver")
        except ValueError:
            ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = [ex.submit(run_one, pid, args.zip, args.work_dir, args.out_dir,
                              args.with_fc80, args.keep_work) for pid in ids]
            for fut in as_completed(futs):
                _tally(*fut.result())

    wall = time.time() - t_start
    print(f"\n[surface] DONE in {wall:.1f}s -> ok={ok} fail={fail} skip={skip}")
    if times:
        a = np.array(times)
        print(f"[surface] per-protein wall (ok only): "
              f"median={np.median(a):.2f}s mean={a.mean():.2f}s p90={np.quantile(a,.9):.2f}s "
              f"min={a.min():.2f}s max={a.max():.2f}s")
        # rough runtime estimate for the full dataset (17,092 entries)
        full = 17092 * np.median(a) / max(args.workers, 1)
        print(f"[surface] rough 17k extrapolation at workers={args.workers}: "
              f"{full/3600:.1f} h")


if __name__ == "__main__":
    main()
