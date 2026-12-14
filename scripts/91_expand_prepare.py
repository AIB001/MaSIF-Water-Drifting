#!/usr/bin/env python3
"""91_expand_prepare.py — convert downloaded PDB-REDO entries into surface input and truth files.

For every entry <id> (pdbredo/<id>/<id>_final.cif, optional <id>_final.json):
  * <NEW>/<NEW>_protein_processed.pdb   solute without waters and hydrogens, first conformer, single-character chain
                                        names; ATOM = standard polypeptide residues, HETATM = everything else
                                        (same convention as the waterbind files that scripts/02 passes to MaSIF-neosurf)
  * clean_npz/<NEW>.npz                 same keys as data/masif_water/clean_npz (scripts/01 cleaning: waters 2.0-5.0 A
                                        from the nearest heavy solute atom, merged within 1.0 A keeping the lower B) plus
                                        water_edia (EDIAm of PDB-REDO density-fitness; NaN if absent), water_occ,
                                        and the resolution in `meta`
NEW = <id> + 'r' (lower case; r = PDB-REDO coordinates), so that these entries never collide with deposited-coordinate
entries (upper case) or plain four-character lower-case ids.
Entries are skipped (reason in the manifest) if they have no protein, fewer than --min-res or more than --max-res
polypeptide residues, more than 62 chains, or fewer than --min-water waters after cleaning.

usage: python scripts/91_expand_prepare.py --ids IDS.txt --src work/expand/pdbredo --out work/expand
out:   <out>/masif_in/<NEW>/<NEW>_protein_processed.pdb , <out>/clean_npz/<NEW>.npz , <out>/manifest/<NEW>.json
"""
import argparse, importlib.util, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_s01", str(ROOT / "scripts/01_clean_waterbind.py")); s01 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s01)
CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
STD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
WAT = {"HOH", "WAT", "DOD", "H2O"}


def one(args):
    pid, src, out, min_res, max_res, min_water = args
    new = pid + "r"; mf = Path(out) / "manifest" / f"{new}.json"
    if mf.exists(): return json.loads(mf.read_text())
    row = dict(id=pid, new=new, status="fail", reason="")
    try:
        import gemmi
        cif = Path(src) / pid / f"{pid}_final.cif"
        if not cif.exists(): row["reason"] = "no_cif"; return row
        st = gemmi.read_structure(str(cif)); st.setup_entities(); st.remove_hydrogens(); st.remove_alternative_conformations()
        row["resolution"] = float(st.resolution) if st.resolution else float("nan")
        model = st[0]
        # ---- density fit of the waters (PDB-REDO density-fitness): (chain, seq number, insertion code) -> EDIAm
        edia = {}
        jf = Path(src) / pid / f"{pid}_final.json"
        if jf.exists():
            try:
                for r in json.loads(jf.read_text()):
                    if r.get("compID") in WAT:
                        p = r.get("pdb", {}); edia[(str(p.get("strandID", "")), int(p.get("seqNum", 0)), str(p.get("insCode", "") or "").strip())] = float(r.get("EDIAm", "nan"))
            except Exception:  # noqa: BLE001
                edia = {}
        row["has_edia"] = bool(edia)
        prot, het, wat = [], [], []                     # (chain name, residue, is_polypeptide_residue)
        pep_chains = []
        for ch in model:
            n_pep = 0
            pol = ch.get_polymer()
            pep_chain = len(pol) > 0 and pol.check_polymer_type() in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD)
            for res in ch:
                if res.name in WAT or res.entity_type == gemmi.EntityType.Water:
                    for at in res:
                        if at.element.name == "O": wat.append((ch.name, res.seqid.num, res.seqid.icode.strip(), at.pos, at.b_iso, at.occ))
                    continue
                is_pep = pep_chain and res.entity_type == gemmi.EntityType.Polymer
                (prot if is_pep else het).append((ch.name, res)); n_pep += is_pep
            if n_pep: pep_chains.append(ch.name)
        n_res = len(prot); row.update(n_res=n_res, n_chain=len(pep_chains), n_het_res=len(het), n_water_raw=len(wat))
        if n_res < min_res: row["reason"] = f"too_few_res({n_res})"; return row
        if n_res > max_res: row["reason"] = f"too_many_res({n_res})"; return row
        allch = list(dict.fromkeys([c for c, _ in prot] + [c for c, _ in het]))
        if len(pep_chains) > len(CHAINS) or len(allch) > len(CHAINS): row["reason"] = f"too_many_chains({len(allch)})"; return row
        cmap = {}; free = [c for c in CHAINS]
        for c in pep_chains + [c for c in allch if c not in pep_chains]:        # keep single-character names where possible
            k = c if (len(c) == 1 and c in free) else None
            if k is None: k = next(x for x in free if x not in cmap.values() and x not in [n for n in allch if len(n) == 1])
            cmap[c] = k; free.remove(k)
        # ---- solute arrays + PDB text (ATOM for standard residues of polypeptide chains, HETATM otherwise)
        xyz, elem, rname, rnum, rchain, bfac, ishet, lines = [], [], [], [], [], [], [], []
        serial = 0
        for group, is_pep in ((prot, True), (het, False)):
            for cname, res in group:
                hflag = not (is_pep and res.het_flag != "H" and res.name in STD)
                rn = res.name if len(res.name) <= 3 else res.name[:3]
                for at in res:
                    el = at.element.name.upper()
                    if el in ("H", "D"): continue
                    serial += 1
                    xyz.append([at.pos.x, at.pos.y, at.pos.z]); elem.append(el[0] + el[1:].lower() if len(el) == 2 else el)
                    rname.append(rn); rnum.append(res.seqid.num); rchain.append(cmap[cname]); bfac.append(at.b_iso); ishet.append(hflag)
                    nm = at.name if len(at.name) >= 4 or len(el) == 2 else " " + at.name
                    lines.append("%-6s%5d %-4s %3s %1s%4d%1s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s" % (
                        "HETATM" if hflag else "ATOM", serial % 100000, nm[:4], rn, cmap[cname], res.seqid.num % 10000, res.seqid.icode.strip() or " ",
                        at.pos.x, at.pos.y, at.pos.z, min(at.occ, 1.0), min(at.b_iso, 999.99), el.rjust(2)))
        xyz = np.asarray(xyz, np.float32)
        if len(xyz) == 0: row["reason"] = "no_atoms"; return row
        # ---- waters: the cleaning of scripts/01 (clash 2.0 A, far 5.0 A, merge within 1.0 A keeping the lower B)
        wx = np.asarray([[w[3].x, w[3].y, w[3].z] for w in wat], np.float32).reshape(-1, 3); wb = np.asarray([w[4] for w in wat], np.float32)
        wo = np.asarray([w[5] for w in wat], np.float32); we = np.asarray([edia.get((w[0], w[1], w[2]), np.nan) for w in wat], np.float32)
        n_clash = n_far = n_dedup = 0
        if len(wx):
            d = s01.min_dist_to_set(wx, xyz); good = (d >= 2.0) & (d <= 5.0); n_clash = int((d < 2.0).sum()); n_far = int((d > 5.0).sum())
            wx, wb, wo, we = wx[good], wb[good], wo[good], we[good]
        if len(wx):
            keep, n_dedup = s01.greedy_dedup(wx, wb, 1.0); wx, wb, wo, we = wx[keep], wb[keep], wo[keep], we[keep]
        row.update(n_atom=int(len(xyz)), n_het_atom=int(np.sum(ishet)), n_water_clean=int(len(wx)), n_water_clash=n_clash, n_water_far=n_far, n_water_dedup=int(n_dedup),
                   edia_frac=float(np.isfinite(we).mean()) if len(we) else 0.0, edia_lt04=float(np.nanmean(we < 0.4)) if np.isfinite(we).any() else float("nan"),
                   chains="".join(cmap[c] for c in pep_chains), bmed=float(np.median(np.asarray(bfac)[~np.asarray(ishet)])) if (~np.asarray(ishet)).any() else float("nan"))
        if len(wx) < min_water: row["reason"] = f"too_few_water({len(wx)})"; return row
        d_in = Path(out) / "masif_in" / new; d_in.mkdir(parents=True, exist_ok=True)
        (d_in / f"{new}_protein_processed.pdb").write_text("\n".join(lines) + "\nEND\n")
        (Path(out) / "clean_npz").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(out) / "clean_npz" / f"{new}.npz", prot_xyz=xyz, prot_elem=np.asarray(elem, "<U2"), prot_resname=np.asarray(rname, "<U4"),
                            prot_resnum=np.asarray(rnum, np.int32), prot_chain=np.asarray(rchain, "<U1"), prot_bfac=np.asarray(bfac, np.float32),
                            prot_is_het=np.asarray(ishet, bool), water_xyz=wx, water_bfac=wb, water_edia=we, water_occ=wo,
                            meta=np.array(json.dumps({"pdb_id": new, "source": "pdb-redo final", "n_res": n_res, "chains": row["chains"], "n_water_clean": int(len(wx)),
                                                      "resolution": row["resolution"]}), dtype=object))
        row["status"] = "pass"
    except Exception as e:  # noqa: BLE001
        row["reason"] = f"error:{type(e).__name__}:{str(e)[:80]}"
    finally:
        if row["status"] == "pass" or row["reason"] not in ("no_cif",):
            mf.parent.mkdir(parents=True, exist_ok=True); mf.write_text(json.dumps(row))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--min-res", type=int, default=40); ap.add_argument("--max-res", type=int, default=1500)
    ap.add_argument("--min-water", type=int, default=10)
    a = ap.parse_args()
    ids = [l.strip().lower() for l in open(a.ids) if l.strip()]
    ids = [i for i in ids if (Path(a.src) / i / f"{i}_final.cif").exists()]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one, (i, a.src, a.out, a.min_res, a.max_res, a.min_water)) for i in ids])):
            rows.append(fu.result())
            if (k + 1) % 1000 == 0: print(f"[prepare] {k + 1}/{len(ids)} pass={sum(r['status'] == 'pass' for r in rows)}", flush=True)
    import collections
    print(f"[prepare] {len(rows)} entries: pass={sum(r['status'] == 'pass' for r in rows)}; fail reasons: {collections.Counter(r['reason'].split('(')[0].split(':')[0] for r in rows if r['status'] != 'pass').most_common(8)}")
    ok = [r for r in rows if r["status"] == "pass"]
    if ok:
        q = lambda k: np.percentile([r[k] for r in ok], [5, 50, 95, 100]).round(1).tolist()
        print(f"[prepare] residues {q('n_res')} | atoms {q('n_atom')} | waters {q('n_water_clean')} | chains {q('n_chain')} | with EDIA {np.mean([r['has_edia'] for r in ok]):.3f}")


if __name__ == "__main__":
    main()
