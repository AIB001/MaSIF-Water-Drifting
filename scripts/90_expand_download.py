#!/usr/bin/env python3
"""90_expand_download.py — download PDB-REDO final models and density-fitness JSON for a list of entries.

The entries of the benchmark lists are PDB-REDO entries (`<id>_final.cif`; per-residue EDIAm in
`<id>_final.json`). Per-connection throughput is low, so files are fetched over many parallel HTTP connections.
Resumable (existing non-empty files are skipped), atomic (tmp + rename); failures are logged to
OUT/../logs/download_fail.tsv and retried on the next run.

layout:  OUT/<id>/<id>_final.cif , OUT/<id>/<id>_final.json
usage:   python scripts/90_expand_download.py --ids IDS.txt --out work/expand/pdbredo
"""
import argparse, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://pdb-redo.eu/db/{i}/{i}_final.{ext}"


def fetch(i, out, exts, retries=3):
    d = out / i; d.mkdir(parents=True, exist_ok=True); res = []
    for ext in exts:
        f = d / f"{i}_final.{ext}"
        if f.exists() and f.stat().st_size > 200: res.append("have"); continue
        err = ""
        for k in range(retries):
            try:
                with urllib.request.urlopen(BASE.format(i=i, ext=ext), timeout=180) as r:
                    data = r.read()
                if len(data) < 200: raise ValueError(f"short({len(data)})")
                tmp = f.with_suffix(f.suffix + ".part"); tmp.write_bytes(data); os.replace(tmp, f); err = ""; break
            except urllib.error.HTTPError as e:
                err = f"http{e.code}"
                if e.code in (404, 500): break                       # entry not in PDB-REDO
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__; time.sleep(3 * (k + 1))
        res.append(err or "ok")
    return i, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--exts", default="cif,json")
    a = ap.parse_args()
    ids = [l.strip().lower() for l in open(a.ids) if l.strip()]; out = Path(a.out); exts = a.exts.split(",")
    (out.parent / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.time(); n = ok = bad = 0; fail = open(out.parent / "logs" / "download_fail.tsv", "a")
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, i, out, exts) for i in ids]
        for fu in as_completed(futs):
            i, res = fu.result(); n += 1
            if all(r in ("ok", "have") for r in res): ok += 1
            else: bad += 1; fail.write(f"{i}\t{','.join(res)}\n"); fail.flush()
            if n % 200 == 0:
                el = time.time() - t0
                print(f"[download] {n}/{len(ids)} ok={ok} bad={bad} {el:.0f}s ({n / el:.2f} entries/s, eta {(len(ids) - n) / (n / el) / 3600:.1f} h)", flush=True)
    print(f"[download] DONE {n} entries ok={ok} bad={bad} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
