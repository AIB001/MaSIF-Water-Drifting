# MaSIF-Water-Drifting

Prediction of crystallographic water sites on protein surfaces. A one-step drifting generator proposes candidate points, a point-wise ranker scores them, and two site-level models (offset and rank) refine the decoded sites.

## Layout

```
model/      config, registry, shared encoder/dataset/trainer (common/), model versions (versions/)
scripts/    train.py                  generator training
            123_decode_ring.py        decode rules, per-epoch scoring of a generator
            65_train_orderrank.py     candidate clouds, reference ranker
            92_patch_ranker.py        surface caches
            110_atom_readout_ranker.py  atom caches, point-wise ranker (sa)
            139_site_ranker.py        site caches, offset and rank models, evaluation
            64_analyze.py             analysis of dumped clouds
            select_epoch.py           epoch selection
            make_splits.py            rebuild the training / validation / development id lists
            01, 02, 09, 90, 91, 93, 97*, 100    data preparation (section 0)
data/splits/  id lists
weights/    trained weights
tests/      CPU tests
```

## Environment

```
pip install -r requirements.txt
```

A GPU is needed for training. `MASIF_WATER_PROJECT_ROOT` points to the repository root (default: the directory of the code). `MW_DATA_ROOT` is the directory for caches and predictions (default: `work/`).

## Data

Expected under `data/masif_water/`:

```
clean_npz/<id>.npz          protein atoms and crystal waters
surfaces_npz_cav/<id>.npz   surfaces with six MaSIF features
surfaces_geo_cav/<id>.npz   geodesic edges of the surfaces
```

The id lists in `data/splits/` are:

| list | use |
|---|---|
| `train_x27` | generator training |
| `val_x27_800` | per-epoch validation and generator epoch selection |
| `val_lig` | second validation list during generator training |
| `x27_sa` | clouds and caches for the ranker |
| `x27_mon1024` | epoch selection of the ranker |
| `x27_off`, `x27_rk` | training of the offset and rank models |
| `dev_x27` (+ `_q1`..`_q4`, `dev_early26`, `wf_validation_lig`) | development evaluation |
| `wf_fair`, `t2026_late_lig` | test sets |

## Trained weights

`weights/` holds the trained models of sections 1-3:

| file | model |
|---|---|
| `generator.pt` | generator (section 1) |
| `ranker_ref/best.pt` | reference ranker (section 2) |
| `ro_sa/ep06.pt` | point-wise ranker sa (section 2) |
| `site_off/best.pt`, `site_rk/best.pt` | offset and rank models (section 3) |

Prediction and evaluation on a list with these weights (here `dev_x27`):

```
python scripts/139_site_ranker.py --phase sites --sa-ckpt weights/ro_sa/ep06.pt --ref-ckpt weights/ranker_ref/best.pt \
  --surf-dir /nonexistent --atom-dir /nonexistent --cache-dir /nonexistent --split dev_x27 --site-dir work/sites_dev
python scripts/139_site_ranker.py --phase eval --site-dir work/sites_dev --ckpt-prefix weights/site_ \
  --split dev_x27 --tag rk --offset-tag off --out-json work/results/dev.json
```

## 0. Data preparation

Needed only if `data/masif_water/` is not already available. Extra packages: `pip install -r requirements-prep.txt`.

```
python scripts/01_clean_waterbind.py --zip data/waterbind.zip --npz-dir work/clean_npz
export MASIF_DIR=/path/to/masif-neosurf
python scripts/02_compute_surface_npz.py --out-dir work/surfaces_npz     # protein-only surfaces
```

Entries with re-refined coordinates:

```
python scripts/90_expand_download.py --ids IDS.txt --out work/expand/pdbredo
python scripts/91_expand_prepare.py --ids IDS.txt --src work/expand/pdbredo --out work/expand
python scripts/93_expand_prepare_lig.py --build-ccd components.cif.gz --out work/expand     # once
python scripts/93_expand_prepare_lig.py --ids IDS.txt --src work/expand/pdbredo --out work/expand
```

The all-component surfaces (outer surface of every body plus internal cavities) are triangulated from the files written by `93` with MaSIF-neosurf. That step is not part of this repository. Its output goes to `work/expand/surfaces_npz_cav/`. Link the truth files of both sources into `data/masif_water/clean_npz/`, then add the geodesic edges and link the surfaces:

```
mkdir -p data/masif_water/clean_npz
find "$PWD/work/clean_npz" "$PWD/work/expand/clean_npz" -name '*.npz' -exec ln -s -t data/masif_water/clean_npz {} +
python scripts/97c_expand_link_cav.py
```

`scripts/100_expand_splits.py` writes the source lists (`train_l1`, `train_e1`, `val_lig`, `t2026_lig`, ...) from the benchmark lists in `work/expand/lists/`; they are already included in `data/splits/`. The lists used for training, validation and development are rebuilt from them with fixed seeds, or checked against the files in `data/splits/`:

```
python scripts/make_splits.py --check
```

`dev_x27_q1`..`dev_x27_q4` need `data/masif_water/clean_npz`; without it that part is skipped.

## 1. Generator

```
python scripts/train.py --version drift_gen --ckpt-dir ckpts/gen --run-name gen \
  --train-split train_x27 --val-split val_x27_800 --val-subset 800 --contract-subset 800 \
  --val2-split val_lig --val2-subset 400 --epochs 50 --seed 0 --surface-layers 6 \
  --num-workers 8 --ckpt-every 1 --val-every 1 --water-edia-min 0.4 \
  --set 'drift_taus=(0.1,0.2,0.3,0.7,1.5)' atom_layers=5 refine_rounds=3
```

Every epoch is kept as `ckpts/gen/epNNN.pt`. Score each epoch with the peak decode and take the best one:

```
for f in ckpts/gen/ep[0-9][0-9][0-9].pt; do
  e=$(basename "$f" .pt); e=${e#ep}
  python scripts/123_decode_ring.py --ckpt "$f" --name gen_e$e --split val_x27_800 --n 800 --rules peak_m1.5
done
E=$(python scripts/select_epoch.py generator --name gen)      # the selected epoch, e.g. 037
cp ckpts/gen/ep$E.pt ckpts/generator.pt
```

## 2. Point-wise ranker (sa)

Candidate clouds of the selected generator:

```
python scripts/65_train_orderrank.py --phase cache --gen-ckpt ckpts/generator.pt --split x27_sa \
  --cache-dir work/cloud_cache --bfac-max 40 --edia-min 0.4
```

Reference ranker, trained on 2,400 of the clouds (the sorted ids shuffled with `random.Random(0)`, the first 2,400):

```
python - <<'EOF'
import os, random
from pathlib import Path
c, r = Path("work/cloud_cache").resolve(), Path("work/cloud_ref")
ids = sorted(p.stem for p in c.glob("*.npz")); random.Random(0).shuffle(ids)
r.mkdir(parents=True, exist_ok=True)
for i in sorted(ids[:2400]): os.symlink(c / f"{i}.npz", r / f"{i}.npz")
EOF
python scripts/65_train_orderrank.py --phase train --gen-ckpt ckpts/generator.pt \
  --cache-dir work/cloud_ref --epochs 12 --out ckpts/ranker_ref/best.pt
```

Surface and atom caches, then the ranker:

```
RQ='--ref-ckpt ckpts/ranker_ref/best.pt --surf-dir work/surf_cache --cache-dir work/cloud_cache'
python scripts/92_patch_ranker.py --phase surfcache --split x27_sa $RQ
python scripts/110_atom_readout_ranker.py --phase atomcache --split x27_sa $RQ --atom-dir work/atom_cache
python scripts/110_atom_readout_ranker.py --phase train --tag sa --arm sa --targets ranker $RQ \
  --atom-dir work/atom_cache --ckpt-prefix ckpts/ro_ --keep-epochs
```

This writes `ckpts/ro_sa/epNN.pt` for every epoch. Choose the epoch on `x27_mon1024`: write site caches for each epoch (one cloud), score them, and pick.

```
for E in 00 01 02 03 04 05 06 07 08 09 10 11; do
  python scripts/139_site_ranker.py --phase sites --sa-ckpt ckpts/ro_sa/ep$E.pt --ref-ckpt ckpts/ranker_ref/best.pt \
    --surf-dir /nonexistent --atom-dir /nonexistent --cache-dir /nonexistent \
    --split x27_mon1024 --site-dir work/sites_sel_$E
  python scripts/select_epoch.py sa-score --site-dir work/sites_sel_$E --out work/sa_sel/sa_$E.json
done
SA=$(python scripts/select_epoch.py sa-pick --dir work/sa_sel --prefix sa_)      # the selected epoch, e.g. 06
```

## 3. Site-level models

Site caches with the selected ranker epoch, for training and for evaluation:

```
S="--phase sites --sa-ckpt ckpts/ro_sa/ep$SA.pt --ref-ckpt ckpts/ranker_ref/best.pt --surf-dir /nonexistent --atom-dir /nonexistent --cache-dir /nonexistent"
python scripts/139_site_ranker.py $S --split train_x27 --site-dir work/sites_train
python scripts/139_site_ranker.py $S --split dev_x27 --site-dir work/sites_dev
```

Offset model and rank model:

```
python scripts/139_site_ranker.py --phase train --ckpt-prefix ckpts/site_ --val-ids data/splits/x27_mon1024.txt \
  --tag off --epochs 20 --site-dir work/sites_train --ids-train data/splits/x27_off.txt --rank-w 0 --select offset --layers 5
python scripts/139_site_ranker.py --phase train --ckpt-prefix ckpts/site_ --val-ids data/splits/x27_mon1024.txt \
  --tag rk --epochs 20 --site-dir work/sites_train --ids-train data/splits/x27_rk.txt --off-w 0 --select rank \
  --D 64 --dropout 0.1 --wd 0.01 --no-emb --layers 4
```

## 4. Evaluation

```
python scripts/139_site_ranker.py --phase eval --site-dir work/sites_dev --ckpt-prefix ckpts/site_ \
  --split dev_x27 --tag rk --offset-tag off --out-json work/results/dev.json
```

Test sets (`S` as in section 3). The evaluation reads every file in `--site-dir`, so each list gets its own directory:

```
for T in wf_fair t2026_late_lig; do
  python scripts/139_site_ranker.py $S --split $T --site-dir work/sites_$T
  python scripts/139_site_ranker.py --phase eval --site-dir work/sites_$T --ckpt-prefix ckpts/site_ \
    --split $T --tag rk --offset-tag off --out-json work/results/$T.json
done
```

Parity F1 is reported at 1.0 and 0.5 A.

## Tests

```
python tests/test_drift.py
python tests/test_110_arms.py
python tests/test_139_site.py
```

## License

MIT, see `LICENSE`. The license covers the code and the trained weights in `weights/`.
