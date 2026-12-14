#!/usr/bin/env python3
"""93_expand_prepare_lig.py — merge the hetero groups of an entry into one pseudo-ligand for the ligand-including surface.

MaSIF-neosurf triangulates the protein together with exactly one ligand residue, so every selected hetero group is merged
into one pseudo-ligand (residue LIG, number 1, a chain letter unused in the entry, unique 4-character atom names, hydrogens
with coordinates, bond orders, partial charges). Inputs: PDB-REDO entries prepared by script 91 (its files are not changed;
id <id>r), or PDB files `protein + hetero groups` (--pdb-dir; id kept).

Selection. Candidates are the residues of the `het` group of script 91: every non-water residue that is not a polymer residue
of a polypeptide chain (ligands, cofactors, additives, glycans, monatomic ions, nucleic-acid residues). HETATM residues of
polypeptide chains (MSE, SEP, ...) stay protein; neosurf's extractPDB / xyzrn drop them from the surface unless
--modres-to-parent is given. A candidate is left out of the surface ligand (it stays in clean_npz) with a logged reason:
  unknown_component      UNX / UNL / UNK and similar placeholders
  not_in_ccd             residue name absent from the Chemical Component Dictionary (CCD)
  atom_not_in_ccd        an atom name (or its element) not in the CCD definition of the residue
  overlap                heavy atom closer than 0.55 x (sum of covalent radii) to another residue (unlabelled alternates);
                         the lower-occupancy group goes, protein always wins
  rdkit                  RDKit cannot sanitise the group, also after the link fall-back
  bad_h_coords           hydrogen placement gave non-finite coordinates
  no_contact             not in the MSMS body of the protein: no heavy-atom sphere within --contact-gap (2.4 A; probe
                         diameter 3.0 A) of a protein surface-atom sphere, directly or through other kept groups. MSMS
                         triangulates only the body with the leftmost atom, so a detached group could replace the protein
  excluded_class         class switched off (--no-ions, --no-nucleic)
Entries in which no group survives go to the protein-only path.

Chemistry. Bond orders, aromaticity and formal charges come from the CCD for the atoms present (first conformer; open
valences of missing atoms are filled with H). Covalent links are found geometrically (non-metal pair closer than the sum of
covalent radii + 0.4 A): hetero-hetero links become single bonds inside the pseudo-ligand; links to protein atoms are closed
with a temporary cap atom so that the linked atom gets the right number of hydrogens, then the cap is removed (the atom is
written as a radical centre so that no reader adds H). Atoms with different altloc labels and monatomic ions are never
linked. Metals are never bonded: CCD bonds to metals are removed, the donor keeps the electron pair and the metal becomes an
ion with its CCD charge plus one per removed bond; if the CCD charge is open ("?") the metal balances its donors, limited to
its highest common oxidation state.
Protonation (pH 7, rule based, before adding hydrogens):
  deprotonated: carboxylic acids, P-OH / P-SH, S-OH of sulfates / sulfonates / sulfinates, As-OH, thiols within 2.8 A of a metal
  protonated:   aliphatic amines (not within 3 bonds of another cationic N, not within 2.6 A of a metal), amidines and
                guanidines that are not acylated / hetero-substituted
  unchanged:    everything else
Hydrogens: RDKit AddHs(addCoords=True). Partial charges (`charge_method` = rdkit_gasteiger_sym): Gasteiger-Marsili PEOE
(12 iterations) including caps, averaged over topologically equivalent atoms; ions carry their formal charge; groups
without PEOE parameters fall back to formal charges (`n_formal_fallback`); a net-charge deficit is spread over the group.
Radii: MSMS radii are neosurf's for H C N O S P (1.20 1.74 1.54 1.40 1.80 1.80), Bondi for other non-metals, Shannon ionic
radii (CN 6, floor 0.60 A) for ions and metals. PQR radii for APBS: Bondi (H 1.20 C 1.70 N 1.55 O 1.52 ...), ionic for ions.

Modified residues (--modres-to-parent; surface input only, clean_npz is not changed). A polypeptide residue that neosurf would
drop (HETATM, or ATOM with a non-standard name) and that has one standard parent (CCD mon_nstd_parent_comp_id; SEC -> CYS,
PYL -> LYS; else gemmi's residue table) is written as ATOM records of the parent: atoms named as heavy atoms of the parent are
kept (MSE SE -> SD as sulfur, SEC SE -> SG, PCA OE -> OE1), other atoms are left out. Residues without a single parent, without
any parent atom name, or at a residue number already in the surface stay as they are (`n_modres_left`, `n_modres_alt`). The
charge state is the parent's. With --modres-rest-to-lig the left-out atoms and parentless residues become pseudo-ligand groups
(classes modres_rest / modres_whole). Output goes to masif_in_lig_m/ and manifest_lig_m/ (_mr with --modres-rest-to-lig), and
every entry gets a folder.

usage: python scripts/93_expand_prepare_lig.py --build-ccd components.cif.gz --out work/expand     (once)
       python scripts/93_expand_prepare_lig.py --ids IDS.txt --src work/expand/pdbredo --out work/expand
       options: --pdb-dir DIR (PDB-file input DIR/<ID>/<ID>_protein_processed.pdb; peptide-bonded HETATM residues count as
                modified residues), --tag NAME, --modres-to-parent [--modres-rest-to-lig], --also-protein-only
out:   <out>/masif_in_lig/<NEW>/<NEW>_protein_processed.pdb   protein file of script 91 (or the converted one)
       <out>/masif_in_lig/<NEW>/<NEW>_lig.pdb    pseudo-ligand, HETATM, all atoms including H
       <out>/masif_in_lig/<NEW>/<NEW>_lig.sdf    the same atoms in the same order, V3000, bond orders and formal charges
       <out>/masif_in_lig/<NEW>/<NEW>_lig.mol2   Tripos types (Open Babel) and partial charges (optional)
       <out>/masif_in_lig/<NEW>/<NEW>_lig.json   merged / dropped groups, links, per-atom table (name, element, charge, radii)
       <out>/manifest_lig/<NEW>.json             one row per entry (path = lig | protein_only | skip)
       <out>/lists/<tag>_lig_ids.txt , <out>/lists/<tag>_protonly_ids.txt
       --also-protein-only: protein-only entries also get masif_in_lig/<NEW>/<NEW>_protein_processed.pdb, so that one batch holds
       both kinds with the same npz keys
"""
import argparse, collections, gzip, json, os, pickle, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

WAT = {"HOH", "WAT", "DOD", "H2O"}
STD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
UNKNOWN = {"UNX", "UNL", "UNK", "UNM", "DUM"}
NONMETAL = {"H", "D", "B", "C", "N", "O", "F", "SI", "P", "S", "CL", "AS", "SE", "BR", "TE", "I", "HE", "NE", "AR", "KR", "XE", "RN", "AT"}
HALOGEN = {"F", "CL", "BR", "I"}
# common buffer / cryo-protectant / precipitant molecules and polyatomic ions (reporting class only; all are merged)
ADDITIVE = set("""SO4 PO4 GOL EDO PEG PGE PG4 1PE 2PE P6G PE4 PE8 12P 15P P33 P4G PG0 PG5 PG6 7PE XPE MPD MRD DMS ACT ACY FMT CIT FLC TRS MES EPE
BME DTT DTU IPA EOH MOH TAR TLA MLI MLA MLT SCN NO3 NO2 IMD BCT CO3 NH4 AZI PEO PER SO3 SO2 BU1 BU3 BUD PDO PGO PGR TBU DIO DOX BEN ACN ACE CAC
OXL OXM SIN TAM BTB B3P NHE CPS LDA BOG HED ETA TFA THJ SUC TRE GLV PYR LAC URE GAI HEZ PG7 1BO OCT D10 UND C14 DAO MYS LFA BEZ PHN CXS CCN
ETX 2OS POL MAE SGM AE3 PEU PYE DPO POP PI 2HP 4PE""".split())
R_MSMS_NEOSURF = {"H": 1.20, "C": 1.74, "N": 1.54, "O": 1.40, "S": 1.80, "P": 1.80}           # masif default_config/chemistry.py
R_BONDI = {"F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90, "B": 1.92, "SI": 2.10, "AS": 1.85, "TE": 2.06,
           "HE": 1.40, "NE": 1.54, "AR": 1.88, "KR": 2.02, "XE": 2.16}
R_PQR = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80, "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "SI": 2.10, "B": 1.92, "SE": 1.90}
R_ION = {"LI": 0.76, "NA": 1.02, "K": 1.38, "RB": 1.52, "CS": 1.67, "BE": 0.45, "MG": 0.72, "CA": 1.00, "SR": 1.18, "BA": 1.35, "AL": 0.535, "GA": 0.62,
         "IN": 0.80, "TL": 1.50, "MN": 0.83, "FE": 0.78, "CO": 0.745, "NI": 0.69, "CU": 0.73, "ZN": 0.74, "CD": 0.95, "HG": 1.02, "PB": 1.19, "AG": 1.15,
         "AU": 1.37, "PT": 0.80, "PD": 0.86, "Y": 0.90, "LA": 1.03, "CE": 1.01, "PR": 0.99, "ND": 0.983, "SM": 0.958, "EU": 0.947, "GD": 0.938,
         "TB": 0.923, "DY": 0.912, "HO": 0.901, "ER": 0.89, "TM": 0.88, "YB": 0.868, "LU": 0.861, "CR": 0.615, "V": 0.64, "MO": 0.65, "W": 0.60,
         "RU": 0.68, "RH": 0.665, "IR": 0.68, "OS": 0.63, "RE": 0.63, "TI": 0.605, "ZR": 0.72, "SC": 0.745, "SN": 0.69, "SB": 0.76, "BI": 1.03,
         "U": 0.89, "TH": 0.94, "F": 1.33, "CL": 1.81, "BR": 1.96, "I": 2.20}                      # Shannon 1976, CN 6
R_ION_DEFAULT, R_ION_FLOOR = 1.00, 0.60
# charge of a metal whose charge the CCD leaves open ("?"): it balances its donor atoms up to OX_MAX; without anionic donors OX_USUAL
OX_USUAL = {"LI": 1, "NA": 1, "K": 1, "RB": 1, "CS": 1, "AG": 1, "TL": 1, "AL": 3, "GA": 3, "IN": 3, "CR": 3, "RU": 3, "RH": 3, "IR": 3, "AU": 3, "Y": 3, "SC": 3,
            "BI": 3, "SB": 3, "LA": 3, "CE": 3, "PR": 3, "ND": 3, "SM": 3, "EU": 3, "GD": 3, "TB": 3, "DY": 3, "HO": 3, "ER": 3, "TM": 3, "YB": 3, "LU": 3,
            "TI": 4, "ZR": 4, "SN": 4, "OS": 4, "TH": 4, "U": 4, "V": 4, "MO": 4, "W": 4, "RE": 4}                   # every other metal: 2
OX_MAX = {"FE": 3, "CO": 3, "MN": 3, "V": 5, "MO": 6, "W": 6, "RE": 7, "OS": 6, "CR": 3, "PT": 4, "U": 6}
CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
B36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LINK_TOL, OVERLAP_FRAC, COORD_N, COORD_S = 0.40, 0.55, 2.6, 2.8
CHARGE_METHOD = "rdkit_gasteiger_sym"
_CCD = None


# ----------------------------------------------------------------------------------------------------------- CCD cache
def build_ccd(src, out_pkl):
    """components.cif(.gz) -> compact pickle {id: {type, atoms: {name: (element, charge|None)}, bonds: [(a, b, order)], nh: {name: n_H},
    alt: {old atom name: name}, parent: mon_nstd_parent_comp_id}} (heavy atoms)."""
    from gemmi import cif
    t0 = time.time(); doc = cif.read(str(src)); ccd = {}
    order = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 1, "DELO": 1, "QUAD": 3}
    for b in doc:
        at = b.find("_chem_comp_atom.", ["atom_id", "type_symbol", "charge", "?alt_atom_id"])
        atoms, hyd, alt = {}, set(), {}
        for r in at:
            el = cif.as_string(r[1]).upper()
            if el in ("H", "D"): hyd.add(cif.as_string(r[0])); continue
            try: q = int(float(r[2]))
            except ValueError: q = None
            atoms[cif.as_string(r[0])] = (el, q)
            if r.has(3) and cif.as_string(r[3]) not in ("", cif.as_string(r[0])): alt[cif.as_string(r[3])] = cif.as_string(r[0])
        alt = {k: v for k, v in alt.items() if k not in atoms}
        bd = b.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"])
        bonds, nh = [], collections.Counter()
        for r in bd:
            x, y = cif.as_string(r[0]), cif.as_string(r[1])
            if x in atoms and y in atoms: bonds.append((x, y, order.get(r[2].upper(), 1)))
            elif x in atoms and y in hyd: nh[x] += 1
            elif y in atoms and x in hyd: nh[y] += 1
        typ = b.find_value("_chem_comp.type"); par = b.find_value("_chem_comp.mon_nstd_parent_comp_id")
        par = "" if par in (None, "?", ".") else cif.as_string(par).upper().replace(" ", "")
        ccd[b.name] = dict(type=cif.as_string(typ).upper() if typ else "", atoms=atoms, bonds=bonds, nh=dict(nh), alt=alt, parent=par)
    Path(out_pkl).parent.mkdir(parents=True, exist_ok=True)
    with open(str(out_pkl) + ".tmp", "wb") as f: pickle.dump(ccd, f, protocol=4)
    os.replace(str(out_pkl) + ".tmp", out_pkl)                # readers see the old or the new file, never half of one
    print(f"[ccd] {len(ccd)} components -> {out_pkl} ({os.path.getsize(out_pkl) / 1e6:.1f} MB, {time.time() - t0:.0f} s)")


def ccd():
    return _CCD


# ----------------------------------------------------------------------------------------------------------- helpers
def is_metal(el):
    return el.upper() not in NONMETAL


def r_msms(el, monatomic):
    e = el.upper()
    if is_metal(e) or (monatomic and e in HALOGEN): return max(R_ION.get(e, R_ION_DEFAULT), R_ION_FLOOR)
    if e in R_MSMS_NEOSURF: return R_MSMS_NEOSURF[e]
    return R_BONDI.get(e, 1.80)


def r_pqr(el, monatomic):
    e = el.upper()
    if is_metal(e) or (monatomic and e in HALOGEN): return max(R_ION.get(e, R_ION_DEFAULT), R_ION_FLOOR)
    return R_PQR.get(e, R_BONDI.get(e, 1.70))


def comp_class(c, cc):
    els = [a["el"] for a in c["atoms"]]
    if c["poly"]: return "nucleic" if c["poly"] in ("Dna", "Rna", "DnaRnaHybrid", "Pna") else ("glycan" if "Saccharide" in c["poly"] else "other_polymer")
    if len(cc["atoms"]) == 1:
        e = next(iter(cc["atoms"].values()))[0]
        return "metal_ion" if is_metal(e) else ("halide_ion" if e in HALOGEN else "monatomic_other")
    if any(is_metal(e) for e in els): return "metal_complex"
    if "SACCHARIDE" in cc["type"]: return "glycan"
    if "DNA" in cc["type"] or "RNA" in cc["type"]: return "nucleic" if (c.get("n_link", 0) or c.get("rec") == "ATOM") else "ligand"
    if c["name"] in ADDITIVE: return "additive"
    if "PEPTIDE" in cc["type"]: return "amino_acid_like"
    return "ligand"


# ----------------------------------------------------------------------------------------------------------- parsing (as script 91)
def parse_entry(pid, src, out):
    """Atoms in the order of script 91 (polypeptide residues first, then the `het` group), cross-checked with its PDB file."""
    import gemmi
    new = pid + "r"
    st = gemmi.read_structure(str(Path(src) / pid / f"{pid}_final.cif")); st.setup_entities(); st.remove_hydrogens()
    alt_of = {(round(at.pos.x, 3), round(at.pos.y, 3), round(at.pos.z, 3)): at.altloc for ch in st[0] for res in ch for at in res if at.altloc != "\0"}
    st.remove_alternative_conformations()
    model = st[0]
    prot, het = [], []
    for ch in model:
        pol = ch.get_polymer()
        ptype = pol.check_polymer_type() if len(pol) > 0 else None
        pep_chain = len(pol) > 0 and ptype in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD)
        for res in ch:
            if res.name in WAT or res.entity_type == gemmi.EntityType.Water: continue
            is_pep = pep_chain and res.entity_type == gemmi.EntityType.Polymer
            poly = "" if (is_pep or res.entity_type != gemmi.EntityType.Polymer) else str(ptype).split(".")[-1]
            (prot if is_pep else het).append((ch.name, res, poly))
    pdb = Path(out) / "masif_in" / new / f"{new}_protein_processed.pdb"
    lines_all = pdb.read_text().splitlines(); line_of = [i for i, l in enumerate(lines_all) if l.startswith(("ATOM", "HETATM"))]
    lines = [lines_all[i] for i in line_of]
    xyz, el, rec, chain, grp, alt = [], [], [], [], [], []  # grp: -1 protein group, k >= 0 index of the hetero residue; alt: altloc label in the file
    comps, k = [], 0
    for gi, group in enumerate((prot, het)):
        for cname, res, poly in group:
            atoms = []
            for at in res:
                e = at.element.name.upper()
                if e in ("H", "D"): continue
                ln = lines[k]
                p = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
                if max(abs(p[0] - at.pos.x), abs(p[1] - at.pos.y), abs(p[2] - at.pos.z)) > 2e-3:
                    raise RuntimeError(f"atom order differs from script 91 at line {k}")
                xyz.append([at.pos.x, at.pos.y, at.pos.z]); el.append(e); rec.append(ln[:6].strip()); chain.append(ln[21]); grp.append(len(comps) if gi else -1)
                alt.append(alt_of.get((round(at.pos.x, 3), round(at.pos.y, 3), round(at.pos.z, 3)), ""))
                atoms.append(dict(name=at.name, el=e, i=k, occ=float(at.occ), b=float(at.b_iso))); k += 1
            if gi and atoms:
                comps.append(dict(name=res.name, chain=chain[-1], num=int(res.seqid.num), icode=res.seqid.icode.strip(), poly=poly, atoms=atoms, alt=alt[-1]))
            elif gi:
                comps.append(dict(name=res.name, chain="?", num=int(res.seqid.num), icode="", poly=poly, atoms=[]))
    if k != len(lines): raise RuntimeError(f"atom count differs from script 91 ({k} vs {len(lines)})")
    used = set(l[21] for l in lines)
    n_modres = len(set((l[21], l[22:27]) for l, g in zip(lines, grp) if g < 0 and l.startswith("HETATM")))
    conn = collections.Counter(str(c.type).split(".")[-1] for c in st.connections)
    return dict(xyz=np.asarray(xyz, np.float64).reshape(-1, 3), el=el, rec=rec, chain=chain, grp=np.asarray(grp, int), comps=comps, used=used, alt=alt,
                resid=[f"{l[17:20].strip()}:{l[21]}:{l[22:27].strip()}:{l[12:16].strip()}" for l in lines], surf=np.array([r == "ATOM" for r in rec], bool),
                n_modres=n_modres, n_modres_atoms=int(sum(1 for l, g in zip(lines, grp) if g < 0 and l.startswith("HETATM"))), conn=dict(conn), pdb=pdb,
                lines_all=lines_all, line_of=line_of)


def parse_entry_pdb(pid, pdb):
    """parse_entry for a PDB file `protein + hetero groups`: ATOM = protein surface atoms, HETATM = hetero groups.
    HETATM residues peptide-bonded to the protein stay protein (modified residues, not merged); non-standard ATOM residues
    that are not peptide-bonded (nucleic acids) are hetero groups. First conformer only (first record per atom name)."""
    from scipy.spatial import cKDTree
    res, cur = [], None; lines_all = Path(pdb).read_text().splitlines()
    for li, l in enumerate(lines_all):
        if not l.startswith(("ATOM", "HETATM")): continue
        e = (l[76:78].strip() or "".join(ch for ch in l[12:14] if ch.isalpha())).upper()
        if e in ("H", "D") or l[17:20].strip() in WAT: continue
        key = (l[21], l[22:27], l[17:20].strip())
        if cur is None or cur["key"] != key: cur = dict(key=key, rec=l[:6].strip(), atoms=[], alt="", seen=set()); res.append(cur)
        al = l[16].strip()
        if al:
            if not cur["alt"]: cur["alt"] = al
            elif al != cur["alt"]: continue
        if l[12:16] in cur["seen"]: continue                  # further conformer of an atom that is already there (first one wins)
        cur["seen"].add(l[12:16])
        cur["atoms"].append(dict(name=l[12:16].strip(), el=e, p=(float(l[30:38]), float(l[38:46]), float(l[46:54])), occ=float(l[54:60].strip() or 1.0),
                                 b=float(l[60:66].strip() or 0.0), line=l, li=li))
    is_prot = [r["rec"] == "ATOM" and r["key"][2] in STD for r in res]; changed = True      # what neosurf's xyzrn keeps: standard residues with ATOM
    bb = lambda r, n: [a["p"] for a in r["atoms"] if a["name"] == n]
    while changed and not all(is_prot):
        changed = False
        pc = [(q, r["key"][0]) for r, f in zip(res, is_prot) if f for q in bb(r, "C")]; pn = [(q, r["key"][0]) for r, f in zip(res, is_prot) if f for q in bb(r, "N")]
        tc = cKDTree(np.array([q for q, _ in pc])) if pc else None; tn = cKDTree(np.array([q for q, _ in pn])) if pn else None
        for k, r in enumerate(res):
            if is_prot[k]: continue
            hit = any(tc is not None and any(pc[j][1] == r["key"][0] for j in tc.query_ball_point(q, 1.87)) for q in bb(r, "N")) or \
                  any(tn is not None and any(pn[j][1] == r["key"][0] for j in tn.query_ball_point(q, 1.87)) for q in bb(r, "C"))
            if hit: is_prot[k] = True; changed = True
    xyz, el, rec, chain, grp, alt, resid, comps, line_of = [], [], [], [], [], [], [], [], []
    for r, f in zip(res, is_prot):
        atoms = []
        for a in r["atoms"]:
            atoms.append(dict(name=a["name"], el=a["el"], i=len(xyz), occ=a["occ"], b=a["b"])); line_of.append(a["li"])
            xyz.append(a["p"]); el.append(a["el"]); rec.append(r["rec"]); chain.append(r["key"][0]); grp.append(-1 if f else len(comps)); alt.append(r["alt"])
            resid.append(f"{r['key'][2]}:{r['key'][0]}:{r['key'][1].strip()}:{a['name']}")
        if not f: comps.append(dict(name=r["key"][2], chain=r["key"][0], num=int(r["key"][1][:4]), icode=r["key"][1][4:].strip(), poly="", atoms=atoms, alt=r["alt"], rec=r["rec"]))
    mod = [r for r, f in zip(res, is_prot) if f and not (r["rec"] == "ATOM" and r["key"][2] in STD)]
    surf = np.array([rc == "ATOM" and rs.split(":")[0] in STD for rc, rs in zip(rec, resid)], bool)
    return dict(xyz=np.asarray(xyz, np.float64).reshape(-1, 3), el=el, rec=rec, chain=chain, grp=np.asarray(grp, int), comps=comps, used=set(chain), alt=alt, resid=resid,
                surf=surf, n_modres=len(mod), n_modres_atoms=int(sum(len(r["atoms"]) for r in mod)), conn={}, pdb=Path(pdb), lines_all=lines_all, line_of=line_of)


# ----------------------------------------------------------------------------------------------------------- modified residues
EXTRA_PARENT = {"SEC": "CYS", "PYL": "LYS"}                  # 21st / 22nd amino acid: nearest standard residue
RENAME = {("MET", "SE"): "SD", ("CYS", "SE"): "SG", ("GLN", "OE"): "OE1"}      # (parent, atom of the modified residue) -> atom of the parent


def parent_of(name, C):
    """Standard amino acid that a residue of a polypeptide chain is written as in the surface input ('' = none): the residue itself if it is
    standard, the single standard parent of the CCD (mon_nstd_parent_comp_id), else gemmi's table (lower-case one-letter code)."""
    if name in STD: return name
    par = (C.get(name) or {}).get("parent", "")
    if par in STD: return par
    if par: return ""                                         # several parents (chromophores made of three residues) or a non-protein parent
    if name in EXTRA_PARENT: return EXTRA_PARENT[name]
    import gemmi
    ti = gemmi.find_tabulated_residue(name)
    if ti.found() and ti.one_letter_code.islower() and ti.kind in (gemmi.ResidueKind.AA, gemmi.ResidueKind.AAD):
        par = gemmi.expand_one_letter(ti.one_letter_code.upper(), gemmi.ResidueKind.AA)
        return par if par in STD else ""
    return ""


def convert_modres(E, C, rest_to_lig=False):
    """--modres-to-parent (surface input only): rewrite modified polypeptide residues as ATOM records of their parent amino acid
    (see module docstring); with rest_to_lig the left-out atoms become pseudo-ligand groups.
    Returns (text of the surface input, statistics); E is updated (converted atoms become protein surface atoms)."""
    lines = [l for l in E["lines_all"]]; lo = E["line_of"]; resid = E["resid"]; grp = E["grp"]; surf = E["surf"]
    groups = collections.OrderedDict()
    for k in range(len(grp)):
        if grp[k] < 0 and not surf[k]:
            nm, ch, num, _ = resid[k].split(":"); groups.setdefault((ch, num, nm), []).append(k)
    names, conv, left, parents = collections.Counter(), collections.Counter(), collections.Counter(), {}
    n_drop, n_rest, n_alt, kill = 0, 0, 0, set()
    occupied = {tuple(r.split(":")[1:3]) for r, f in zip(resid, surf) if f}      # (chain, residue number) that already has a residue in the surface
    def to_lig(nm, ch, num, ks, kind):                        # a group of the pseudo-ligand made of atoms of a modified residue
        atoms = []
        for k in ks:
            l = lines[lo[k]].ljust(80); atoms.append(dict(name=resid[k].split(":")[3], el=E["el"][k], i=k, occ=float(l[54:60].strip() or 1.0), b=float(l[60:66].strip() or 0.0)))
            grp[k] = len(E["comps"]); kill.add(lo[k])
        E["comps"].append(dict(name=nm, chain=ch, num=int(num[:4]) if num[:4].lstrip("-").isdigit() else 0, icode=num[4:].strip(), poly="", atoms=atoms, alt=E["alt"][ks[0]],
                               rec="HETATM", cls=kind))
    for (ch, num, nm), ks in groups.items():
        names[nm] += 1; par = parent_of(nm, C)
        if (ch, num) in occupied:                             # alternate state of a position that is in the surface already (CYS / CSO at one
            left[nm] += 1; n_alt += 1; continue               # residue number): a second copy would duplicate the atoms, it stays as it is
        if not par:
            left[nm] += 1
            if rest_to_lig: to_lig(nm, ch, num, ks, "modres_whole"); n_rest += len(ks)
            continue
        pat = C[par]["atoms"]; have = {resid[k].split(":")[3] for k in ks}; used, extra = set(), []
        for k in ks:
            an = resid[k].split(":")[3]; new = an if an in pat else RENAME.get((par, an), "")
            if new not in pat or (new != an and new in have) or new in used: extra.append(k); continue
            e_par = pat[new][0]
            if E["el"][k] != e_par and (E["el"][k], e_par) != ("SE", "S"): extra.append(k); continue
            used.add(new); l = lines[lo[k]].ljust(80)
            lines[lo[k]] = ("ATOM  " + l[6:12] + (" %-3s" % new if len(new) < 4 else new[:4]) + " " + "%3s" % par + l[20:76] + e_par.rjust(2) + l[78:]).rstrip()
            surf[k] = True; E["rec"][k] = "ATOM"
        if not used:                                          # nothing of the parent is there: the residue stays as it is
            left[nm] += 1
            if rest_to_lig: to_lig(nm, ch, num, ks, "modres_whole"); n_rest += len(ks)
            continue
        conv[nm] += 1; parents[nm] = par; occupied.add((ch, num))
        if extra and rest_to_lig: to_lig(nm, ch, num, extra, "modres_rest"); n_rest += len(extra)
        elif extra:
            n_drop += len(extra); kill.update(lo[k] for k in extra)
    text = "\n".join(l for i, l in enumerate(lines) if i not in kill) + "\n"
    return text, dict(n_modres_converted=int(sum(conv.values())), n_modres_left=int(sum(left.values())), modres_names=dict(names), modres_converted=dict(conv),
                      modres_left=dict(left), modres_parents=parents, n_modres_atoms_dropped=int(n_drop), n_modres_atoms_to_lig=int(n_rest), n_modres_alt=int(n_alt))


# ----------------------------------------------------------------------------------------------------------- RDKit building blocks
def comp_mol(c, cc):
    """Heavy-atom RDKit molecule of one hetero residue from the CCD; metals disconnected.  Atom property `gi` = global atom index."""
    from rdkit import Chem
    rw = Chem.RWMol(); idx = {}
    for a in c["atoms"]:
        e, q = cc["atoms"][a["name"]]
        at = Chem.Atom(e[0] + e[1:].lower()); at.SetFormalCharge(int(q or 0)); at.SetIntProp("gi", a["i"]); at.SetProp("nm", a["name"])
        if is_metal(e): at.SetNoImplicit(True)
        idx[a["name"]] = rw.AddAtom(at)
    donors = collections.defaultdict(list)                   # donor atom index -> metals it was bonded to
    bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for a, b, o in cc["bonds"]:
        if a not in idx or b not in idx: continue
        ma, mb = is_metal(cc["atoms"][a][0]), is_metal(cc["atoms"][b][0])
        if ma or mb:
            if ma != mb: donors[idx[b] if ma else idx[a]].append(idx[a] if ma else idx[b])
            continue
        rw.AddBond(idx[a], idx[b], bt[o])
    rw.UpdatePropertyCache(strict=False)
    for at in rw.GetAtoms():                                 # CCD drawings without charge: R4N, R4B, R3O, R6P -> onium / ate
        v = sum(b.GetBondTypeAsDouble() for b in at.GetBonds()); fix = {("N", 4): 1, ("B", 4): -1, ("O", 3): 1, ("P", 6): -1}.get((at.GetSymbol(), int(v)))
        if fix and at.GetFormalCharge() == 0: at.SetFormalCharge(fix)
    metals = [i for n, i in idx.items() if is_metal(cc["atoms"][n][0])]
    moved = {}                                               # donor -> charge units taken over from the bond to the metal
    if donors:                                               # the donor keeps the electron pair: no hydrogen in place of the metal
        rw.UpdatePropertyCache(strict=False)
        for d in donors:
            at = rw.GetAtomWithIdx(d); nh = at.GetTotalNumHs(); keep = min(nh, int(cc.get("nh", {}).get(at.GetProp("nm"), 0)))
            if nh > keep: at.SetFormalCharge(at.GetFormalCharge() - (nh - keep))
            moved[d] = nh - keep; at.SetNoImplicit(True); at.SetNumExplicitHs(keep); at.SetBoolProp("mdon", True)
    if metals and len(cc["atoms"]) > 1:
        don_of = collections.defaultdict(list)
        for d, ms in donors.items():
            for m in ms: don_of[m].append(d)
        for m in metals:
            at = rw.GetAtomWithIdx(m); e = at.GetSymbol().upper(); q0 = cc["atoms"][at.GetProp("nm")][1]
            if q0 is not None: q = q0 + sum(moved[d] / len(donors[d]) for d in don_of[m])
            else:
                q = sum(-rw.GetAtomWithIdx(d).GetFormalCharge() / len(donors[d]) for d in don_of[m])
                q = min(q, OX_MAX.get(e, OX_USUAL.get(e, 2))) if q > 0 else OX_USUAL.get(e, 2)
            at.SetFormalCharge(int(round(q))); at.SetDoubleProp("qm", float(q))
    mol = rw.GetMol(); Chem.SanitizeMol(mol)
    return mol


PH_ACID = ["[CX3;!$(C([OX2H1,OX1-])[OX2H1,OX1-])](=[OX1])[OX2H1:1]", "[PX4][OX2H1,SX2H1:1]", "[SX4](=[OX1])[OX2H1:1]", "[SX3](=[OX1])[OX2H1:1]",
           "[AsX4](=[OX1])[OX2H1:1]"]
PH_AMINE = "[NX3;+0;!$(N~[!#6;!#1]);!$(N~[#6;!X4]):1]"
PH_AMIDINE = ("[NX2;+0;!a;!$(N-[!#6;!#1]);!$(N-[#6]=[O,S]):1]=[CX3;!a;!$(C-[#6]=[O,S]);!$(C-[O,S])]"
              "[NX3;+0;!$(N-[#6]=[O,S]);!$(N-[SX4]);!$(N-[!#6;!#1])]")
_PATT = {}


def patt(s):
    from rdkit import Chem
    if s not in _PATT: _PATT[s] = Chem.MolFromSmarts(s)
    return _PATT[s]


def ph_adjust(mol, protected, near_metal_n, near_metal_s):
    """Rule-based pH-7 protonation on the heavy-atom graph (implicit H).  Returns (molecule, number of changed atoms)."""
    from rdkit import Chem
    rw = Chem.RWMol(mol); n = 0
    def labelled(p, m):                                     # atom carrying map number 1
        for qa in p.GetAtoms():
            if qa.GetAtomMapNum() == 1: return m[qa.GetIdx()]
    for s in PH_ACID:
        p = patt(s)
        for m in rw.GetSubstructMatches(p):
            if any(i in protected for i in m): continue
            a = rw.GetAtomWithIdx(labelled(p, m))
            if a.GetFormalCharge() == 0 and a.GetTotalNumHs() == 1: a.SetFormalCharge(-1); n += 1
    for m in rw.GetSubstructMatches(patt("[SX2H1;+0]")):     # thiol on a metal -> thiolate
        if m[0] in near_metal_s and m[0] not in protected: rw.GetAtomWithIdx(m[0]).SetFormalCharge(-1); n += 1
    p = patt(PH_AMIDINE)
    for m in rw.GetSubstructMatches(p):
        if any(i in protected for i in m) or any(i in near_metal_n for i in m): continue
        a = rw.GetAtomWithIdx(labelled(p, m))
        if a.GetFormalCharge() == 0 and all(rw.GetAtomWithIdx(i).GetFormalCharge() == 0 for i in m): a.SetFormalCharge(1); n += 1
    cation = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0]
    dm = Chem.GetDistanceMatrix(rw) if rw.GetNumAtoms() > 1 else None
    for m in rw.GetSubstructMatches(patt(PH_AMINE)):
        i = m[0]; a = rw.GetAtomWithIdx(i)
        if i in protected or i in near_metal_n or any(nb.GetIdx() in protected for nb in a.GetNeighbors()): continue
        if dm is not None and any(dm[i, j] <= 3 for j in cation): continue
        a.SetFormalCharge(1); cation.append(i); n += 1
    out = rw.GetMol(); Chem.SanitizeMol(out)
    return out, n


def peoe_sym(mh):
    """Gasteiger charges averaged over topologically equivalent atoms; (charges, used_fallback)."""
    from rdkit import Chem
    from rdkit.Chem import rdPartialCharges
    q = np.zeros(mh.GetNumAtoms()); fallback = 0
    try:
        rdPartialCharges.ComputeGasteigerCharges(mh, nIter=12, throwOnParamFailure=False)
        q = np.array([float(a.GetProp("_GasteigerCharge")) for a in mh.GetAtoms()], float)
    except Exception:  # noqa: BLE001
        q[:] = np.nan
    formal = np.array([a.GetDoubleProp("qm") if a.HasProp("qm") else float(a.GetFormalCharge()) for a in mh.GetAtoms()])
    frags = Chem.GetMolFrags(mh)
    for fr in frags:
        fr = list(fr)
        lone = len(fr) == 1 or any(mh.GetAtomWithIdx(i).HasProp("qm") for i in fr)
        if lone or not np.all(np.isfinite(q[fr])):
            if not lone: fallback += 1
            q[fr] = formal[fr]
        elif abs(q[fr].sum() - formal[fr].sum()) > 1e-3:     # RDKit PEOE loses charge in some conjugated cations: spread the deficit
            q[fr] += (formal[fr].sum() - q[fr].sum()) / len(fr)
    sk = Chem.RWMol(mh)                                      # skeleton: no bond orders, no charges
    for b in sk.GetBonds(): b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
    for a in sk.GetAtoms(): a.SetFormalCharge(0); a.SetIsAromatic(False); a.SetNoImplicit(True); a.SetNumRadicalElectrons(0)
    sk.UpdatePropertyCache(strict=False); Chem.FastFindRings(sk)
    rank = np.array(list(Chem.CanonicalRankAtoms(sk, breakTies=False)))
    fid = np.zeros(mh.GetNumAtoms(), int)
    for k, fr in enumerate(frags): fid[list(fr)] = k
    for key in set(zip(fid.tolist(), rank.tolist())):
        sel = np.where((fid == key[0]) & (rank == key[1]))[0]
        if len(sel) > 1: q[sel] = q[sel].mean()
    return q, fallback


def build_cluster(members, comps, mols, bonds, caps, E, coordN, coordS):
    """One covalently linked set of hetero residues -> list of atom records (heavy + H) and the RDKit molecule (H explicit, caps removed)."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    rw = Chem.RWMol(); g2i = {}
    for ci in members:
        off = rw.GetNumAtoms(); rw.InsertMol(mols[ci])
        for a in mols[ci].GetAtoms(): g2i[a.GetIntProp("gi")] = off + a.GetIdx()
        for a in mols[ci].GetAtoms(): rw.GetAtomWithIdx(off + a.GetIdx()).SetIntProp("ci", ci)
    def open_valence(i):                                     # an anion without hydrogen gives up its charge for the new bond
        a = rw.GetAtomWithIdx(i); a.UpdatePropertyCache(strict=False)
        if a.GetFormalCharge() < 0 and a.GetTotalNumHs() == 0: a.SetFormalCharge(a.GetFormalCharge() + 1)
    for ga, gb in bonds:
        open_valence(g2i[ga]); open_valence(g2i[gb]); rw.AddBond(g2i[ga], g2i[gb], Chem.BondType.SINGLE)
    cap_idx = []
    for ga, gb in caps:                                      # gb: atom outside the pseudo-ligand
        e = E["el"][gb]; at = Chem.Atom(e[0] + e[1:].lower()); at.SetIntProp("gi", int(gb)); at.SetBoolProp("cap", True)
        j = rw.AddAtom(at); open_valence(g2i[ga]); rw.AddBond(g2i[ga], j, Chem.BondType.SINGLE); cap_idx.append(j)
    conf = Chem.Conformer(rw.GetNumAtoms())
    for a in rw.GetAtoms():
        p = E["xyz"][a.GetIntProp("gi")]; conf.SetAtomPosition(a.GetIdx(), Point3D(float(p[0]), float(p[1]), float(p[2])))
    rw.AddConformer(conf, assignId=True)
    mol = rw.GetMol(); Chem.SanitizeMol(mol)
    protected = set(cap_idx) | {a.GetIdx() for a in mol.GetAtoms() if a.HasProp("mdon")}
    inv = {v: k for k, v in g2i.items()}
    mol, n_ph = ph_adjust(mol, protected, {i for i in inv if inv[i] in coordN}, {i for i in inv if inv[i] in coordS})
    mh = Chem.AddHs(mol, addCoords=True)
    pos = mh.GetConformer().GetPositions()
    if not np.all(np.isfinite(pos)): raise ValueError("bad_h_coords")
    q, fb = peoe_sym(mh)
    kill = set(cap_idx)
    for j in cap_idx: kill |= {nb.GetIdx() for nb in mh.GetAtomWithIdx(j).GetNeighbors() if nb.GetAtomicNum() == 1}
    keep = [i for i in range(mh.GetNumAtoms()) if i not in kill]
    ed = Chem.RWMol(mh)
    for a in ed.GetAtoms(): a.SetNoImplicit(True); a.SetNumExplicitHs(0)
    for i in sorted(kill, reverse=True): ed.RemoveAtom(i)
    fin = ed.GetMol(); Chem.SanitizeMol(fin)
    recs = []
    for new_i, old_i in enumerate(keep):
        a = mh.GetAtomWithIdx(old_i); heavy = a.GetAtomicNum() > 1
        par = a if heavy else a.GetNeighbors()[0]
        recs.append(dict(el=a.GetSymbol().upper(), xyz=[float(v) for v in pos[old_i]], q=float(q[old_i]), ci=int(par.GetIntProp("ci")),
                         src=a.GetProp("nm") if heavy else "", gi=int(a.GetIntProp("gi")) if heavy else -1, fc=int(a.GetFormalCharge()),
                         mono=bool(a.GetDegree() == 0), metal=bool(is_metal(a.GetSymbol().upper())), par=int(par.GetIntProp("gi"))))
    return recs, fin, dict(n_ph=n_ph, n_fallback=fb)


# ----------------------------------------------------------------------------------------------------------- one entry
def prepare(pid, src, out, a):
    """Returns (row, payload or None, text of the converted surface input or None).  payload = files of the pseudo-ligand."""
    from rdkit import Chem, RDLogger
    from scipy.spatial import cKDTree
    import gemmi
    RDLogger.DisableLog("rdApp.*")
    new = pid if a.pdb_dir else pid + "r"; row = dict(id=pid, new=new, path="skip", reason="")
    E = parse_entry_pdb(pid, Path(a.pdb_dir) / pid / f"{pid}_protein_processed.pdb") if a.pdb_dir else parse_entry(pid, src, out)
    C = ccd(); ptxt = None
    row.update(n_het_res=len(E["comps"]), n_modres=E["n_modres"], n_modres_atoms=E["n_modres_atoms"], conn=E["conn"])
    if a.modres_to_parent:
        E["rec"] = list(E["rec"]); ptxt, st = convert_modres(E, C, a.modres_rest_to_lig); row.update(st)
    comps = E["comps"]
    dropped, cls = {}, {}
    def drop(ci, reason):
        if ci not in dropped: dropped[ci] = reason
    # ---- 1. CCD lookup, classes
    for ci, c in enumerate(comps):
        if not c["atoms"]: drop(ci, "no_heavy_atoms"); cls[ci] = "empty"; continue
        if c["name"] in UNKNOWN: drop(ci, "unknown_component"); cls[ci] = "unknown"; continue
        cc = C.get(c["name"])
        if cc is None: drop(ci, "not_in_ccd"); cls[ci] = "unknown"; continue
        cls[ci] = c.get("cls") or comp_class(c, cc)
        for x in c["atoms"]:                                  # names from before the 2007 remediation (O1P -> OP1 ...): alt_atom_id of the CCD
            if x["name"] not in cc["atoms"] and cc.get("alt", {}).get(x["name"]) in cc["atoms"]: x["name"] = cc["alt"][x["name"]]
        names = [x["name"] for x in c["atoms"]]
        bad = [x["name"] for x in c["atoms"] if x["name"] not in cc["atoms"] or cc["atoms"][x["name"]][0] != x["el"]]
        if bad or len(set(names)) != len(names): drop(ci, f"atom_not_in_ccd:{(bad or ['duplicate'])[0]}"); continue
        if (a.no_ions and cls[ci] in ("metal_ion", "halide_ion")) or (a.no_nucleic and cls[ci] in ("nucleic", "other_polymer")): drop(ci, "excluded_class")
    # ---- 2. each residue alone (CCD chemistry, metals disconnected)
    mols = {}
    for ci, c in enumerate(comps):
        if ci in dropped: continue
        try: mols[ci] = comp_mol(c, C[c["name"]])
        except Exception as e:  # noqa: BLE001
            drop(ci, f"rdkit:{str(e).strip().splitlines()[-1][:70]}")
    # ---- 3. contacts between residues: overlaps (unlabelled alternates), covalent links, metal coordination
    xyz, el, grp = E["xyz"], E["el"], E["grp"]
    rcov = np.array([gemmi.Element(e).covalent_r for e in el]); metal = np.array([is_metal(e) for e in el])
    resid = E["resid"]
    tree = cKDTree(xyz); pairs = tree.query_pairs(3.0, output_type="ndarray")
    pairs = pairs[(grp[pairs[:, 0]] >= 0) | (grp[pairs[:, 1]] >= 0)] if len(pairs) else pairs.reshape(0, 2)
    link_c, coordN, coordS, overlaps, alt, close = [], set(), set(), [], set(), []
    A = E["alt"]
    for i, j in pairs:
        if grp[i] == grp[j] and grp[i] >= 0: continue
        if grp[i] < 0 and grp[j] < 0: continue
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        if not (metal[i] or metal[j]) and d < 2.2: close.append((int(i), int(j)))
        if metal[i] or metal[j]:
            for x, m in ((i, j), (j, i)):
                if metal[m] and not metal[x]:
                    if el[x] == "N" and d <= COORD_N: coordN.add(int(x))
                    if el[x] == "S" and d <= COORD_S: coordS.add(int(x))
            if metal[i] and metal[j] and d < 1.0: overlaps.append((int(i), int(j), d)); alt.add((min(grp[i], grp[j]), max(grp[i], grp[j])))
            continue
        s = rcov[i] + rcov[j]
        if d < OVERLAP_FRAC * s: overlaps.append((int(i), int(j), d)); alt.add((min(grp[i], grp[j]), max(grp[i], grp[j])))
        elif d <= s + LINK_TOL and not (A[i] and A[j] and A[i] != A[j]): link_c.append((d, int(i), int(j)))
    occ = {ci: float(np.mean([x["occ"] for x in c["atoms"]])) if c["atoms"] else 0.0 for ci, c in enumerate(comps)}
    for i, j, d in sorted(overlaps, key=lambda t: t[2]):
        gi_, gj_ = int(grp[i]), int(grp[j])
        if gi_ in dropped or gj_ in dropped: continue
        if gi_ < 0 or gj_ < 0: drop(max(gi_, gj_), f"overlap:protein({d:.2f}A)"); continue
        lose = min((gi_, gj_), key=lambda k: (occ[k], len(comps[k]["atoms"]), -k))
        drop(lose, f"overlap:{comps[gj_ if lose == gi_ else gi_]['name']}({d:.2f}A)")
    for ci in list(mols):
        if ci in dropped: del mols[ci]
    # ---- 4. links: capacity (a hydrogen or a negative charge to give up) decides; hetero-hetero -> bond, else -> cap
    cap_left = {}
    def capacity(g):
        ci = int(grp[g])
        if ci < 0 or ci in dropped: return 9
        if g not in cap_left:
            at = next(x for x in mols[ci].GetAtoms() if x.GetIntProp("gi") == g)
            ion = at.HasProp("mdon") or is_metal(el[g]) or cls[ci] in ("metal_ion", "halide_ion")
            cap_left[g] = 0 if ion else at.GetTotalNumHs() + (1 if (at.GetFormalCharge() < 0 and at.GetTotalNumHs() == 0) else 0)
        return cap_left[g]
    bonds, caps, n_unlink, links = [], [], 0, []
    for d, i, j in sorted(link_c):
        gi_, gj_ = int(grp[i]), int(grp[j])
        in_i, in_j = gi_ >= 0 and gi_ not in dropped, gj_ >= 0 and gj_ not in dropped
        if (not in_i and not in_j) or (min(gi_, gj_), max(gi_, gj_)) in alt: continue
        if (gi_ < 0 and dropped.get(gj_, "").startswith("overlap:protein")) or (gj_ < 0 and dropped.get(gi_, "").startswith("overlap:protein")): continue
        if capacity(i) < 1 or capacity(j) < 1: n_unlink += 1; continue
        if in_i: cap_left[i] -= 1
        if in_j: cap_left[j] -= 1
        if in_i and in_j: bonds.append((i, j))
        else: caps.append((i, j) if in_i else (j, i))
        links.append((i, j, round(d, 2)))
    # ---- 5. clusters of linked residues
    parent = {ci: ci for ci in mols}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in bonds: parent[find(int(grp[i]))] = find(int(grp[j]))
    clusters = collections.defaultdict(list)
    for ci in mols: clusters[find(ci)].append(ci)
    built, n_ph, n_fb, n_fallback_cluster = [], 0, 0, 0       # (members, recs, mol)
    for root, members in clusters.items():
        ms = set(members)
        b_in = [(i, j) for i, j in bonds if int(grp[i]) in ms]
        c_in = [(i, j) for i, j in caps if int(grp[i]) in ms]
        try:
            recs, fin, info = build_cluster(members, comps, mols, b_in, c_in, E, coordN, coordS)
            built.append((members, recs, fin)); n_ph += info["n_ph"]; n_fb += info["n_fallback"]
        except Exception as e0:  # noqa: BLE001
            if len(members) == 1: drop(members[0], f"rdkit:{str(e0).strip().splitlines()[-1][:70]}"); continue
            n_fallback_cluster += 1                           # fall-back: every residue alone, all its links as caps
            for ci in members:
                c_one = [(i, j) for i, j in caps if int(grp[i]) == ci] + [(i, j) for i, j in bonds if int(grp[i]) == ci] + [(j, i) for i, j in bonds if int(grp[j]) == ci]
                try:
                    recs, fin, info = build_cluster([ci], comps, mols, [], c_one, E, coordN, coordS)
                    built.append(([ci], recs, fin)); n_ph += info["n_ph"]; n_fb += info["n_fallback"]
                except Exception as e:  # noqa: BLE001
                    drop(ci, f"rdkit:{str(e).strip().splitlines()[-1][:70]}")
    # ---- 6. same MSMS body as the protein?  (sphere-to-sphere gap to a protein surface atom, directly or through kept groups)
    surf = E["surf"]                                          # atoms of the protein-only MSMS body: standard residues written as ATOM
    if surf.any() and built:
        def min_gap(x, rx, tree, ry):                          # smallest surface-to-surface distance between two atom sets
            g = np.inf
            for p, r1, nb in zip(x, rx, tree.query_ball_point(x, 7.0)):
                if nb: g = min(g, float(np.min(np.linalg.norm(tree.data[nb] - p, axis=1) - r1 - ry[nb])))
            return g
        ts = cKDTree(xyz[surf]); rs = np.array([R_MSMS_NEOSURF.get(e, 1.80) for e, f in zip(el, surf) if f])
        heavy = [np.array([r["xyz"] for r in recs if r["el"] != "H"]) for _, recs, _ in built]
        hrad = [np.array([r_msms(r["el"], r["mono"] or r["metal"]) for r in recs if r["el"] != "H"]) for _, recs, _ in built]
        gap = [min_gap(h, hr, ts, rs) for h, hr in zip(heavy, hrad)]
        ok = [g <= a.contact_gap for g in gap]; changed = True
        while changed and not all(ok):
            changed = False
            kx = np.vstack([heavy[k] for k in range(len(built)) if ok[k]] or [np.zeros((0, 3))]); kr = np.concatenate([hrad[k] for k in range(len(built)) if ok[k]] or [np.zeros(0)])
            if not len(kx): break
            tk = cKDTree(kx)
            for k in range(len(built)):
                if not ok[k] and min_gap(heavy[k], hrad[k], tk, kr) <= a.contact_gap: ok[k] = True; changed = True
        for k, (members, _, _) in enumerate(built):
            if not ok[k]:
                for ci in members: drop(ci, "no_contact(gap=%s)" % ("%.1fA" % gap[k] if np.isfinite(gap[k]) else ">4A"))
        built = [b for k, b in enumerate(built) if ok[k]]
    # ---- 7. report + decide the path
    ncls = collections.Counter(cls.values()); kept = sorted(ci for members, _, _ in built for ci in members); kset = set(kept)
    linked = {(min(i, j), max(i, j)) for i, j, _ in links}
    clash = {i if grp[i] in kset else j for i, j in close if (min(i, j), max(i, j)) not in linked and ((grp[i] in kset and grp[j] < 0) or (grp[j] in kset and grp[i] < 0))}
    row.update(n_candidates=len(comps), n_merged=len(kept), n_dropped=len(dropped), class_all=dict(ncls), class_merged=dict(collections.Counter(cls[ci] for ci in kept)),
               drop_reasons=dict(collections.Counter(r.split(":")[0].split("(")[0] for r in dropped.values())),
               dropped=[f"{comps[ci]['name']}:{comps[ci]['chain']}:{comps[ci]['num']}:{cls.get(ci, '?')}:{r}" for ci, r in sorted(dropped.items())],
               n_links_hetero=len(bonds), n_links_protein=len([1 for i, j in caps if grp[j] < 0]), n_unlinkable=n_unlink, n_cluster_fallback=n_fallback_cluster,
               n_ph_changed=n_ph, n_formal_fallback=n_fb, n_clash_atoms=len(clash), n_alt_groups=sum(1 for ci in kept if comps[ci]["alt"]),
               min_occ=round(min([occ[ci] for ci in kept], default=1.0), 2))
    if not built: row["path"] = "protein_only"; row["reason"] = "no_hetero_group" if not comps else "all_groups_dropped"; return row, None, ptxt
    free = [x for x in CHAINS[::-1] if x not in E["used"]]
    if not free: row["path"] = "protein_only"; row["reason"] = "no_free_chain"; return row, None, ptxt
    lig_chain = "Z" if "Z" in free else free[0]
    # ---- 8. merge: one residue, unique names, files
    allrecs, mol = [], None
    for members, recs, fin in built:
        allrecs += recs; mol = fin if mol is None else Chem.CombineMols(mol, fin)
    if len(allrecs) != mol.GetNumAtoms() or len(allrecs) >= 36 ** 3: raise RuntimeError("atom bookkeeping")
    pdb_l, tab = [], []
    for k, r in enumerate(allrecs):
        e = r["el"]; nm = e[0] + B36[k // 1296] + B36[(k // 36) % 36] + B36[k % 36]
        src_c = comps[r["ci"]]; par = src_c["atoms"][0]
        bfac = next((x["b"] for x in src_c["atoms"] if x["i"] == r["par"]), par["b"])
        mono = r["mono"] or r["metal"]
        pdb_l.append("HETATM%5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s" % ((k + 1) % 100000, nm, "LIG", lig_chain, 1, r["xyz"][0], r["xyz"][1], r["xyz"][2], 1.0, min(bfac, 999.99), e.rjust(2)))
        tab.append(dict(name=nm, el=e, q=round(r["q"], 4), fc=r["fc"], r_msms=r_msms(e, mono), r_pqr=r_pqr(e, mono), comp=kept.index(r["ci"]), src=r["src"], gi=r["gi"],
                        ion=bool(mono and (r["metal"] or e in HALOGEN)), xyz=[round(v, 3) for v in r["xyz"]]))
    blk = Chem.MolToV3KMolBlock(mol)
    chk = Chem.MolFromMolBlock(blk, sanitize=False, removeHs=False)       # read back the way the surface step does
    for at in chk.GetAtoms(): at.SetNoImplicit(True)
    Chem.SanitizeMol(chk)
    if chk.GetNumAtoms() != len(tab) or any(x.GetSymbol().upper() != t["el"] for x, t in zip(chk.GetAtoms(), tab)): raise RuntimeError("sdf round trip")
    sdf = blk + f">  <atom_names>\n{' '.join(t['name'] for t in tab)}\n\n>  <partial_charges>\n{' '.join('%.4f' % t['q'] for t in tab)}\n\n$$$$\n"
    q_net = float(sum(t["q"] for t in tab)); n_heavy = sum(1 for t in tab if t["el"] != "H")
    meta = dict(id=new, lig_resname="LIG", lig_chain=lig_chain, charge_method=CHARGE_METHOD, n_atoms=len(tab), n_heavy=n_heavy, net_charge=round(q_net, 3),
                components=[dict(name=comps[ci]["name"], chain=comps[ci]["chain"], num=comps[ci]["num"], icode=comps[ci]["icode"], cls=cls[ci],
                                 n_heavy=len(comps[ci]["atoms"]), n_missing=len(C[comps[ci]["name"]]["atoms"]) - len(comps[ci]["atoms"]),
                                 occ=round(occ[ci], 2), alt=comps[ci]["alt"], n_clash=sum(1 for g in clash if grp[g] == ci),
                                 q=round(float(sum(t["q"] for t in tab if t["comp"] == k)), 3)) for k, ci in enumerate(kept)],
                dropped=row["dropped"], links=[dict(a=resid[i], b=resid[j], d=d,
                                                    kind="hetero" if (grp[i] >= 0 and grp[j] >= 0) else "protein") for i, j, d in links],
                n_formal_fallback=n_fb, n_ph_changed=n_ph, atoms=tab)
    row.update(path="lig", lig_chain=lig_chain, n_lig_atoms=len(tab), n_lig_heavy=n_heavy, lig_net_charge=round(q_net, 3),
               merged=[f"{c['name']}:{c['chain']}:{c['num']}:{c['cls']}" for c in meta["components"]])
    return row, dict(pdb="\n".join(pdb_l) + "\nEND\n", sdf=sdf, meta=meta, src_pdb=E["pdb"]), ptxt


def write_mol2(sdf_path, tab, out_path):
    """Tripos mol2 via Open Babel (atom types) with the pseudo-ligand atom names and partial charges; False if Open Babel fails."""
    try:
        from openbabel import openbabel as ob
        ob.obErrorLog.SetOutputLevel(0)
        conv = ob.OBConversion(); conv.SetInAndOutFormats("sdf", "mol2"); m = ob.OBMol()
        if not conv.ReadFile(m, str(sdf_path)) or m.NumAtoms() != len(tab): return False
        m.SetPartialChargesPerceived()
        for k, at in enumerate(ob.OBMolAtomIter(m)): at.SetPartialCharge(float(tab[k]["q"]))
        txt = conv.WriteString(m).splitlines(); out, sec, k = [], "", 0
        for ln in txt:
            if ln.startswith("@<TRIPOS>"): sec = ln.strip(); out.append(ln); continue
            if sec == "@<TRIPOS>ATOM" and ln.strip():
                p = ln.split()
                if len(p) < 9: return False
                out.append("%7d %-6s %10.4f %10.4f %10.4f %-6s %3d  %-6s %9.4f" % (k + 1, tab[k]["name"], float(p[2]), float(p[3]), float(p[4]), p[5], 1, "LIG", tab[k]["q"])); k += 1
            else: out.append(ln)
        if k != len(tab): return False
        Path(out_path).write_text("\n".join(out) + "\n"); return True
    except Exception:  # noqa: BLE001
        return False


def protein_only_folder(row, pid, out, a):
    """--also-protein-only: an entry without surface ligand gets a folder with the protein file alone."""
    if not a.also_protein_only or row.get("path") != "protein_only": return
    new = row["new"]; d = Path(out) / a.in_name / new; dst = d / f"{new}_protein_processed.pdb"
    if dst.exists(): return
    srcf = Path(a.pdb_dir) / pid / f"{pid}_protein_processed.pdb" if a.pdb_dir else Path(out) / "masif_in" / new / f"{new}_protein_processed.pdb"
    d.mkdir(parents=True, exist_ok=True); shutil.copyfile(srcf, dst)


def one(args):
    pid, src, out, a = args
    new = pid if a.pdb_dir else pid + "r"; mf = Path(out) / a.manifest_name / f"{new}.json"; d = Path(out) / a.in_name / new
    if mf.exists() and not a.force:
        row = json.loads(mf.read_text())
        if not a.modres_to_parent: protein_only_folder(row, pid, out, a); return row
        if row.get("path") == "skip" or (d / f"{new}_protein_processed.pdb").exists(): return row     # else: the folder is missing, do it again
    row = dict(id=pid, new=new, path="skip", reason="")
    try:
        m91 = Path(out) / "manifest" / f"{new}.json"
        if not a.pdb_dir and not m91.exists(): row["reason"] = "no_manifest_91"; return row
        if not a.pdb_dir and json.loads(m91.read_text()).get("status") != "pass":
            row["reason"] = "not_pass_91"; mf.parent.mkdir(parents=True, exist_ok=True); mf.write_text(json.dumps(row)); return row
        row, pay, ptxt = prepare(pid, src, out, a)
        if pay is None and d.exists(): shutil.rmtree(d, ignore_errors=True)      # stale ligand folder from a previous run
        if ptxt is None: protein_only_folder(row, pid, out, a)
        elif pay is None:                                     # --modres-to-parent: write the converted protein file also without ligand
            d.mkdir(parents=True, exist_ok=True); (d / f"{new}_protein_processed.pdb").write_text(ptxt)
        if pay is not None:
            d.mkdir(parents=True, exist_ok=True)
            if ptxt is None: shutil.copyfile(pay["src_pdb"], d / f"{new}_protein_processed.pdb")
            else: (d / f"{new}_protein_processed.pdb").write_text(ptxt)
            (d / f"{new}_lig.pdb").write_text(pay["pdb"]); (d / f"{new}_lig.sdf").write_text(pay["sdf"])
            pay["meta"]["mol2"] = write_mol2(d / f"{new}_lig.sdf", pay["meta"]["atoms"], d / f"{new}_lig.mol2"); row["mol2"] = pay["meta"]["mol2"]
            (d / f"{new}_lig.json").write_text(json.dumps(pay["meta"]))
    except Exception as e:  # noqa: BLE001
        row["path"] = "skip"; row["reason"] = f"error:{type(e).__name__}:{str(e)[:120]}"
    mf.parent.mkdir(parents=True, exist_ok=True); mf.write_text(json.dumps(row))
    return row


def _init(pkl):
    global _CCD
    if _CCD is None:
        with open(pkl, "rb") as f: _CCD = pickle.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-ccd", default=""); ap.add_argument("--ids", default=""); ap.add_argument("--src", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--pdb-dir", default="", help="PDB-file input: <pdb-dir>/<ID>/<ID>_protein_processed.pdb (benchmark set); the id is kept, script 91 is not needed")
    ap.add_argument("--ccd", default=""); ap.add_argument("--workers", type=int, default=24); ap.add_argument("--tag", default="")
    ap.add_argument("--contact-gap", type=float, default=2.4, help="largest sphere-to-sphere gap (A) to the protein / a kept group for a group to be merged")
    ap.add_argument("--no-ions", action="store_true"); ap.add_argument("--no-nucleic", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo entries that already have a manifest_lig row")
    ap.add_argument("--also-protein-only", action="store_true", help="entries without surface ligand: write masif_in_lig/<NEW>/ with the protein file alone")
    ap.add_argument("--modres-to-parent", action="store_true", help="surface input: modified residues of polypeptide chains as ATOM records of their parent amino acid")
    ap.add_argument("--modres-rest-to-lig", action="store_true", help="with --modres-to-parent: atoms that the parent does not have, and residues without parent, "
                    "become groups of the pseudo-ligand instead of being left out")
    ap.add_argument("--in-name", default="", help="folder under --out for the surface input (default masif_in_lig; masif_in_lig_m with --modres-to-parent, masif_in_lig_mr with --modres-rest-to-lig)")
    ap.add_argument("--manifest-name", default="", help="folder under --out for the rows (default manifest_lig; manifest_lig_m / manifest_lig_mr)")
    a = ap.parse_args()
    if a.modres_rest_to_lig and not a.modres_to_parent: ap.error("--modres-rest-to-lig needs --modres-to-parent")
    sfx = "_mr" if a.modres_rest_to_lig else "_m" if a.modres_to_parent else ""           # a separate pair of folders per variant: nothing is overwritten
    a.in_name = a.in_name or "masif_in_lig" + sfx; a.manifest_name = a.manifest_name or "manifest_lig" + sfx
    pkl = a.ccd or str(Path(a.out) / "ccd" / "ccd_min.pkl")
    if a.build_ccd: build_ccd(a.build_ccd, pkl); return
    _init(pkl)
    if a.pdb_dir:
        ids = [i for i in dict.fromkeys(l.strip() for l in open(a.ids) if l.strip()) if (Path(a.pdb_dir) / i / f"{i}_protein_processed.pdb").exists()]
    else:
        ids = [l.strip().lower() for l in open(a.ids) if l.strip()]
        ids = [i[:-1] if (len(i) == 5 and i.endswith("r")) else i for i in ids]
        ids = [i for i in dict.fromkeys(ids) if (Path(a.src) / i / f"{i}_final.cif").exists()]
    rows = []; t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(pkl,)) as ex:
        for k, fu in enumerate(as_completed([ex.submit(one, (i, a.src, a.out, a)) for i in ids])):
            rows.append(fu.result())
            if (k + 1) % 1000 == 0: print(f"[lig] {k + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    tag = a.tag or Path(a.ids).stem
    lig = sorted(r["new"] for r in rows if r["path"] == "lig"); po = sorted(r["new"] for r in rows if r["path"] == "protein_only")
    (Path(a.out) / "lists").mkdir(exist_ok=True)
    (Path(a.out) / "lists" / f"{tag}_lig_ids.txt").write_text("\n".join(lig) + ("\n" if lig else ""))
    (Path(a.out) / "lists" / f"{tag}_protonly_ids.txt").write_text("\n".join(po) + ("\n" if po else ""))
    C = collections.Counter
    print(f"[lig] {len(rows)} entries in {time.time() - t0:.0f}s: ligand path {len(lig)} | protein-only path {len(po)} {dict(C(r['reason'] for r in rows if r['path'] == 'protein_only'))}"
          f" | skipped {dict(C(r['reason'].split(':')[0] + (':' + r['reason'].split(':')[1] if r['reason'].startswith('error') else '') for r in rows if r['path'] == 'skip'))}")
    ok = [r for r in rows if r["path"] in ("lig", "protein_only") and "n_candidates" in r]
    tot = lambda key: dict(sum((C(r.get(key, {})) for r in ok), C()).most_common())
    print(f"[lig] hetero residues: candidates {sum(r['n_candidates'] for r in ok)} merged {sum(r['n_merged'] for r in ok)} dropped {sum(r['n_dropped'] for r in ok)}")
    print(f"[lig] candidates per class {tot('class_all')}\n[lig] merged per class     {tot('class_merged')}\n[lig] drop reasons         {tot('drop_reasons')}")
    print(f"[lig] links hetero-hetero {sum(r['n_links_hetero'] for r in ok)} | hetero-protein {sum(r['n_links_protein'] for r in ok)} | close contacts without free valence "
          f"{sum(r['n_unlinkable'] for r in ok)} | linked sets rebuilt residue-by-residue {sum(r['n_cluster_fallback'] for r in ok)} | groups on formal charges {sum(r['n_formal_fallback'] for r in ok)}"
          f" | atoms changed by the pH rules {sum(r['n_ph_changed'] for r in ok)}")
    print(f"[lig] entries with HETATM residues inside polypeptide chains (not merged, see header): {sum(1 for r in ok if r.get('n_modres', 0) > 0)} ({sum(r.get('n_modres', 0) for r in ok)} residues)")
    print(f"[lig] ligand-path entries with a merged group that has an altloc label in the file: {sum(1 for r in ok if r.get('n_alt_groups', 0) > 0)}; with merged heavy atoms closer than 2.2 A to a protein atom "
          f"without a link (mixed alternate states / modelling errors): {sum(1 for r in ok if r.get('n_clash_atoms', 0) > 0)} ({sum(r.get('n_clash_atoms', 0) for r in ok)} atoms)")
    if a.modres_to_parent:
        mm = [r for r in ok if r.get("n_modres", 0) > 0]; full = sum(1 for r in mm if r["n_modres_converted"] > 0 and r["n_modres_left"] == 0)
        part = sum(1 for r in mm if r["n_modres_converted"] > 0 and r["n_modres_left"] > 0); none = sum(1 for r in mm if r["n_modres_converted"] == 0)
        print(f"[lig] --modres-to-parent: entries with modified residues {len(mm)}: all converted {full} | partly {part} | unchanged {none}; residues converted {sum(r['n_modres_converted'] for r in mm)}"
              f" left {sum(r['n_modres_left'] for r in mm)} (of these, alternate states of a residue that is in the surface: {sum(r.get('n_modres_alt', 0) for r in mm)}); atoms of converted residues left out {sum(r['n_modres_atoms_dropped'] for r in mm)}, moved to the pseudo-ligand {sum(r['n_modres_atoms_to_lig'] for r in mm)}")
        print(f"[lig] converted {tot('modres_converted')}\n[lig] left      {tot('modres_left')}")
    if lig:
        q = lambda key: np.percentile([r[key] for r in rows if r["path"] == "lig"], [5, 50, 95, 100]).round(1).tolist()
        print(f"[lig] per ligand-path entry (5/50/95/100 %): merged groups {q('n_merged')} | pseudo-ligand heavy atoms {q('n_lig_heavy')} | atoms with H {q('n_lig_atoms')} | net charge {q('lig_net_charge')}"
              f" | mol2 written {np.mean([bool(r.get('mol2')) for r in rows if r['path'] == 'lig']):.3f}")
    print(f"[lig] input folders -> {a.out}/{a.in_name}/ , rows -> {a.out}/{a.manifest_name}/ , lists -> {a.out}/lists/{tag}_lig_ids.txt , {tag}_protonly_ids.txt")


if __name__ == "__main__":
    main()
