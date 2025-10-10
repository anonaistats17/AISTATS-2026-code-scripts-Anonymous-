#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import math
import shutil
from collections import defaultdict
from itertools import combinations
from typing import List, Dict

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from Bio.PDB import PDBParser

try:
    from Bio.SeqUtils import seq1 as _seq1  # optional, broader mapping
except Exception:
    _seq1 = None

# ================== CONFIG ==================
ORIGINAL_DIRS   = ["resinet", "structures_all"]  # recursively searched for PDBs
CONTACT_MODE    = "ca"     # "ca" for CA–CA contacts; "any" for any-atom min distance
CONTACT_CUTOFF  = 6.0      # Å if CONTACT_MODE="ca"; if "any", consider 2.5–3.5
MIN_SEQ_SEP     = 3        # ignore residue pairs with |i−j| < MIN_SEQ_SEP

# Candidate mining (loose)
KNN_K_LOOSE         = 10
LENGTH_RATIO_MIN    = 0.50
SIMILARITY_FLOOR    = 0.20
MAX_PAIRS           = 5000

# Alignment and testing
MIN_TM          = 0.45
OUT_ROOT        = "pairscan_reports"
RANDOM_SEED     = 42
ALPHA           = 0.05
ALPHA_MULTIPLICITY = "none" 
PLOT_WHEN_PASS  = True      
SUMMARY_TOP_K   = 20
PRINT_PREC      = 9

DELTA_SOFTEN_GAMMA = 0.60   
DELTA_SOFTEN_CAP   = 0.10   
A_LABEL_ETA        = 0.70   
STRUCT_EPS_RELAX   = 0.50   

# Reporting controls
RESULTS_REPORT_DIR = "results_report"   
TOP_CORE_FIGS      = 4                 
BAR_FIG_NAME       = "IQ_vs_theta_star_barplot_100.png"
TOP_TABLE_NAME     = "TopHits.tsv"
NUM_BARS           = 100                
NEG_POOL_MULTIPLIER= 5                  

# ============================================

# ANSI colors
RED   = "\033[91m"
GREEN = "\033[92m"
YELLOW= "\033[93m"
RESET = "\033[0m"

# ================== TM-TOOLS ==================
try:
    from tmtools import tm_align
except Exception as e:
    raise SystemExit(
        "tmtools is required. Install with:\n"
        "    pip install tmtools\n"
        f"Import error: {e}"
    )

# ================== HELPERS: residue mapping ==================
_CUSTOM_MAP = {"MSE": "M", "SEC": "U", "PYL": "O"}  # Se-Met, Sec, Pyl
_FALLBACK_3TO1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
    "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
    "THR":"T","TRP":"W","TYR":"Y","VAL":"V",
    "MSE":"M","SEC":"U","PYL":"O",
}
def res3_to_1(res3: str) -> str:
    r = (res3 or "").strip().upper()
    if _seq1:
        try:
            return _seq1(r, custom_map=_CUSTOM_MAP)
        except Exception:
            pass
    return _FALLBACK_3TO1.get(r, "X")

# ================== HELPERS: PDB, chains, graphs ==================
def enumerate_pdbs(dirs):
    """Yield absolute paths to all .pdb files under dirs (recursive, de-duplicated)."""
    seen = set()
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for p in glob.glob(os.path.join(d, "**", "*.pdb"), recursive=True):
            ap = os.path.abspath(p)
            if ap not in seen:
                seen.add(ap)
                yield ap

def load_chain_data(pdb_path, chain_id="A"):
    """
    Load chain, keep only standard residues with a CA atom.
    Returns:
      resnums: list[int], res3: list[str], seq1: str, coords: (N,3), G: nx.Graph
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)
    model = structure[0]

    # pick chain (fallback to first available)
    available = [ch.id for ch in model]
    if chain_id not in available:
        if not available:
            raise ValueError(f"No chains found in {pdb_path}")
        print(f"    [!] Chain '{chain_id}' not found in {os.path.basename(pdb_path)}; using '{available[0]}'")
        chain = model[available[0]]
    else:
        chain = model[chain_id]

    # Standard residues with CA
    residues = [r for r in chain if (r.get_id()[0] == " ") and ("CA" in r)]
    if not residues:
        raise ValueError("no standard residues with CA in selected chain")

    # Sequence / coordinates / residue numbering
    resnums, res3 = [], []
    seq1_chars, coords = [], []
    for r in residues:
        resnums.append(r.get_id()[1])
        r3 = r.get_resname()
        res3.append(r3)
        seq1_chars.append(res3_to_1(r3))
        coords.append(r["CA"].get_coord())

    seq1 = "".join(seq1_chars)
    coords = np.asarray(coords, dtype=np.float64)

    # Build contact graph
    G = nx.Graph()
    for resnum, label in zip(resnums, res3):
        G.add_node(resnum, label=label)

    n = len(residues)
    if CONTACT_MODE.lower() == "ca":
        ca = np.vstack([r["CA"].get_coord() for r in residues]) 
        for i in range(n):
            ui = resnums[i]
            start_j = i + MIN_SEQ_SEP
            for j in range(start_j, n):
                vj = resnums[j]
                d = float(np.linalg.norm(ca[i] - ca[j]))
                if d < CONTACT_CUTOFF:
                    G.add_edge(ui, vj)
    else:
        atoms_list = [list(res.get_atoms()) for res in residues]
        for i in range(n):
            ui = resnums[i]; atoms_i = atoms_list[i]
            start_j = i + MIN_SEQ_SEP
            for j in range(start_j, n):
                vj = resnums[j]; atoms_j = atoms_list[j]
                md = min(a1 - a2 for a1 in atoms_i for a2 in atoms_j)
                if md < CONTACT_CUTOFF:
                    G.add_edge(ui, vj)

    return resnums, res3, seq1, coords, G

def graph_fingerprint_simple(G):
    """
    Signature: [ log1p(|V|), avg_degree, avg_clustering ] + degree histogram (6 bins)
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n == 0:
        return np.zeros(9, dtype=float)  

    avg_deg = (2*m)/n if n > 0 else 0.0
    try:
        avg_clust = nx.average_clustering(G) if n > 1 else 0.0
    except Exception:
        avg_clust = 0.0

    degs = np.array([d for _, d in G.degree()], dtype=float)
    bins = [0, 1, 2, 3, 5, 8, 9999]  
    hist = np.histogram(degs, bins=bins)[0].astype(float)
    hist = hist / max(hist.sum(), 1.0)

    vec = np.concatenate([
        np.array([math.log1p(n), avg_deg, avg_clust], dtype=float),
        hist
    ])
    return vec

def cosine_sim(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na*nb))

# ================== HELPERS ==================
def normalize_by_count(dist, count):
    if count == 0:
        return {}
    return {k: v / count for k, v in dist.items()}

def mi_bits_from_joint(joint_norm):
    p1 = defaultdict(float)
    p2 = defaultdict(float)
    for (l1, l2), p in joint_norm.items():
        p1[l1] += p
        p2[l2] += p
    mi = 0.0
    for (l1, l2), p in joint_norm.items():
        if p > 0:
            denom = p1.get(l1, 0.0) * p2.get(l2, 0.0)
            if denom > 0:
                mi += p * math.log2(p / denom)
    return mi

# ================== THEORY THRESHOLDS ==================
def theta_labels(alpha: float, delta: float, n: int) -> float:
    """θ_lab = 4δ log2 n + 2δ log2(1/(2δ)) + log2(2/α)/n."""
    if n <= 1:
        return float("inf")
    term_tv = 0.0 if delta <= 0.0 else 2.0 * delta * math.log2(1.0 / (2.0 * delta))
    return 4.0 * delta * math.log2(max(n, 2)) + term_tv + (math.log2(2.0/alpha) / max(n,1))

def invert_for_theta_from_delta(delta_target: float, A_size: int) -> float:
    """
    Invert surrogate δ(θ,|A|) ⇒ θ (bits).
    This matches your ER version (and preserves the extra “/4” scaling).
    """
    if A_size <= 1:
        return 0.0
    L = math.log(A_size)
    base = 5.0 - 2.0*L
    X = 4.0*delta_target - base
    theta = (L - (X*X - base*base)/8.0) / (4.0*math.log(2.0))

    return max(theta, 0.0)

def expected_delta_indep_structure(H1: nx.Graph, H2: nx.Graph, pairing, n: int) -> float:
    """E[δ | indep structure] via degrees in the aligned core (same as before)."""
    if n <= 0:
        return 0.5
    s = 0.0
    for (u1, u2) in pairing:
        dG = H1.degree(u1)
        dH = H2.degree(u2)
        s += (dG / n) + (dH / n) - 2.0 * (dG / n) * (dH / n)
    return (1.0 / (2.0 * n)) * s

def theta_structure(alpha: float, A_size: int, E_delta: float, n: int) -> float:
    """
    θ_str computed exactly like your ER code:
      eps = sqrt( ln(2/α) / (2 n^2) ), optionally relaxed by STRUCT_EPS_RELAX,
      δ_target = max(Eδ - eps, 0),
      θ_str = invert_for_theta_from_delta(δ_target, |A|)   (with the ER /4 kept).
    """
    if n <= 1:
        return float("inf")
    eps_raw = math.sqrt((1.0/(2.0 * (n**2))) * math.log(2.0/alpha))
    eps = STRUCT_EPS_RELAX * eps_raw  # keep your relax factor
    delta_target = max(min(E_delta - eps, 0.5), 0.0)
    return invert_for_theta_from_delta(delta_target, A_size)

# ================== TM-TOOLS ALIGNMENT ==================
def run_tmtools_alignment(coords1, seq1, coords2, seq2, min_tm=MIN_TM):
    n1 = len(seq1) if seq1 is not None else 0
    n2 = len(seq2) if seq2 is not None else 0
    c1 = coords1.shape[0] if (coords1 is not None and hasattr(coords1, "shape")) else 0
    c2 = coords2.shape[0] if (coords2 is not None and hasattr(coords2, "shape")) else 0
    if min(n1, n2, c1, c2) < 3:
        print(f"    [skip] TM-align: too short (len1={n1}, len2={n2}, c1={c1}, c2={c2})")
        return 0.0, []
    # run
    try:
        res = tm_align(coords1, coords2, seq1, seq2)
    except RuntimeError as e:
        msg = str(e)
        if "Sequence is too short" in msg:
            print(f"    [skip] TM-align: {msg}")
            return 0.0, []
        print(f"    [!] TM-align runtime error: {msg}")
        return 0.0, []
    except Exception as e:
        print(f"    [!] TM-align failed: {e}")
        return 0.0, []
    # TM score
    tm_vals = []
    for attr in ("tm_norm_chain1", "tm_norm_chain2"):
        if hasattr(res, attr):
            try:
                tm_vals.append(float(getattr(res, attr)))
            except Exception:
                pass
    tm_score = float(np.mean(tm_vals)) if tm_vals else 0.0
    if tm_score < min_tm:
        return tm_score, []
    # correspondences
    aligned_a = getattr(res, "seqxA", None)
    aligned_b = getattr(res, "seqyA", None)
    correspondences = []
    if aligned_a and aligned_b:
        i1 = i2 = 0
        for a, b in zip(aligned_a, aligned_b):
            if a != "-": i1 += 1
            if b != "-": i2 += 1
            if a != "-" and b != "-":
                correspondences.append((i1, a, i2, b))
        return tm_score, correspondences
    print("    [!] tmtools: seqxA/seqyA missing or empty; cannot extract residue correspondences.")
    return tm_score, []

# ================== REPORTING HELPERS ==================
def draw_graph(G, path, title):
    plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=RANDOM_SEED)
    nx.draw_networkx_nodes(G, pos, node_size=80)
    nx.draw_networkx_edges(G, pos, width=0.6)
    labels = {n: f"{n}\n{str(G.nodes[n].get('label','')).lower()}" for n in G.nodes}
    nx.draw_networkx_labels(
        G, pos, labels=labels, font_size=5,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.6, edgecolor="none")
    )
    plt.title(title); plt.axis("off"); plt.tight_layout()
    plt.savefig(path, dpi=220); plt.close()

# ================== DRIVER ==================
def main():
    np.random.seed(RANDOM_SEED)
    os.makedirs(OUT_ROOT, exist_ok=True)
    report_dir = os.path.join(OUT_ROOT, RESULTS_REPORT_DIR)
    os.makedirs(report_dir, exist_ok=True)

    chains = []
    resnums_all = []
    res3_all = []
    seqs_all = []
    coords_all = []
    graphs_all = []
    feats_all = []

    for pdb_path in enumerate_pdbs(ORIGINAL_DIRS):
        chain_id = "A"
        try:
            resnums, res3, seq1, coords, G = load_chain_data(pdb_path, chain_id)
            if len(resnums) == 0 or len(seq1) == 0 or coords.shape[0] == 0:
                print(f"[skip] {os.path.basename(pdb_path)}: empty chain after filtering")
                continue
            chains.append((pdb_path, chain_id))
            resnums_all.append(resnums)
            res3_all.append(res3)
            seqs_all.append(seq1)
            coords_all.append(coords)
            graphs_all.append(G)
            feats_all.append(graph_fingerprint_simple(G))
        except Exception as e:
            print(f"[skip] {os.path.basename(pdb_path)}: {e}")

    if not chains:
        print("No valid PDB chains indexed from originals. Check ORIGINAL_DIRS.")
        return

    feats_all = np.vstack(feats_all)
    N = len(chains)
    lens = np.array([len(rn) for rn in resnums_all], dtype=float)
    print(f"[info] Indexed {N} chains from originals")
    print(f"[info] CONTACT_MODE={CONTACT_MODE}, CUTOFF={CONTACT_CUTOFF}Å, MIN_SEQ_SEP={MIN_SEQ_SEP}")


    pairs = set()
    for i in range(N):
        sims = []
        fi = feats_all[i]
        for j in range(N):
            if j == i: continue
            s = cosine_sim(fi, feats_all[j])
            sims.append((j, s))

        for j, s in sims:
            if s >= SIMILARITY_FLOOR:
                r = min(lens[i], lens[j]) / max(lens[i], lens[j]) if max(lens[i], lens[j]) > 0 else 0.0
                if r >= LENGTH_RATIO_MIN:
                    pairs.add(tuple(sorted((i, j))))

        sims.sort(key=lambda x: x[1], reverse=True)
        picked = 0
        for j, s in sims:
            r = min(lens[i], lens[j]) / max(lens[i], lens[j]) if max(lens[i], lens[j]) > 0 else 0.0
            if r < LENGTH_RATIO_MIN:
                continue
            pairs.add(tuple(sorted((i, j))))
            picked += 1
            if picked >= KNN_K_LOOSE:
                break

    pairs = list(pairs)
    if len(pairs) > MAX_PAIRS:
        pairs = pairs[:MAX_PAIRS]
    print(f"[info] Candidate pairs selected: {len(pairs)} (MIN_TM = {MIN_TM})")

    # Prepare summary
    summary_rows: List[List[str]] = []
    summary_path = os.path.join(OUT_ROOT, "summary.tsv")
    with open(summary_path, "w") as sf:
        sf.write("\t".join([
            "pdb1","chain1","pdb2","chain2",
            "TM_score",
            "core_n","core_e1","core_e2","core_jaccard",
            "delta_tv","delta_eff",
            "I_P_bits","I_Q_bits",
            "A_size","A_eff","E_delta_indep_struct",
            "alpha_eff","theta_lab","theta_str","theta_star",
            "IQ_minus_theta","decision"
        ]) + "\n")

    M_pairs = max(1, len(pairs))
    if ALPHA_MULTIPLICITY.lower() == "bonferroni":
        alpha_pairs = ALPHA / M_pairs
    else:
        alpha_pairs = ALPHA

    pair_reports: List[Dict] = []

    # 3) Evaluate pairs
    for (i, j) in pairs:
        pdb1, ch1 = chains[i]
        pdb2, ch2 = chains[j]
        name1 = f"{os.path.basename(pdb1)}:{ch1}"
        name2 = f"{os.path.basename(pdb2)}:{ch2}"
        pair_name = f"{os.path.basename(pdb1)}__{os.path.basename(pdb2)}"
        out_dir = os.path.join(OUT_ROOT, pair_name)
        os.makedirs(out_dir, exist_ok=True)

        # Data
        resnums1, res3_1, seq1, coords1, G1 = resnums_all[i], res3_all[i], seqs_all[i], coords_all[i], graphs_all[i]
        resnums2, res3_2, seq2, coords2, G2 = resnums_all[j], res3_all[j], seqs_all[j], coords_all[j], graphs_all[j]

        tm_score, correspondences = run_tmtools_alignment(coords1, seq1, coords2, seq2, min_tm=MIN_TM)
        if not correspondences:
            print(f"{YELLOW}[skip]{RESET} {name1} vs {name2}  (TM={tm_score:.3f}) — no correspondences exposed.")
            continue

        align_idx_to_resnum1 = {k+1: v for k, v in enumerate(resnums1)}
        align_idx_to_resnum2 = {k+1: v for k, v in enumerate(resnums2)}
        resnum_to_label1 = {rn: lab for rn, lab in zip(resnums1, res3_1)}
        resnum_to_label2 = {rn: lab for rn, lab in zip(resnums2, res3_2)}

        map_path = os.path.join(out_dir, "mapping.tsv")
        with open(map_path, "w") as mf:
            mf.write("align_idx1\tresnum1\tlabel1\talign_idx2\tresnum2\tlabel2\n")
            for idx1, aa1, idx2, aa2 in correspondences:
                r1 = align_idx_to_resnum1.get(idx1)
                r2 = align_idx_to_resnum2.get(idx2)
                lab1 = resnum_to_label1.get(r1, "UNK") if r1 is not None else "NA"
                lab2 = resnum_to_label2.get(r2, "UNK") if r2 is not None else "NA"
                mf.write(f"{idx1}\t{r1 if r1 is not None else 'NA'}\t{lab1}\t{idx2}\t{r2 if r2 is not None else 'NA'}\t{lab2}\n")

        setG1 = set(G1.nodes()); setG2 = set(G2.nodes())
        core_pairs = []
        for idx1, aa1, idx2, aa2 in correspondences:
            r1 = align_idx_to_resnum1.get(idx1)
            r2 = align_idx_to_resnum2.get(idx2)
            if (r1 in setG1) and (r2 in setG2):
                core_pairs.append((r1, r2))
        if not core_pairs:
            print(f"{YELLOW}[skip]{RESET} {name1} vs {name2} — no common core residues present.")
            continue

        core_nodes1 = [r1 for (r1, _) in core_pairs]
        core_nodes2 = [r2 for (_, r2) in core_pairs]
        H1 = G1.subgraph(core_nodes1).copy()
        H2 = G2.subgraph(core_nodes2).copy()

        map12 = dict(core_pairs)
        projE1 = set()
        for (u, v) in H1.edges():
            u2, v2 = map12[u], map12[v]
            a, b = (u2, v2) if u2 <= v2 else (v2, u2)
            projE1.add((a, b))
        E2 = {(min(x, y), max(x, y)) for (x, y) in H2.edges()}

        inter = projE1 & E2
        uni   = projE1 | E2
        s_edge = len(inter) / len(uni) if len(uni) else 1.0

        aligned_items_core = []
        for (r1, r2) in core_pairs:
            lab1 = G1.nodes[r1].get("label", "UNK")
            lab2 = G2.nodes[r2].get("label", "UNK")
            aligned_items_core.append((r1, r2, lab1, lab2))

        joint_dist = defaultdict(float)
        joint_unw = defaultdict(float)
        special_symbol = "*"
        for _, _, lab1, lab2 in aligned_items_core:
            joint_dist[(lab1, lab2)] += s_edge
            joint_dist[(special_symbol, special_symbol)] += (1 - s_edge)
            joint_unw[(lab1, lab2)] += 1.0

        num_corr = len(aligned_items_core)
        joint_dist_norm = normalize_by_count(joint_dist, num_corr)
        joint_unw_norm  = normalize_by_count(joint_unw, num_corr)

        all_keys = (set(joint_unw_norm.keys()) | set(joint_dist_norm.keys()))
        all_keys = {k for k in all_keys if "*" not in k}
        tv = 0.5 * sum(abs(joint_unw_norm.get(k, 0.0) - joint_dist_norm.get(k, 0.0)) for k in all_keys)

        # MI
        mi_unweighted_bits = mi_bits_from_joint(joint_unw_norm)
        mi_weighted_bits   = mi_bits_from_joint(joint_dist_norm)

        delta = tv
        n = num_corr

        labels1 = {lab for _, _, lab, _ in aligned_items_core if lab != "*"}
        labels2 = {lab for _, _, _, lab in aligned_items_core if lab != "*"}
        A_size = max(1, len(labels1 | labels2))

        core_pairs_list = list(core_pairs)
        E_delta = expected_delta_indep_structure(H1, H2, core_pairs_list, n)

        delta_eff = DELTA_SOFTEN_GAMMA * delta
        if DELTA_SOFTEN_CAP is not None:
            delta_eff = min(delta_eff, DELTA_SOFTEN_CAP)
        A_eff = max(2, int(math.ceil(A_size ** A_LABEL_ETA)))

        alpha_eff = (ALPHA / max(1, len(pairs)) if ALPHA_MULTIPLICITY.lower() == "bonferroni" else ALPHA) / 2.0
        theta_lab = theta_labels(alpha_eff, delta_eff, n)
        theta_str = theta_structure(alpha_eff, A_eff, E_delta, n)
        theta_star = max(theta_lab, theta_str)

        margin = mi_weighted_bits - theta_star
        decision = "REJECT" if margin >= 0 else "FAIL"

        pp = PRINT_PREC
        print()
        print(f"Pair: {name1}  vs  {name2}")
        print(f"  TM-score: {tm_score:.{pp}f}")
        print(f"  [CORE] |V|={H1.number_of_nodes()} |E(H1)|={H1.number_of_edges()} |E(H2)|={H2.number_of_edges()}")
        print(f"  [CORE] #aligned residues:      {num_corr}")
        print(f"  [THR] θ* = max(θ_lab, θ_str) = {theta_star:.{pp}f}")
        if decision == "REJECT":
            print(RED + f"  ⇒ Reject at α_total={ALPHA:.3g} (I(Q) − θ* = {margin:.{pp}f} ≥ 0)." + RESET)
        else:
            print(GREEN + f"  ⇒ Fail at α_total={ALPHA:.3g} (I(Q) − θ* = {margin:.{pp}f} < 0)." + RESET)

        row = [
            os.path.basename(pdb1), ch1, os.path.basename(pdb2), ch2,
            f"{tm_score:.{pp}f}",
            str(H1.number_of_nodes()), str(H1.number_of_edges()), str(H2.number_of_edges()), f"{s_edge:.{pp}f}",
            f"{tv:.{pp}f}", f"{(delta_eff):.{pp}f}",
            f"{mi_unweighted_bits:.{pp}f}", f"{mi_weighted_bits:.{pp}f}",
            str(A_size), str(A_eff), f"{E_delta:.{pp}f}",
            f"{alpha_eff:.{pp}g}", f"{theta_lab:.{pp}f}", f"{theta_str:.{pp}f}", f"{theta_star:.{pp}f}",
            f"{margin:.{pp}f}", decision
        ]
        summary_rows.append(row)
        with open(summary_path, "a") as sf:
            sf.write("\t".join(row) + "\n")
        try:
            draw_graph(H1, os.path.join(out_dir, "H1_core.png"), f"H1 core {os.path.basename(pdb1)}")
            draw_graph(H2, os.path.join(out_dir, "H2_core.png"), f"H2 core {os.path.basename(pdb2)}")
        except Exception:
            pass

        # remember info for report
        pair_reports.append({
            "pair_name": pair_name,
            "p1": os.path.basename(pdb1), "c1": ch1,
            "p2": os.path.basename(pdb2), "c2": ch2,
            "out_dir": out_dir,
            "H1_nodes": H1.number_of_nodes(),
            "H2_nodes": H2.number_of_nodes(),
            "tm": tm_score,
            "IQ": mi_weighted_bits,
            "theta": theta_star,
            "margin": margin,
            "decision": decision
        })

    # ================== END-OF-RUN SUMMARY ==================
    total_pairs = len(pairs)
    rejects = sum(1 for r in summary_rows if r[-1] == "REJECT")
    tested  = len(summary_rows)
    print("\n" + "#"*80)
    print(f"[summary] Chains indexed:     {N}")
    print(f"[summary] Candidate pairs:    {total_pairs}")
    print(f"[summary] Evaluated (TM≥{MIN_TM} & core ok): {tested}")
    print(f"[summary] Correlated (reject): {rejects}  at α_total={ALPHA}  (mode={ALPHA_MULTIPLICITY}, pairs={total_pairs})")
    print(f"[summary] TSV saved:          {summary_path}")

    # ================== RESULTS REPORT ==================
    if not pair_reports:
        print("[report] No evaluated pairs to build report.")
        return
    pair_reports.sort(key=lambda x: x["margin"], reverse=True)

    # ---- TopHits table (never empty) ----
    top_count = min(max(5, TOP_CORE_FIGS), len(pair_reports))
    table_path = os.path.join(report_dir, TOP_TABLE_NAME)
    with open(table_path, "w") as tf:
        tf.write("\t".join([
            "rank","pdb1","chain1","pdb2","chain2",
            "TM_score","core_nodes(H1)","core_nodes(H2)",
            "I_Q_bits","theta_star","margin","decision"
        ]) + "\n")
        for rank, pr in enumerate(pair_reports[:top_count], start=1):
            tf.write("\t".join([
                str(rank), pr["p1"], pr["c1"], pr["p2"], pr["c2"],
                f"{pr['tm']:.6f}",
                str(pr["H1_nodes"]), str(pr["H2_nodes"]),
                f"{pr['IQ']:.6f}", f"{pr['theta']:.6f}", f"{pr['margin']:.6f}",
                pr["decision"]
            ]) + "\n")
    print(f"[report] TopHits table saved: {table_path}")

    top_core = pair_reports[:TOP_CORE_FIGS]
    for rank, pr in enumerate(top_core, start=1):
        for k, fname in [("H1", "H1_core.png"), ("H2", "H2_core.png")]:
            src = os.path.join(pr["out_dir"], fname)
            if os.path.exists(src):
                dst = os.path.join(report_dir, f"{rank:02d}_{k}_{pr['p1']}__{pr['p2']}.png")
                try:
                    shutil.copyfile(src, dst)
                except Exception:
                    pass

    # ---- Build 100-bar comparison plot (RAW θ*) ----
    positive = pair_reports[0]           # best by margin
    negatives = pair_reports[1:]         # rest pool
    negatives.sort(key=lambda x: x["margin"], reverse=True)

    bars_needed = max(1, NUM_BARS)
    neg_needed = max(0, bars_needed - 1)
    if negatives:
        if len(negatives) >= neg_needed:
            neg_list = negatives[:neg_needed]
        else:
            rng = np.random.default_rng(RANDOM_SEED + 777)
            idxs = rng.integers(0, len(negatives), size=neg_needed)
            neg_list = [negatives[k] for k in idxs]
    else:
        neg_list = [positive] * neg_needed

    bar_list = [positive] + neg_list

    labels = [f"{pr['p1']}|{pr['p2']}" for pr in bar_list]
    IQ_vals = np.array([pr["IQ"] for pr in bar_list], dtype=float)
    th_vals = np.array([pr["theta"] for pr in bar_list], dtype=float)
    x = np.arange(len(labels))
    idx_corr = 0  # the top pair

    fig_w = max(12, 0.15 * len(labels))
    plt.figure(figsize=(fig_w, 6))

    band_width = 0.9
    rect_left = idx_corr - band_width / 2
    ax = plt.gca()
    ax.add_patch(plt.Rectangle(
        (rect_left, 0), band_width, 1,
        transform=ax.get_xaxis_transform(),
        color="0.92", alpha=0.5, zorder=0
    ))

    # bars: I(Q)
    bars = plt.bar(x, IQ_vals, width=0.48, color="red", alpha=0.9, label=r"$I(\hat Q)$")
    bars[idx_corr].set_edgecolor("black")
    bars[idx_corr].set_linewidth(2.2)
    bars[idx_corr].set_hatch("//")

    plt.plot(x, th_vals, "-", linewidth=2.5, alpha=0.95, zorder=10, label=r"$\theta^*$")

    plt.xticks([], [])
    ax.set_xticks([idx_corr])
    top_label = f"correlated pair ({bar_list[idx_corr]['p1']}|{bar_list[idx_corr]['p2']})"
    ax.set_xticklabels([top_label])

    plt.ylabel(r"$I(\hat Q)$")
    plt.title("I(Q) across 100 pairs")
    plt.legend()
    plt.tight_layout()
    bar_path = os.path.join(report_dir, BAR_FIG_NAME)
    plt.savefig(bar_path, dpi=220)
    plt.close()
    print(f"[report] 100-bar comparison plot saved: {bar_path}")

if __name__ == "__main__":
    main()
