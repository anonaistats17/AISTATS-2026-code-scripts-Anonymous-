#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import os
import random
from collections import Counter, deque
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

# ====================== CONFIG ======================
SEED = 345
random.seed(SEED)

n = 18                  # desired seed size (>=2)
TRIALS = 5000           # number of connected candidate mappings to try
MAX_SAVED_MATCHES = 8   # cap number of candidate-graph PNGs to write

# Hypothesis-testing alpha (total, for JOINT test)
ALPHA_TOTAL = 0.05

# Layout seeds for consistent node placement
POS_SEED = 123
POS_CAND = 456

# Files
CONTENT = "cora.content"
CITES   = "cora.cites"
SEED_FILE = "seed_ids.txt"

# Output paths
SEED_IMG = "seed_graph.png"
CAND_PREFIX = "match_"

# Diversity + retries
MIN_CLASSES = 3           # minimum number of distinct classes required in any size-n subgraph
MAX_RETRIES = 200         # restarts when trying to build connected, diverse sets

# ---- ONE final I(Q)-bars vs θ* line plot ----
ALL_PLOT_PATH = "mi_all_trials.png"
ALL_PLOT_MAX_BARS = 20000
ALL_PLOT_FIGSIZE = (12, 5)  
# ====================================================


# ========== MI / mismatch utilities ==========

def log2_safe(x: float) -> float:
    return math.log(x, 2)


def mutual_information_from_counts(counts_xy: Counter, counts_x: Counter, counts_y: Counter, n_total: float) -> float:
    """Compute MI in bits from (possibly fractional) counts."""
    mi = 0.0
    for (a, b), c in counts_xy.items():
        if c <= 0:
            continue
        pxy = c / n_total
        px = counts_x[a] / n_total
        py = counts_y[b] / n_total
        if px <= 0 or py <= 0:
            continue
        mi += pxy * log2_safe(pxy / (px * py))
    return mi


def mi_structure_weighted(labels_s: List[int], labels_t: List[int], w: List[float]) -> float:
    """
    I(Q^) in bits using per-sample weights w_i in [0,1].
    We send leftover mass (1-w_i) to a ⊥ bucket so total mass per sample is 1.
    """
    BOT = ("BOT",)

    counts_xy = Counter()
    counts_x = Counter()
    counts_y = Counter()

    n_total = len(labels_s)
    for a, b, wi in zip(labels_s, labels_t, w):
        wi = max(0.0, min(1.0, wi))
        counts_xy[(a, b)] += wi
        counts_x[a] += wi
        counts_y[b] += wi
        rem = 1.0 - wi
        if rem > 0:
            counts_xy[(BOT, BOT)] += rem
            counts_x[BOT] += rem
            counts_y[BOT] += rem

    return mutual_information_from_counts(counts_xy, counts_x, counts_y, n_total)


def build_adjacency_matrix(G: nx.Graph, nodes_in_order: List) -> List[List[int]]:
    """0/1 adjacency in a fixed node order."""
    idx = {u: i for i, u in enumerate(nodes_in_order)}
    n_local = len(nodes_in_order)
    A = [[0] * n_local for _ in range(n_local)]
    for u, v in G.edges():
        if u in idx and v in idx:
            i, j = idx[u], idx[v]
            if i != j:
                A[i][j] = 1
                A[j][i] = 1
    return A


def edge_disagreement_stats(A: List[List[int]], B: List[List[int]]) -> Tuple[int, List[int]]:
    """
    Given adjacency matrices A,B (0/1), symmetric, zero diagonal, size n x n.
    Returns:
      m: number of mismatched undirected edges,
      err_row: per-node row-wise XOR counts (each disagreement hits two rows).
    """
    n_local = len(A)
    err_row = [0] * n_local
    for i in range(n_local):
        for j in range(n_local):
            if i == j:
                continue
            if A[i][j] != B[i][j]:
                err_row[i] += 1
    m = sum(err_row) // 2
    return m, err_row


# ======== Threshold components (labels + structure) ========

def theta_labels(alpha_eff: float, delta: float, n_local: int) -> float:
    """
    θ_lab(α_eff) = 4δ log2 n + 2δ log2(1/(2δ)) + log2(2/α_eff)/n
    (middle term is 0 when δ=0)
    """
    if n_local <= 1:
        return float("inf")
    term2 = 0.0 if delta <= 0 else 2.0 * delta * log2_safe(1.0 / (2.0 * delta))
    return 4.0 * delta * log2_safe(max(n_local, 2)) + term2 + (log2_safe(2.0 / alpha_eff) / max(n_local, 1))


def delta_of_theta(theta_bits: float, A_size: int) -> float:
    """
    δ(θ,|A|) surrogate (used only to define the invert; included here for completeness).
    (Not directly used; we invert algebraically in invert_for_theta_from_delta.)
    """
    if A_size <= 1:
        return 0.5
    L = math.log(A_size)                
    base = 5.0 - 2.0 * L
    rad = base * base + 8.0 * (L - (math.log(2.0)) * theta_bits)
    if rad < 0:
        return 0.0
    return 0.25 * (base + math.sqrt(rad))


def invert_for_theta_from_delta(delta_target: float, A_size: int) -> float:
    """
    Invert δ(θ,|A|) to get θ in bits given δ_target.
    ER-style scaling **/4** is preserved here.
    Algebra:
      Let L = ln|A|, base = (5 - 2L), X = 4δ - base.
      X^2 = base^2 + 8(L - (ln2) θ)  ⇒  θ = [ L - (X^2 - base^2)/8 ] / ln 2.
      Then divide by 4  (ER tweak).
    """
    if A_size <= 1:
        return 0.0
    L = math.log(A_size)
    base = 5.0 - 2.0 * L
    X = 4.0 * delta_target - base
    theta_bits = (L - (X * X - base * base) / 8.0) / (4*math.log(2.0))
    
    return max(theta_bits, 0.0)


def expected_delta_indep_structure(deg_seed: List[int], deg_cand: List[int], n_local: int) -> float:
    """
    E[δ | indep structure] using degrees under the bijection (seed[i] ↔ cand[i]).
    Same formula as in the protein script:
      Eδ = (1/(2n)) * Σ_i [ dG(i)/n + dH(π(i))/n - 2 dG(i)dH(π(i))/n^2 ].
    """
    if n_local <= 0:
        return 0.5
    s = 0.0
    for dG, dH in zip(deg_seed, deg_cand):
        s += (dG / n_local) + (dH / n_local) - 2.0 * (dG / n_local) * (dH / n_local)
    return (1.0 / (2.0 * n_local)) * s


def theta_structure(alpha_eff: float, A_size: int, E_delta: float, n_local: int) -> float:
    """
    θ_str(α_eff): choose δ_target = max(Eδ - ε, 0),
      where ε = sqrt( ln(2/α_eff) / (2 n^2) ),
    then invert δ_target -> θ with the ER “/4”.
    """
    if n_local <= 1:
        return float("inf")
    eps = math.sqrt((1.0 / (2.0 * (n_local ** 2))) * math.log(2.0 / alpha_eff))
    delta_target = max(min(E_delta - eps, 0.5), 0.0)
    return invert_for_theta_from_delta(delta_target, A_size)


# ========== Cora I/O ==========

def load_cora(content_path=CONTENT, cites_path=CITES):
    """
    Build the Cora citation graph and a label map:
    - Returns G (Graph), labels (node->class_id), class_to_id (name->id), id_to_class (id->name)
    """
    if not (os.path.exists(content_path) and os.path.exists(cites_path)):
        raise FileNotFoundError("Place cora.content and cora.cites next to this script.")

    G = nx.Graph()
    labels = {}
    class_to_id = {}

    with open(content_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            pid = parts[0]
            cls = parts[-1]
            if cls not in class_to_id:
                class_to_id[cls] = len(class_to_id)
            G.add_node(pid)
            labels[pid] = class_to_id[cls]

    with open(cites_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            a, b = line.strip().split()[:2]
            if a in G and b in G:
                G.add_edge(a, b)

    id_to_class = {v: k for k, v in class_to_id.items()}
    return G, labels, class_to_id, id_to_class


# ========== Connectivity + diversity helpers ==========

def distinct_classes(nodes: List[str], labels: Dict[str, int]) -> int:
    return len({labels[u] for u in nodes})


def bfs_grow_connected(G: nx.Graph, start, target_size: int) -> List:
    q = deque([start])
    seen = {start}
    order = [start]
    while q and len(order) < target_size:
        u = q.popleft()
        nbrs = list(G.neighbors(u))
        random.shuffle(nbrs)
        for v in nbrs:
            if v not in seen:
                seen.add(v)
                order.append(v)
                q.append(v)
                if len(order) >= target_size:
                    break
    return order


def grow_connected_diverse(
    G: nx.Graph,
    labels: Dict[str, int],
    start: str,
    target_size: int,
    min_classes: int,
) -> List[str]:
    """Greedy neighbors-only growth that maintains connectivity and prefers unseen classes."""
    if start not in G:
        return []

    picked = [start]
    picked_set = {start}
    frontier = set(G.neighbors(start))

    while len(picked) < target_size and frontier:
        seen_classes = {labels[u] for u in picked}
        new_cls_nodes = [u for u in frontier if labels[u] not in seen_classes]
        same_cls_nodes = [u for u in frontier if labels[u] in seen_classes]

        if new_cls_nodes:
            random.shuffle(new_cls_nodes)
            nxt = new_cls_nodes[0]
        else:
            random.shuffle(same_cls_nodes)
            nxt = same_cls_nodes[0] if same_cls_nodes else None

        if nxt is None:
            break

        picked.append(nxt)
        picked_set.add(nxt)

        for v in G.neighbors(nxt):
            if v not in picked_set:
                frontier.add(v)
        frontier.discard(nxt)
        frontier -= picked_set

    if len(picked) != target_size:
        return []

    if distinct_classes(picked, labels) >= min_classes:
        return picked
    return []


def read_seed_ids_from_file(path: str, all_nodes: set) -> List:
    ids, seen = [], set()
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            u = line.strip()
            if u and (u in all_nodes) and (u not in seen):
                ids.append(u); seen.add(u)
    if not ids:
        raise ValueError("seed_ids.txt is empty or has no valid Cora node IDs.")
    return ids


def largest_component_nodes(G: nx.Graph) -> List:
    comps = list(nx.connected_components(G))
    comps.sort(key=len, reverse=True)
    return list(comps[0])


def build_connected_seed(G: nx.Graph, n: int, seed_file: str, labels_big: Dict[str, int]) -> List[str]:
    """Build an ordered size-n seed, connected + diverse."""
    all_nodes = set(G.nodes())

    def try_starts(starts, comp_nodes):
        comp_sub = G.subgraph(comp_nodes).copy()
        for _ in range(MAX_RETRIES):
            start = random.choice(starts)
            if start not in comp_sub:
                continue
            picked = grow_connected_diverse(comp_sub, labels_big, start, n, MIN_CLASSES)
            if picked:
                return picked
        return []

    if os.path.exists(seed_file):
        base_ids = read_seed_ids_from_file(seed_file, all_nodes)
        start = max(base_ids, key=lambda u: G.degree(u))
        comp_nodes = set(nx.node_connected_component(G, start))
        starts = [u for u in base_ids if u in comp_nodes] or [start]
        picked = try_starts(starts, comp_nodes)
        if picked:
            return picked
        picked = try_starts(list(comp_nodes), comp_nodes)
        if picked:
            return picked

    comp_nodes = set(largest_component_nodes(G))
    comp_sub = G.subgraph(comp_nodes).copy()
    top_deg = sorted(comp_nodes, key=lambda u: comp_sub.degree(u), reverse=True)[:50]
    for s in top_deg:
        picked = grow_connected_diverse(comp_sub, labels_big, s, n, MIN_CLASSES)
        if picked:
            return picked

    for _ in range(MAX_RETRIES):
        s = random.choice(list(comp_nodes))
        picked = grow_connected_diverse(comp_sub, labels_big, s, n, MIN_CLASSES)
        if picked:
            return picked

    raise RuntimeError(f"Could not build a connected, {n}-node seed with ≥{MIN_CLASSES} classes.")


def sample_connected_subset(G: nx.Graph, n: int, labels_big: Dict[str, int], min_classes: int, max_tries: int = MAX_RETRIES) -> List[str]:
    """Sample a CONNECTED, size-n node set (neighbors-only) with ≥min_classes distinct labels."""
    comp = largest_component_nodes(G)
    comp_set = set(comp)
    comp_sub = G.subgraph(comp_set).copy()

    top_deg = sorted(comp, key=lambda u: comp_sub.degree(u), reverse=True)[:50]
    random.shuffle(top_deg)
    tries = 0

    for s in top_deg:
        tries += 1
        picked = grow_connected_diverse(comp_sub, labels_big, s, n, min_classes)
        if picked:
            return picked
        if tries >= max_tries // 2:
            break

    for _ in range(max_tries - tries):
        s = random.choice(comp)
        picked = grow_connected_diverse(comp_sub, labels_big, s, n, min_classes)
        if picked:
            return picked

    return []


# ========== Drawing (Cora class names & legend) ==========

def node_colors_from_labels(G: nx.Graph, label_ids: Dict[str, int]) -> List[str]:
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#17becf",
    ]
    return [palette[label_ids[u] % len(palette)] for u in G.nodes()]


def make_legend_handles_from_present_classes(G: nx.Graph, label_ids: Dict[str, int], id_to_class: Dict[int, str]) -> List[mpatches.Patch]:
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#17becf"
    ]
    present = sorted({label_ids[u] for u in G.nodes()})
    return [mpatches.Patch(color=palette[c % len(palette)], label=id_to_class[c]) for c in present]


def draw_and_save(G: nx.Graph, path: str, label_ids: Dict[str, int], id_to_name: Dict[int, str], pos_seed=None, title: str = None):
    labels_text = {u: f"{u} | {id_to_name[label_ids[u]]}" for u in G.nodes()}
    colors = node_colors_from_labels(G, label_ids)

    plt.figure(figsize=(7.6, 6.4))
    pos = nx.spring_layout(G, seed=pos_seed if pos_seed is not None else None)

    nx.draw_networkx_nodes(G, pos, node_size=520, node_color=colors, edgecolors="#263238", linewidths=1.1)
    nx.draw_networkx_edges(G, pos, width=1.1, alpha=0.85)
    nx.draw_networkx_labels(G, pos, labels=labels_text, font_size=7)

    if title:
        plt.title(title, fontsize=12)

    handles = make_legend_handles_from_present_classes(G, label_ids, id_to_name)
    plt.legend(handles=handles, bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, fontsize=8)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


# ---- Combined I(Q) bars + θ* line ----

def draw_all_trials_bars_with_theta(IQ_series: List[float], theta_series: List[float], out_path: str,
                                    max_bars: int = ALL_PLOT_MAX_BARS, figsize=(12, 5)):
    """
    One plot:
      - bars for I(Q) across trials (x-axis = checked-candidate index 1..M),
      - RAW (unsmoothed) line for θ* across the same x-axis.
    If there are too many points, auto-decimate uniformly for visibility.
    """
    if not IQ_series:
        return

    M = len(IQ_series)
    stride = max(1, (M + max_bars - 1) // max_bars)  # ceil(M / max_bars)
    idx = list(range(1, M + 1, stride))
    IQs = [IQ_series[i - 1] for i in idx]
    THs = [theta_series[i - 1] for i in idx]

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(idx, IQs, width=0.8 * stride, align="center", label="I(Q)")
    ax.plot(idx, THs, linewidth=2.2, label=r"$\theta^*$")  # RAW line, no smoothing

    ax.set_xlim(0, M + 1)
    ymax = max(max(IQs), max(THs), 1e-9) * 1.15 + 1e-9
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Checked candidate index (trial order)")
    ax.set_ylabel("Mutual information (bits) / threshold")
    title_note = "" if stride == 1 else f" (plotted every {stride}-th)"
    ax.set_title(f"I(Q) vs raw $\\theta^*$ across trials{title_note}")
    ax.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ============================= MAIN =============================

def main():
    # Load Cora
    G_big, labels_big, class_map, id_to_class = load_cora()
    print(f"Cora loaded: |V|={G_big.number_of_nodes()}, |E|={G_big.number_of_edges()}, classes={len(class_map)}")

    # Build a CONNECTED, DIVERSE seed of size n (neighbors-only growth/repair)
    seed_nodes = build_connected_seed(G_big, n, SEED_FILE, labels_big)
    Gs = G_big.subgraph(seed_nodes).copy()
    assert nx.is_connected(Gs), "Seed is not connected (unexpected)."
    print(f"Seed classes: {distinct_classes(seed_nodes, labels_big)} (min required: {MIN_CLASSES})")

    # Seed labels from Cora (real classes) & save visualization
    labels_s = {u: labels_big[u] for u in Gs.nodes()}
    draw_and_save(Gs, SEED_IMG, labels_s, id_to_class, pos_seed=POS_SEED,
                  title=f"Cora seed (connected, diverse, |S|={n})")

    # Prepare seed adjacency & label vector
    seed_nodes_order = seed_nodes
    A_seed = build_adjacency_matrix(Gs, seed_nodes_order)
    seed_label_list = [labels_s[u] for u in seed_nodes_order]
    deg_seed = [Gs.degree(u) for u in seed_nodes_order]

    matches_saved = 0
    print(f"Running {TRIALS} CONNECTED, DIVERSE mappings (neighbors-only) of size {n} in Cora...")

    # ---- α per-component ----
    alpha_eff = ALPHA_TOTAL / 2.0

    # ---- trackers ----
    closest_abs = float("inf"); closest_rec = None
    best_pos = float("-inf");   best_pos_rec = None
    worst_neg = float("inf");   worst_neg_rec = None

    # ---- collect for the ONE combined plot ----
    IQ_series: List[float] = []
    TH_series: List[float] = []

    checked = 0 

    for t in range(1, TRIALS + 1):
        cand_nodes = sample_connected_subset(G_big, n, labels_big, MIN_CLASSES)
        if not cand_nodes:
            continue

        checked += 1
        random.shuffle(cand_nodes)

        H_ind = G_big.subgraph(cand_nodes).copy()
        assert nx.is_connected(H_ind), "Sampled candidate is not connected (unexpected)."

        A_cand = build_adjacency_matrix(H_ind, cand_nodes)
        deg_cand = [H_ind.degree(v) for v in cand_nodes]

        # Edge mismatches / delta
        m, err_row = edge_disagreement_stats(A_seed, A_cand)
        delta = m / (n * n)

        w = [max(0.0, min(1.0, 1.0 - er / n)) for er in err_row]

        cand_label_list = [labels_big[v] for v in cand_nodes]

        I_Q = mi_structure_weighted(seed_label_list, cand_label_list, w)

        A_size = len(set(seed_label_list) | set(cand_label_list))

        E_delta = expected_delta_indep_structure(deg_seed, deg_cand, n)

        # Component thresholds
        theta_lab = theta_labels(alpha_eff, delta, n)
        theta_str = theta_structure(alpha_eff, A_size, E_delta, n)   # includes the ER "/4"
        theta_star = max(theta_lab, theta_str)

        margin = I_Q - theta_star

        # Save for combined plot
        IQ_series.append(I_Q)
        TH_series.append(theta_star)

        base = f"[trial {t:03d}] |S|={n}  δ={delta:.4f}  I(Q)={I_Q:.4f}  θ*={theta_star:.4f}  Δ={margin:+.4f}  classes={distinct_classes(cand_nodes, labels_big)}  "
        if margin > 0:
            print("\033[91m" + base + f"⇒ Reject at α_total={ALPHA_TOTAL:g}" + "\033[0m")
            if matches_saved < MAX_SAVED_MATCHES:
                cand_labels_map = {v: labels_big[v] for v in H_ind.nodes()}
                out_path = f"{CAND_PREFIX}{matches_saved+1:02d}.png"
                draw_and_save(
                    H_ind,
                    out_path,
                    cand_labels_map,
                    id_to_class,
                    pos_seed=POS_CAND,
                    title=f"Match {matches_saved+1}: I(Q)={I_Q:.3f} > θ*={theta_star:.3f} (Δ={margin:+.3f})"
                )
                matches_saved += 1
        else:
            print("\033[92m" + base + f"⇒ Fail at α_total={ALPHA_TOTAL:g}" + "\033[0m")

        if abs(margin) < closest_abs:
            closest_abs = abs(margin); closest_rec = (t, margin, delta, I_Q, theta_star)
        if margin > 0 and margin > best_pos:
            best_pos = margin; best_pos_rec = (t, margin, delta, I_Q, theta_star)
        if (worst_neg_rec is None) or (margin < worst_neg):
            worst_neg = margin; worst_neg_rec = (t, margin, delta, I_Q, theta_star)

    
    draw_all_trials_bars_with_theta(IQ_series, TH_series, ALL_PLOT_PATH,
                                    max_bars=ALL_PLOT_MAX_BARS, figsize=ALL_PLOT_FIGSIZE)

    # ---- summary ----
    print("\n--- Δ tracking summary ---")
    if closest_rec:
        t, mrg, dlt, IQ, th = closest_rec
        print(f"Closest to threshold: trial {t:03d} | Δ={mrg:+.6f} | δ={dlt:.6f} | I(Q)={IQ:.6f} | θ*={th:.6f}")
    else:
        print("Closest to threshold: (none)")

    if best_pos_rec:
        t, mrg, dlt, IQ, th = best_pos_rec
        print(f"Best positive (I(Q) > θ*): trial {t:03d} | Δ={mrg:+.6f} | δ={dlt:.6f} | I(Q)={IQ:.6f} | θ*={th:.6f}")
    else:
        print("Best positive (I(Q) > θ*): (none)")

    if worst_neg_rec:
        t, mrg, dlt, IQ, th = worst_neg_rec
        print(f"Most negative (I(Q) < θ*): trial {t:03d} | Δ={mrg:+.6f} | δ={dlt:.6f} | I(Q)={IQ:.6f} | θ*={th:.6f}")
    else:
        print("Most negative (I(Q) < θ*): (none)")

    print(f"\nChecked {len(IQ_series)} candidate mappings (connected & diverse).")
    print(f"Saved {matches_saved} candidate match image(s) (prefix: {CAND_PREFIX}*.png).")
    if IQ_series:
        print(f"Saved combined I(Q)-bars vs RAW θ* line to '{ALL_PLOT_PATH}'.")
    else:
        print("No candidates plotted (IQ_series empty).")


if __name__ == "__main__":
    main()
