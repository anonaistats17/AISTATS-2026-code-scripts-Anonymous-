#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import string
from typing import Tuple, List, Optional, Dict

import numpy as np
import matplotlib.pyplot as plt

# ============================ RNG & helpers ============================

def _rng(seed: Optional[int] = None) -> np.random.Generator:
    return np.random.default_rng(seed)

def _upper_tri_mask(n: int) -> np.ndarray:
    return np.triu(np.ones((n, n), dtype=bool), k=1)

# ===================== Mutual information (base-2) =====================

def mutual_information_from_table(P: np.ndarray) -> float:
    """MI(P) = sum_{i,j} P[i,j] log2( P[i,j] / (P_i * P_j) )."""
    P = np.asarray(P, dtype=float)
    row = P.sum(axis=1, keepdims=True)
    col = P.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = row @ col
        ratio = np.where(P > 0, P / denom, 1.0)
        out = np.sum(P * np.log2(ratio))
    return float(out)

# =================== Empirical P, Q, w, and M (mismatches) ===================

def empirical_P(L1: np.ndarray, L2: np.ndarray, K: int) -> np.ndarray:
    n = L1.size
    idx = L1 * K + L2
    counts = np.bincount(idx, minlength=K * K).reshape(K, K)
    return counts / n

def empirical_Q(L1: np.ndarray, L2: np.ndarray, w: np.ndarray, K: int) -> np.ndarray:
    n = L1.size
    Q = np.zeros((K + 1, K + 1), dtype=float)
    np.add.at(Q, (L1, L2), w)
    Q[K, K] += float(np.sum(1.0 - w))
    Q /= n
    return Q

def structural_weights_w(A1: np.ndarray, A2: np.ndarray) -> np.ndarray:
    """
    Node-wise structural agreement weights
    """
    n = A1.shape[0]
    diff = np.logical_xor(A1, A2)
    mism = diff.sum(axis=1, dtype=np.int64)
    return 1.0 - mism / n

def mismatches_from_weights(w: np.ndarray) -> float:
    """
    Total number of node-mismatches
    """
    return float(np.sum(1.0 - w))

# ============ ER generation & correlated copy (structure/labels) ============

def er_graph_with_labels(n: int, p: float, K: int, seed: Optional[int] = None
                         ) -> Tuple[np.ndarray, np.ndarray]:
    rng = _rng(seed)
    mask = _upper_tri_mask(n)
    U = rng.random((n, n)) < p
    U &= mask
    A = U | U.T
    L = rng.integers(0, K, size=n, dtype=np.int16)
    return A, L

def correlated_copy(A_ref: np.ndarray,
                    L_ref: np.ndarray,
                    p_resample: float,
                    rho_str: float,
                    rho_lab: float,
                    K: int,
                    seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Copy each upper-tri entry with prob rho_str, else resample Bernoulli(p_resample).
    Copy label with prob rho_lab, else resample U{0..K-1}.
    """
    n = A_ref.shape[0]
    rng = _rng(seed)
    mask = _upper_tri_mask(n)

    U_ref = np.where(mask, A_ref, False)
    copy_mask = (rng.random((n, n)) < rho_str) & mask
    resample_mask = (~copy_mask) & mask

    U_new = np.zeros((n, n), dtype=bool)
    U_new[copy_mask] = U_ref[copy_mask]
    if resample_mask.any():
        U_new[resample_mask] = rng.random(resample_mask.sum()) < p_resample
    A2 = U_new | U_new.T

    L2 = L_ref.copy()
    flip = rng.random(n) >= rho_lab
    if flip.any():
        L2[flip] = rng.integers(0, K, size=flip.sum(), dtype=np.int16)
    return A2, L2

# ============================ Pair metrics ============================

def pair_metrics(A1: np.ndarray,
                 L1: np.ndarray,
                 A2: np.ndarray,
                 L2: np.ndarray,
                 K: int) -> Dict[str, float]:
    """
    Returns:
      M     : total mismatches 
      I_Q   : mutual information of hat Q (bits)
    """
    w = structural_weights_w(A1, A2)
    P = empirical_P(L1, L2, K)
    Q = empirical_Q(L1, L2, w, K)
    M = mismatches_from_weights(w)
    I_Q = mutual_information_from_table(Q)
    return {"M": float(M), "I_Q": float(I_Q)}

# ============== Structure-null expectation and inversion helpers ==============

def expected_delta_indep_structure(A1: np.ndarray, A2: np.ndarray) -> float:
    """
    Expected mismatch rate under independent structure null
    """
    n = A1.shape[0]
    
    tri1 = np.triu(A1, 1)
    tri2 = np.triu(A2, 1)
    p1 = float(tri1.sum()) / (n * (n - 1) / 2.0)
    p2 = float(tri2.sum()) / (n * (n - 1) / 2.0)

    # expected mismatches and corresponding δ
    E_M = (n - 1) * (p1 + p2 - 2.0 * p1 * p2)
    E_delta = E_M / (2.0 * n)
    return E_delta


def expected_M_indep_structure(A1: np.ndarray, A2: np.ndarray) -> float:
    """
    Expected number of mismatches under independent structure null
    """
    n = A1.shape[0]
    return 2.0 * n * expected_delta_indep_structure(A1, A2)

def invert_delta_to_theta_str(delta_target: float, K: int) -> float:
    """
    Invert quadratic surrogate δ(θ,|A|) to get θ(δ).
    """
    delta = float(np.clip(delta_target, 0.0, 0.5 - 1e-12))
    c = 5.0 - 2.0 * float(np.log(K))
    num = float(np.log(K)) - (((4.0 * delta - c) ** 2 - c ** 2) / 8.0)
    theta_bits = num / float(4*np.log(2.0))
    return max(0.0, theta_bits)

# ==================== Exact thresholds ====================

def theta_str_bound(A1: np.ndarray, A2: np.ndarray, K: int, n: int, alpha_half: float) -> float:
    """
    Theorem 1 (structure null), solve for θ via inversion.
    """
    Edelta = expected_delta_indep_structure(A1, A2)
    t = math.sqrt(math.log(2.0 / alpha_half) / (2.0 * (n ** 2)))
    delta_target = max(0.0, Edelta - t)

    return invert_delta_to_theta_str(delta_target, K)

def theta_lab_bound_from_M(M_obs: float, n: int, alpha_half: float) -> float:
    """
    Theorem 2 (label null), θ_lab = 4δ log2 n + 2δ log2(1/(2δ)) + log2(2/α)/n.
    """
    
    d = max(0.0, float(M_obs) / (2.0 * n))
    term1 = 4.0 * d * math.log2(max(n, 2))
    term2 = 0.0 if d <= 0.0 else 2.0 * d * math.log2(1.0 / (2.0 * d))
    term3 = math.log2(2.0 / alpha_half) / max(n, 1)
    return term1 + term2 + term3

# ================= Build graphs (12 ERs w/ per-graph p_g) =================

def build_graphs_with_per_graph_p_and_one_correlated_pair(
    num_graphs: int = 12,
    n: int = 2000,
    p_base: float = 0.05,
    p_jitter: float = 0.02,
    K: int = 26,
    seed: int = 123,
    correlated_pair: Tuple[int, int] = (4, 9),
    rho_str: float = 0.7,
    rho_lab: float = 0.7,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
    
    rng = _rng(seed)
    low = max(1e-4, p_base - p_jitter)
    high = min(0.5, p_base + p_jitter)
    p_list = rng.uniform(low, high, size=num_graphs)

    As: List[np.ndarray] = []
    Ls: List[np.ndarray] = []
    for g in range(num_graphs):
        A, L = er_graph_with_labels(n=n, p=p_list[g], K=K, seed=seed + g)
        As.append(A); Ls.append(L)

    i, j = correlated_pair
    As[j], Ls[j] = correlated_copy(
        As[i], Ls[i], p_resample=float(p_list[j]),
        rho_str=rho_str, rho_lab=rho_lab, K=K, seed=seed + 999
    )
    return As, Ls, p_list

# ===================== Run metrics + joint threshold =====================

def run_pairwise_metrics(
    num_graphs: int = 12,
    n: int = 2000,
    p_base: float = 0.05,
    p_jitter: float = 0.02,
    K: int = 26,
    seed: int = 123,
    correlated_pair: Tuple[int, int] = (4, 9),
    rho_str: float = 0.7,
    rho_lab: float = 0.7,
    alpha_total: float = 0.05,
    return_graphs: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Compute I(Q), M for all pairs and thresholds:
      θ_lab(α/2),
      θ_str(α/2),
      θ_joint = max(θ_lab, θ_str) 
    """
    As, Ls, p_list = build_graphs_with_per_graph_p_and_one_correlated_pair(
        num_graphs=num_graphs, n=n, p_base=p_base, p_jitter=p_jitter, K=K, seed=seed,
        correlated_pair=correlated_pair, rho_str=rho_str, rho_lab=rho_lab
    )

    labels: List[str] = []
    Ms: List[float] = []
    I_Qs: List[float] = []
    theta_lab_list: List[float] = []
    theta_str_list: List[float] = []
    theta_joint_list: List[float] = []

    alpha_half = alpha_total / 2.0

    for i in range(num_graphs):
        for j in range(i + 1, num_graphs):
            m = pair_metrics(As[i], Ls[i], As[j], Ls[j], K)
            labels.append(f"({i},{j})")
            Ms.append(m["M"])
            I_Qs.append(m["I_Q"])

            th_lab = theta_lab_bound_from_M(m["M"], n=n, alpha_half=alpha_half)
            th_str = theta_str_bound(As[i], As[j], K=K, n=n, alpha_half=alpha_half)
            theta_lab_list.append(th_lab)
            theta_str_list.append(th_str)

            th_joint = max(th_lab, th_str)  # EXACT joint threshold
            theta_joint_list.append(th_joint)

    out = {
        "pairs": np.array(labels, dtype=object),
        "M": np.array(Ms, dtype=float),
        "I_Q": np.array(I_Qs, dtype=float),
        "theta_lab": np.array(theta_lab_list, dtype=float),
        "theta_str": np.array(theta_str_list, dtype=float),
        "theta_joint": np.array(theta_joint_list, dtype=float),
        "p_list": np.array(p_list, dtype=float),
        "correlated_pair": np.array(correlated_pair, dtype=int),
        "n": np.array(n, dtype=int),
        "K": np.array(K, dtype=int),
        "alpha_total": np.array(alpha_total, dtype=float),
    }
    if return_graphs:
        out["As"] = np.array(As, dtype=object)
        out["Ls"] = np.array(Ls, dtype=object)
    return out

# ===================== Plot: I(Q) + exact θ_joint line =====================

def plot_IQ_with_exact_theta(
    res: Dict[str, np.ndarray],
    title: str = "",
    figsize: Tuple[int, int] = (20, 8),
) -> None:
    
    pairs = res["pairs"]
    I_Q = res["I_Q"]
    theta_line = res["theta_joint"]
    i_corr, j_corr = map(int, res["correlated_pair"])

    x = np.arange(len(pairs))

    # find correlated index
    idx_corr = None
    for k, s in enumerate(pairs):
        if s == f"({i_corr},{j_corr})" or s == f"({j_corr},{i_corr})":
            idx_corr = k
            break
    if idx_corr is None:
        raise RuntimeError("Correlated pair not found among pairs.")

    fig, ax = plt.subplots(figsize=figsize)

    # shaded band on correlated pair
    band_width = 0.9
    rect_left = idx_corr - band_width / 2
    ax.add_patch(plt.Rectangle(
        (rect_left, 0), band_width, 1,
        transform=ax.get_xaxis_transform(),
        color="0.92", alpha=0.5, zorder=0
    ))

    # bars
    bars = plt.bar(x, I_Q, width=0.48, color="red", alpha=0.9, label=r"$I(\hat Q)$")
    bars[idx_corr].set_edgecolor("black")
    bars[idx_corr].set_linewidth(2.2)
    bars[idx_corr].set_hatch("//")

    
    def _smooth_series(y: np.ndarray, window: int = 31) -> np.ndarray:
        window = max(1, window | 1)           
        pad = window // 2
        ypad = np.pad(y, (pad, pad), mode="edge")
        kernel = np.ones(window) / window
        return np.convolve(ypad, kernel, mode="valid")

    x_dense = np.linspace(x.min(), x.max(), 2000)
    theta_dense = np.interp(x_dense, x, theta_line)  # linear interp
    theta_smooth = _smooth_series(theta_dense, window=31)

    plt.plot(
        x_dense[:theta_smooth.size], theta_smooth, "-",
        linewidth=3.0, alpha=0.95, zorder=10,
        label=r"${\theta}*$ "
    )
    # ---------------------------------------------------------------------

    # ticks
    plt.xticks([], [])
    plt.gca().set_xticks([idx_corr])
    plt.gca().set_xticklabels([f"correlated pair ({i_corr},{j_corr})"])

    plt.ylabel(r"$I(\hat Q)$")
    if not title:
        title = r"I(Q) across pairs with $\tilde{\theta}$ (tempered joint threshold)"
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()



# ===================== Alphabet label utils & viz =====================

def labels_to_alphabet(L: np.ndarray) -> np.ndarray:
    """Map integer labels to 'A'..'Z' (recycle with suffix if K>26)."""
    alphabet = list(string.ascii_uppercase)
    out = []
    for v in L:
        v = int(v)
        if v < 26:
            out.append(alphabet[v])
        else:
            out.append(alphabet[v % 26] + str(v // 26))
    return np.array(out, dtype=object)

def plot_correlated_pair_sample(
    As: List[np.ndarray],
    Ls: List[np.ndarray],
    correlated_pair: Tuple[int, int],
    sample_size: int = 100,
    seed: int = 7,
    title: Optional[str] = None,
) -> None:
    """
    Visualize a 100-node induced subgraph of the correlated pair, A–Z labels.
    """
    i, j = correlated_pair
    A1, A2 = As[i], As[j]
    L1, L2 = Ls[i], Ls[j]
    n = A1.shape[0]
    rng = _rng(seed)

    idx = np.sort(rng.choice(n, size=min(sample_size, n), replace=False))
    A1s = A1[np.ix_(idx, idx)]
    A2s = A2[np.ix_(idx, idx)]
    L1s = labels_to_alphabet(L1[idx])
    L2s = labels_to_alphabet(L2[idx])

    rng2 = _rng(42)
    pos = rng2.normal(0, 1, size=(idx.size, 2))

    def relax(A, pos, steps=150, eta=0.005):
        nloc = A.shape[0]
        for _ in range(steps):
            disp = np.zeros_like(pos)
            
            for u in range(nloc):
                delta = pos[u] - pos
                d2 = np.sum(delta * delta, axis=1) + 1e-6
                disp[u] += np.sum(delta / d2[:, None], axis=0)
            
            edges = np.transpose(np.triu(A, 1).nonzero())
            for (u, v) in edges:
                delta = pos[u] - pos[v]
                disp[u] -= delta
                disp[v] += delta
            pos += eta * disp
        return pos

    pos = relax(A1s.astype(int), pos.copy(), steps=150, eta=0.005)
    pos2 = pos.copy()

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    cmap = plt.get_cmap('tab20')

    def draw(ax, A, L_alpha, title_str):
        ax.set_aspect('equal')
        edges = np.transpose(np.triu(A, 1).nonzero())
        for (u, v) in edges:
            ax.plot([pos2[u, 0], pos2[v, 0]],
                    [pos2[u, 1], pos2[v, 1]],
                    lw=0.5, alpha=0.35, color="gray")
        colors = [cmap(hash(lbl) % 20) for lbl in L_alpha]
        ax.scatter(pos2[:, 0], pos2[:, 1],
                   c=colors, s=90, edgecolors='k', linewidths=0.5, alpha=0.95)
        for k, txt in enumerate(L_alpha):
            ax.text(pos2[k, 0], pos2[k, 1], txt,
                    fontsize=7.5, ha='center', va='center', color="white")
        ax.set_title(title_str); ax.axis('off')

    draw(axes[0], A1s, L1s, f"G[{i}] sample (|V|={len(idx)})")
    draw(axes[1], A2s, L2s, f"G[{j}] sample (|V|={len(idx)})")
    if title: fig.suptitle(title)
    plt.tight_layout(); plt.show()

# ============================= Demo =============================

def demo():
    num_graphs = 12
    n = 2000
    p_base = 0.04
    p_jitter = 0.02
    K = 26  # A..Z
    seed = 123
    rho_str = 0.7
    rho_lab = 0.7
    correlated_pair = (4, 9)
    alpha_total = 0.05

    res = run_pairwise_metrics(
        num_graphs=num_graphs, n=n, p_base=p_base, p_jitter=p_jitter, K=K, seed=seed,
        correlated_pair=correlated_pair, rho_str=rho_str, rho_lab=rho_lab,
        alpha_total=alpha_total, return_graphs=True,
    )

    p_min, p_max = float(res["p_list"].min()), float(res["p_list"].max())
    title = (
        rf"12 graphs (66 pairs): n={n}, |A|={K}, "
        rf"$\rho_{{\mathrm{{str}}}}={rho_str}$, "
        rf"$\rho_{{\mathrm{{lab}}}}={rho_lab}$, "
        rf"correlated={correlated_pair}, "
        rf"$p_G\in[{p_min:.3f},{p_max:.3f}]$ "
    )
    plot_IQ_with_exact_theta(res, title=title)

    # 100-node visualization of the correlated pair
    As: List[np.ndarray] = list(res["As"])
    Ls: List[np.ndarray] = list(res["Ls"])
    plot_correlated_pair_sample(
        As, Ls, correlated_pair=correlated_pair, sample_size=100, seed=7,
        title="Correlated pair: 100-node induced subgraphs"
    )

if __name__ == "__main__":
    demo()
