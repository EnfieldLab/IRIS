"""QThread-Safe Single-Cell Clustering Engine.

- Builds exact and IVF k-NN graphs in pure float64 NumPy/SciPy without external JIT or
  subprocess pooling.
- Runs thread-safe Leiden (``leidenalg.find_partition`` with explicit ``seed`` and
  ``n_iterations=-1``), PhenoGraph, and MiniBatchKMeans safely inside small worker stacks.
"""
from __future__ import annotations

from typing import Optional, Tuple

import igraph as ig
import numpy as np
import scipy.sparse as sp


def _sanitize_feature_matrix(
    X: np.ndarray,
    *,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Convert *X* to a finite contiguous 2D array of *dtype*."""
    arr = np.asarray(X, dtype=dtype)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}.")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=dtype)


def _merge_d2_hits(
    best_pos: np.ndarray,
    best_d2: np.ndarray,
    d2_sec: np.ndarray,
    col_offset: int,
    k: int,
    *,
    col_map: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge sorted top-*k* candidates with any entries in *d2_sec* strictly below threshold."""
    bs, n_sec = d2_sec.shape
    thresh = best_d2[:, -1:]
    flat_hits = np.flatnonzero(d2_sec < thresh)
    if flat_hits.size == 0:
        return best_pos, best_d2

    rr = flat_hits // n_sec
    local_cc = flat_hits % n_sec
    cc = col_map[local_cc] if col_map is not None else (local_cc + col_offset)
    hit_vals = d2_sec.ravel()[flat_hits]
    hit_counts = np.bincount(rr, minlength=bs)
    max_hits = int(hit_counts.max())

    comb_d2 = np.full((bs, k + max_hits), np.inf, dtype=np.float64)
    comb_pos = np.zeros((bs, k + max_hits), dtype=np.int32)
    comb_d2[:, :k] = best_d2
    comb_pos[:, :k] = best_pos

    row_starts = np.zeros(bs, dtype=np.int64)
    if bs > 1:
        np.cumsum(hit_counts[:-1], out=row_starts[1:])
    hit_col = k + (np.arange(rr.size) - row_starts[rr])
    comb_d2[rr, hit_col] = hit_vals
    comb_pos[rr, hit_col] = cc

    part = np.argpartition(comb_d2, kth=k - 1, axis=1)[:, :k]
    cd2 = np.take_along_axis(comb_d2, part, axis=1)
    ord_k = np.argsort(cd2, axis=1, kind="stable")
    return (
        np.take_along_axis(np.take_along_axis(comb_pos, part, axis=1), ord_k, axis=1).astype(
            np.int32
        ),
        np.take_along_axis(cd2, ord_k, axis=1),
    )


def _select_topk_from_d2(
    d2: np.ndarray,
    k: int,
    init_cols: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted ``(col_indices, squared_distances)`` for the smallest *k* per row."""
    _, n_cols = d2.shape
    if n_cols <= max(init_cols, k + 1):
        part = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        pd2 = np.take_along_axis(d2, part, axis=1)
        ord_k = np.argsort(pd2, axis=1, kind="stable")
        return (
            np.take_along_axis(part, ord_k, axis=1).astype(np.int32),
            np.take_along_axis(pd2, ord_k, axis=1),
        )

    m0 = min(n_cols, max(init_cols, 4 * k))
    d2_0 = np.ascontiguousarray(d2[:, :m0])
    p0 = np.argpartition(d2_0, kth=k - 1, axis=1)[:, :k]
    pd2_0 = np.take_along_axis(d2_0, p0, axis=1)
    ord0 = np.argsort(pd2_0, axis=1, kind="stable")
    p0 = np.take_along_axis(p0, ord0, axis=1).astype(np.int32)
    pd2_0 = np.take_along_axis(pd2_0, ord0, axis=1)
    return _merge_d2_hits(p0, pd2_0, np.ascontiguousarray(d2[:, m0:]), m0, k)


def _build_augmented_distance_matrices(
    X_work: np.ndarray,
    norms: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build float64 ``(Q_aug, DB_aug)`` packing ``||q||^2 + ||x||^2 - 2(q . x)`` into DGEMM."""
    n_cells, n_dims = X_work.shape
    Q_aug = np.empty((n_cells, n_dims + 2), dtype=np.float64)
    Q_aug[:, :n_dims] = -2.0 * X_work
    Q_aug[:, n_dims] = norms
    Q_aug[:, n_dims + 1] = 1.0

    DB_aug = np.empty((n_cells, n_dims + 2), dtype=np.float64)
    DB_aug[:, :n_dims] = X_work
    DB_aug[:, n_dims] = 1.0
    DB_aug[:, n_dims + 1] = norms
    return Q_aug, DB_aug


def _exact_knn_numpy(
    X_work: np.ndarray,
    k: int,
    *,
    norms: Optional[np.ndarray] = None,
    chunk: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact chunked float64 squared Euclidean kNN before float32 sqrt."""
    X_f64 = _sanitize_feature_matrix(X_work, dtype=np.float64)
    n_cells, _ = X_f64.shape
    k = min(int(k), max(0, n_cells - 1))
    if n_cells <= 1 or k <= 0:
        return np.empty((n_cells, 0), dtype=np.int32), np.empty((n_cells, 0), dtype=np.float32)

    norms_f64 = (
        np.asarray(norms, dtype=np.float64)
        if norms is not None
        else np.sum(X_f64 * X_f64, axis=1, dtype=np.float64)
    )
    Q_aug, DB_aug = _build_augmented_distance_matrices(X_f64, norms_f64)
    DB_T = np.ascontiguousarray(DB_aug.T)

    nbr_idx = np.empty((n_cells, k), dtype=np.int32)
    nbr_dist = np.empty((n_cells, k), dtype=np.float32)
    step = max(1, int(chunk))
    for start in range(0, n_cells, step):
        end = min(start + step, n_cells)
        bs = end - start
        d2 = Q_aug[start:end] @ DB_T
        row_ids = np.arange(bs)
        d2[row_ids, start + row_ids] = np.inf
        chosen_idx, chosen_d2 = _select_topk_from_d2(d2, k, init_cols=max(512, 8 * k))
        nbr_idx[start:end] = chosen_idx
        nbr_dist[start:end] = np.sqrt(np.maximum(chosen_d2, 0.0)).astype(np.float32)
    return nbr_idx, nbr_dist


def _kmeans_ivf_centroids(
    X_work: np.ndarray,
    norms: np.ndarray,
    n_centroids: int,
    rng: np.random.Generator,
    n_iters: int = 10,
) -> np.ndarray:
    """Train *n_centroids* float64 IVF Voronoi centroids on a deterministic subsample."""
    n_cells, n_dims = X_work.shape
    n_sub = min(n_cells, max(n_centroids * 32, 16384))
    sub_idx = (
        rng.choice(n_cells, size=n_sub, replace=False)
        if n_sub < n_cells
        else np.arange(n_cells)
    )
    X_sub = np.ascontiguousarray(X_work[sub_idx], dtype=np.float64)
    sub_norms = np.asarray(norms[sub_idx], dtype=np.float64)

    seed_pool_n = min(n_sub, max(1024, n_centroids * 4))
    X_pool = X_sub[:seed_pool_n]
    pool_norms = sub_norms[:seed_pool_n]
    centroids = np.empty((n_centroids, n_dims), dtype=np.float64)
    first_idx = int(rng.integers(0, seed_pool_n))
    centroids[0] = X_pool[first_idx]
    min_d2 = pool_norms + float(pool_norms[first_idx]) - 2.0 * (X_pool @ centroids[0])
    min_d2 = np.maximum(min_d2, 0.0)
    for c_i in range(1, n_centroids):
        next_idx = int(np.argmax(min_d2))
        centroids[c_i] = X_pool[next_idx]
        d2_new = pool_norms + float(pool_norms[next_idx]) - 2.0 * (X_pool @ centroids[c_i])
        np.minimum(min_d2, np.maximum(d2_new, 0.0), out=min_d2)

    for _ in range(int(n_iters)):
        c_norms = np.sum(centroids * centroids, axis=1, dtype=np.float64)
        d2_sub = sub_norms[:, None] + c_norms[None, :] - 2.0 * (X_sub @ centroids.T)
        lbl = np.argmin(d2_sub, axis=1)
        counts = np.bincount(lbl, minlength=n_centroids)
        new_c = np.zeros_like(centroids, dtype=np.float64)
        for dim in range(n_dims):
            new_c[:, dim] = np.bincount(lbl, weights=X_sub[:, dim], minlength=n_centroids)
        nonempty = counts > 0
        new_c[nonempty] /= counts[nonempty, None]
        if not np.all(nonempty):
            empty_ids = np.flatnonzero(~nonempty)
            repl = rng.choice(n_sub, size=len(empty_ids), replace=True)
            new_c[empty_ids] = X_sub[repl]
        centroids = np.ascontiguousarray(new_c, dtype=np.float64)
    return centroids


def _ivf_knn(
    X_work: np.ndarray,
    k: int,
    *,
    norms: Optional[np.ndarray] = None,
    n_centroids: Optional[int] = None,
    n_probe: Optional[int] = None,
    random_state: int = 42,
    q_chunk: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate float64 IVF kNN ranking Voronoi buckets by exact ``||q - mu_j||^2``."""
    X_f64 = _sanitize_feature_matrix(X_work, dtype=np.float64)
    n_cells, _ = X_f64.shape
    k = min(int(k), max(0, n_cells - 1))
    if n_cells <= 1 or k <= 0:
        return np.empty((n_cells, 0), dtype=np.int32), np.empty((n_cells, 0), dtype=np.float32)

    norms_f64 = (
        np.asarray(norms, dtype=np.float64)
        if norms is not None
        else np.sum(X_f64 * X_f64, axis=1, dtype=np.float64)
    )
    rng = np.random.default_rng(int(random_state))
    if n_centroids is None:
        raw_centroids = min(1024, max(1, int(np.sqrt(n_cells))))
        n_list = min(raw_centroids, max(1, n_cells // 16))
    else:
        n_list = min(n_cells, max(1, int(n_centroids)))
    if n_probe is None:
        eff_probe = min(n_list, max(10, int(round(0.05 * n_list))))
    else:
        eff_probe = min(n_list, max(1, int(n_probe)))

    centroids = _kmeans_ivf_centroids(X_f64, norms_f64, n_list, rng, n_iters=10)
    c_norms = np.sum(centroids * centroids, axis=1, dtype=np.float64)
    c_T = np.ascontiguousarray(centroids.T)

    cell_assign = np.empty(n_cells, dtype=np.int32)
    assign_chunk = 16384
    for s in range(0, n_cells, assign_chunk):
        e = min(s + assign_chunk, n_cells)
        d2_c = norms_f64[s:e, None] + c_norms[None, :] - 2.0 * (X_f64[s:e] @ c_T)
        cell_assign[s:e] = np.argmin(d2_c, axis=1)

    order = np.argsort(cell_assign, kind="stable")
    counts = np.bincount(cell_assign[order], minlength=n_list)
    offsets = np.zeros(n_list + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])

    Q_aug, DB_aug = _build_augmented_distance_matrices(X_f64, norms_f64)
    X_sorted = np.ascontiguousarray(X_f64[order])
    norms_sorted = np.ascontiguousarray(norms_f64[order])
    Q_sorted = np.ascontiguousarray(Q_aug[order])
    DB_sorted = np.ascontiguousarray(DB_aug[order])
    orig_idx_sorted = order.astype(np.int32)

    DB_buckets_T = [
        np.ascontiguousarray(DB_sorted[int(offsets[j]) : int(offsets[j + 1])].T)
        if counts[j] > 0
        else None
        for j in range(n_list)
    ]

    nbr_idx = np.empty((n_cells, k), dtype=np.int32)
    nbr_dist = np.empty((n_cells, k), dtype=np.float32)
    step = max(1, int(q_chunk))

    for s in range(0, n_cells, step):
        e = min(s + step, n_cells)
        bs = e - s
        # Vectorized exact query-to-centroid squared distances ||q - mu_j||^2 in float64.
        d2_qc = norms_sorted[s:e, None] + c_norms[None, :] - 2.0 * (X_sorted[s:e] @ c_T)
        if eff_probe >= n_list:
            probe_mask = np.ones((bs, n_list), dtype=bool)
        else:
            top_p = np.argpartition(d2_qc, kth=eff_probe - 1, axis=1)[:, :eff_probe]
            probe_mask = np.zeros((bs, n_list), dtype=bool)
            probe_mask[np.arange(bs)[:, None], top_p] = True

            # Guarantee every query probes enough centroids to gather > k candidates.
            cand_counts = counts[top_p].sum(axis=1)
            short_rows = np.flatnonzero(cand_counts <= k)
            if short_rows.size > 0:
                sorted_c = np.argsort(d2_qc[short_rows], axis=1, kind="stable")
                for pos, r_idx in enumerate(short_rows):
                    cur_cands = int(cand_counts[r_idx])
                    for col_c in sorted_c[pos]:
                        c_id = int(col_c)
                        if not probe_mask[r_idx, c_id] and counts[c_id] > 0:
                            probe_mask[r_idx, c_id] = True
                            cur_cands += int(counts[c_id])
                            if cur_cands > k:
                                break

        best_pos = np.zeros((bs, k), dtype=np.int32)
        best_d2 = np.full((bs, k), np.inf, dtype=np.float64)
        Qq = Q_sorted[s:e]

        for j in range(n_list):
            db_j_T = DB_buckets_T[j]
            if db_j_T is None:
                continue
            rows_j = np.flatnonzero(probe_mask[:, j])
            if rows_j.size == 0:
                continue
            js = int(offsets[j])
            je = int(offsets[j + 1])
            d2_j = Qq[rows_j] @ db_j_T
            q_global = s + rows_j
            self_mask = (q_global >= js) & (q_global < je)
            if np.any(self_mask):
                self_r = np.flatnonzero(self_mask)
                d2_j[self_r, q_global[self_mask] - js] = np.inf

            bp_sub, bd_sub = _merge_d2_hits(
                best_pos[rows_j],
                best_d2[rows_j],
                d2_j,
                js,
                k,
            )
            best_pos[rows_j] = bp_sub
            best_d2[rows_j] = bd_sub

        ord_final = np.argsort(best_d2, axis=1, kind="stable")
        sorted_pos = np.take_along_axis(best_pos, ord_final, axis=1)
        sorted_d2 = np.take_along_axis(best_d2, ord_final, axis=1)
        q_orig = orig_idx_sorted[s:e]
        nbr_idx[q_orig] = orig_idx_sorted[sorted_pos]
        nbr_dist[q_orig] = np.sqrt(np.maximum(sorted_d2, 0.0)).astype(np.float32)

    return nbr_idx, nbr_dist


def build_knn_indices_and_distances(
    X: np.ndarray,
    n_neighbors: int,
    exact_max_cells: int = 50000,
    random_state: int = 42,
    *,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute *n_neighbors* nearest neighbors (excluding self) via pure-NumPy BLAS.

    Uses chunked exact float64 squared Euclidean distances for ``N <= exact_max_cells``
    and a sublinear ``sqrt(N)``-centroid float64 IVF Voronoi index ranking buckets by exact
    query-to-centroid distances ``||q - mu_j||^2`` for larger cohorts.

    Args:
        X: Feature matrix of shape ``(n_cells, n_features)``.
        n_neighbors: Number of nearest neighbors (excluding self) to retain per cell.
        exact_max_cells: Maximum cell count using exact quadratic search before IVF.
        random_state: Random seed for IVF k-means centroid initialization.
        seed: Optional keyword alias for *random_state*.

    Returns:
        Tuple ``(nbr_idx, nbr_dist)`` of ``int32`` indices and ``float32`` Euclidean
        distances, each with shape ``(n_cells, min(n_neighbors, n_cells - 1))``.
    """
    arr = _sanitize_feature_matrix(X, dtype=np.float64)
    n_cells, n_dims = arr.shape
    k = int(n_neighbors)
    if n_cells <= 1 or k <= 0:
        return np.empty((n_cells, 0), dtype=np.int32), np.empty((n_cells, 0), dtype=np.float32)

    k = min(k, n_cells - 1)
    if n_dims == 0:
        offsets = np.arange(1, k + 1, dtype=np.int32)[None, :]
        nbr_idx = ((np.arange(n_cells, dtype=np.int32)[:, None] + offsets) % n_cells).astype(
            np.int32
        )
        return nbr_idx, np.zeros((n_cells, k), dtype=np.float32)

    eff_seed = int(random_state if seed is None else seed)
    col_mean = arr.mean(axis=0, dtype=np.float64)
    X_work = np.ascontiguousarray(arr - col_mean[None, :], dtype=np.float64)
    norms = np.sum(X_work * X_work, axis=1, dtype=np.float64)

    if n_cells <= int(exact_max_cells):
        return _exact_knn_numpy(X_work, k, norms=norms)

    return _ivf_knn(X_work, k, norms=norms, random_state=eff_seed)


def build_umap_connectivities(nbr_idx: np.ndarray, nbr_dist: np.ndarray) -> sp.csr_matrix:
    """Build symmetric fuzzy-union UMAP connectivity CSR matrix from kNN outputs.

    Args:
        nbr_idx: Neighbor index array of shape ``(n_cells, k)``.
        nbr_dist: Neighbor distance array of shape ``(n_cells, k)``.

    Returns:
        Symmetric ``float32`` CSR sparse graph with fuzzy-union edge weights.
    """
    idx_arr = np.asarray(nbr_idx, dtype=np.int32)
    dist_arr = np.asarray(nbr_dist, dtype=np.float32)
    n_cells = int(idx_arr.shape[0])
    k = int(idx_arr.shape[1]) if idx_arr.ndim == 2 else 0
    if n_cells == 0 or k == 0:
        return sp.csr_matrix((n_cells, n_cells), dtype=np.float32)

    rho = dist_arr[:, 0:1].astype(np.float64)
    diffs = np.maximum(dist_arr.astype(np.float64) - rho, 0.0)
    if k <= 1:
        sigma = np.ones((n_cells, 1), dtype=np.float64)
    else:
        target = float(np.log2(float(k)))
        lo = np.zeros(n_cells, dtype=np.float64)
        hi = np.full(n_cells, np.inf, dtype=np.float64)
        mid = np.ones(n_cells, dtype=np.float64)
        active = ~np.all(diffs == 0.0, axis=1)
        for _ in range(64):
            if not np.any(active):
                break
            idx_act = np.flatnonzero(active)
            psum = np.sum(np.exp(-diffs[idx_act] / mid[idx_act, None]), axis=1)
            diff = psum - target
            converged = np.abs(diff) < 1e-5
            hi_mask = diff > 0.0
            hi_upd = idx_act[hi_mask]
            lo_upd = idx_act[~hi_mask]
            if hi_upd.size > 0:
                hi[hi_upd] = mid[hi_upd]
                mid[hi_upd] = 0.5 * (lo[hi_upd] + hi[hi_upd])
            if lo_upd.size > 0:
                lo[lo_upd] = mid[lo_upd]
                is_inf = np.isinf(hi[lo_upd])
                inf_lo = lo_upd[is_inf]
                fin_lo = lo_upd[~is_inf]
                if inf_lo.size > 0:
                    mid[inf_lo] *= 2.0
                if fin_lo.size > 0:
                    mid[fin_lo] = 0.5 * (lo[fin_lo] + hi[fin_lo])
            if np.any(converged):
                active[idx_act[converged]] = False
        sigma = np.maximum(mid[:, None], 1e-30)

    weights = np.exp(-diffs / sigma).astype(np.float32)

    rows = np.repeat(np.arange(n_cells, dtype=np.int32), k)
    cols = idx_arr.ravel()
    W = sp.csr_matrix((weights.ravel(), (rows, cols)), shape=(n_cells, n_cells), dtype=np.float32)
    W.setdiag(0.0)
    W.eliminate_zeros()
    conn = (W + W.T - W.multiply(W.T)).tocsr()
    conn.eliminate_zeros()
    return conn


def _build_directed_knn_csr(idx_arr: np.ndarray, n_cells: int, k: int) -> sp.csr_matrix:
    """Construct loopless binary directed kNN CSR matrix *B*."""
    rows = np.repeat(np.arange(n_cells, dtype=np.int32), k)
    cols = idx_arr.ravel()
    valid = (cols >= 0) & (cols < n_cells)
    B = sp.csr_matrix(
        (np.ones(int(np.sum(valid)), dtype=np.int32), (rows[valid], cols[valid])),
        shape=(n_cells, n_cells),
    )
    B.sum_duplicates()
    B.setdiag(0)
    B.eliminate_zeros()
    if B.nnz > 0:
        B.data[:] = 1
    return B


def _jaccard_upper_edges_large(
    idx_arr: np.ndarray,
    n_cells: int,
    k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact directed-symmetrized ``0.5 * (W + W.T)`` upper-triangle Jaccard edges."""
    B = _build_directed_knn_csr(idx_arr, n_cells, k)
    if B.nnz == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, np.empty(0, dtype=np.float32)

    row_deg = np.asarray(B.sum(axis=1), dtype=np.float32).ravel()
    B_sym = (B + B.T).tocsr()
    B_tri = sp.triu(B_sym, k=1).tocoo()
    u = B_tri.row.astype(np.int32)
    v = B_tri.col.astype(np.int32)
    reciprocity_scale = (0.5 * B_tri.data.astype(np.float32)).astype(np.float32)
    n_edges = int(u.size)
    if n_edges == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, np.empty(0, dtype=np.float32)

    shared = np.empty(n_edges, dtype=np.int32)
    chunk = 200_000
    for s in range(0, n_edges, chunk):
        e = min(s + chunk, n_edges)
        a = idx_arr[u[s:e]]
        b = idx_arr[v[s:e]]
        shared[s:e] = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)

    denom = np.maximum(row_deg[u] + row_deg[v] - shared.astype(np.float32), 1e-6)
    weights = ((shared.astype(np.float32) / denom) * reciprocity_scale).astype(np.float32)
    keep = weights > 0.0
    return u[keep], v[keep], weights[keep]


def _jaccard_affinity_csr(idx_arr: np.ndarray) -> sp.csr_matrix:
    """Build directed-edge shared-kNN Jaccard CSR and symmetrize via ``(W + W.T) * 0.5``."""
    idx_int = np.asarray(idx_arr, dtype=np.int32)
    n_cells = int(idx_int.shape[0])
    k = int(idx_int.shape[1]) if idx_int.ndim == 2 else 0
    if n_cells == 0 or k == 0:
        return sp.csr_matrix((n_cells, n_cells), dtype=np.float32)

    if n_cells > 20_000:
        u_k, v_k, w_k = _jaccard_upper_edges_large(idx_int, n_cells, k)
        if u_k.size == 0:
            return sp.csr_matrix((n_cells, n_cells), dtype=np.float32)
        sym_r = np.concatenate((u_k, v_k))
        sym_c = np.concatenate((v_k, u_k))
        sym_w = np.concatenate((w_k, w_k))
        return sp.csr_matrix((sym_w, (sym_r, sym_c)), shape=(n_cells, n_cells), dtype=np.float32)

    B = _build_directed_knn_csr(idx_int, n_cells, k)
    if B.nnz == 0:
        return sp.csr_matrix((n_cells, n_cells), dtype=np.float32)

    # Restrict shared-neighbor counts strictly to directed edges in B, then average W and W.T.
    S = (B @ B.T).multiply(B).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    if S.nnz == 0:
        return sp.csr_matrix((n_cells, n_cells), dtype=np.float32)

    row_deg = np.asarray(B.sum(axis=1), dtype=np.float32).ravel()
    if np.all(row_deg == float(k)):
        s_float = S.data.astype(np.float32)
        denom = np.maximum(2.0 * float(k) - s_float, 1e-6)
        weights = (s_float / denom).astype(np.float32)
        W = sp.csr_matrix(
            (weights, S.indices, S.indptr),
            shape=(n_cells, n_cells),
            dtype=np.float32,
        )
    else:
        coo = S.tocoo()
        denom = np.maximum(
            row_deg[coo.row] + row_deg[coo.col] - coo.data.astype(np.float32),
            1e-6,
        )
        weights = (coo.data.astype(np.float32) / denom).astype(np.float32)
        W = sp.csr_matrix((weights, (coo.row, coo.col)), shape=(n_cells, n_cells), dtype=np.float32)

    conn = ((W + W.T) * 0.5).tocsr()
    conn.setdiag(0.0)
    conn.eliminate_zeros()
    return conn


def build_jaccard_connectivities(nbr_idx: np.ndarray) -> sp.csr_matrix:
    """Build shared-kNN Jaccard similarity CSR matrix via directed ``B`` and ``(W + W.T) * 0.5``.

    Args:
        nbr_idx: Neighbor index array of shape ``(n_cells, k)``.

    Returns:
        Symmetric ``float32`` CSR sparse graph of shared-neighbor Jaccard weights.
    """
    return _jaccard_affinity_csr(np.asarray(nbr_idx, dtype=np.int32))


def _run_leiden_on_graph(
    g: ig.Graph,
    resolution: float,
    seed: int,
) -> np.ndarray:
    """Optimize RB-configuration Leiden partition without mutating global RNG state."""
    seed_val = int(seed)
    res_val = float(resolution)
    try:
        import leidenalg

        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=res_val,
            n_iterations=-1,
            seed=seed_val,
        )
        return np.asarray(part.membership, dtype=np.int32)
    except ImportError:
        part = g.community_leiden(
            objective_function="modularity",
            weights="weight",
            resolution=res_val,
            n_iterations=-1,
        )
        return np.asarray(part.membership, dtype=np.int32)


def _leiden_from_upper_csr(
    upper: sp.csr_matrix,
    n_cells: int,
    resolution: float,
    random_state: int,
    *,
    use_weighted_adjacency: bool = True,
) -> np.ndarray:
    """Run converged thread-safe Leiden optimization on an upper-triangular CSR."""
    upper.eliminate_zeros()
    if upper.nnz == 0:
        return np.zeros(n_cells, dtype=np.int32)

    if use_weighted_adjacency:
        g = ig.Graph.Weighted_Adjacency(
            upper,
            mode="undirected",
            attr="weight",
            loops=False,
        )
    else:
        rows, cols = upper.nonzero()
        edges = np.column_stack((rows.astype(np.int64), cols.astype(np.int64)))
        g = ig.Graph(
            n=n_cells,
            edges=edges,
            directed=False,
            edge_attrs={"weight": upper.data.astype(float)},
        )

    return _run_leiden_on_graph(g, resolution=float(resolution), seed=int(random_state))


def run_leiden(
    X: np.ndarray,
    n_neighbors: int = 30,
    resolution: float = 0.8,
    random_state: int = 42,
    *,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Run UMAP-connectivity + converged Leiden clustering and return int32 labels.

    Args:
        X: Single-cell feature matrix of shape ``(n_cells, n_features)``.
        n_neighbors: Number of nearest neighbors used for UMAP connectivity.
        resolution: Leiden RBConfiguration resolution parameter.
        random_state: Random seed passed directly to IVF and ``leidenalg.find_partition``.
        seed: Optional keyword alias for *random_state*.

    Returns:
        1D ``int32`` cluster assignment array of length ``n_cells``.
    """
    arr = _sanitize_feature_matrix(X, dtype=np.float64)
    n_cells = int(arr.shape[0])
    if n_cells == 0:
        return np.empty(0, dtype=np.int32)
    if n_cells == 1:
        return np.zeros(1, dtype=np.int32)

    eff_seed = int(random_state if seed is None else seed)
    nbr_idx, nbr_dist = build_knn_indices_and_distances(
        arr,
        n_neighbors=n_neighbors,
        random_state=eff_seed,
    )
    conn = build_umap_connectivities(nbr_idx, nbr_dist)
    upper = sp.triu(conn, k=1).tocsr()
    return _leiden_from_upper_csr(
        upper,
        n_cells,
        resolution=float(resolution),
        random_state=eff_seed,
        use_weighted_adjacency=True,
    )


def run_phenograph(
    X: np.ndarray,
    k: int = 30,
    min_cluster_size: int = 10,
    resolution: float = 1.0,
    random_state: int = 42,
    *,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Run Jaccard shared-kNN + converged Leiden clustering, pruning small clusters to ``-1``.

    Args:
        X: Single-cell feature matrix of shape ``(n_cells, n_features)``.
        k: Number of nearest neighbors used for shared-kNN Jaccard graph construction.
        min_cluster_size: Minimum cells required to retain a community (smaller -> ``-1``).
        resolution: Leiden RBConfiguration resolution parameter.
        random_state: Random seed passed directly to IVF and ``leidenalg.find_partition``.
        seed: Optional keyword alias for *random_state*.

    Returns:
        1D ``int32`` cluster assignment array (contiguous non-negative IDs, or ``-1``).
    """
    arr = _sanitize_feature_matrix(X, dtype=np.float64)
    n_cells = int(arr.shape[0])
    if n_cells == 0:
        return np.empty(0, dtype=np.int32)
    min_sz = max(1, int(min_cluster_size))
    if n_cells == 1:
        return np.array([-1 if min_sz > 1 else 0], dtype=np.int32)

    eff_seed = int(random_state if seed is None else seed)
    nbr_idx, _ = build_knn_indices_and_distances(
        arr,
        n_neighbors=k,
        random_state=eff_seed,
    )
    if n_cells > 20_000 and nbr_idx.shape[1] > 0:
        u_k, v_k, w_k = _jaccard_upper_edges_large(nbr_idx, n_cells, int(nbr_idx.shape[1]))
        if u_k.size == 0:
            labels = np.zeros(n_cells, dtype=np.int32)
        else:
            edges = np.column_stack((u_k.astype(np.int64), v_k.astype(np.int64)))
            g = ig.Graph(
                n=n_cells,
                edges=edges,
                directed=False,
                edge_attrs={"weight": w_k.astype(float)},
            )
            labels = _run_leiden_on_graph(g, resolution=float(resolution), seed=eff_seed)
    else:
        jaccard = build_jaccard_connectivities(nbr_idx)
        upper = sp.triu(jaccard, k=1).tocsr()
        if upper.nnz == 0:
            labels = np.zeros(n_cells, dtype=np.int32)
        else:
            labels = _leiden_from_upper_csr(
                upper,
                n_cells,
                resolution=float(resolution),
                random_state=eff_seed,
                use_weighted_adjacency=True,
            )

    counts = np.bincount(labels)
    kept = np.flatnonzero(counts >= min_sz)
    remap = np.full(len(counts), -1, dtype=np.int32)
    if kept.size > 0:
        remap[kept] = np.arange(kept.size, dtype=np.int32)
    return remap[labels]


def run_minibatch_kmeans(
    X: np.ndarray,
    n_clusters: int = 15,
    batch_size: int = 2048,
    random_state: int = 42,
    *,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Run pure-NumPy MiniBatchKMeans on sanitized features and return int32 labels.

    Args:
        X: Single-cell feature matrix of shape ``(n_cells, n_features)``.
        n_clusters: Target number of k-means centroids (clamped to ``n_cells``).
        batch_size: Mini-batch size per centroid update step.
        random_state: Random seed for k-means++ initialization and mini-batch sampling.
        seed: Optional keyword alias for *random_state*.

    Returns:
        1D ``int32`` cluster assignment array of length ``n_cells``.
    """
    arr = _sanitize_feature_matrix(X, dtype=np.float64)
    n_cells, n_dims = arr.shape
    if n_cells == 0:
        return np.empty(0, dtype=np.int32)
    if n_dims == 0:
        return np.zeros(n_cells, dtype=np.int32)

    eff_seed = int(random_state if seed is None else seed)
    k_cl = max(1, min(int(n_clusters), n_cells))
    if k_cl == 1:
        return np.zeros(n_cells, dtype=np.int32)

    bs = max(1, min(int(batch_size), n_cells))
    rng = np.random.default_rng(eff_seed)
    col_mean = arr.mean(axis=0, dtype=np.float64)
    X_work = np.ascontiguousarray(arr - col_mean[None, :], dtype=np.float64)
    norms = np.sum(X_work * X_work, axis=1, dtype=np.float64)

    init_pool_n = min(n_cells, max(k_cl * 32, 2048))
    pool_idx = (
        rng.choice(n_cells, size=init_pool_n, replace=False)
        if init_pool_n < n_cells
        else np.arange(n_cells)
    )
    X_pool = X_work[pool_idx]
    pool_norms = norms[pool_idx]
    centers = np.empty((k_cl, n_dims), dtype=np.float64)
    first_i = int(rng.integers(0, init_pool_n))
    centers[0] = X_pool[first_i]
    min_d2 = np.maximum(
        pool_norms + float(pool_norms[first_i]) - 2.0 * (X_pool @ centers[0]),
        0.0,
    )
    for c_i in range(1, k_cl):
        nxt = int(np.argmax(min_d2))
        centers[c_i] = X_pool[nxt]
        d2_new = np.maximum(
            pool_norms + float(pool_norms[nxt]) - 2.0 * (X_pool @ centers[c_i]),
            0.0,
        )
        np.minimum(min_d2, d2_new, out=min_d2)

    v_counts = np.zeros(k_cl, dtype=np.float64)
    n_steps = max(25, min(100, (n_cells + bs - 1) // bs * 2))
    for _ in range(n_steps):
        b_idx = rng.integers(0, n_cells, size=bs)
        Xb = X_work[b_idx]
        nb = norms[b_idx]
        c_norms = np.sum(centers * centers, axis=1, dtype=np.float64)
        c_T = np.ascontiguousarray(centers.T)
        assign = np.argmin(nb[:, None] + c_norms[None, :] - 2.0 * (Xb @ c_T), axis=1)
        b_counts = np.bincount(assign, minlength=k_cl)
        for dim in range(n_dims):
            dim_sums = np.bincount(assign, weights=Xb[:, dim], minlength=k_cl)
            nz = b_counts > 0
            if np.any(nz):
                tot = v_counts[nz] + b_counts[nz]
                eta = b_counts[nz] / tot
                centers[nz, dim] = (1.0 - eta) * centers[nz, dim] + eta * (
                    dim_sums[nz] / b_counts[nz]
                )
        v_counts += b_counts

    c_norms = np.sum(centers * centers, axis=1, dtype=np.float64)
    c_T = np.ascontiguousarray(centers.T)
    labels = np.empty(n_cells, dtype=np.int32)
    assign_chunk = 8192
    for s in range(0, n_cells, assign_chunk):
        e = min(s + assign_chunk, n_cells)
        labels[s:e] = np.argmin(
            norms[s:e, None] + c_norms[None, :] - 2.0 * (X_work[s:e] @ c_T),
            axis=1,
        )
    return labels


__all__ = [
    "build_jaccard_connectivities",
    "build_knn_indices_and_distances",
    "build_umap_connectivities",
    "run_leiden",
    "run_minibatch_kmeans",
    "run_phenograph",
]
