import os
import sys

## VIASH START
par = {
    "input_train_mod1": "resources_test/task_predict_modality/openproblems_neurips2021/bmmc_cite/swap/train_mod1.h5ad",
    "input_train_mod2": "resources_test/task_predict_modality/openproblems_neurips2021/bmmc_cite/swap/train_mod2.h5ad",
    "input_test_mod1": "resources_test/task_predict_modality/openproblems_neurips2021/bmmc_cite/swap/test_mod1.h5ad",
    "output": "output.h5ad",
    "n_pcs": 128,
    "seed": 0,
}
meta = {
    "name": "hybrid_kernel_pm",
    "cpus": 4,
    "resources_dir": ".",
}
## VIASH END

if meta.get("cpus"):
    n_threads = str(meta["cpus"])
    os.environ.setdefault("OMP_NUM_THREADS", n_threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", n_threads)
    os.environ.setdefault("MKL_NUM_THREADS", n_threads)

import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

if meta.get("resources_dir"):
    sys.path.insert(0, str(meta["resources_dir"]))
try:
    from seed import seed_everything

    seed_everything(int(par["seed"]))
except Exception:
    np.random.seed(int(par["seed"]))


def _tfidf_sparse(X_csr: sp.csr_matrix) -> sp.csr_matrix:
    X = X_csr.tocsr().astype(np.float32, copy=True)
    n = X.shape[0]
    row_sum = np.asarray(X.sum(axis=1)).ravel()
    inv_row = 1.0 / np.maximum(row_sum, 1e-6)
    X = sp.diags(inv_row.astype(np.float32)) @ X
    df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float32)
    idf = np.log1p(float(n) / np.maximum(df, 1.0)).astype(np.float32)
    X = X @ sp.diags(idf)
    X.data = np.log1p(X.data * 1e4)
    return normalize(X, norm="l2", axis=1, copy=False)


def _per_batch_zscore_svd(
    X_all: sp.csr_matrix,
    b_all: np.ndarray,
    n_pcs: int = 64,
    seed: int = 0,
) -> np.ndarray:
    n_cells, n_feat = X_all.shape
    if n_feat > 8000:
        m1 = np.asarray(X_all.mean(axis=0)).ravel()
        m2 = np.asarray(X_all.multiply(X_all).mean(axis=0)).ravel()
        top_f = np.argsort(np.maximum(m2 - m1 * m1, 0.0))[::-1][:8000]
        X_sub = X_all[:, top_f].toarray().astype(np.float32)
    else:
        X_sub = X_all.toarray().astype(np.float32)

    b_str = np.asarray(b_all, dtype=str)
    for ub in np.unique(b_str):
        mask = b_str == ub
        if mask.sum() >= 8:
            sub = X_sub[mask]
            mu = sub.mean(axis=0, keepdims=True)
            sd = sub.std(axis=0, keepdims=True)
            X_sub[mask] = np.clip((sub - mu) / np.maximum(sd, 1e-4), -8.0, 8.0)

    X_sub = normalize(X_sub, norm="l2", axis=1, copy=False)
    k = min(n_pcs, n_cells - 2, X_sub.shape[1] - 1)
    Z = TruncatedSVD(n_components=max(2, k), random_state=seed).fit_transform(X_sub).astype(np.float32)
    return normalize(Z, norm="l2", axis=1, copy=False)


def _fit_ridge_weights(Z_tr: np.ndarray, Y_tr, lam: float) -> tuple[np.ndarray, np.ndarray]:
    zm = Z_tr.mean(axis=0, keepdims=True)
    Zc = (Z_tr - zm).astype(np.float64)
    if sp.issparse(Y_tr):
        ym = np.asarray(Y_tr.mean(axis=0)).ravel().astype(np.float64)
    else:
        ym = np.asarray(Y_tr, dtype=np.float64).mean(axis=0)
    G = Zc.T @ Zc + float(lam) * np.eye(Zc.shape[1], dtype=np.float64)
    ZtY = Zc.T @ Y_tr
    if sp.issparse(ZtY):
        ZtY = ZtY.toarray()
    W = np.linalg.solve(G, np.asarray(ZtY, dtype=np.float64)).astype(np.float32)
    b = (ym - zm.ravel() @ W).astype(np.float32)
    return W, b


def _rbf_krr_sweep_lams(
    Z_tr: np.ndarray,
    Y_tr_eval: np.ndarray,
    Z_va: np.ndarray,
    gamma: float,
    lams: tuple[float, ...],
    max_exact: int = 2500,
    m_nystrom: int = 512,
    seed: int = 0,
) -> list[np.ndarray]:
    nt = Z_tr.shape[0]
    if nt <= max_exact:
        K_tt = np.exp(-gamma * np.maximum(2.0 - 2.0 * (Z_tr @ Z_tr.T), 0.0)).astype(np.float64)
        K_vt = np.exp(-gamma * np.maximum(2.0 - 2.0 * (Z_va @ Z_tr.T), 0.0)).astype(np.float64)
        ev, Q = np.linalg.eigh(K_tt)
        ev = np.maximum(ev, 0.0)
        QtY = Q.T @ Y_tr_eval.astype(np.float64)
        KvtQ = K_vt @ Q
        return [np.clip((KvtQ * (1.0 / (ev + float(lam))[None, :])) @ QtY, 0.0, None).astype(np.float32) for lam in lams]

    rng = np.random.RandomState(seed)
    m = min(m_nystrom, nt)
    lm = np.sort(rng.choice(nt, size=m, replace=False))
    Z_lm = Z_tr[lm]
    Phi_t = np.exp(-gamma * np.maximum(2.0 - 2.0 * (Z_tr @ Z_lm.T), 0.0)).astype(np.float64)
    Phi_v = np.exp(-gamma * np.maximum(2.0 - 2.0 * (Z_va @ Z_lm.T), 0.0)).astype(np.float64)
    G = Phi_t.T @ Phi_t
    ev, Q = np.linalg.eigh(G)
    ev = np.maximum(ev, 0.0)
    QtPhiTY = Q.T @ (Phi_t.T @ Y_tr_eval.astype(np.float64))
    PhivQ = Phi_v @ Q
    return [np.clip((PhivQ * (1.0 / (ev + float(lam))[None, :])) @ QtPhiTY, 0.0, None).astype(np.float32) for lam in lams]


def _rbf_kernel_factor(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    gamma: float,
    lam: float,
    max_exact: int = 2500,
    m_nystrom: int = 1024,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    nt = Z_tr.shape[0]
    if nt <= max_exact:
        D2_tt = np.maximum(2.0 - 2.0 * (Z_tr @ Z_tr.T), 0.0).astype(np.float64)
        D2_vt = np.maximum(2.0 - 2.0 * (Z_te @ Z_tr.T), 0.0).astype(np.float64)
        K_tt = np.exp(-gamma * D2_tt)
        K_vt = np.exp(-gamma * D2_vt)
        K_tt[np.diag_indices_from(K_tt)] += float(lam)
        H = np.linalg.solve(K_tt, K_vt.T).T.astype(np.float32)
        return H, None

    rng = np.random.RandomState(seed)
    m = min(m_nystrom, nt)
    lm = np.sort(rng.choice(nt, size=m, replace=False))
    Z_lm = Z_tr[lm]
    Phi_t = np.exp(-gamma * np.maximum(2.0 - 2.0 * (Z_tr @ Z_lm.T), 0.0)).astype(np.float64)
    Phi_v = np.exp(-gamma * np.maximum(2.0 - 2.0 * (Z_te @ Z_lm.T), 0.0)).astype(np.float64)
    G = Phi_t.T @ Phi_t + float(lam) * np.eye(m, dtype=np.float64)
    left = np.linalg.solve(G, Phi_v.T).T.astype(np.float32)
    return left, Phi_t.astype(np.float32)


def _adaptive_knn_weights(Z_ref: np.ndarray, Z_qry: np.ndarray, k: int = 50) -> sp.csr_matrix:
    k_eff = min(k, max(2, Z_ref.shape[0] - 1))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="cosine", n_jobs=1)
    nn.fit(Z_ref)
    dists, idxs = nn.kneighbors(Z_qry)
    sigma = np.maximum(np.median(dists, axis=1, keepdims=True), 1e-4)
    w = np.exp(-0.5 * (dists / sigma) ** 2).astype(np.float32)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
    rows = np.repeat(np.arange(Z_qry.shape[0]), k_eff)
    return sp.csr_matrix((w.ravel(), (rows, idxs.ravel())), shape=(Z_qry.shape[0], Z_ref.shape[0]), dtype=np.float32)


def _cv_objective(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    diff = Y_true - Y_pred
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    yt_c = Y_true - Y_true.mean(axis=1, keepdims=True)
    yp_c = Y_pred - Y_pred.mean(axis=1, keepdims=True)
    num = np.sum(yt_c * yp_c, axis=1)
    den = np.sqrt(np.sum(yt_c * yt_c, axis=1) * np.sum(yp_c * yp_c, axis=1))
    p_cell = float(np.mean(np.where(den > 1e-8, num / np.where(den > 1e-8, den, 1.0), 0.0)))
    return p_cell - 0.55 * rmse - 0.35 * mae


def fit_predict_hybrid_kernel_pm(
    X_train,
    Y_train,
    X_test,
    batches_train: np.ndarray | None = None,
    batches_test: np.ndarray | None = None,
    n_pcs: int = 128,
    seed: int = 0,
) -> sp.csc_matrix:
    X_tr = X_train.tocsr().astype(np.float32) if sp.issparse(X_train) else sp.csr_matrix(X_train, dtype=np.float32)
    X_te = X_test.tocsr().astype(np.float32) if sp.issparse(X_test) else sp.csr_matrix(X_test, dtype=np.float32)
    Y_tr = Y_train.tocsr().astype(np.float32) if sp.issparse(Y_train) else sp.csr_matrix(Y_train, dtype=np.float32)

    n_tr, n_in = X_tr.shape
    n_te = X_te.shape[0]
    n_out = Y_tr.shape[1]
    nnz_frac_in = float(X_tr.nnz) / max(float(n_tr * n_in), 1.0)
    nnz_frac_out = float(Y_tr.nnz) / max(float(n_tr * n_out), 1.0)
    mean_row_nnz_out = float(Y_tr.nnz) / max(float(n_tr), 1.0)

    X_all = sp.vstack([X_tr, X_te], format="csr")
    views = []

    X_l2 = normalize(X_all, norm="l2", axis=1, copy=True)
    k1 = min(n_pcs, X_all.shape[0] - 2, X_all.shape[1] - 1)
    Z1 = TruncatedSVD(n_components=max(2, k1), random_state=seed).fit_transform(X_l2).astype(np.float32)
    views.append(normalize(Z1, norm="l2", axis=1))

    if nnz_frac_in < 0.55 and n_in >= 200:
        X_tf = _tfidf_sparse(X_all)
        k_tf = min(96, X_all.shape[0] - 2, X_all.shape[1] - 1)
        Z_tf = TruncatedSVD(n_components=max(2, k_tf), random_state=seed).fit_transform(X_tf).astype(np.float32)
        views.append(normalize(Z_tf, norm="l2", axis=1))

    if batches_train is not None and batches_test is not None:
        b_all = np.concatenate([np.asarray(batches_train, dtype=str), np.asarray(batches_test, dtype=str)])
        if len(np.unique(b_all)) >= 2:
            views.append(_per_batch_zscore_svd(X_all, b_all, n_pcs=64, seed=seed))

    Z_all = normalize(np.hstack(views), norm="l2", axis=1).astype(np.float32)
    Z_tr = Z_all[:n_tr]
    Z_te = Z_all[n_tr:]

    if batches_train is not None and len(np.unique(batches_train)) >= 3:
        b_arr = np.asarray(batches_train, dtype=str)
        splits = list(GroupKFold(n_splits=min(4, len(np.unique(b_arr)))).split(Z_tr, groups=b_arr))
    else:
        n_sp = min(4, max(2, n_tr // 2))
        splits = list(KFold(n_splits=n_sp, shuffle=True, random_state=seed).split(Z_tr))

    rng = np.random.RandomState(seed)
    eval_cols = np.sort(rng.choice(n_out, size=min(2000, n_out), replace=False))
    Y_eval = Y_tr[:, eval_cols].toarray().astype(np.float32)

    best_rlam, best_r_sc = 10.0, -1e18
    for lam in (0.5, 2.0, 10.0, 50.0, 200.0):
        scs = []
        for tr_i, va_i in splits:
            W, b = _fit_ridge_weights(Z_tr[tr_i], Y_eval[tr_i], lam)
            pred = np.clip(Z_tr[va_i] @ W + b[None, :], 0.0, None)
            scs.append(_cv_objective(Y_eval[va_i], pred))
        m_sc = float(np.mean(scs))
        if m_sc > best_r_sc:
            best_r_sc = m_sc
            best_rlam = lam

    krr_lams = (0.1, 0.5, 2.0, 8.0)
    best_krr, best_k_sc = (1.5, 1.0), -1e18
    for gamma in (0.5, 1.5, 3.5):
        lam_scs = [[] for _ in krr_lams]
        for tr_i, va_i in splits:
            preds_g = _rbf_krr_sweep_lams(Z_tr[tr_i], Y_eval[tr_i], Z_tr[va_i], gamma, krr_lams, seed=seed)
            for li, pred in enumerate(preds_g):
                lam_scs[li].append(_cv_objective(Y_eval[va_i], pred))
        for li, lam in enumerate(krr_lams):
            m_sc = float(np.mean(lam_scs[li]))
            if m_sc > best_k_sc:
                best_k_sc = m_sc
                best_krr = (gamma, lam)

    f_r, f_krr, f_knn, f_y = [], [], [], []
    k_nb_cv = min(60, max(8, n_tr // 5))
    for tr_i, va_i in splits:
        W, b = _fit_ridge_weights(Z_tr[tr_i], Y_eval[tr_i], best_rlam)
        f_r.append(np.clip(Z_tr[va_i] @ W + b[None, :], 0.0, None))
        H_l, Phi_t = _rbf_kernel_factor(Z_tr[tr_i], Z_tr[va_i], best_krr[0], best_krr[1], seed=seed)
        pk = (H_l @ (Phi_t.T @ Y_eval[tr_i])) if Phi_t is not None else (H_l @ Y_eval[tr_i])
        f_krr.append(np.clip(pk, 0.0, None))
        K_va = _adaptive_knn_weights(Z_tr[tr_i], Z_tr[va_i], k=k_nb_cv)
        f_knn.append((K_va @ Y_eval[tr_i]).astype(np.float32))
        f_y.append(Y_eval[va_i])

    best_w, best_delta, best_tot = (0.2, 0.6, 0.2), 0.0, -1e18
    deltas = (0.0, 0.02, 0.05, 0.10, 0.16) if nnz_frac_out < 0.70 else (0.0,)
    for wr in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        for wk in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            wn = round(1.0 - wr - wk, 2)
            if wn < -1e-6:
                continue
            wn = max(0.0, wn)
            blends = [wr * pr + wk * pk + wn * pn for pr, pk, pn in zip(f_r, f_krr, f_knn)]
            for delta in deltas:
                scs = []
                for y, bl in zip(f_y, blends):
                    p_sh = np.where(bl > delta, bl, np.float32(0.0)) if delta > 0.0 else bl
                    scs.append(_cv_objective(y, p_sh))
                m_sc = float(np.mean(scs))
                if m_sc > best_tot:
                    best_tot = m_sc
                    best_w = (wr, wk, wn)
                    best_delta = delta

    wr, wk, wn = best_w
    W_full, b_full = _fit_ridge_weights(Z_tr, Y_tr, best_rlam) if wr > 0 else (None, None)
    if wk > 0:
        H_left, Phi_tr = _rbf_kernel_factor(Z_tr, Z_te, best_krr[0], best_krr[1], seed=seed)
        PhiT_Y = (Phi_tr.T @ Y_tr) if Phi_tr is not None else None
        if PhiT_Y is not None and sp.issparse(PhiT_Y):
            PhiT_Y = PhiT_Y.toarray().astype(np.float32)
    else:
        H_left, Phi_tr, PhiT_Y = None, None, None
    K_te = _adaptive_knn_weights(Z_tr, Z_te, k=min(80, max(10, n_tr // 4))) if wn > 0 else None

    high_dim_sparse = (n_out > 20000) and (nnz_frac_out < 0.20)
    k_keep = int(min(n_out, max(600, round(2.5 * mean_row_nnz_out)))) if high_dim_sparse else n_out

    row_chunk = max(64, min(1024, 32_000_000 // max(n_out, 1)))
    blocks = []
    for s in range(0, n_te, row_chunk):
        e = min(n_te, s + row_chunk)
        pred = np.zeros((e - s, n_out), dtype=np.float32)
        if wr > 0 and W_full is not None:
            pred += wr * np.clip(Z_te[s:e] @ W_full + b_full[None, :], 0.0, None)
        if wk > 0 and H_left is not None:
            if PhiT_Y is not None:
                pk = H_left[s:e] @ PhiT_Y
            else:
                pk = H_left[s:e] @ Y_tr
                if sp.issparse(pk):
                    pk = pk.toarray()
            pred += wk * np.clip(np.asarray(pk, dtype=np.float32), 0.0, None)
        if wn > 0 and K_te is not None:
            pn = K_te[s:e] @ Y_tr
            if sp.issparse(pn):
                pn = pn.toarray()
            pred += wn * np.asarray(pn, dtype=np.float32)

        if best_delta > 0.0:
            pred = np.where(pred > best_delta, pred, np.float32(0.0))

        if high_dim_sparse and k_keep < n_out:
            rows_l, cols_l, vals_l = [], [], []
            for ri in range(pred.shape[0]):
                row = pred[ri]
                idx = np.argpartition(row, n_out - k_keep)[-k_keep:]
                v = row[idx]
                pos = v > 1e-6
                if np.any(pos):
                    rows_l.append(np.full(int(pos.sum()), ri, dtype=np.int32))
                    cols_l.append(idx[pos].astype(np.int32))
                    vals_l.append(v[pos])
            if rows_l:
                blk = sp.csr_matrix(
                    (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                    shape=(e - s, n_out),
                    dtype=np.float32,
                )
            else:
                blk = sp.csr_matrix((e - s, n_out), dtype=np.float32)
            blocks.append(blk)
        else:
            blocks.append(sp.csr_matrix(pred))

    print(
        f"HybridKernel-PM calibrated: n_views={len(views)}, rlam={best_rlam}, krr={best_krr}, weights={best_w}, delta={best_delta}",
        flush=True,
    )
    return sp.vstack(blocks, format="csc")


print("Reading h5ad files...", flush=True)
input_train_mod1 = ad.read_h5ad(par["input_train_mod1"])
input_train_mod2 = ad.read_h5ad(par["input_train_mod2"])
input_test_mod1 = ad.read_h5ad(par["input_test_mod1"])

b_tr = input_train_mod1.obs["batch"].to_numpy() if "batch" in input_train_mod1.obs.columns else None
b_te = input_test_mod1.obs["batch"].to_numpy() if "batch" in input_test_mod1.obs.columns else None

print("Running HybridKernel-PM...", flush=True)
y_pred = fit_predict_hybrid_kernel_pm(
    X_train=input_train_mod1.layers["normalized"],
    Y_train=input_train_mod2.layers["normalized"],
    X_test=input_test_mod1.layers["normalized"],
    batches_train=b_tr,
    batches_test=b_te,
    n_pcs=int(par["n_pcs"]),
    seed=int(par["seed"]),
)

adata = ad.AnnData(
    layers={"normalized": y_pred},
    obs=input_test_mod1.obs[[]],
    var=input_train_mod2.var[[]],
    uns={
        "dataset_id": input_train_mod1.uns["dataset_id"],
        "method_id": meta["name"],
    },
)

print("Storing annotated data...", flush=True)
adata.write_h5ad(par["output"], compression="gzip")
