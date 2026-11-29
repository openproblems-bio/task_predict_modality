"""OpenProblems.bio `task_predict_modality` method: Pure Raw-Counts Observer Algebra (`multiobserver`).

Enforces the Raw-Data Axiom (WE CANNOT CHANGE THE DATA, WE DO NOT KNOW WHAT IS NOISE):
  1. Drops `layers["normalized"]` on input and reads 100% unmodified raw `layers["counts"]` across ALL
     features in `input_train_mod1`, `input_train_mod2`, and `input_test_mod1` (`max_dim=None`, zero
     HVG/peak dropping, zero `sklearn`).
  2. Partitions raw Modality-1 counts into M = 3 disjoint observers (`0::3`, `1::3`, `2::3`) wrapped in
     explicit `Log1p` / `Linear` sensor units from `project.toml` (`--profile best`) or `project.strict.toml`
     (`--profile strict`) via one-time O(nnz) CSR ingest, fits `HarmonicSupervisedMultiObserver(max_dim=None, groups=batch)`,
     and persists the pure raw-unit model archive via `.save_npz()`.
  3. Reloads the `.npz` archive to predict held-out raw Modality-2 counts on `input_test_mod1`, and
     strictly AFTER `.npz` prediction maps predicted raw counts into OpenProblems' required
     `output.layers["normalized"]` evaluation slot (`log_cp10k`, `clr`, or `atac_tfidf`).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import tomllib
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
from multiobserver import (
    HarmonicSupervisedMultiObserver,
    Linear,
    Log1p,
    Observer,
    SupervisedMultiObserver,
)

## VIASH START
par = {
    "input_train_mod1": "resources_test/task_predict_modality/openproblems_neurips2021/bmmc_cite/swap/train_mod1.h5ad",
    "input_train_mod2": "resources_test/task_predict_modality/openproblems_neurips2021/bmmc_cite/swap/train_mod2.h5ad",
    "input_test_mod1": "resources_test/task_predict_modality/openproblems_neurips2021/bmmc_cite/swap/test_mod1.h5ad",
    "output": "output.h5ad",
    "seed": 0,
    "output_model": "",
    "n_panels": 3,
    "k_candidates": None,
    "n_iter": 25,
    "readout": "auto_h4",
    "use_batch": True,
    "profile": "best",
    "device": "auto",
}
meta = {"name": "observer_algebra", "resources_dir": str(Path(__file__).resolve().parent)}
## VIASH END

RES_DIR = Path(meta.get("resources_dir", Path(__file__).resolve().parent))


def _load_project_toml(profile: str = "best") -> dict:
    fname = "project.strict.toml" if str(profile).strip().lower() == "strict" else "project.toml"
    p = RES_DIR / fname
    if not p.is_file():
        p = RES_DIR / "project.toml"
    return tomllib.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _build_unit_from_spec(ospec: dict, default_label: str, default_unit: str = "log1p", default_exp: str = "row_sum") -> Linear | Log1p:
    u = str(ospec.get("unit", default_unit)).strip().lower()
    sp_pol = str(ospec.get("scale_policy", "per_channel"))
    ep_pol = str(ospec.get("exposure", default_exp))
    return Log1p(default_label, scale_policy=sp_pol, exposure=ep_pol) if u == "log1p" else Linear(default_label, scale_policy=sp_pol, exposure=ep_pol)


def _parse_cli_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean ('true' or 'false'), got {val!r}.")


def _override_par_from_cli(defaults: dict) -> dict:
    if len(sys.argv) <= 1:
        return defaults
    p = argparse.ArgumentParser(description="OpenProblems task_predict_modality: Pure Raw-Counts Observer Algebra")
    p.add_argument("--input_train_mod1", default=defaults["input_train_mod1"])
    p.add_argument("--input_train_mod2", default=defaults["input_train_mod2"])
    p.add_argument("--input_test_mod1", default=defaults["input_test_mod1"])
    p.add_argument("--output", default=defaults["output"])
    p.add_argument("--seed", type=int, default=int(defaults.get("seed") or 0))
    p.add_argument("--output_model", default=str(defaults.get("output_model") or ""))
    p.add_argument("--n_panels", type=int, default=int(defaults["n_panels"]))
    p.add_argument("--k_candidates", type=int, nargs="*", default=list(defaults.get("k_candidates") or []))
    p.add_argument("--n_iter", type=int, default=int(defaults["n_iter"]))
    p.add_argument("--readout", choices=["auto_h4", "linear"], default=str(defaults.get("readout", "auto_h4")))
    p.add_argument("--use_batch", nargs="?", const=True, default=None, type=_parse_cli_bool, help="Enable or disable hierarchical groups=batch")
    p.add_argument("--no_batch", action="store_true", help="Disable hierarchical groups=batch option")
    p.add_argument("--profile", choices=["best", "strict"], default=str(defaults.get("profile", "best")))
    p.add_argument("--device", default=str(defaults.get("device", "auto")))
    args = p.parse_args()
    out = dict(defaults)
    eff_batch = bool(defaults.get("use_batch", True)) if args.use_batch is None else bool(args.use_batch)
    if args.no_batch:
        eff_batch = False
    out.update(
        {
            "input_train_mod1": args.input_train_mod1,
            "input_train_mod2": args.input_train_mod2,
            "input_test_mod1": args.input_test_mod1,
            "output": args.output,
            "seed": args.seed,
            "output_model": args.output_model,
            "n_panels": args.n_panels,
            "k_candidates": args.k_candidates,
            "n_iter": args.n_iter,
            "readout": args.readout,
            "use_batch": eff_batch,
            "profile": args.profile,
            "device": args.device,
        }
    )
    return out


def _get_raw_counts(adata: ad.AnnData) -> sp.csr_matrix:
    """Extract unmodified raw `layers['counts']` (dropping any `layers['normalized']` variant)."""
    if "counts" in adata.layers:
        mat = adata.layers["counts"]
    elif adata.raw is not None and adata.raw.X is not None and adata.raw.shape == adata.shape:
        mat = adata.raw.X
    elif adata.X is not None:
        mat = adata.X
    else:
        raise KeyError("Expected raw `layers['counts']` in input AnnData (normalized variants are dropped).")
    return mat.tocsr().astype(np.float64) if sp.issparse(mat) else sp.csr_matrix(np.asarray(mat, dtype=np.float64))


def _map_predicted_counts_to_openproblems_slot(
    y_pred_counts: np.ndarray,
    y_tr_counts: sp.csr_matrix,
    normalization_id: str,
    *,
    target_exposure: str = "row_sum",
) -> np.ndarray:
    """Apply OpenProblems' literal output-slot definition (`clr`, `log_cp10k`, `atac_tfidf`) after `.npz` prediction."""
    norm_key = normalization_id.strip().lower()
    y_pos = np.maximum(0.0, np.nan_to_num(y_pred_counts, nan=0.0, posinf=0.0, neginf=0.0))
    n_tr = int(y_tr_counts.shape[0])

    if norm_key in ("clr", "prot_clr"):
        # OpenProblems `prot_clr` (`muon.prot.pp.clr` axis=0): log1p(counts / gmean_tr)
        gmean_tr = np.exp(np.asarray(y_tr_counts.maximum(0.0).log1p().mean(axis=0), dtype=np.float64).ravel())
        return np.log1p(y_pos / np.maximum(gmean_tr[None, :], 1e-8))

    if "tfidf" in norm_key:
        # OpenProblems `atac_tfidf` (`muon.atac.pp.tfidf`): log1p(TF) * log1p(N / col_sum)
        col_sum_tr = np.maximum(np.asarray(y_tr_counts.sum(axis=0), dtype=np.float64).ravel(), 1.0)
        log_idf = np.log1p(float(n_tr) / col_sum_tr)
        tf_scaled = y_pos if target_exposure in ("row_sum", "cp10k") else (y_pos / np.maximum(y_pos.sum(axis=1, keepdims=True), 1.0)) * 1e4
        return np.log1p(tf_scaled) * log_idf[None, :]

    # OpenProblems `log_cp10k`: when `target_exposure == 'cp10k'`, `y_pos` is already in CP10k units (`log1p(expm1(h)) == h`)
    if target_exposure == "cp10k":
        return np.log1p(y_pos)
    ref_tr = max(float(np.mean(np.asarray(y_tr_counts.sum(axis=1), dtype=np.float64).ravel())), 1.0)
    cp10k = (
        y_pos * (10000.0 / ref_tr)
        if target_exposure == "row_sum"
        else y_pos * (10000.0 / np.maximum(y_pos.sum(axis=1, keepdims=True), 1.0))
    )
    return np.log1p(cp10k)


def run(cfg: dict, method_name: str) -> None:
    print(
        ">> Reading input AnnData files (100% unmodified raw layers['counts'], "
        "dropping layers['normalized'], max_dim=None)...",
        flush=True,
    )
    ad_tr_1 = ad.read_h5ad(cfg["input_train_mod1"])
    ad_tr_2 = ad.read_h5ad(cfg["input_train_mod2"])
    ad_te_1 = ad.read_h5ad(cfg["input_test_mod1"])

    x_tr = _get_raw_counts(ad_tr_1)
    x_te = _get_raw_counts(ad_te_1)
    y_tr_csr = _get_raw_counts(ad_tr_2)

    n_tr, n_in = int(x_tr.shape[0]), int(x_tr.shape[1])
    n_te, n_out = int(x_te.shape[0]), int(y_tr_csr.shape[1])
    n_panels = max(2, min(int(cfg["n_panels"]), n_in))
    mod1_norm_id = str(ad_tr_1.uns.get("normalization_id", "log_cp10k")) or "log_cp10k"
    target_norm_id = str(ad_tr_2.uns.get("normalization_id", "log_cp10k")) or "log_cp10k"

    profile = str(cfg.get("profile", "best")).strip().lower()
    proj = _load_project_toml(profile)
    m1_spec = dict((proj.get("observer_specs") or {}).get("Mod1_Panel", {}))
    op_cfg = proj.get("openproblems") or {}
    m1_key_l = mod1_norm_id.strip().lower()
    if m1_key_l in (op_cfg.get("mod1_scale_by_slot") or {}):
        m1_spec["scale_policy"] = op_cfg["mod1_scale_by_slot"][m1_key_l]
    if m1_key_l in (op_cfg.get("mod1_exposure_by_slot") or {}):
        m1_spec["exposure"] = op_cfg["mod1_exposure_by_slot"][m1_key_l]
    m1_unit = _build_unit_from_spec(m1_spec, "counts_mod1", "log1p", "none")
    slot_exp_map = op_cfg.get("target_exposure_by_slot") or {}
    slot_sc_map = op_cfg.get("target_scale_by_slot") or {}
    t_unit_str = str(proj.get("target_unit", "log1p")).strip().lower()
    norm_key_l = target_norm_id.strip().lower()
    t_exp_str = str(slot_exp_map.get(norm_key_l, proj.get("target_exposure", "none")))
    t_sc_str = str(slot_sc_map.get(norm_key_l, proj.get("target_scale_policy", "isotropic")))
    m2_unit = _build_unit_from_spec(
        {"unit": t_unit_str, "scale_policy": t_sc_str, "exposure": t_exp_str}, "counts_mod2", "log1p", t_exp_str
    )

    print(
        f">> Partitioning ALL {n_in} raw Modality-1 count channels into {n_panels} disjoint observers "
        f"(profile={profile!r}, N_tr={n_tr}, N_te={n_te}, D_out={n_out}, mod1_unit={m1_unit!r}, mod2_unit={m2_unit!r}, slot={target_norm_id!r})...",
        flush=True,
    )
    views_tr = {
        f"Mod1_Panel_{p_idx + 1}": Observer(x_tr[:, p_idx::n_panels], m1_unit)
        for p_idx in range(n_panels)
    }
    views_te = {
        f"Mod1_Panel_{p_idx + 1}": Observer(x_te[:, p_idx::n_panels], m1_unit)
        for p_idx in range(n_panels)
    }

    groups_tr = None
    groups_te = None
    if bool(cfg.get("use_batch", True)) and "batch" in ad_tr_1.obs and "batch" in ad_te_1.obs:
        b_tr = ad_tr_1.obs["batch"].astype(str).to_numpy()
        b_te = ad_te_1.obs["batch"].astype(str).to_numpy()
        if len(np.unique(b_tr)) >= 2:
            groups_tr = b_tr
            groups_te = b_te

    joint_pol = str(proj.get("allow_joint", "force_false")).strip().lower()
    joint_flag = joint_pol != "force_false"
    sum_d = sum(int(w.data.shape[1]) for w in views_tr.values())
    max_d = max(int(w.data.shape[1]) for w in views_tr.values())
    max_k = min(sum_d - max_d, n_tr - 5) if not joint_flag else min(sum_d - max_d, max(4, n_out), n_tr - 5)
    raw_cands = cfg.get("k_candidates") or op_cfg.get("k_candidates") or []
    k_cands = ([int(k) for k in raw_cands if 1 <= int(k) <= max_k] or None) if raw_cands else None
    readout_mode = str(cfg.get("readout", "auto_h4"))
    dev_spec = str(cfg.get("device", "auto"))

    if readout_mode == "auto_h4":
        print(
            f">> Fitting HarmonicSupervisedMultiObserver on pure raw counts "
            f"(joint={joint_flag}, harmonics='auto', max_dim=None, groups={groups_tr is not None}, k_candidates={k_cands})...",
            flush=True,
        )
        mdl: HarmonicSupervisedMultiObserver | SupervisedMultiObserver = HarmonicSupervisedMultiObserver(
            k=None,
            harmonics="auto",
            harmonics_candidates=None,
            include_interactions=True,
            joint=joint_flag,
            k_candidates=k_cands,
            max_dim=None,
            n_iter=int(cfg["n_iter"]),
            device=dev_spec,
        ).fit(views_tr, Observer(y_tr_csr, m2_unit), groups=groups_tr, allow_monotonic=True)
        print(
            f">> Selected latent k_={mdl.k_}, MacKay harmonics_={mdl.harmonics_} "
            f"(evidence={mdl.harmonic_evidence_})",
            flush=True,
        )
    else:
        print(
            f">> Fitting SupervisedMultiObserver on pure raw counts "
            f"(joint={joint_flag}, max_dim=None, groups={groups_tr is not None}, k_candidates={k_cands})...",
            flush=True,
        )
        mdl = SupervisedMultiObserver(
            k=None,
            joint=joint_flag,
            k_candidates=k_cands,
            max_dim=None,
            n_iter=int(cfg["n_iter"]),
            device=dev_spec,
        ).fit(views_tr, Observer(y_tr_csr, m2_unit), groups=groups_tr, allow_monotonic=True)
        print(f">> Selected latent k_={mdl.k_}", flush=True)

    # Persist pure raw-counts `.npz` archive and predict raw counts from the reloaded `.npz` model
    out_model_str = str(cfg.get("output_model") or "").strip()
    with tempfile.TemporaryDirectory(prefix="mo_raw_npz_") as tmp_npz_dir:
        npz_path = Path(out_model_str) if out_model_str else (Path(tmp_npz_dir) / "raw_counts_model.npz")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        mdl.save_npz(npz_path)
        if out_model_str:
            print(f">> Saved pure raw-counts MultiObserver .npz -> {npz_path}", flush=True)
        loaded_cls = HarmonicSupervisedMultiObserver if readout_mode == "auto_h4" else SupervisedMultiObserver
        mdl_loaded = loaded_cls.load_npz(npz_path, device=dev_spec)
        y_pred_raw_counts = mdl_loaded.predict(views_te, groups=groups_te).mean

    # Strictly AFTER `.npz` raw-count prediction, map into OpenProblems' required output evaluation slot
    y_pred_norm = _map_predicted_counts_to_openproblems_slot(
        y_pred_raw_counts,
        y_tr_csr,
        target_norm_id,
        target_exposure=m2_unit.exposure,
    )
    y_pred_norm = np.nan_to_num(y_pred_norm, nan=0.0, posinf=0.0, neginf=0.0)

    output = ad.AnnData(
        layers={"normalized": sp.csc_matrix(y_pred_norm)},
        obs=ad_te_1.obs[[]].copy(),
        var=ad_tr_2.var[[]].copy(),
        uns={
            "dataset_id": str(ad_tr_1.uns.get("dataset_id", "unknown")),
            "method_id": str(method_name),
        },
    )
    print(
        f">> Post-.npz mapped raw counts -> {target_norm_id!r} slot {y_pred_norm.shape} -> {cfg['output']}",
        flush=True,
    )
    output.write_h5ad(cfg["output"], compression="gzip")


if __name__ == "__main__":
    run(_override_par_from_cli(par), meta["name"])
