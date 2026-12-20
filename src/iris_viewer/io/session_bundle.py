"""Self-contained companion session bundle (<stem>.iris_session/) persistence.

Flushes in-memory segmentation masks, Final Curated Mask decisions, unsaved tissue
boundaries, workspace-cached sidecars, trained Tissue QC models, dual master/features
cohort tables, Manual Gating trees, HITL Ensemble Studio models/adjudications, and
Spatial Analyzer ROIs/results/overlays alongside <stem>.json for 100% portability.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from iris_common.logging import iris_log, log_warn
from iris_viewer.core.layers import get_layer_sample_name, get_layer_type
from iris_viewer.engine.artifact_qc import (
    coerce_region_classes,
    load_artifact_classifier,
    save_artifact_classifier,
)
from iris_viewer.engine.curation import FINAL_CURATED_MASK_NAME, CuratedMaskState
from iris_viewer.io.mask_store import (
    _is_inside_workspaces_cache,
    discover_saved_masks_in_directory,
    load_annotated_regions_mask_for_sample,
    load_exclusion_mask_for_sample,
    load_region_annotations_for_sample,
    load_saved_pipeline_mask,
    load_saved_sample_masks,
    resolve_sidecar_read_path,
    save_annotated_regions_mask_for_sample,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
    save_region_annotations_for_sample,
)


def get_session_bundle_dir(session_file: Union[str, Path]) -> Path:
    """Return companion ``<stem>.iris_session`` directory path for *session_file*."""
    p = Path(session_file)
    return p.with_name(f"{p.stem}.iris_session")


def adata_requires_h5ad(adata: Any) -> bool:
    """Return True when *adata* has layers, obsp, non-spatial obsm, custom uns, or custom var."""
    if adata is None:
        return False
    layers = getattr(adata, "layers", None)
    if layers is not None and len(layers) > 0:
        return True
    obsp = getattr(adata, "obsp", None)
    if obsp is not None and len(obsp) > 0:
        return True
    obsm = getattr(adata, "obsm", None)
    if obsm is not None and any(str(k) != "spatial" for k in obsm.keys()):
        return True
    uns = getattr(adata, "uns", None)
    if uns is not None and any(str(k) != "iris" for k in uns.keys()):
        return True
    var = getattr(adata, "var", None)
    if isinstance(var, pd.DataFrame) and any(
        str(c) not in {"marker", "modality"} for c in var.columns
    ):
        return True
    return False


def _unpack_entry(entry: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if isinstance(entry, dict):
        nuc = entry.get("nuclear")
        cyto = entry.get("cytoplasm")
        return (
            np.asarray(nuc) if nuc is not None else None,
            np.asarray(cyto) if cyto is not None else None,
        )
    if hasattr(entry, "shape") and hasattr(entry, "dtype"):
        return np.asarray(entry), None
    return None, None


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        c_res = child.expanduser().resolve()
        p_res = parent.expanduser().resolve()
        return c_res == p_res or p_res in c_res.parents
    except OSError:
        return False


def _safe_key(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(raw))
    return cleaned.strip("_") or "sample"


def _write_json_atomic(target: Path, payload: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _collect_all_session_samples(ctrl: Any) -> List[str]:
    state = getattr(ctrl, "state", None)
    if state is None:
        return []
    seen: List[str] = []

    def _add(name: Any) -> None:
        s = str(name or "").strip()
        if s and s != "__default__" and s not in seen:
            seen.append(s)

    for mapping_attr in (
        "file_map",
        "sample_layers_map",
        "mosaic_core_slots",
        "multi_sample_images",
        "batch_results",
        "masks_map",
        "saved_mask_index",
        "artifact_annotations",
        "annotated_region_masks",
        "exclusion_masks",
        "artifact_class_maps",
    ):
        m = getattr(state, mapping_attr, None)
        if isinstance(m, dict):
            for k in m.keys():
                _add(k)
    for s in getattr(state, "active_canvas_samples", None) or ():
        _add(s)
    _add(getattr(state, "current_sample_name", None))
    return seen


def _flush_masks_and_qc_to_bundle(ctrl: Any, bundle_dir: Path) -> Optional[Path]:
    """Persist all in-memory and disk segmentation/Tissue-QC masks into ``<bundle>/iris_masks``."""
    state = getattr(ctrl, "state", None)
    if state is None:
        return None

    viewer = getattr(ctrl, "viewer", None)
    if viewer is not None and hasattr(ctrl, "_sync_annotations_from_layer"):
        ann_lname = getattr(ctrl, "_ARTIFACT_ANNOTATIONS_LAYER", "Artifact QC Annotations")
        if ann_lname in viewer.layers:
            lyr = viewer.layers[ann_lname]
            if getattr(lyr, "data", None):
                try:
                    ctrl._sync_annotations_from_layer(lyr)
                except Exception:
                    pass

    bundle_masks_dir = bundle_dir / "iris_masks"
    written_any = False
    written_Sample_methods: Dict[str, set[str]] = {}

    def _save_mask(sn: str, method: str, nuc: Optional[np.ndarray], cyto: Optional[np.ndarray]) -> None:
        nonlocal written_any
        if not sn or not method or (nuc is None and cyto is None):
            return
        try:
            saved_p = save_pipeline_mask_for_sample(bundle_masks_dir, sn, method, nuc, cyto)
            if saved_p is not None:
                written_any = True
                written_Sample_methods.setdefault(sn, set()).add(method)
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Could not bundle mask '{method}' for '{sn}': {exc}")

    all_samples = _collect_all_session_samples(ctrl)
    cur_sample = getattr(state, "current_sample_name", None)
    if not cur_sample and len(all_samples) == 1:
        cur_sample = all_samples[0]
    if not cur_sample and getattr(state, "segmentation_results", None):
        cur_sample = "Sample"
        if cur_sample not in all_samples:
            all_samples.append(cur_sample)

    if cur_sample:
        seg_res = getattr(state, "segmentation_results", None) or {}
        for m_name, entry in seg_res.items():
            nuc, cyto = _unpack_entry(entry)
            _save_mask(cur_sample, str(m_name), nuc, cyto)
        if not seg_res:
            c_nuc = getattr(state, "current_mask", None)
            c_cyto = getattr(state, "cytoplasm_mask", None)
            if c_nuc is not None or c_cyto is not None:
                fallback_m = str(getattr(state, "active_segmentation_method", None) or "Loaded")
                _save_mask(cur_sample, fallback_m, c_nuc, c_cyto)

    for attr_name in ("batch_results", "_sample_seg_results"):
        b_map = getattr(state, attr_name, None)
        if not isinstance(b_map, dict):
            continue
        for sn, m_dict in b_map.items():
            if not isinstance(m_dict, dict):
                continue
            for m_name, entry in m_dict.items():
                if m_name in written_Sample_methods.get(str(sn), set()):
                    continue
                nuc, cyto = _unpack_entry(entry)
                if nuc is not None or cyto is not None:
                    _save_mask(str(sn), str(m_name), nuc, cyto)
                elif isinstance(entry, dict) and entry.get("saved_path"):
                    sp = Path(entry["saved_path"])
                    if sp.is_file():
                        loaded = load_saved_pipeline_mask(sp)
                        _save_mask(str(sn), str(m_name), loaded.get("nuclear"), loaded.get("cytoplasm"))

    msvc = getattr(ctrl, "multi_sample_svc", None)
    cached_cores = getattr(msvc, "_mosaic_cached_cores", None) if msvc is not None else None
    if isinstance(cached_cores, dict):
        fallback_m = str(getattr(state, "active_segmentation_method", None) or "Loaded")
        for sn, c_entry in cached_cores.items():
            if not isinstance(c_entry, dict) or written_Sample_methods.get(str(sn)):
                continue
            c_nuc = c_entry.get("nuc_mask")
            c_cyto = c_entry.get("cyto_mask")
            if c_nuc is not None or c_cyto is not None:
                _save_mask(str(sn), fallback_m, c_nuc, c_cyto)

    saved_idx = getattr(state, "saved_mask_index", None) or {}
    img_dir = getattr(state, "image_dir", None)
    mask_root = getattr(state, "saved_masks_dir", None)
    for sn in all_samples:
        already = written_Sample_methods.get(sn, set())
        idx_entries = saved_idx.get(sn) if isinstance(saved_idx, dict) else None
        if isinstance(idx_entries, dict):
            for m_name, p_path in idx_entries.items():
                if m_name in already or p_path is None:
                    continue
                pp = Path(p_path)
                if pp.is_file():
                    loaded = load_saved_pipeline_mask(pp)
                    _save_mask(sn, str(m_name), loaded.get("nuclear"), loaded.get("cytoplasm"))
        sn_img_dir = img_dir
        if sn_img_dir is None and sn in (getattr(state, "file_map", None) or {}):
            sn_img_dir = Path(state.file_map[sn]).parent
        if sn_img_dir is not None or mask_root is not None:
            try:
                disk_masks = load_saved_sample_masks(
                    sn_img_dir,
                    sn,
                    mask_root=mask_root,
                    discovered_entries=idx_entries if isinstance(idx_entries, dict) else None,
                )
            except Exception:
                disk_masks = {}
            for m_name, entry in disk_masks.items():
                if m_name not in written_Sample_methods.get(sn, set()):
                    _save_mask(sn, str(m_name), entry.get("nuclear"), entry.get("cytoplasm"))

        if not written_Sample_methods.get(sn):
            mm_arr = (getattr(state, "masks_map", None) or {}).get(sn)
            if mm_arr is not None:
                fallback_m = str(getattr(state, "active_segmentation_method", None) or "Loaded")
                _save_mask(sn, fallback_m, np.asarray(mm_arr), None)

    specs_dicts = [
        s.to_dict() for s in coerce_region_classes(getattr(state, "region_classes", None))
    ]
    for sn in all_samples:
        sn_dir = img_dir
        if sn_dir is None and sn in (getattr(state, "file_map", None) or {}):
            sn_dir = Path(state.file_map[sn]).parent

        anns = (getattr(state, "artifact_annotations", None) or {}).get(sn)
        if not anns and (sn_dir is not None or mask_root is not None):
            try:
                anns, _ = load_region_annotations_for_sample(sn_dir, sn, mask_root=mask_root)
            except Exception:
                anns = None
        if anns:
            try:
                save_region_annotations_for_sample(
                    bundle_masks_dir, sn, anns, region_classes=specs_dicts
                )
                written_any = True
            except Exception:
                pass

        ann_mask = (getattr(state, "annotated_region_masks", None) or {}).get(sn)
        if ann_mask is None and (sn_dir is not None or mask_root is not None):
            try:
                ann_mask, _ = load_annotated_regions_mask_for_sample(
                    sn_dir, sn, mask_root=mask_root
                )
            except Exception:
                ann_mask = None
        if ann_mask is not None and np.any(np.asarray(ann_mask) > 0):
            try:
                save_annotated_regions_mask_for_sample(
                    bundle_masks_dir, sn, np.asarray(ann_mask), region_classes=specs_dicts
                )
                written_any = True
            except Exception:
                pass

        excl_mask = (getattr(state, "exclusion_masks", None) or {}).get(sn)
        cls_map = (getattr(state, "artifact_class_maps", None) or {}).get(sn)
        if excl_mask is None and (sn_dir is not None or mask_root is not None):
            try:
                excl_mask, cls_map = load_exclusion_mask_for_sample(
                    sn_dir, sn, mask_root=mask_root
                )
            except Exception:
                excl_mask, cls_map = None, None
        if excl_mask is not None and (
            np.any(np.asarray(excl_mask) > 0)
            or (cls_map is not None and np.any(np.asarray(cls_map) > 0))
        ):
            try:
                save_exclusion_mask_for_sample(
                    bundle_masks_dir,
                    sn,
                    np.asarray(excl_mask),
                    np.asarray(cls_map) if cls_map is not None else None,
                    region_classes=specs_dicts,
                )
                written_any = True
            except Exception:
                pass

    return bundle_masks_dir if written_any and bundle_masks_dir.is_dir() else None


def _save_curation_states(ctrl: Any, bundle_dir: Path, bundle_masks_dir: Optional[Path]) -> None:
    """Serialize ``review_svc._curated_states`` decisions and manual region patches."""
    state = getattr(ctrl, "state", None)
    review_svc = getattr(ctrl, "review_svc", None)
    curated_map: Dict[str, CuratedMaskState] = {}
    raw_states = getattr(review_svc, "_curated_states", None)
    if isinstance(raw_states, dict):
        for k, v in raw_states.items():
            if isinstance(v, CuratedMaskState):
                curated_map[str(k)] = v
    live_cur = getattr(state, "curated_mask_state", None) if state is not None else None
    if isinstance(live_cur, CuratedMaskState):
        cur_s = (
            getattr(state, "_curated_sample_name", None)
            or getattr(state, "current_sample_name", None)
            or "__default__"
        )
        curated_map.setdefault(str(cur_s), live_cur)

    if not curated_map:
        return

    eff_masks_dir = bundle_masks_dir or (bundle_dir / "iris_masks")
    npz_dir = bundle_dir / "curation_masks"
    npz_dir.mkdir(parents=True, exist_ok=True)
    serialized: Dict[str, Any] = {}

    for idx, (sample_key, cstate) in enumerate(curated_map.items()):
        eff_sn = sample_key
        if eff_sn == "__default__":
            eff_sn = getattr(state, "current_sample_name", None) or "Sample"
        try:
            save_pipeline_mask_for_sample(
                eff_masks_dir,
                eff_sn,
                FINAL_CURATED_MASK_NAME,
                cstate.nuclear,
                cstate.cytoplasm,
            )
        except Exception:
            pass

        npz_arrays: Dict[str, np.ndarray] = {}
        if cstate.source_map is not None:
            npz_arrays["source_map"] = np.asarray(cstate.source_map)

        manual_meta: Dict[str, Any] = {}
        for rid, m_entry in (cstate.manual_region_masks or {}).items():
            rid_str = str(int(rid))
            if isinstance(m_entry, dict):
                polys_raw = m_entry.get("polygons_yx") or m_entry.get("polygons") or []
                polys_json = [
                    np.asarray(p, dtype=float).tolist()
                    for p in polys_raw
                    if p is not None and np.asarray(p).ndim == 2 and len(p) >= 3
                ]
                m_json: Dict[str, Any] = {"polygons_yx": polys_json}
                if m_entry.get("bbox") is not None:
                    m_json["bbox"] = [int(v) for v in m_entry["bbox"]]
                if m_entry.get("cyto_radius_px") is not None:
                    m_json["cyto_radius_px"] = int(m_entry["cyto_radius_px"])
                if m_entry.get("nuclear") is not None:
                    k_n = f"manual_{rid_str}_nuc"
                    npz_arrays[k_n] = np.asarray(m_entry["nuclear"])
                    m_json["nuclear_key"] = k_n
                if m_entry.get("cytoplasm") is not None:
                    k_c = f"manual_{rid_str}_cyto"
                    npz_arrays[k_c] = np.asarray(m_entry["cytoplasm"])
                    m_json["cytoplasm_key"] = k_c
                manual_meta[rid_str] = m_json
            elif isinstance(m_entry, (list, tuple)):
                manual_meta[rid_str] = {
                    "polygons_yx": [
                        np.asarray(p, dtype=float).tolist()
                        for p in m_entry
                        if p is not None and np.asarray(p).ndim == 2 and len(p) >= 3
                    ]
                }

        npz_name: Optional[str] = None
        if npz_arrays:
            npz_name = f"{idx:03d}_{_safe_key(eff_sn)}.npz"
            np.savez_compressed(str(npz_dir / npz_name), **npz_arrays)

        serialized[sample_key] = {
            "sample_name": eff_sn,
            "base_method": str(cstate.base_method),
            "method_legend": [str(m) for m in (cstate.method_legend or [])],
            "curated_regions_count": int(cstate.curated_regions_count),
            "roi_splices_count": int(cstate.roi_splices_count),
            "cell_source_methods": {
                str(int(k)): str(v) for k, v in (cstate.cell_source_methods or {}).items()
            },
            "region_decisions": {
                str(int(k)): str(v) for k, v in (cstate.region_decisions or {}).items()
            },
            "cell_region_ids": {
                str(int(k)): int(v) for k, v in (cstate.cell_region_ids or {}).items()
            },
            "manual_region_masks": manual_meta,
            "npz_file": npz_name,
        }

    _write_json_atomic(bundle_dir / "curation_states.json", serialized)


def _restore_curation_states(ctrl: Any, bundle_dir: Path) -> None:
    """Restore ``review_svc._curated_states`` and active sample's ``Final Curated Mask``."""
    curation_json = bundle_dir / "curation_states.json"
    if not curation_json.is_file():
        return
    state = getattr(ctrl, "state", None)
    review_svc = getattr(ctrl, "review_svc", None)
    if state is None or review_svc is None:
        return
    try:
        with open(curation_json, "r", encoding="utf-8") as fh:
            raw_map = json.load(fh)
    except Exception as exc:
        log_warn("IRIS-Viewer", "Session", f"Failed reading curation_states.json: {exc}")
        return
    if not isinstance(raw_map, dict):
        return

    bundle_masks_dir = bundle_dir / "iris_masks"
    npz_dir = bundle_dir / "curation_masks"
    cur_sample = getattr(state, "current_sample_name", None)
    restored_states: Dict[str, CuratedMaskState] = {}

    for sample_key, meta in raw_map.items():
        if not isinstance(meta, dict):
            continue
        eff_sn = str(meta.get("sample_name") or sample_key)
        nuc: Optional[np.ndarray] = None
        cyto: Optional[np.ndarray] = None
        if eff_sn == cur_sample and FINAL_CURATED_MASK_NAME in getattr(
            state, "segmentation_results", {}
        ):
            nuc, cyto = _unpack_entry(state.segmentation_results[FINAL_CURATED_MASK_NAME])
        if nuc is None and bundle_masks_dir.is_dir():
            loaded = load_saved_sample_masks(
                getattr(state, "image_dir", None),
                eff_sn,
                mask_root=bundle_masks_dir,
                pipeline_names=[FINAL_CURATED_MASK_NAME],
            )
            if FINAL_CURATED_MASK_NAME in loaded:
                nuc = loaded[FINAL_CURATED_MASK_NAME].get("nuclear")
                cyto = loaded[FINAL_CURATED_MASK_NAME].get("cytoplasm")
        if nuc is None:
            continue

        npz_data: Dict[str, np.ndarray] = {}
        npz_name = meta.get("npz_file")
        if npz_name and (npz_dir / str(npz_name)).is_file():
            try:
                with np.load(str(npz_dir / str(npz_name)), allow_pickle=False) as zf:
                    npz_data = {k: zf[k] for k in zf.files}
            except Exception:
                npz_data = {}

        source_map = npz_data.get("source_map")
        if source_map is None or source_map.shape != nuc.shape:
            source_map = np.where(nuc > 0, np.uint8(1), np.uint8(0))

        manual_restored: Dict[int, Dict[str, Any]] = {}
        for rid_str, m_info in (meta.get("manual_region_masks") or {}).items():
            if not isinstance(m_info, dict):
                continue
            rid = int(rid_str)
            entry_out: Dict[str, Any] = {
                "polygons_yx": [
                    np.asarray(p, dtype=float)
                    for p in (m_info.get("polygons_yx") or [])
                    if p is not None and len(p) >= 3
                ]
            }
            if "bbox" in m_info:
                entry_out["bbox"] = tuple(int(v) for v in m_info["bbox"])
            if "cyto_radius_px" in m_info:
                entry_out["cyto_radius_px"] = int(m_info["cyto_radius_px"])
            nk = m_info.get("nuclear_key")
            if nk and nk in npz_data:
                entry_out["nuclear"] = npz_data[nk]
            ck = m_info.get("cytoplasm_key")
            if ck and ck in npz_data:
                entry_out["cytoplasm"] = npz_data[ck]
            manual_restored[rid] = entry_out

        cstate = CuratedMaskState(
            nuclear=np.asarray(nuc, dtype=np.uint32),
            cytoplasm=np.asarray(cyto, dtype=np.uint32) if cyto is not None else None,
            base_method=str(meta.get("base_method") or "Base"),
            method_legend=[str(m) for m in (meta.get("method_legend") or [])],
            source_map=np.asarray(source_map, dtype=np.uint8),
            curated_regions_count=int(meta.get("curated_regions_count", 0)),
            cell_source_methods={
                int(k): str(v) for k, v in (meta.get("cell_source_methods") or {}).items()
            },
            region_decisions={
                int(k): str(v) for k, v in (meta.get("region_decisions") or {}).items()
            },
            roi_splices_count=int(meta.get("roi_splices_count", 0)),
            cell_region_ids={
                int(k): int(v) for k, v in (meta.get("cell_region_ids") or {}).items()
            },
            manual_region_masks=manual_restored,
        )
        restored_states[sample_key] = cstate
        if eff_sn != sample_key:
            restored_states.setdefault(eff_sn, cstate)

    if not restored_states:
        return

    if isinstance(getattr(review_svc, "_curated_states", None), dict):
        review_svc._curated_states.update(restored_states)

    active_cstate = (
        restored_states.get(str(cur_sample))
        if cur_sample
        else None
    ) or restored_states.get("__default__")
    if active_cstate is not None:
        state.curated_mask_state = active_cstate
        state._curated_sample_name = cur_sample
        state.segmentation_results[FINAL_CURATED_MASK_NAME] = {
            "nuclear": active_cstate.nuclear,
            "cytoplasm": active_cstate.cytoplasm,
        }
        if cur_sample:
            state.masks_map[cur_sample] = active_cstate.nuclear
        n_cells = (
            int(np.sum(np.unique(active_cstate.nuclear) > 0))
            if active_cstate.nuclear.size > 0
            else 0
        )
        status_txt = (
            f"Final Mask: {FINAL_CURATED_MASK_NAME} "
            f"({n_cells:,} cells | base={active_cstate.base_method} | "
            f"{active_cstate.curated_regions_count} region(s) curated)"
        )
        dp = getattr(ctrl, "disagreement_panel", None)
        if dp is not None:
            if hasattr(dp, "set_final_mask_status"):
                dp.set_final_mask_status(status_txt, active=True)
            elif hasattr(dp, "lbl_final_mask_status"):
                dp.lbl_final_mask_status.setText(status_txt)
            if hasattr(dp, "_refresh_hotspot_curation_bar"):
                dp._refresh_hotspot_curation_bar()


def _flush_boundaries_and_subsets_to_bundle(
    ctrl: Any,
    bundle_dir: Path,
    prev_bundle_dir: Optional[Union[str, Path]] = None,
) -> None:
    """Flush live ``Boundary - <sample>`` shapes and copy sidecar boundaries/subsets into bundle."""
    state = getattr(ctrl, "state", None)
    if state is None:
        return
    viewer = getattr(ctrl, "viewer", None)
    bnd_dir = bundle_dir / "boundaries"
    saved_boundary_samples: set[str] = set()

    if viewer is not None:
        for lyr in getattr(viewer, "layers", []):
            lname = str(getattr(lyr, "name", "") or "")
            ltype = get_layer_type(lyr)
            if ltype != "tissue_boundary" and not lname.startswith("Boundary - "):
                continue
            sn = get_layer_sample_name(lyr)
            if not sn and lname.startswith("Boundary - "):
                sn = lname[len("Boundary - ") :].strip()
            if not sn:
                sn = getattr(state, "current_sample_name", None) or "Sample"
            data = getattr(lyr, "data", None)
            if data is None or len(data) == 0:
                continue
            incl_list = [
                np.asarray(poly, dtype=float).tolist()
                for poly in data
                if poly is not None and len(poly) >= 3
            ]
            if not incl_list:
                continue
            meta = getattr(lyr, "metadata", None)
            raw_excl = meta.get("exclusion_polygons", []) if isinstance(meta, dict) else []
            excl_list = [
                np.asarray(poly, dtype=float).tolist()
                for poly in (raw_excl or [])
                if poly is not None and len(poly) >= 3
            ]
            sc_arr = getattr(lyr, "scale", (1.0, 1.0))
            sc_val = float(sc_arr[0]) if sc_arr is not None and len(sc_arr) > 0 else 1.0
            _write_json_atomic(
                bnd_dir / f"{sn}_boundary.json",
                {
                    "sample_name": sn,
                    "vertices": incl_list[0],
                    "inclusion_polygons": incl_list,
                    "exclusion_polygons": excl_list,
                    "scale": sc_val,
                },
            )
            saved_boundary_samples.add(sn)

    prev_b_path = (
        Path(prev_bundle_dir)
        if prev_bundle_dir is not None and Path(prev_bundle_dir).is_dir()
        else None
    )
    img_dir = getattr(state, "image_dir", None)
    file_map = getattr(state, "file_map", None) or {}
    for sn in _collect_all_session_samples(ctrl):
        if sn in saved_boundary_samples:
            continue
        src_bnd: Optional[Path] = None
        if prev_b_path is not None:
            prev_cand = prev_b_path / "boundaries" / f"{sn}_boundary.json"
            if prev_cand.is_file():
                src_bnd = prev_cand
        f_p = file_map.get(sn)
        if src_bnd is None and f_p is not None:
            cand = Path(f_p).with_name(f"{sn}_boundary.json")
            if cand.is_file():
                src_bnd = cand
            else:
                src_bnd = resolve_sidecar_read_path(Path(f_p).parent, f"{sn}_boundary.json")
        if src_bnd is None and img_dir is not None:
            src_bnd = resolve_sidecar_read_path(Path(img_dir), f"{sn}_boundary.json")
        if src_bnd is not None and src_bnd.is_file():
            bnd_dir.mkdir(parents=True, exist_ok=True)
            dst_bnd = bnd_dir / f"{sn}_boundary.json"
            if src_bnd.resolve() != dst_bnd.resolve():
                shutil.copy2(str(src_bnd), str(dst_bnd))

    subsets_dir = bundle_dir / "subsets"
    for sn, f_p in list(file_map.items()):
        if f_p is None:
            continue
        fp = Path(f_p)
        if not fp.is_file() and prev_b_path is not None:
            prev_sub = prev_b_path / "subsets" / fp.name
            if prev_sub.is_file():
                fp = prev_sub
        if not fp.is_file():
            continue
        is_cached_subset = _is_inside_workspaces_cache(fp) or (
            fp.name.endswith(("_subset_image.tiff", "_standardized_image.tiff"))
            and (img_dir is None or not _is_subpath(fp, Path(img_dir)))
        )
        if is_cached_subset:
            subsets_dir.mkdir(parents=True, exist_ok=True)
            dst = subsets_dir / fp.name
            if fp.resolve() != dst.resolve():
                shutil.copy2(str(fp), str(dst))
            if prev_b_path is not None and _is_subpath(fp, prev_b_path):
                file_map[sn] = dst
    if prev_b_path is not None and (prev_b_path / "subsets").is_dir():
        for prev_sub in (prev_b_path / "subsets").iterdir():
            if not prev_sub.is_file():
                continue
            subsets_dir.mkdir(parents=True, exist_ok=True)
            dst = subsets_dir / prev_sub.name
            if not dst.exists() and prev_sub.resolve() != dst.resolve():
                shutil.copy2(str(prev_sub), str(dst))


def _save_hitl_studio_to_bundle(ctrl: Any, bundle_dir: Path) -> None:
    """Persist open/cached ``HITLEnsembleStudioDialog`` AnnData, Stage 2 models, and review queue."""
    pp = getattr(ctrl, "phenotyper_panel", None)
    dlg = getattr(pp, "ensemble_studio_dialog", None) if pp is not None else None
    if dlg is None or not isinstance(getattr(dlg, "review_round", None), int):
        return

    prior_df = getattr(dlg, "prior_df", None)
    has_prior = isinstance(prior_df, pd.DataFrame) and not prior_df.empty
    df_working = getattr(dlg, "df_working", None)
    has_working = isinstance(df_working, pd.DataFrame) and not df_working.empty
    conv_df = getattr(dlg, "convergence_df", None)
    has_conv = isinstance(conv_df, pd.DataFrame) and not conv_df.empty
    adata = getattr(dlg, "adata", None)
    s1 = getattr(dlg, "stage1_res", None)
    s2 = getattr(dlg, "stage2_res", None)
    roles = getattr(dlg, "channel_roles", None)

    if not (has_prior or has_working or has_conv or adata is not None or s1 is not None or s2 is not None):
        return

    hitl_dir = bundle_dir / "hitl_studio"
    hitl_dir.mkdir(parents=True, exist_ok=True)

    meta: Dict[str, Any] = {
        "review_round": int(dlg.review_round),
        "channel_roles": {str(k): str(v) for k, v in (roles or {}).items()},
    }
    export_fn = getattr(dlg, "export_ui_state", None)
    if callable(export_fn):
        ui_cfg = export_fn()
        if isinstance(ui_cfg, dict):
            meta["ui_state"] = ui_cfg

    if has_prior:
        meta["prior_matrix"] = {
            "cell_types": [str(i) for i in prior_df.index],
            "markers": [str(c) for c in prior_df.columns],
            "values": np.asarray(prior_df.to_numpy(dtype=float), dtype=float).tolist(),
        }

    if adata is not None:
        try:
            from iris_common.anndata_io import write_spatial_anndata

            write_spatial_anndata(adata, hitl_dir / "hitl_adata.h5ad")
            meta["has_adata"] = True
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Could not write HITL AnnData: {exc}")

    if has_working:
        try:
            w_attrs = dict(getattr(df_working, "attrs", {}) or {})
            ens_probs = w_attrs.get("ensemble_probs")
            if isinstance(ens_probs, np.ndarray):
                np.save(str(hitl_dir / "ensemble_probs.npy"), ens_probs)
                meta["has_ensemble_probs"] = True
            ens_weights = w_attrs.get("ensemble_weights")
            if isinstance(ens_weights, dict):
                meta["ensemble_weights"] = {
                    str(k): float(v) for k, v in ens_weights.items() if np.isfinite(float(v))
                }
            ens_classes = w_attrs.get("ensemble_classes")
            if isinstance(ens_classes, (list, tuple)):
                meta["ensemble_classes"] = [str(c) for c in ens_classes]
            df_w_clean = df_working.copy(deep=False)
            df_w_clean.attrs = {}
            df_w_clean.to_parquet(str(hitl_dir / "df_working.parquet"), index=False)
            meta["has_df_working"] = True
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Could not write HITL df_working: {exc}")

    if has_conv:
        try:
            conv_clean = conv_df.copy(deep=False)
            conv_clean.attrs = {}
            conv_clean.to_parquet(str(hitl_dir / "convergence_df.parquet"), index=False)
            meta["has_convergence_df"] = True
        except Exception:
            pass

    cal_df = getattr(s1, "cal_thresh_df", None) if s1 is not None else None
    if isinstance(cal_df, pd.DataFrame) and not cal_df.empty:
        try:
            cal_clean = cal_df.copy(deep=False)
            cal_clean.attrs = {}
            cal_clean.to_parquet(str(hitl_dir / "cal_thresh_df.parquet"), index=True)
            meta["has_cal_thresh_df"] = True
        except Exception:
            pass

    if s2 is not None and getattr(s2, "models", None):
        try:
            from iris_phenotyper.hitl_ensemble import save_model_bundle

            models_dir = bundle_dir / "hitl_models"
            save_model_bundle(s2, models_dir)
            meta["has_stage2_bundle"] = True
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Could not save HITL Stage 2 bundle: {exc}")

    _write_json_atomic(hitl_dir / "studio_meta.json", meta)


def _restore_hitl_studio_from_bundle(ctrl: Any, bundle_dir: Path) -> None:
    """Rehydrate ``HITLEnsembleStudioDialog`` from ``<bundle>/hitl_studio`` & ``hitl_models``."""
    hitl_dir = bundle_dir / "hitl_studio"
    meta_file = hitl_dir / "studio_meta.json"
    if not meta_file.is_file():
        return
    pp = getattr(ctrl, "phenotyper_panel", None)
    if pp is None or not callable(getattr(pp, "_ensure_ensemble_studio_dialog", None)):
        return
    try:
        with open(meta_file, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as exc:
        log_warn("IRIS-Viewer", "Session", f"Failed reading HITL studio_meta.json: {exc}")
        return
    if not isinstance(meta, dict):
        return

    try:
        dlg = pp._ensure_ensemble_studio_dialog(refresh=True)
    except Exception as exc:
        log_warn("IRIS-Viewer", "Session", f"Could not initialize HITL Studio on load: {exc}")
        return
    if dlg is None or not isinstance(getattr(dlg, "review_round", None), int):
        return

    adata_path = hitl_dir / "hitl_adata.h5ad"
    if meta.get("has_adata") and adata_path.is_file():
        try:
            from iris_common.anndata_io import read_spatial_anndata

            dlg.adata = read_spatial_anndata(adata_path)
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Failed loading HITL AnnData: {exc}")

    roles = meta.get("channel_roles")
    if isinstance(roles, dict) and roles:
        dlg.channel_roles.update({str(k): str(v) for k, v in roles.items()})
        if hasattr(dlg, "_populate_channel_roles_table"):
            dlg._populate_channel_roles_table()

    pm = meta.get("prior_matrix")
    if isinstance(pm, dict) and "values" in pm:
        p_df = pd.DataFrame(
            np.asarray(pm["values"], dtype=np.float64),
            index=pd.Index([str(c) for c in pm.get("cell_types", [])], name="CellTypes"),
            columns=[str(m) for m in pm.get("markers", [])],
        )
        dlg.prior_df = p_df
        if hasattr(dlg, "prior_widget"):
            pheno = (
                dlg._active_phenotyping_markers()
                if hasattr(dlg, "_active_phenotyping_markers")
                else list(p_df.columns)
            )
            dlg.prior_widget.set_prior(p_df, all_markers=pheno or list(p_df.columns))
            dlg.prior_df = dlg.prior_widget.get_prior()

    models_dir = bundle_dir / "hitl_models"
    if meta.get("has_stage2_bundle") and models_dir.is_dir() and hasattr(dlg, "load_models_from_dir"):
        try:
            dlg.load_models_from_dir(models_dir)
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Failed loading HITL Stage 2 bundle: {exc}")

    working_path = hitl_dir / "df_working.parquet"
    if meta.get("has_df_working") and working_path.is_file():
        try:
            loaded_w = pd.read_parquet(working_path)
            probs_path = hitl_dir / "ensemble_probs.npy"
            if meta.get("has_ensemble_probs") and probs_path.is_file():
                loaded_w.attrs["ensemble_probs"] = np.load(str(probs_path), allow_pickle=False)
            if isinstance(meta.get("ensemble_weights"), dict):
                loaded_w.attrs["ensemble_weights"] = {
                    str(k): float(v) for k, v in meta["ensemble_weights"].items()
                }
            if isinstance(meta.get("ensemble_classes"), list):
                loaded_w.attrs["ensemble_classes"] = [str(c) for c in meta["ensemble_classes"]]
            dlg.df_working = loaded_w
            if hasattr(dlg, "_invalidate_stage4_caches"):
                dlg._invalidate_stage4_caches()
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Failed loading HITL df_working: {exc}")

    conv_path = hitl_dir / "convergence_df.parquet"
    if meta.get("has_convergence_df") and conv_path.is_file():
        try:
            dlg.convergence_df = pd.read_parquet(conv_path)
        except Exception:
            pass

    dlg.review_round = int(meta.get("review_round", 0))
    ui_cfg = meta.get("ui_state")
    if isinstance(ui_cfg, dict) and callable(getattr(dlg, "apply_ui_state", None)):
        dlg.apply_ui_state(ui_cfg)

    for method_name in (
        "_sync_patch_provider_counts",
        "_refresh_adjudicate_label_combo",
        "_refresh_review_filters_and_queue",
        "_render_tab5_convergence",
        "_sync_stepper_buttons",
        "_emit_review_state",
    ):
        fn = getattr(dlg, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    if callable(getattr(pp, "_sync_hitl_telemetry_from_dialog", None)):
        try:
            pp._sync_hitl_telemetry_from_dialog(dlg)
        except Exception:
            pass
    if callable(getattr(dlg, "get_review_state_snapshot", None)) and callable(
        getattr(pp, "_on_studio_review_state_changed", None)
    ):
        try:
            pp._on_studio_review_state_changed(dlg.get_review_state_snapshot())
        except Exception:
            pass


def _save_spatial_analyzer_to_bundle(ctrl: Any, bundle_dir: Path) -> None:
    """Persist Spatial Analyzer ROIs, cached results, and active spatial canvas overlay spec."""
    az = getattr(ctrl, "analyzer_panel", None)
    if az is None or not callable(getattr(az, "export_session_bundle", None)):
        return
    try:
        az.export_session_bundle(bundle_dir / "spatial_analyzer")
    except Exception as exc:
        log_warn("IRIS-Viewer", "Session", f"Could not save Spatial Analyzer bundle: {exc}")


def _restore_spatial_analyzer_from_bundle(ctrl: Any, bundle_dir: Path) -> None:
    """Restore Spatial Analyzer ROIs, cached results, and active spatial canvas overlay."""
    az = getattr(ctrl, "analyzer_panel", None)
    az_dir = bundle_dir / "spatial_analyzer"
    if az is None or not az_dir.is_dir() or not callable(getattr(az, "restore_session_bundle", None)):
        return
    try:
        az.restore_session_bundle(az_dir)
    except Exception as exc:
        log_warn("IRIS-Viewer", "Session", f"Could not restore Spatial Analyzer bundle: {exc}")


def save_session_bundle(ctrl: Any, session_file: Union[str, Path]) -> Path:
    """Flush all dirty/in-memory artifacts and workspace sidecars into ``<stem>.iris_session/``."""
    session_path = Path(session_file)
    bundle_dir = get_session_bundle_dir(session_path)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    state = getattr(ctrl, "state", None)
    prev_bundle_dir = (
        getattr(state, "session_bundle_dir", None) if state is not None else None
    )
    if state is not None:
        state.session_bundle_dir = bundle_dir

    bundle_masks_dir = _flush_masks_and_qc_to_bundle(ctrl, bundle_dir)
    _save_curation_states(ctrl, bundle_dir, bundle_masks_dir)
    _flush_boundaries_and_subsets_to_bundle(
        ctrl, bundle_dir, prev_bundle_dir=prev_bundle_dir
    )

    if state is not None and getattr(state, "artifact_classifier", None) is not None:
        try:
            save_artifact_classifier(
                state.artifact_classifier,
                bundle_dir / "artifact_classifier.iris_qc.npz",
            )
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Could not save artifact classifier: {exc}")

    pp = getattr(ctrl, "phenotyper_panel", None)
    mg = getattr(pp, "manual_gating", None) if pp is not None else None
    if mg is not None and callable(getattr(mg, "export_ui_state", None)):
        mg_state = mg.export_ui_state()
        if isinstance(mg_state, dict) and mg_state:
            _write_json_atomic(bundle_dir / "manual_gating.json", mg_state)

    _save_hitl_studio_to_bundle(ctrl, bundle_dir)
    _save_spatial_analyzer_to_bundle(ctrl, bundle_dir)

    return bundle_dir


def restore_session_bundle_pre_canvas(
    ctrl: Any,
    session_file: Union[str, Path],
    restored: Any,
) -> Optional[Path]:
    """Bind companion ``<stem>.iris_session/`` masks, subsets, and classifier before canvas load."""
    bundle_dir = getattr(restored, "session_bundle_dir", None)
    if bundle_dir is None or not Path(bundle_dir).is_dir():
        cand = get_session_bundle_dir(session_file)
        bundle_dir = cand if cand.is_dir() else None
    else:
        bundle_dir = Path(bundle_dir)

    state = getattr(ctrl, "state", None)
    if state is None:
        return None
    state.session_bundle_dir = bundle_dir
    if bundle_dir is None:
        return None

    clf_path = bundle_dir / "artifact_classifier.iris_qc.npz"
    if clf_path.is_file():
        if callable(getattr(ctrl, "_on_load_artifact_classifier", None)):
            ctrl._on_load_artifact_classifier(clf_path)
        else:
            try:
                state.artifact_classifier = load_artifact_classifier(clf_path)
            except Exception as exc:
                log_warn("IRIS-Viewer", "Session", f"Failed loading artifact classifier: {exc}")

    bundle_masks_dir = bundle_dir / "iris_masks"
    if bundle_masks_dir.is_dir():
        if getattr(restored, "saved_masks_dir", None) is None or not Path(
            restored.saved_masks_dir
        ).is_dir():
            restored.saved_masks_dir = bundle_masks_dir
            state.saved_masks_dir = bundle_masks_dir

    return bundle_dir


def merge_bundle_masks_into_index(ctrl: Any, bundle_dir: Optional[Path], sample_names: List[str]) -> None:
    """Merge ``<bundle>/iris_masks`` entries into ``state.saved_mask_index`` as portable fallback."""
    if bundle_dir is None or not Path(bundle_dir).is_dir():
        return
    bundle_masks_dir = Path(bundle_dir) / "iris_masks"
    if not bundle_masks_dir.is_dir():
        return
    state = getattr(ctrl, "state", None)
    if state is None:
        return
    scan_dir = getattr(state, "image_dir", None) or bundle_masks_dir.parent
    try:
        discovered = discover_saved_masks_in_directory(
            scan_dir,
            mask_root=bundle_masks_dir,
            sample_names=sample_names or None,
        )
    except Exception:
        discovered = {}
    if not discovered:
        return
    if getattr(state, "saved_masks_dir", None) is None or not Path(state.saved_masks_dir).is_dir():
        state.saved_masks_dir = bundle_masks_dir
    for sn, p_map in discovered.items():
        dst = state.saved_mask_index.setdefault(sn, {})
        for m_name, m_path in p_map.items():
            existing = dst.get(m_name)
            if existing is None or not Path(existing).is_file():
                dst[m_name] = m_path


def restore_session_bundle_post_canvas(
    ctrl: Any,
    bundle_dir: Optional[Path],
) -> None:
    """Restore Step 3 curation decisions, Manual Gating, HITL Studio, and Spatial Analyzer."""
    if bundle_dir is None or not Path(bundle_dir).is_dir():
        return
    b_path = Path(bundle_dir)
    _restore_curation_states(ctrl, b_path)

    pp = getattr(ctrl, "phenotyper_panel", None)
    mg = getattr(pp, "manual_gating", None) if pp is not None else None
    mg_json = b_path / "manual_gating.json"
    if mg is not None and mg_json.is_file() and callable(getattr(mg, "apply_ui_state", None)):
        try:
            with open(mg_json, "r", encoding="utf-8") as fh:
                mg_cfg = json.load(fh)
            if isinstance(mg_cfg, dict):
                mg.apply_ui_state(mg_cfg)
        except Exception as exc:
            log_warn("IRIS-Viewer", "Session", f"Failed restoring manual_gating.json: {exc}")

    _restore_hitl_studio_from_bundle(ctrl, b_path)
    _restore_spatial_analyzer_from_bundle(ctrl, b_path)
    iris_log("IRIS-Viewer", "Session", f"Restored companion session bundle '{b_path.name}'.")
