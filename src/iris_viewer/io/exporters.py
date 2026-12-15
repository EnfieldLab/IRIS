"""Shared exporters for segmentation masks, feature tables, maps, and phenotypes."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import tifffile

from iris_common.anndata_io import anndata_to_dataframe, is_anndata, write_spatial_anndata


def export_segmentation_mask(
    filepath: Path,
    nuclear_mask: np.ndarray,
    cytoplasm_mask: Optional[np.ndarray] = None,
) -> None:
    """Export nuclear (Ch0) and optional cytoplasm (Ch1) masks to TIFF, PNG, NPY, or NPZ."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if cytoplasm_mask is not None:
        if nuclear_mask.shape != cytoplasm_mask.shape:
            raise ValueError(
                f"Mask shape mismatch: nuclear {nuclear_mask.shape} "
                f"vs cytoplasm {cytoplasm_mask.shape}."
            )
        output = np.stack([nuclear_mask, cytoplasm_mask], axis=0).astype(np.uint32)
    else:
        output = nuclear_mask.astype(np.uint32)

    suffix = filepath.suffix.lower()
    lower_name = filepath.name.lower()

    if suffix == ".npy":
        np.save(str(filepath), output)
    elif suffix == ".npz":
        np.savez_compressed(str(filepath), mask=output)
    elif suffix == ".png":
        if output.ndim != 2:
            raise ValueError(
                f"PNG mask export requires a 2D single-channel mask, got shape {output.shape}."
            )
        max_id = int(np.max(output)) if output.size > 0 else 0
        if max_id > 65535:
            raise ValueError(
                f"PNG mask export supports label IDs up to 65535 (uint16); got max ID {max_id}. "
                "Use .tiff, .ome.tif, .npy, or .npz for 32-bit labels."
            )
        from PIL import Image

        if max_id > 255:
            img = Image.fromarray(output.astype(np.uint16))
        else:
            img = Image.fromarray(output.astype(np.uint8))
        img.save(str(filepath))
    elif ".ome.tif" in lower_name:
        tifffile.imwrite(str(filepath), output, ome=True, compression="zlib")
    else:
        tifffile.imwrite(str(filepath), output, compression="zlib")


def export_mask_tiff(
    filepath: Path,
    mask: np.ndarray,
    cytoplasm_mask: Optional[np.ndarray] = None,
) -> None:
    """Export a segmentation mask (2D or 2-channel nuclear+cytoplasm) to TIFF, PNG, NPY, or NPZ."""
    export_segmentation_mask(filepath, mask, cytoplasm_mask=cytoplasm_mask)


def export_anndata(
    filepath: Path | str,
    data: Any,
    *,
    sample_name: str = "",
    **kwargs: Any,
) -> Path:
    """Export an ``AnnData`` or feature ``DataFrame`` to ``.h5ad``."""
    out_path = Path(filepath)
    if is_anndata(data):
        if sample_name and "Image" not in data.obs.columns:
            to_write = data.copy()
            to_write.obs["Image"] = str(sample_name)
        else:
            to_write = data
        return write_spatial_anndata(to_write, out_path, **kwargs)
    if isinstance(data, pd.DataFrame):
        out = data.copy()
        if "Image" not in out.columns and sample_name:
            out.insert(0, "Image", sample_name)
        return write_spatial_anndata(out, out_path, **kwargs)
    raise TypeError(f"Unsupported data type for AnnData export: {type(data).__name__}")


def export_features_csv(
    filepath: Path,
    df_or_adata: Any,
    sample_name: str = "",
) -> None:
    """
    Export a feature table or AnnData in multiple formats (CSV, Excel XLSX, Parquet, TSV, JSON, H5AD).
    Inserts an ``Image`` column with *sample_name* if not already present.
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()
    if suffix == ".h5ad":
        export_anndata(filepath, df_or_adata, sample_name=sample_name)
        return

    filepath.parent.mkdir(parents=True, exist_ok=True)
    if is_anndata(df_or_adata):
        out = anndata_to_dataframe(df_or_adata, include_markers=True)
    else:
        out = df_or_adata.copy()

    if "Image" not in out.columns and sample_name:
        out.insert(0, "Image", sample_name)

    if suffix == ".xlsx":
        try:
            out.to_excel(str(filepath), index=False)
        except Exception as e:
            raise RuntimeError(
                f"Could not write Excel file '{filepath}': {e}"
            ) from e
    elif suffix == ".parquet":
        try:
            out.to_parquet(str(filepath), index=False)
        except Exception as e:
            raise RuntimeError(
                f"Could not write Parquet file '{filepath}': {e}"
            ) from e
    elif suffix in (".tsv", ".txt"):
        out.to_csv(str(filepath), sep="\t", index=False, encoding="utf-8")
    elif suffix == ".json":
        out.to_json(str(filepath), orient="records", indent=2)
    else:
        out.to_csv(str(filepath), index=False, encoding="utf-8")


def _export_scalar_map(filepath: Path, scalar_map: np.ndarray, npz_key: str) -> None:
    """Export a 2D float32 map to TIFF, PNG, NPY, or NPZ."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    suffix = filepath.suffix.lower()
    lower_name = filepath.name.lower()
    arr = np.asarray(scalar_map, dtype=np.float32)

    if suffix == ".npy":
        np.save(str(filepath), arr)
    elif suffix == ".npz":
        np.savez_compressed(str(filepath), **{npz_key: arr})
    elif suffix == ".png":
        norm = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        try:
            from PIL import Image

            Image.fromarray(norm).save(str(filepath))
        except Exception:
            tifffile.imwrite(str(filepath), norm)
    elif ".ome.tif" in lower_name:
        tifffile.imwrite(str(filepath), arr, ome=True, compression="zlib")
    else:
        tifffile.imwrite(str(filepath), arr, compression="zlib")


def export_confidence_map(filepath: Path, confidence_map: np.ndarray) -> None:
    """
    Export a per-pixel confidence map in multiple formats (float32 TIFF, PNG, NPY/NPZ).
    """
    _export_scalar_map(filepath, confidence_map, npz_key="confidence")


def export_disagreement_map(filepath: Path, disagreement_map: np.ndarray) -> None:
    """
    Export a per-pixel model disagreement heatmap in multiple formats (float32 TIFF, PNG, NPY/NPZ).
    """
    _export_scalar_map(filepath, disagreement_map, npz_key="disagreement")


def export_batch_summary(filepath: Path, batch_results: dict) -> None:
    """Export a batch-processing summary CSV (one row per sample)."""
    rows = []
    for sample_name, res in batch_results.items():
        rows.append(
            {
                "Sample": sample_name,
                "Total_Cells": res.get("total_cells", 0),
                "High_Confidence_Cells": res.get("high_conf", 0),
                "Medium_Confidence_Cells": res.get("med_conf", 0),
                "Low_Confidence_Cells": res.get("low_conf", 0),
                "Mean_Confidence": res.get("mean_confidence", 0.0),
                "Methods_Used": ", ".join(res.get("methods", [])),
            }
        )
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(str(filepath), index=False, encoding="utf-8")


def export_phenotyping_results(
    filepath: Path,
    df_or_adata: Any,
    sample_name: str = "",
) -> None:
    """Export phenotyping DataFrame or AnnData (cell types, confidences, probabilities) to table or H5AD."""
    export_features_csv(filepath, df_or_adata, sample_name)


def export_neighborhood_composition_matrix(
    filepath: Path,
    centers: np.ndarray,
    type_labels: list,
    niche_metadata: dict,
    cell_data: Optional[pd.DataFrame] = None,
) -> None:
    """
    Standardizes and writes a Cell-Type Proportion vs Niche Matrix to disk.
    Optionally exports the secondary per-cell assignment CSV.
    """
    if centers is None or type_labels is None:
        raise ValueError("Cannot serialize an empty or uninitialized composition matrix.")

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    row_names = [
        niche_metadata.get(i, {}).get("name", f"Niche {i}") for i in range(centers.shape[0])
    ]
    df_export = pd.DataFrame(centers, index=row_names, columns=type_labels)
    df_export.index.name = "Neighborhood_Label"
    df_export.to_csv(str(filepath), encoding="utf-8")

    if cell_data is not None and not cell_data.empty:
        cell_filepath = filepath.with_name(filepath.stem + "_cell_assignments" + filepath.suffix)
        base_cols = ["Image", "ObjectNumber", "Pos_X", "Pos_Y"]
        pheno_col = next(
            (col for col in ["cell_type", "Verified_CellType", "CellType"] if col in cell_data.columns),
            None,
        )
        if pheno_col and pheno_col not in base_cols:
            base_cols.append(pheno_col)

        export_cols = [c for c in base_cols if c in cell_data.columns]
        if "Cellular_Neighborhood" in cell_data.columns:
            export_cols.append("Cellular_Neighborhood")

        export_df = cell_data[export_cols].copy()
        if "Cellular_Neighborhood" in export_df.columns:

            def _map_name(x):
                if x in niche_metadata:
                    return niche_metadata[x].get("name", f"Niche {x}")
                if isinstance(x, str) and x.startswith("Niche "):
                    try:
                        idx = int(x.replace("Niche ", "").strip())
                        if idx in niche_metadata:
                            return niche_metadata[idx].get("name", x)
                    except ValueError:
                        pass
                try:
                    idx = int(x)
                    if idx in niche_metadata:
                        return niche_metadata[idx].get("name", f"Niche {idx}")
                except (ValueError, TypeError):
                    pass
                return str(x)

            export_df["Neighborhood_Name"] = export_df["Cellular_Neighborhood"].map(_map_name)
        export_df.to_csv(str(cell_filepath), index=False, encoding="utf-8")
