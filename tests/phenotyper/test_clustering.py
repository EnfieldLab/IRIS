"""Headless clustering tests: Leiden, PhenoGraph, MiniBatchKMeans, and QThread 147k check."""
from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest

from iris_phenotyper.clustering import (
    build_jaccard_connectivities,
    build_knn_indices_and_distances,
    build_umap_connectivities,
    run_leiden,
    run_minibatch_kmeans,
    run_phenograph,
)


def test_headless_clustering_determinism_and_connectivities(repo_root: Path) -> None:
    """Verify clustering.py AST purity and determinism across Leiden, PhenoGraph, and KMeans."""
    clust_path = repo_root / "src" / "iris_phenotyper" / "clustering.py"
    tree = ast.parse(clust_path.read_text(encoding="utf-8"), filename=str(clust_path))
    forbidden_mods = (
        "qtpy",
        "pyqt",
        "pyside",
        "napari",
        "scanpy",
        "pynndescent",
        "numba",
        "joblib",
        "phenograph",
        "sklearn",
    )
    bad_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name.lower() for tok in forbidden_mods):
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(tok in node.module.lower() for tok in forbidden_mods):
                bad_imports.append(node.module)
    assert bad_imports == []

    rng = np.random.default_rng(18)
    x_small = np.vstack(
        [
            rng.normal(0.0, 0.3, (40, 6)),
            rng.normal(5.0, 0.3, (40, 6)),
            rng.normal(-4.0, 0.3, (40, 6)),
        ]
    ).astype(np.float32)

    idx_s, dist_s = build_knn_indices_and_distances(x_small, n_neighbors=10, random_state=42)
    assert idx_s.shape == (120, 10)
    assert dist_s.shape == (120, 10)

    umap_adj = build_umap_connectivities(idx_s, dist_s)
    assert umap_adj.shape == (120, 120)
    jacc_adj = build_jaccard_connectivities(idx_s)
    assert jacc_adj.shape == (120, 120)

    lbl_a = run_leiden(x_small, n_neighbors=10, resolution=0.8, random_state=42)
    lbl_b = run_leiden(x_small, n_neighbors=10, resolution=0.8, random_state=42)
    np.testing.assert_array_equal(lbl_a, lbl_b)
    assert len(np.unique(lbl_a)) >= 3

    pg_lbl = run_phenograph(x_small, k=10, min_cluster_size=5, resolution=1.0, random_state=42)
    assert pg_lbl.shape == (120,)

    km_lbl = run_minibatch_kmeans(x_small, n_clusters=3, batch_size=32, random_state=42)
    assert len(np.unique(km_lbl)) == 3


def test_leiden_clustering_igraph_parameters() -> None:
    """Verify scanpy leiden executes cleanly with igraph parameters or fallback."""
    try:
        import anndata as ad
        import scanpy as sc
    except ImportError:
        pytest.skip("Scanpy/AnnData not installed in test environment")

    if not (importlib.util.find_spec("igraph") or importlib.util.find_spec("leidenalg")):
        pytest.skip("Neither igraph nor leidenalg installed in this environment")

    X = np.random.default_rng(7).random((40, 5))
    adata = ad.AnnData(X=X)
    sc.pp.neighbors(adata, n_neighbors=5)
    try:
        sc.tl.leiden(adata, resolution=0.5, flavor="igraph", n_iterations=2, directed=False)
    except (TypeError, ValueError, Exception):
        sc.tl.leiden(adata, resolution=0.5)
    assert "leiden" in adata.obs.columns


@pytest.mark.slow_regression
def test_qthread_clustering_147k_no_leaked_semaphores() -> None:
    """Verify QThread 147,801x14 execution completes with zero leaked semaphore warnings."""
    sub_code = r"""
import time
import warnings
from types import SimpleNamespace
import numpy as np
import pandas as pd
from qtpy.QtCore import QEventLoop, QObject, QThread, Signal
from qtpy.QtWidgets import QApplication, QComboBox

from iris_phenotyper.clustering import run_leiden, run_phenograph
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget

warnings.simplefilter("always")
app = QApplication.instance() or QApplication([])

rng = np.random.default_rng(1801)
n_cells, n_dims = 147801, 14
centers = rng.normal(0.0, 4.0, size=(8, n_dims)).astype(np.float32)
assign = np.arange(n_cells) % 8
X = (centers[assign] + rng.normal(0.0, 0.5, size=(n_cells, n_dims))).astype(np.float32)


class _Runner(QObject):
    done = Signal(object)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def run(self):
        res = self._fn()
        self.done.emit(res)


def _run_in_qthread(fn):
    thread = QThread()
    runner = _Runner(fn)
    runner.moveToThread(thread)
    out = []
    loop = QEventLoop()

    def _on_done(val):
        out.append(val)
        loop.quit()

    runner.done.connect(_on_done)
    thread.started.connect(runner.run)
    thread.start()
    loop.exec()
    thread.quit()
    thread.wait(10000)
    return out[0]


t0 = time.perf_counter()
l_labels = _run_in_qthread(
    lambda: run_leiden(X, n_neighbors=15, resolution=0.8, random_state=42)
)
t_leiden = time.perf_counter() - t0
assert l_labels.shape == (n_cells,) and l_labels.dtype == np.int32
assert len(np.unique(l_labels)) >= 2

t1 = time.perf_counter()
p_labels = _run_in_qthread(
    lambda: run_phenograph(X, k=15, min_cluster_size=10, resolution=1.0, random_state=42)
)
t_pheno = time.perf_counter() - t1
assert p_labels.shape == (n_cells,) and p_labels.dtype == np.int32
assert len(np.unique(p_labels[p_labels >= 0])) >= 2

markers = [f"M{i}" for i in range(n_dims)]
df = pd.DataFrame(np.expm1(np.clip(X, 0.0, 6.0)), columns=markers)
df["file"] = np.where(np.arange(n_cells) % 2 == 0, "Core_A", "Core_B")

state = ViewerAppState()
state.features_df = df
state.master_df = df.copy()
state.markers = list(markers)
combo_ref = QComboBox()
combo_ref.addItems(["Cluster"])

workers = []
panel_loop = QEventLoop()


def _track_worker(worker, on_error=None, **_kw):
    workers.append(worker)

    def _fin():
        if worker in workers:
            workers.remove(worker)
        if not workers and panel_loop.isRunning():
            panel_loop.quit()

    worker.finished.connect(_fin)
    if on_error is not None:
        worker.errored.connect(on_error)
    return worker


ctx = AppContext(
    state=state,
    control_widget=SimpleNamespace(combo_ref=combo_ref),
    track_worker=_track_worker,
)
panel = PhenotyperPanelWidget(ctx=ctx)
panel.set_data(df=df, markers=markers)
panel.combo_cluster_method.setCurrentText("Leiden")
panel.spin_leiden_knn.setValue(15)
panel.spin_leiden_res.setValue(0.8)

t2 = time.perf_counter()
panel._run_clustering()
if workers or not panel.btn_run_cluster.isEnabled():
    panel_loop.exec()
t_panel = time.perf_counter() - t2
app.processEvents()

assert "Cluster" in df.columns
assert panel.list_clusters.count() >= 2
assert not panel.lbl_cluster_status.text().startswith("Clustering failed")
panel.close()
app.processEvents()
print(
    f"QTHREAD_147K_CLUSTERING_OK leiden={t_leiden:.2f}s "
    f"pheno={t_pheno:.2f}s panel={t_panel:.2f}s"
)
"""
    env = dict(os.environ)
    env.pop("QT_QPA_PLATFORM", None)
    env.setdefault("QT_API", os.environ.get("QT_API", "pyqt5"))
    if sys.platform in ("darwin", "win32"):
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "QTHREAD_147K_CLUSTERING_OK" in proc.stdout
    assert "leaked semaphore" not in proc.stderr.lower(), proc.stderr
    assert "semaphore" not in proc.stderr.lower(), proc.stderr
