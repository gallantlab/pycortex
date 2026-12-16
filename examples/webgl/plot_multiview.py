"""
=======================================================
Synchronized Multi-Panel and Multi-Subject WebGL Viewer
=======================================================

:func:`cortex.webgl.show_multi` (and :func:`cortex.webshow_multi`) renders
multiple cortical views side-by-side inside a single WebGL context. Camera
rotation, zoom, pan, surface unfolding (folded / inflated / 2D flatmap), and
cursor picking remain synchronized across panels without hitting browser
WebGL context limits.

When panels show different participants, clicking any cortical location maps
the picked vertex across participants via FreeSurfer spherical registration
(``sphere.reg``, cached offline by :func:`cortex.freesurfer.import_subj` or
:func:`cortex.freesurfer.import_sphere_reg`), with an optional pinned
template/reference panel (such as ``fsaverage``).

This example uses the bundled subject ``S1`` and
:func:`cortex.export.headless_multiviewer` to render the multi-panel viewer
offline via headless Chromium so screenshots appear directly in the gallery.

Prerequisites
-------------
Headless rendering requires Playwright Chromium::

    pip install playwright
    playwright install chromium
"""

# sphinx_gallery_thumbnail_number = 2

import os
import tempfile
from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np

import cortex
import cortex.export

###############################################################################
# Build category-selective surface maps
# --------------------------------------
# We build three synthetic contrast maps (Faces, Places, and Bodies) on
# subject ``S1`` centered on known functional ROIs (``FFA``, ``OFA``,
# ``PPA``, ``RSC``, and ``EBA``), and pin a clean anatomical + ROI reference
# view of ``S1`` at the top of the grid.

pts_lh, _ = cortex.db.get_surf("S1", "fiducial", "lh")
pts_rh, _ = cortex.db.get_surf("S1", "fiducial", "rh")
flat_lh, flat_polys_lh = cortex.db.get_surf("S1", "flat", "lh")
n_lh = len(pts_lh)
n_total = n_lh + len(pts_rh)

roi_names = ["FFA", "OFA", "PPA", "RSC", "EBA", "V1"]
rois = cortex.get_roi_verts("S1", roi_names)


def make_roi_contrast(
    roi_weights: Mapping[str, float],
    sigma: float = 14.0,
) -> cortex.Vertex:
    """Synthesize smooth cortical t-statistic blobs anchored to ROI centroids."""
    stat = np.zeros(n_total, dtype=np.float32)
    for name, weight in roi_weights.items():
        verts = rois[name]
        lh_verts = verts[verts < n_lh]
        rh_verts = verts[verts >= n_lh] - n_lh
        if len(lh_verts) > 0:
            center_lh = pts_lh[lh_verts].mean(axis=0)
            dist_lh = np.linalg.norm(pts_lh - center_lh, axis=1)
            stat[:n_lh] += weight * np.exp(-0.5 * (dist_lh / sigma) ** 2)
        if len(rh_verts) > 0:
            center_rh = pts_rh[rh_verts].mean(axis=0)
            dist_rh = np.linalg.norm(pts_rh - center_rh, axis=1)
            stat[n_lh:] += weight * np.exp(-0.5 * (dist_rh / sigma) ** 2)
        stat[verts] += 0.35 * weight
    return cortex.Vertex(stat, "S1", cmap="RdBu_r", vmin=-5.0, vmax=5.0)


views = {
    "Faces > Objects": make_roi_contrast({"FFA": 4.2, "OFA": 3.2, "PPA": -2.0}),
    "Places > Objects": make_roi_contrast({"PPA": 4.4, "RSC": 3.4, "FFA": -2.0}),
    "Bodies > Objects": make_roi_contrast({"EBA": 4.5, "PPA": -1.2}),
}

# Pick a vertex inside left-hemisphere FFA that lies inside the cut flatmap.
ffa_all = rois["FFA"]
ffa_lh_flat = np.intersect1d(ffa_all[ffa_all < n_lh], np.unique(flat_polys_lh))
ffa_center_2d = flat_lh[ffa_lh_flat, :2].mean(axis=0)
ffa_lh_vertex = int(
    ffa_lh_flat[
        np.argmin(np.linalg.norm(flat_lh[ffa_lh_flat, :2] - ffa_center_2d, axis=1))
    ]
)

# For interactive exploration in a browser tab, run:
# cortex.webgl.show_multi(
#     views,
#     reference="S1",
#     reference_label="S1 Anatomy + ROIs",
#     reference_position="top",
# )

###############################################################################
# Render yoked 3D inflated and 2D flatmap views with a synchronized cursor
# ------------------------------------------------------------------------
# Using :func:`cortex.export.headless_multiviewer`, we unfold the brains to the
# inflated state, rotate to a ventral-posterior angle showing ventral temporal
# and lateral occipital cortex, click a vertex inside left ``FFA``, capture a
# 3D screenshot, morph all panels together to 2D flatmaps, and capture a
# second screenshot. Both images share the synchronized cyan source crosshair
# and white synced crosshairs across panels.

# sphinx_gallery_multi_image_block = "single"

TARGET_WIDTH = 10  # inches

with tempfile.TemporaryDirectory() as tmpdir:
    inflated_png = os.path.join(tmpdir, "multiview_inflated.png")
    flat_png = os.path.join(tmpdir, "multiview_flat.png")

    with cortex.export.headless_multiviewer(
        views,
        viewer_params=dict(
            reference="S1",
            reference_label="S1 Anatomy + ROIs",
            reference_position="top",
            yoke=True,
            sync_cursor=True,
            overlays_visible=("rois", "sulci"),
            labels_visible=("rois",),
        ),
        windowsize=(1280, 820),
    ) as viewer:
        viewer.setInflateMode()
        viewer.setCamera(azimuth=135, altitude=130)
        viewer.pickVertex(1, "lh", ffa_lh_vertex)
        viewer.getImage(inflated_png, size=(1280, 820))

        viewer.setFlatMode()
        viewer.getImage(flat_png, size=(1280, 820))

    captures = [
        ("Yoked 3D Inflated Views (LH FFA Cursor Synced)", inflated_png),
        ("Yoked 2D Flatmap Views (LH FFA Cursor Synced)", flat_png),
    ]
    for title, fname in captures:
        img = plt.imread(fname)
        aspect = img.shape[0] / img.shape[1]
        fig, ax = plt.subplots(figsize=(TARGET_WIDTH, TARGET_WIDTH * aspect))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title, fontsize=13, fontweight="bold")
        fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0)
        plt.show()

###############################################################################
# Multi-subject cohorts and standalone static export
# --------------------------------------------------
# In a multi-participant study, pass each participant's own ``Volume`` or
# ``Vertex`` object and pin a filestore template such as ``fsaverage``
# (imported via :func:`cortex.download_subject` or
# :func:`cortex.freesurfer.import_subj`) as ``reference``. A ``$SUBJECTS_DIR``
# entry may still serve as the spherical registration hub:
#
# .. code-block:: python
#
#     import cortex
#
#     # One-time setup if existing subjects were imported before sphere_reg support:
#     for subj in ("sub-01", "sub-02", "sub-03"):
#         cortex.freesurfer.import_sphere_reg(subj)
#
#     cohort = {
#         "sub-01": cortex.Vertex(stat_01, "sub-01", vmin=-5, vmax=5),
#         "sub-02": cortex.Vertex(stat_02, "sub-02", vmin=-5, vmax=5),
#         "sub-03": cortex.Vertex(stat_03, "sub-03", vmin=-5, vmax=5),
#     }
#
#     # Live multi-subject viewer with FreeSurfer spherical cursor correspondence
#     cortex.webgl.show_multi(
#         cohort,
#         reference="fsaverage",
#         reference_label="fsaverage (Group Template)",
#         reference_position="top",
#         yoke=True,
#         sync_cursor=True,
#     )
#
#     # Export a self-contained static directory to host on any web server
#     cortex.webgl.make_static_multi(
#         "multiview_cohort_static",
#         cohort,
#         reference="fsaverage",
#         anonymize=True,
#     )
