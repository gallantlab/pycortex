"""Multi-subject yoked WebGL viewer for pycortex.

Renders N cortical views in a single WebGL context (``<canvas>`` +
``THREE.WebGLRenderer``) using viewport/scissor passes so dozens of panels can
be displayed side-by-side without hitting browser WebGL context limits.
Supports an optional pinned reference/template surface (e.g. ``fsaverage``),
flatmap morphing, and FreeSurfer spherical registration (``sphere.reg``)
cross-subject cursor synchronization.
"""

from __future__ import annotations

import binascii
import html as html_mod
import inspect
import json
import math
import mimetypes
import os
import queue
import re
import shutil
import struct
import threading
import time
import uuid
import warnings
import webbrowser
from collections.abc import Mapping, Sequence
from glob import glob
from hashlib import sha1
from typing import Any, Callable, Optional, ParamSpec, Union

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree
from tornado import ioloop, web

from .. import brainctm, dataset, freesurfer, options, utils
from ..database import db
from . import serve, view as single_view
from .FallbackLoader import FallbackLoader
from .data import Package

_colormaps = single_view.colormaps

_SURFMAP_MAGIC = b"CXSM"
_SURFMAP_VERSION = 1
_SURFMAP_HEADER_FMT = "<4s7I"


def _multiview_urls(port: int) -> tuple[str, str]:
    """Return ``(local_url, network_url)`` for a running multi-viewer server."""
    local = "http://localhost:%d/multi.html" % port
    network = "http://%s%s:%d/multi.html" % (serve.hostname, single_view.domain_name, port)
    return local, network


def _build_viewopts(
    overlays_visible: Optional[Sequence[str]],
    labels_visible: Optional[Sequence[str]],
    curvature_brightness: Optional[float],
    curvature_contrast: Optional[float],
    curvature_smoothness: Optional[float],
    surface_specularity: Optional[float],
    subjects: Sequence[str],
    sync_cursor: bool,
    mapping_mode: str,
    hub_subject: Optional[str],
    submap: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Assemble ``viewopts`` JSON dictionary matching ``view.show`` defaults."""
    my_viewopts: dict[str, Any] = dict(options.config.items("webgl_viewopts"))
    my_viewopts["overlays_visible"] = list(overlays_visible or ())
    my_viewopts["labels_visible"] = list(labels_visible or ())
    my_viewopts["brightness"] = (
        options.config.get("curvature", "brightness")
        if curvature_brightness is None
        else curvature_brightness
    )
    my_viewopts["contrast"] = (
        options.config.get("curvature", "contrast")
        if curvature_contrast is None
        else curvature_contrast
    )
    my_viewopts["smoothness"] = (
        options.config.get("curvature", "webgl_smooth")
        if curvature_smoothness is None
        else curvature_smoothness
    )
    my_viewopts["specularity"] = (
        options.config.get("webgl_viewopts", "specularity")
        if surface_specularity is None
        else surface_specularity
    )
    for sec in options.config.sections():
        if "paths" in sec or "labels" in sec:
            my_viewopts[sec] = dict(options.config.items(sec))
    subject_names = dict(submap) if submap else {subj: subj for subj in subjects}
    my_viewopts["saved_views"] = {
        subject_names[subj]: saved
        for subj, saved in single_view._load_saved_views(list(subjects)).items()
        if subj in subject_names
    }
    my_viewopts["quickflat_size"] = {
        subject_names[subj]: single_view._quickflat_size(subj)
        for subj in subjects
        if subj in subject_names
    }
    my_viewopts["sync_cursor"] = bool(sync_cursor)
    my_viewopts["mapping_mode"] = mapping_mode
    my_viewopts["hub_subject"] = (
        subject_names.get(hub_subject, hub_subject) if hub_subject is not None else None
    )
    return my_viewopts


def pack_surfmap_bin(
    ctm2fs_lh: npt.ArrayLike,
    ctm2fs_rh: npt.ArrayLike,
    to_hub_lh: Optional[npt.ArrayLike] = None,
    to_hub_rh: Optional[npt.ArrayLike] = None,
    from_hub_lh: Optional[npt.ArrayLike] = None,
    from_hub_rh: Optional[npt.ArrayLike] = None,
) -> bytes:
    """Serialize per-subject CTM<->FreeSurfer and hub-sphere vertex maps.

    Parameters
    ----------
    ctm2fs_lh, ctm2fs_rh : array_like
        Per-CTM-vertex mapping to original left/right surface vertex indices.
    to_hub_lh, to_hub_rh : array_like, optional
        Per-CTM-vertex mapping into hub-sphere vertex indices.
    from_hub_lh, from_hub_rh : array_like, optional
        Per-hub-vertex inverse mapping into left/right CTM vertex indices.

    Returns
    -------
    payload : bytes
        Binary ``CXSM`` v1 payload.

    Notes
    -----
    Binary format (little-endian):

    - 32-byte header ``<4s7I``:
      ``(b"CXSM", version=1, has_hub, n_left, n_right, n_hub_lh, n_hub_rh, 0)``
    - ``ctm2fs_lh`` (``uint32[n_left]``)
    - ``ctm2fs_rh`` (``uint32[n_right]``)
    - If ``has_hub == 1``:
      ``to_hub_lh`` (``uint32[n_left]``),
      ``to_hub_rh`` (``uint32[n_right]``),
      ``from_hub_lh`` (``uint32[n_hub_lh]``),
      ``from_hub_rh`` (``uint32[n_hub_rh]``)
    """
    c2f_l = np.asarray(ctm2fs_lh, dtype="<u4")
    c2f_r = np.asarray(ctm2fs_rh, dtype="<u4")
    has_hub = (
        to_hub_lh is not None
        and to_hub_rh is not None
        and from_hub_lh is not None
        and from_hub_rh is not None
    )
    if has_hub:
        t_l = np.asarray(to_hub_lh, dtype="<u4")
        t_r = np.asarray(to_hub_rh, dtype="<u4")
        f_l = np.asarray(from_hub_lh, dtype="<u4")
        f_r = np.asarray(from_hub_rh, dtype="<u4")
        header = struct.pack(
            _SURFMAP_HEADER_FMT,
            _SURFMAP_MAGIC,
            _SURFMAP_VERSION,
            1,
            len(c2f_l),
            len(c2f_r),
            len(f_l),
            len(f_r),
            0,
        )
        return b"".join(
            [
                header,
                c2f_l.tobytes(),
                c2f_r.tobytes(),
                t_l.tobytes(),
                t_r.tobytes(),
                f_l.tobytes(),
                f_r.tobytes(),
            ]
        )

    header = struct.pack(
        _SURFMAP_HEADER_FMT,
        _SURFMAP_MAGIC,
        _SURFMAP_VERSION,
        0,
        len(c2f_l),
        len(c2f_r),
        0,
        0,
        0,
    )
    return b"".join([header, c2f_l.tobytes(), c2f_r.tobytes()])


def _split_ctm_indices(
    subject: str, ctm_json_path: str
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]:
    """Load CTM<->surface index arrays split cleanly by left/right hemisphere."""
    base = os.path.splitext(ctm_json_path)[0]
    with np.load(base + ".npz") as npz:
        index = np.asarray(npz["index"])
        inverse = np.asarray(npz["inverse"])

    fs_lpts: Optional[np.ndarray] = None
    fs_rpts: Optional[np.ndarray] = None
    for surf_type in ("pia", "fiducial"):
        try:
            fs_lpts, _ = db.get_surf(subject, surf_type, hemisphere="lh")
            fs_rpts, _ = db.get_surf(subject, surf_type, hemisphere="rh")
            break
        except (IOError, KeyError, FileNotFoundError):
            continue

    if fs_lpts is not None and fs_rpts is not None and len(fs_lpts) + len(fs_rpts) == len(index):
        n_left = len(fs_lpts)
        ctm2fs_lh = index[:n_left].astype(np.uint32)
        ctm2fs_rh = (index[n_left:] - n_left).astype(np.uint32)
        fs2ctm_lh = inverse[:n_left].astype(np.uint32)
        fs2ctm_rh = (inverse[n_left:] - n_left).astype(np.uint32)
        return ctm2fs_lh, ctm2fs_rh, fs2ctm_lh, fs2ctm_rh

    (ctm_lpts, _), (ctm_rpts, _) = brainctm.read_pack(base + ".ctm")
    if fs_lpts is not None and fs_rpts is not None:
        _, ctm2fs_lh = KDTree(fs_lpts).query(ctm_lpts, k=1)
        _, ctm2fs_rh = KDTree(fs_rpts).query(ctm_rpts, k=1)
        _, fs2ctm_lh = KDTree(ctm_lpts).query(fs_lpts, k=1)
        _, fs2ctm_rh = KDTree(ctm_rpts).query(fs_rpts, k=1)
        return (
            np.asarray(ctm2fs_lh, dtype=np.uint32),
            np.asarray(ctm2fs_rh, dtype=np.uint32),
            np.asarray(fs2ctm_lh, dtype=np.uint32),
            np.asarray(fs2ctm_rh, dtype=np.uint32),
        )

    n_left = len(ctm_lpts)
    ctm2fs_lh = index[:n_left].astype(np.uint32)
    ctm2fs_rh = (index[n_left:] - n_left).astype(np.uint32)
    fs2ctm_lh = inverse[:n_left].astype(np.uint32)
    fs2ctm_rh = (inverse[n_left:] - n_left).astype(np.uint32)
    return ctm2fs_lh, ctm2fs_rh, fs2ctm_lh, fs2ctm_rh


def _sphere_signature(lh: np.ndarray, rh: np.ndarray) -> str:
    """Short content digest of a subject's spherical coordinates for cache checks."""
    h = sha1()
    h.update(np.ascontiguousarray(lh, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(rh, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def _try_load_cached_surf2surf(
    subject: str,
    fs_subj: str,
    fs_hub: str,
    expected_hub_n: tuple[int, int],
    expected_subj_n: tuple[int, int],
    hub_cx_subj: Optional[str] = None,
) -> Optional[tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32], npt.NDArray[np.uint32], npt.NDArray[np.uint32]]]:
    """Fallback: derive vertex correspondence from a cached ``surf2surf`` HDF5 file."""
    from ..utils import load_sparse_array

    for src, tgt, reversed_dir in (
        (fs_subj, fs_hub, False),
        (fs_hub, fs_subj, True),
    ):
        lookup_subjs = [subject]
        if reversed_dir and hub_cx_subj and hub_cx_subj in db.subjects:
            lookup_subjs = [hub_cx_subj, subject]
        matches: list[str] = []
        for lookup_subj in lookup_subjs:
            try:
                pattern = db.get_paths(lookup_subj)["surf2surf"].format(
                    source=src, target=tgt, surface_type="*"
                )
            except Exception:
                continue
            matches.extend(sorted(glob(pattern)))
        if not matches:
            continue
        for fpath in matches:
            try:
                mat_lh = load_sparse_array(fpath, "lh").tocsr()
                mat_rh = load_sparse_array(fpath, "rh").tocsr()
                if reversed_dir:
                    mat_lh = mat_lh.T.tocsr()
                    mat_rh = mat_rh.T.tocsr()
                if mat_lh.shape != (expected_hub_n[0], expected_subj_n[0]) or mat_rh.shape != (
                    expected_hub_n[1],
                    expected_subj_n[1],
                ):
                    continue
                hub_to_fs_lh = np.asarray(mat_lh.argmax(axis=1)).ravel().astype(np.uint32)
                hub_to_fs_rh = np.asarray(mat_rh.argmax(axis=1)).ravel().astype(np.uint32)
                fs_to_hub_lh = np.asarray(mat_lh.T.tocsr().argmax(axis=1)).ravel().astype(np.uint32)
                fs_to_hub_rh = np.asarray(mat_rh.T.tocsr().argmax(axis=1)).ravel().astype(np.uint32)
                return fs_to_hub_lh, fs_to_hub_rh, hub_to_fs_lh, hub_to_fs_rh
            except Exception:
                continue
    return None


def build_surfmaps(
    subjects: Sequence[str],
    ctms: Mapping[str, str],
    preferred_hub: Optional[str] = None,
    freesurfer_subject_dir: Optional[str] = None,
    fs_subjects: Optional[Mapping[str, str]] = None,
    recache: bool = False,
) -> tuple[dict[str, bytes], str, Optional[str]]:
    """Precompute binary per-subject CTM<->hub vertex maps for cursor sync.

    Parameters
    ----------
    subjects : list of str
        Unique pycortex subjects displayed in the multi-viewer.
    ctms : mapping of str -> str
        Mapping from pycortex subject name to its CTM descriptor ``.json`` path.
    preferred_hub : str, optional
        Preferred hub subject (e.g. the reference/template subject).
    freesurfer_subject_dir : str, optional
        FreeSurfer ``$SUBJECTS_DIR`` override for reading ``?h.sphere.reg``.
    fs_subjects : mapping of str -> str, optional
        Optional mapping from pycortex subject name to FreeSurfer subject name.
    recache : bool, optional
        Force recomputation of cached surfmap files.

    Returns
    -------
    blobs : dict of str -> bytes
        Binary ``CXSM`` payload per subject.
    mapping_mode : str
        One of ``"same_subject"``, ``"freesurfer"``, ``"partial_freesurfer"``,
        or ``"anatomical_fallback"``.
    hub_name : str or None
        Name of the hub sphere used, or None if no subject had spherical
        registration available.
    """
    fs_subjects = dict(fs_subjects or {})
    spheres: dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]] = {}
    for subj in subjects:
        loaded = freesurfer.read_subject_sphere_reg(
            subj,
            freesurfer_subject_dir=freesurfer_subject_dir,
            fs_subject=fs_subjects.get(subj),
        )
        if loaded is not None:
            spheres[subj] = loaded

    hub_name: Optional[str] = None
    hub_spheres: Optional[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]] = None

    candidates: list[str] = []
    if preferred_hub:
        candidates.append(preferred_hub)
    if "fsaverage" not in candidates:
        candidates.append("fsaverage")
    for subj in subjects:
        if subj not in candidates:
            candidates.append(subj)

    for cand in candidates:
        if cand in spheres:
            hub_name = cand
            hub_spheres = spheres[cand]
            break
        ext = freesurfer.read_subject_sphere_reg(
            cand,
            freesurfer_subject_dir=freesurfer_subject_dir,
            fs_subject=fs_subjects.get(cand),
        )
        if ext is not None:
            hub_name = cand
            hub_spheres = ext
            break

    blobs: dict[str, bytes] = {}
    mapped_subjects: list[str] = []
    missing_subjects: list[str] = []

    for subj in subjects:
        ctm2fs_lh, ctm2fs_rh, fs2ctm_lh, fs2ctm_rh = _split_ctm_indices(
            subj, ctms[subj]
        )
        if hub_name is None or hub_spheres is None:
            blobs[subj] = pack_surfmap_bin(ctm2fs_lh, ctm2fs_rh)
            missing_subjects.append(subj)
            continue

        hub_lh, hub_rh = hub_spheres
        subj_spheres = spheres.get(subj)
        fs_name = fs_subjects.get(subj, subj)
        fs_hub_name = fs_subjects.get(hub_name, hub_name)

        if subj_spheres is None:
            s2s = _try_load_cached_surf2surf(
                subj,
                fs_name,
                fs_hub_name,
                expected_hub_n=(len(hub_lh), len(hub_rh)),
                expected_subj_n=(len(fs2ctm_lh), len(fs2ctm_rh)),
                hub_cx_subj=hub_name,
            )
            if s2s is None or int(ctm2fs_lh.max()) >= len(s2s[0]) or int(ctm2fs_rh.max()) >= len(s2s[1]):
                blobs[subj] = pack_surfmap_bin(ctm2fs_lh, ctm2fs_rh)
                missing_subjects.append(subj)
                continue
            fs_to_hub_lh, fs_to_hub_rh, hub_to_fs_lh, hub_to_fs_rh = s2s
            to_hub_lh = fs_to_hub_lh[ctm2fs_lh].astype(np.uint32)
            to_hub_rh = fs_to_hub_rh[ctm2fs_rh].astype(np.uint32)
            from_hub_lh = fs2ctm_lh[hub_to_fs_lh].astype(np.uint32)
            from_hub_rh = fs2ctm_rh[hub_to_fs_rh].astype(np.uint32)
            blobs[subj] = pack_surfmap_bin(
                ctm2fs_lh, ctm2fs_rh, to_hub_lh, to_hub_rh, from_hub_lh, from_hub_rh
            )
            mapped_subjects.append(subj)
            continue

        s_lh, s_rh = subj_spheres
        if len(ctm2fs_lh) == 0 or len(ctm2fs_rh) == 0:
            blobs[subj] = pack_surfmap_bin(ctm2fs_lh, ctm2fs_rh)
            missing_subjects.append(subj)
            continue
        if (
            int(ctm2fs_lh.max()) >= len(s_lh)
            or int(ctm2fs_rh.max()) >= len(s_rh)
            or len(fs2ctm_lh) != len(s_lh)
            or len(fs2ctm_rh) != len(s_rh)
        ):
            blobs[subj] = pack_surfmap_bin(ctm2fs_lh, ctm2fs_rh)
            missing_subjects.append(subj)
            continue

        npz_path = os.path.splitext(ctms[subj])[0] + ".npz"
        deps = json.dumps(
            {
                "version": 1,
                "hub": hub_name,
                "ctm_npz_mtime": os.path.getmtime(npz_path),
                "n_left": int(len(ctm2fs_lh)),
                "n_right": int(len(ctm2fs_rh)),
                "n_hub_lh": int(len(hub_lh)),
                "n_hub_rh": int(len(hub_rh)),
                "subj_sig": _sphere_signature(s_lh, s_rh),
                "hub_sig": _sphere_signature(hub_lh, hub_rh),
            },
            sort_keys=True,
        )

        safe_hub = re.sub(r"[^A-Za-z0-9_.-]", "_", hub_name)
        cache_path: Optional[str] = None
        try:
            cache_path = os.path.join(
                db.get_cache(subj), f"multiview_surfmap_{safe_hub}.npz"
            )
        except OSError:
            cache_path = None

        cached = None
        if not recache and cache_path is not None and os.path.exists(cache_path):
            try:
                with np.load(cache_path) as data:
                    if str(data["deps"]) == deps:
                        cached = (
                            np.asarray(data["to_hub_lh"], dtype=np.uint32),
                            np.asarray(data["to_hub_rh"], dtype=np.uint32),
                            np.asarray(data["from_hub_lh"], dtype=np.uint32),
                            np.asarray(data["from_hub_rh"], dtype=np.uint32),
                        )
            except Exception:
                cached = None

        if cached is None:
            if subj == hub_name:
                fs_to_hub_lh = np.arange(len(s_lh), dtype=np.uint32)
                fs_to_hub_rh = np.arange(len(s_rh), dtype=np.uint32)
                hub_to_fs_lh = fs_to_hub_lh
                hub_to_fs_rh = fs_to_hub_rh
            else:
                _, fs_to_hub_lh = KDTree(hub_lh).query(s_lh, k=1)
                _, hub_to_fs_lh = KDTree(s_lh).query(hub_lh, k=1)
                _, fs_to_hub_rh = KDTree(hub_rh).query(s_rh, k=1)
                _, hub_to_fs_rh = KDTree(s_rh).query(hub_rh, k=1)

            to_hub_lh = np.asarray(fs_to_hub_lh, dtype=np.uint32)[ctm2fs_lh]
            to_hub_rh = np.asarray(fs_to_hub_rh, dtype=np.uint32)[ctm2fs_rh]
            from_hub_lh = fs2ctm_lh[np.asarray(hub_to_fs_lh, dtype=np.uint32)]
            from_hub_rh = fs2ctm_rh[np.asarray(hub_to_fs_rh, dtype=np.uint32)]

            if cache_path is not None:
                try:
                    np.savez(
                        cache_path,
                        deps=np.array(deps),
                        to_hub_lh=to_hub_lh,
                        to_hub_rh=to_hub_rh,
                        from_hub_lh=from_hub_lh,
                        from_hub_rh=from_hub_rh,
                    )
                except OSError:
                    pass
        else:
            to_hub_lh, to_hub_rh, from_hub_lh, from_hub_rh = cached

        blobs[subj] = pack_surfmap_bin(
            ctm2fs_lh, ctm2fs_rh, to_hub_lh, to_hub_rh, from_hub_lh, from_hub_rh
        )
        mapped_subjects.append(subj)

    if len(subjects) <= 1:
        mapping_mode = "same_subject"
    elif len(mapped_subjects) == len(subjects):
        mapping_mode = "freesurfer"
    elif len(mapped_subjects) >= 2:
        mapping_mode = "partial_freesurfer"
    else:
        mapping_mode = "anatomical_fallback"

    if len(subjects) > 1 and missing_subjects:
        warnings.warn(
            "FreeSurfer spherical registration (?h.sphere.reg) was not found for "
            "subject(s): %s. Multi-viewer cursor synchronization will fall back to "
            "3D anatomical nearest-vertex matching for unmapped subjects. Pass "
            "`freesurfer_subject_dir=...`, set $SUBJECTS_DIR, or run "
            "`cortex.freesurfer.import_sphere_reg(...)` to enable exact FreeSurfer "
            "vertex correspondence." % ", ".join(missing_subjects),
            UserWarning,
            stacklevel=2,
        )

    return blobs, mapping_mode, hub_name


def _auto_grid(n: int) -> tuple[int, int]:
    """Compute a balanced ``(nrows, ncols)`` grid for ``n`` panels."""
    if n <= 0:
        return (1, 1)
    if n <= 3:
        return (1, n)
    if n == 4:
        return (2, 2)
    if n <= 6:
        return (2, 3)
    if n <= 8:
        return (2, 4)
    if n <= 9:
        return (3, 3)
    ncols = int(math.ceil(math.sqrt(n * 1.25)))
    nrows = int(math.ceil(n / ncols))
    return (nrows, ncols)


def _reference_dataset_from_subject(subject: str) -> dataset.Dataset:
    """Create a transparent curvature+ROI anatomy-only Dataset for ``subject``."""
    if subject not in db.subjects:
        raise ValueError(
            f"Reference subject {subject!r} was not found in the pycortex filestore "
            "(subject surfaces and overlays require a pycortex filestore entry). "
            f"Import it first with `cortex.freesurfer.import_subj({subject!r})` "
            f"or `cortex.download_subject({subject!r})`."
        )
    try:
        lpts, _ = db.get_surf(subject, "fiducial", hemisphere="lh")
        rpts, _ = db.get_surf(subject, "fiducial", hemisphere="rh")
    except (IOError, FileNotFoundError, KeyError):
        lpts, _ = db.get_surf(subject, "pia", hemisphere="lh")
        rpts, _ = db.get_surf(subject, "pia", hemisphere="rh")
    nverts = len(lpts) + len(rpts)
    vert = dataset.Vertex(
        np.full(nverts, np.nan, dtype=np.float32),
        subject,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
    )
    return dataset.Dataset(data={subject: vert})


def _to_dataset(item: Any) -> dataset.Dataset:
    """Normalize a Volume/Vertex/Dataview/tuple/dict/Dataset into a ``Dataset``."""
    normed = dataset.normalize(item)
    if isinstance(normed, dataset.Dataset):
        if len(list(normed)) == 0:
            raise ValueError("Panel Dataset must contain at least one dataview")
        return normed
    return dataset.Dataset(data=normed)


def _dataset_primary_info(ds: dataset.Dataset) -> tuple[str, str]:
    """Return ``(first_view_name, primary_subject)`` for a ``Dataset``."""
    first_name, first_view = next(iter(ds))
    brain: Any = first_view
    return str(first_name), str(brain.subject)


def _normalize_multi_inputs(
    views: Union[Sequence[Any], Mapping[str, Any], dataset.Dataset],
    labels: Optional[Sequence[str]] = None,
    reference: Optional[Any] = None,
    reference_label: Optional[str] = None,
    reference_position: str = "top",
    layout: Optional[tuple[int, int]] = None,
) -> tuple[list[dict[str, Any]], tuple[int, int], str]:
    """Validate and normalize multi-viewer inputs into panel specs and grid shape."""
    valid_ref_pos = ("top", "left", "grid", "none")
    if reference_position not in valid_ref_pos:
        raise ValueError(
            f"reference_position must be one of {valid_ref_pos}, got {reference_position!r}"
        )

    if isinstance(views, dataset.Dataset):
        pairs = list(views)
        if len(pairs) == 0:
            raise ValueError("show_multi requires at least one view")
        raw_labels = [str(k) for k, _ in pairs]
        raw_items = [v for _, v in pairs]
    elif isinstance(views, Mapping):
        if len(views) == 0:
            raise ValueError("show_multi requires at least one view")
        raw_labels = list(views.keys())
        raw_items = list(views.values())
    elif isinstance(views, Sequence) and not isinstance(views, (str, bytes)):
        if len(views) == 0:
            raise ValueError("show_multi requires a non-empty list of views")
        raw_items = list(views)
        raw_labels = None
    else:
        raise TypeError("views must be a sequence, mapping, or Dataset of panel views")

    panel_specs: list[dict[str, Any]] = []
    if reference is not None:
        if isinstance(reference, str):
            ref_ds = _reference_dataset_from_subject(reference)
        else:
            ref_ds = _to_dataset(reference)
        _, ref_subj = _dataset_primary_info(ref_ds)
        ref_lbl = reference_label
        auto_ref_lbl = False
        if ref_lbl is None and labels is not None and len(labels) == len(raw_items) + 1:
            ref_lbl = str(labels[0])
            labels = list(labels[1:])
        if ref_lbl is None:
            ref_lbl = f"{ref_subj} (Reference)"
            auto_ref_lbl = True
        panel_specs.append(
            {
                "dataset": ref_ds,
                "subject": ref_subj,
                "label": ref_lbl,
                "auto_label_kind": "ref" if auto_ref_lbl else None,
                "is_reference": True,
            }
        )

    if labels is not None:
        if len(labels) != len(raw_items):
            raise ValueError(
                f"Expected {len(raw_items)} labels to match views, got {len(labels)}"
            )
        resolved_labels = [str(lbl) for lbl in labels]
    elif raw_labels is not None:
        resolved_labels = [str(lbl) for lbl in raw_labels]
    else:
        resolved_labels = None

    for idx, item in enumerate(raw_items):
        ds = _to_dataset(item)
        first_name, subj = _dataset_primary_info(ds)
        auto_lbl = resolved_labels is None
        lbl = resolved_labels[idx] if resolved_labels is not None else f"{subj}: {first_name}"
        panel_specs.append(
            {
                "dataset": ds,
                "subject": subj,
                "first_view": first_name,
                "label": lbl,
                "auto_label_kind": "view" if auto_lbl else None,
                "is_reference": False,
            }
        )

    if reference is None or reference_position == "none":
        effective_ref_pos = "none" if reference is None else "grid"
    else:
        effective_ref_pos = reference_position

    n_grid = (
        len(panel_specs)
        if reference is None or effective_ref_pos == "grid"
        else len(panel_specs) - 1
    )
    if layout is None:
        nrows, ncols = _auto_grid(max(1, n_grid))
    else:
        nrows, ncols = int(layout[0]), int(layout[1])
        if nrows < 1 or ncols < 1 or nrows * ncols < n_grid:
            raise ValueError(
                f"layout {(nrows, ncols)} cannot fit {n_grid} grid panel(s)"
            )

    return panel_specs, (nrows, ncols), effective_ref_pos


def _anonymize_text(text: str, submap: Optional[Mapping[str, str]]) -> str:
    """Replace original subject identifiers in ``text`` in a single pass."""
    if not submap or not text:
        return text
    pattern = re.compile(
        "|".join(re.escape(k) for k in sorted(submap, key=len, reverse=True))
    )
    return pattern.sub(lambda m: submap[m.group(0)], text)


def _json_for_html_script(obj: Any) -> str:
    """Serialize ``obj`` to JSON safe for embedding inside an inline ``<script>``."""
    return (
        json.dumps(obj)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _namespace_package(
    pkg: Package,
    panel_idx: int,
    data_fmt: str = "data/{name}/{frame}/",
    submap: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Prefix brain keys in ``pkg`` with ``p{panel_idx}__`` to prevent collisions."""
    prefix = f"p{panel_idx}__"
    new_brains: dict[str, Any] = {}
    for k, v in pkg.brains.items():
        v_copy = dict(v)
        v_copy["name"] = prefix + k
        new_brains[prefix + k] = v_copy
    pkg.brains = new_brains

    new_images: dict[str, list[Any]] = {}
    for k, v in pkg.images.items():
        new_images[prefix + k] = v
    pkg.images = new_images

    new_pending: dict[str, Any] = {}
    for k, v in pkg._pending.items():
        new_pending[prefix + k] = v
    pkg._pending = new_pending

    meta = pkg.metadata(fmt=data_fmt, submap=dict(submap) if submap else None)
    for view in meta["views"]:
        if submap:
            if "name" in view:
                view["name"] = _anonymize_text(str(view["name"]), submap)
            if isinstance(view.get("desc"), str):
                view["desc"] = _anonymize_text(view["desc"], submap)
        new_data: list[Any] = []
        for entry in view["data"]:
            if isinstance(entry, list):
                new_data.append([prefix + x for x in entry])
            else:
                new_data.append(prefix + entry)
        view["data"] = new_data
        if view.get("alpha"):
            view["alpha"] = [prefix + x for x in view["alpha"]]
    return meta


def _collect_stims(ds: dataset.Dataset, stims: dict[str, str]) -> None:
    """Register existing stimulus files referenced by ``ds``."""
    for _, view in ds:
        stim = view.attrs.get("stim") if getattr(view, "attrs", None) else None
        if stim and os.path.exists(stim):
            stims[os.path.split(stim)[1]] = stim


def _prepare_multi_bundle(
    panel_specs: list[dict[str, Any]],
    types: Sequence[str],
    recache: bool,
    overlay_file: Optional[Union[str, Mapping[str, str]]],
    overlays_available: Optional[Sequence[str]],
    freesurfer_subject_dir: Optional[str],
    fs_subjects: Optional[Mapping[str, str]],
    lazy: bool,
    data_fmt: str,
    anonymize: bool = False,
) -> tuple[
    list[dict[str, Any]],
    dict[str, str],
    dict[str, bytes],
    str,
    Optional[str],
    list[str],
    dict[str, Package],
    dict[str, str],
    Optional[dict[str, str]],
]:
    """Package all panels, build CTM packs, and compute surfmaps."""
    all_subjects: list[str] = []
    seen_subjects: set[str] = set()
    stims: dict[str, str] = {}
    packages: list[Package] = []
    ctms: dict[str, str] = {}

    prev_aux = getattr(db, "auxfile", None)
    try:
        for spec in panel_specs:
            ds: dataset.Dataset = spec["dataset"]
            db.auxfile = ds
            _collect_stims(ds, stims)
            pkg = Package(ds, lazy=lazy)
            packages.append(pkg)
            for subj in pkg.subjects:
                if subj not in seen_subjects:
                    seen_subjects.add(subj)
                    all_subjects.append(subj)
                    ext_svg = (
                        overlay_file.get(subj)
                        if isinstance(overlay_file, Mapping)
                        else overlay_file
                    )
                    ctmargs: dict[str, Any] = dict(
                        method="mg2",
                        level=9,
                        recache=recache,
                        external_svg=ext_svg,
                        overlays_available=overlays_available,
                    )
                    ctms[subj] = utils.get_ctmpack(subj, tuple(types), **ctmargs)

        submap: Optional[dict[str, str]] = (
            {subj: f"S{i}" for i, subj in enumerate(sorted(all_subjects))}
            if anonymize
            else None
        )

        brain_to_pkg: dict[str, Package] = {}
        panels_payload: list[dict[str, Any]] = []
        for idx, (spec, pkg) in enumerate(zip(panel_specs, packages)):
            db.auxfile = spec["dataset"]
            pkg.reorder(ctms)
            meta = _namespace_package(pkg, idx, data_fmt=data_fmt, submap=submap)
            for bname in pkg.images:
                brain_to_pkg[bname] = pkg
            raw_subj = spec["subject"]
            disp_subj = submap.get(raw_subj, raw_subj) if submap else raw_subj
            lbl = spec["label"]
            if submap and spec.get("auto_label_kind") == "ref":
                lbl = f"{disp_subj} (Reference)"
            elif submap and spec.get("auto_label_kind") == "view":
                lbl = f"{disp_subj}: {_anonymize_text(str(spec.get('first_view', '')), submap)}"
            elif submap:
                lbl = _anonymize_text(str(lbl), submap)
            panels_payload.append(
                {
                    "index": idx,
                    "label": lbl,
                    "subject": disp_subj,
                    "is_reference": spec["is_reference"],
                    "data": meta,
                }
            )
    finally:
        db.auxfile = prev_aux

    preferred_hub: Optional[str] = None
    for spec in panel_specs:
        if spec["is_reference"]:
            preferred_hub = spec["subject"]
            break

    surfmaps, mapping_mode, hub_subject = build_surfmaps(
        all_subjects,
        ctms,
        preferred_hub=preferred_hub,
        freesurfer_subject_dir=freesurfer_subject_dir,
        fs_subjects=fs_subjects,
        recache=recache,
    )

    return (
        panels_payload,
        ctms,
        surfmaps,
        mapping_mode,
        hub_subject,
        all_subjects,
        brain_to_pkg,
        stims,
        submap,
    )


def show_multi(
    views: Union[Sequence[Any], Mapping[str, Any], dataset.Dataset],
    layout: Optional[tuple[int, int]] = None,
    yoke: bool = True,
    sync_cursor: bool = True,
    reference: Optional[Any] = None,
    reference_label: Optional[str] = None,
    reference_position: str = "top",
    labels: Optional[Sequence[str]] = None,
    freesurfer_subject_dir: Optional[str] = None,
    fs_subjects: Optional[Mapping[str, str]] = None,
    template: str = "multi.html",
    open_browser: Optional[bool] = None,
    autoclose: Optional[bool] = None,
    port: Optional[int] = None,
    pickerfun: Optional[Callable[..., None]] = None,
    title: str = "Brain (multi)",
    overlays_available: Optional[Sequence[str]] = None,
    overlays_visible: Optional[Sequence[str]] = ("rois", "sulci"),
    labels_visible: Optional[Sequence[str]] = ("rois",),
    types: Optional[Sequence[str]] = ("inflated",),
    overlay_file: Optional[Union[str, Mapping[str, str]]] = None,
    curvature_brightness: Optional[float] = None,
    curvature_contrast: Optional[float] = None,
    curvature_smoothness: Optional[float] = None,
    surface_specularity: Optional[float] = None,
    recache: bool = False,
    display_url: bool = True,
    **kwargs: Any,
) -> Union[serve.JSProxy[Any], serve.WebApp]:
    """Serve N brain viewers in a single yoked WebGL context.

    All panels share one WebGL ``<canvas>`` and ``THREE.WebGLRenderer`` via
    scissor/viewport passes, avoiding browser WebGL context limits while
    supporting heterogeneous subjects, 2D flatmap morphing, an optional pinned
    template/reference surface, and FreeSurfer spherical cursor sync.

    Parameters
    ----------
    views : sequence, mapping, or Dataset
        Sequence of Volume/Vertex/Dataview/Dataset items (one per panel), a
        mapping ``{label: view}`` whose keys become panel headers, or a
        ``cortex.Dataset``.
    layout : tuple of (nrows, ncols), optional
        Grid dimensions for participant panels. Auto-computed when omitted.
    yoke : bool, optional
        Synchronize camera rotation, normalized zoom/pan, and surface unfolding
        across panels. Default True.
    sync_cursor : bool, optional
        Synchronize clicked cursor positions across panels via FreeSurfer
        ``sphere.reg`` spherical correspondence (or 3D anatomical fallback when
        spherical registration is unavailable). Default True.
    reference : str, Dataview, or Dataset, optional
        Optional reference/template subject or dataview (e.g., ``"fsaverage"``
        or a group-average ``Vertex``). Displayed as a pinned hero panel.
    reference_label : str, optional
        Header label for the reference panel.
    reference_position : {"top", "left", "grid", "none"}, optional
        Placement of the reference panel. Default ``"top"``.
    labels : sequence of str, optional
        Explicit panel header labels matching ``views``.
    freesurfer_subject_dir : str, optional
        FreeSurfer ``$SUBJECTS_DIR`` path for reading ``?h.sphere.reg`` when
        not already stored in the pycortex filestore.
    fs_subjects : mapping of str -> str, optional
        Mapping from pycortex subject IDs to FreeSurfer subject IDs.

    Other Parameters
    ----------------
    template : str, optional
        HTML template filename or path. Default ``"multi.html"``.
    open_browser : bool, optional
        Open the viewer in a web browser and block until connected. Defaults
        to the ``[webshow] open_browser`` config option.
    autoclose : bool, optional
        Shut down the Tornado server when the browser window closes. Defaults
        to the ``[webshow] autoclose`` config option.
    port : int, optional
        HTTP/WebSocket server port (``0`` or ``None`` picks an ephemeral port).
    pickerfun : callable, optional
        Callback invoked when the user clicks on a cortical surface. Called
        with ``(voxel, vertex, hemi)`` (or ``(voxel, vertex, hemi, panel,
        subject)`` if its signature accepts 4 or 5 arguments), where ``voxel``
        is ``(x, y, z)`` or ``None`` for Vertex views and ``vertex`` is in
        original FreeSurfer surface vertex indexing.
    title : str, optional
        Browser page title. Default ``"Brain (multi)"``.
    overlays_available : sequence of str, optional
        SVG overlay layers included in the viewer.
    overlays_visible : sequence of str, optional
        SVG overlay layers visible initially. Default ``("rois", "sulci")``.
    labels_visible : sequence of str, optional
        SVG layers whose labels are visible initially. Default ``("rois",)``.
    types : sequence of str, optional
        Surface morph targets between fiducial and flatmap. Pass ``()`` for no
        intermediate morphs. Default ``("inflated",)``.
    overlay_file : str or mapping of str -> str, optional
        Override ``overlays.svg`` path (single path or ``{subject: path}``).
    curvature_brightness, curvature_contrast, curvature_smoothness : float, optional
        Override ``[curvature]`` display defaults.
    surface_specularity : float, optional
        Override ``[webgl_viewopts] specularity`` default.
    recache : bool, optional
        Force regeneration of CTM packs and surfmap caches. Default False.
    display_url : bool, optional
        Display an IPython HTML link when ``open_browser`` is False.
    **kwargs
        Extra template keyword arguments passed to Tornado template generation.

    Returns
    -------
    client_or_server : JSMultiMixer or MultiWebApp
        RPC client proxy if ``open_browser=True``, otherwise the Tornado server.
    """
    if autoclose is None:
        autoclose = options.config.get("webshow", "autoclose", fallback="true") == "true"
    if open_browser is None:
        open_browser = (
            options.config.get("webshow", "open_browser", fallback="true") == "true"
        )
    resolved_types: tuple[str, ...] = ("inflated",) if types is None else tuple(types)
    default_cmap = kwargs.pop("default_cmap", "RdBu_r")

    panel_specs, (nrows, ncols), effective_ref_pos = _normalize_multi_inputs(
        views,
        labels=labels,
        reference=reference,
        reference_label=reference_label,
        reference_position=reference_position,
        layout=layout,
    )

    if os.path.exists(template):
        templatedir, templatefile = os.path.split(os.path.abspath(template))
        rootdirs = [templatedir, serve.cwd]
    else:
        templatefile = template
        rootdirs = [serve.cwd]
    html = FallbackLoader(rootdirs).load(templatefile)

    panels_payload: list[dict[str, Any]] = []
    ctms: dict[str, str] = {}
    ctm_index_cache: dict[str, tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32]]] = {}
    surfmaps: dict[str, bytes] = {}
    brain_to_pkg: dict[str, Package] = {}
    stims: dict[str, str] = {}
    subjects_json = "{}"
    panels_json = "[]"
    viewopts_json = "{}"
    _ready = threading.Event()
    _prepare_failure: list[BaseException] = []
    captures_lock = threading.Lock()
    pending_captures: dict[str, tuple[str, queue.Queue[Optional[BaseException]]]] = {}

    class _WaitUntilPrepared:
        async def prepare(self) -> None:
            if not _ready.is_set():
                await ioloop.IOLoop.current().run_in_executor(None, _ready.wait)
            if _prepare_failure:
                raise web.HTTPError(503, reason="The multi-viewer failed to start")

    def _prepare() -> None:
        nonlocal panels_payload, ctms, surfmaps, brain_to_pkg, stims
        nonlocal subjects_json, panels_json, viewopts_json
        (
            panels_payload,
            ctms,
            surfmaps,
            mapping_mode,
            hub_subject,
            all_subjects,
            brain_to_pkg,
            stims,
            _,
        ) = _prepare_multi_bundle(
            panel_specs,
            types=resolved_types,
            recache=recache,
            overlay_file=overlay_file,
            overlays_available=overlays_available,
            freesurfer_subject_dir=freesurfer_subject_dir,
            fs_subjects=fs_subjects,
            lazy=True,
            data_fmt="data/{name}/{frame}/",
        )
        my_viewopts = _build_viewopts(
            overlays_visible=overlays_visible,
            labels_visible=labels_visible,
            curvature_brightness=curvature_brightness,
            curvature_contrast=curvature_contrast,
            curvature_smoothness=curvature_smoothness,
            surface_specularity=surface_specularity,
            subjects=all_subjects,
            sync_cursor=sync_cursor,
            mapping_mode=mapping_mode,
            hub_subject=hub_subject,
        )
        subjects_json = _json_for_html_script(
            {subj: f"ctm/{subj}/" for subj in all_subjects}
        )
        panels_json = _json_for_html_script(panels_payload)
        viewopts_json = _json_for_html_script(my_viewopts)

    if pickerfun is None:
        def _noop_picker(*_args: Any) -> None:
            return None

        pickerfun = _noop_picker

    def _picker_arity() -> int:
        assert pickerfun is not None
        try:
            sig = inspect.signature(pickerfun)
        except (TypeError, ValueError):
            return 3
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()):
            return 3
        return len(positional)

    def _remap_ctm_to_fs(subj: str, hemi: str, ctm_vert: int) -> int:
        if subj not in ctms:
            return ctm_vert
        if subj not in ctm_index_cache:
            c2f_lh, c2f_rh, _, _ = _split_ctm_indices(subj, ctms[subj])
            ctm_index_cache[subj] = (c2f_lh, c2f_rh)
        c2f = ctm_index_cache[subj][0 if hemi == "left" else 1]
        if 0 <= ctm_vert < len(c2f):
            return int(c2f[ctm_vert])
        return ctm_vert

    class CTMHandler(_WaitUntilPrepared, web.RequestHandler):
        def get(self, path: str) -> None:
            subj, sep, subpath = path.partition("/")
            if not sep or subj not in ctms:
                self.set_status(404)
                self.finish("Unknown subject")
                return
            self.set_header("Cache-Control", "public, max-age=86400")
            if subpath == "":
                self.set_header("Content-Type", "application/json")
                with open(ctms[subj], "r") as fp:
                    self.write(fp.read())
                return
            base_dir = os.path.abspath(os.path.dirname(ctms[subj]))
            target = os.path.abspath(os.path.join(base_dir, subpath))
            if not target.startswith(base_dir + os.sep) or not os.path.isfile(target):
                self.set_status(404)
                self.finish("Not found")
                return
            mtype = mimetypes.guess_type(target)[0] or "application/octet-stream"
            self.set_header("Content-Type", mtype)
            with open(target, "rb") as fp:
                self.write(fp.read())

    class SurfmapHandler(_WaitUntilPrepared, web.RequestHandler):
        def get(self, path: str) -> None:
            subj = path.strip("/")
            if subj.endswith(".bin"):
                subj = subj[:-4]
            if subj not in surfmaps:
                self.set_status(404)
                self.finish("Unknown subject surfmap")
                return
            self.set_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.set_header("Content-Type", "application/octet-stream")
            self.write(surfmaps[subj])

    class DataHandler(_WaitUntilPrepared, web.RequestHandler):
        def get(self, path: str) -> None:
            path = path.strip("/")
            frame_idx = 0
            try:
                dataname, frame_s = path.split("/")
                frame_idx = int(frame_s)
            except ValueError:
                dataname = path
            pkg = brain_to_pkg.get(dataname)
            if pkg is None:
                self.set_status(404)
                self.write_error(404)
                return
            dataimg = pkg.get_image(dataname, frame_idx)
            self.set_header("Cache-Control", "public, max-age=86400")
            if dataimg[1:6] == b"NUMPY":
                self.set_header("Content-Type", "application/octet-stream")
            else:
                self.set_header("Content-Type", "image/png")

            if "Range" in self.request.headers:
                rangestr = self.request.headers["Range"].split("=")[1]
                start_s, end_s = rangestr.split("-")
                start = int(start_s) if len(start_s) > 0 else 0
                end = (
                    min(int(end_s), len(dataimg) - 1)
                    if len(end_s) > 0
                    else len(dataimg) - 1
                )
                if start < 0 or start >= len(dataimg) or end < start:
                    self.set_status(416)
                    self.finish()
                    return
                self.set_status(206)
                clenheader = "bytes %s-%s/%s" % (
                    start,
                    end,
                    len(dataimg),
                )
                self.set_header("Content-Range", clenheader)
                self.set_header("Content-Length", end - start + 1)
                self.write(dataimg[start : end + 1])
            else:
                self.write(dataimg)

    class StimHandler(_WaitUntilPrepared, web.StaticFileHandler):
        def initialize(
            self,
            path: str = "",
            default_filename: Optional[str] = None,
            allowed_symlink_directory: Optional[Union[str, list[str]]] = None,
        ) -> None:
            super().initialize("")

        async def get(self, path: str, include_body: bool = True) -> None:
            if path not in stims:
                self.set_status(404)
                self.write_error(404)
            else:
                self.root, fname = os.path.split(stims[path])
                await super().get(fname, include_body=include_body)

    class PickerHandler(_WaitUntilPrepared, web.RequestHandler):
        def get(self) -> None:
            voxel_arg = self.get_argument("voxel", None)
            voxel: Optional[tuple[int, int, int]]
            if voxel_arg is None or voxel_arg.strip() in ("", "none", "None"):
                voxel = None
            else:
                parts = voxel_arg.split(",")
                if len(parts) != 3:
                    self.set_status(400)
                    self.finish("Invalid 'voxel' query parameter")
                    return
                if any(p.strip().lower() == "nan" for p in parts):
                    voxel = None
                else:
                    try:
                        voxel = (int(parts[0]), int(parts[1]), int(parts[2]))
                    except ValueError:
                        self.set_status(400)
                        self.finish("Invalid 'voxel' query parameter")
                        return
            try:
                vertex = int(self.get_argument("vertex"))
                panel_idx = int(self.get_argument("panel", "0"))
            except (TypeError, ValueError):
                self.set_status(400)
                self.finish("Invalid 'vertex' or 'panel' query parameter")
                return
            hemi = self.get_argument("hemi")
            is_fs = self.get_argument("fs", "0") == "1"
            subj_arg = self.get_argument("subject", None)
            subj: Optional[str]
            if subj_arg is not None and subj_arg in ctms:
                subj = subj_arg
            elif 0 <= panel_idx < len(panels_payload):
                subj = panels_payload[panel_idx]["subject"]
            else:
                subj = None
            if not is_fs and subj is not None:
                vertex = _remap_ctm_to_fs(subj, hemi, vertex)

            assert pickerfun is not None
            arity = _picker_arity()
            if arity >= 5:
                pickerfun(voxel, vertex, hemi, panel_idx, subj)
            elif arity == 4:
                pickerfun(voxel, vertex, hemi, panel_idx)
            else:
                pickerfun(voxel, vertex, hemi)
            self.finish({"status": "ok"})

    class MultiMixerHandler(_WaitUntilPrepared, web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "text/html")
            generated = html.generate(
                colormaps=_colormaps,
                default_cmap=default_cmap,
                python_interface=True,
                leapmotion=False,
                subjects=subjects_json,
                panels_json=panels_json,
                nrows=nrows,
                ncols=ncols,
                yoke=("true" if yoke else "false"),
                sync_cursor=("true" if sync_cursor else "false"),
                reference_position=_json_for_html_script(effective_ref_pos),
                viewopts=viewopts_json,
                title=html_mod.escape(str(title)),
                **kwargs,
            )
            self.write(generated)

        def post(self) -> None:
            data_url = self.get_argument("png", None)
            if data_url is None:
                self.set_status(400)
                self.finish("Missing 'png' payload")
                return
            capture_id = self.get_argument("capture_id", "")
            with captures_lock:
                entry = pending_captures.pop(capture_id, None)
            if entry is None:
                self.set_status(409)
                self.finish("Unknown or expired capture_id")
                return
            target_path, done_q = entry
            prefix = "data:image/png;base64,"
            if not data_url.startswith(prefix):
                err = ValueError("Expected data:image/png;base64 payload")
                done_q.put(err)
                self.set_status(400)
                self.finish(str(err))
                return
            try:
                raw = binascii.a2b_base64(data_url[len(prefix) :])
                with open(target_path, "wb") as fp:
                    fp.write(raw)
                done_q.put(None)
                self.finish({"bytes": len(raw)})
            except BaseException as exc:
                done_q.put(exc)
                self.set_status(500)
                self.finish(str(exc))

    P = ParamSpec("P")

    class JSMultiMixer(serve.JSProxy[P]):
        """Programmatic Python RPC handle for an open multi-viewer page."""

        def _ensure_loaded(self, timeout: float = 30.0) -> None:
            if self.__dict__.get("_loaded_ok"):
                return
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                res = self.send(
                    method="run", params=["window.multiviewer.loaded.state", []]
                )
                val = res[0] if isinstance(res, list) and res else res
                if val == "resolved":
                    object.__setattr__(self, "_loaded_ok", True)
                    return
                time.sleep(0.05)
            raise TimeoutError(
                f"Multi-viewer did not finish loading within {timeout:.0f}s"
            )

        def getImage(self, filename: str, size: tuple[int, int] = (1920, 1080)) -> str:
            """Render the full multi-viewer grid to ``filename`` as a PNG."""
            self._ensure_loaded()
            filename = os.path.abspath(os.path.expanduser(filename))
            capture_id = uuid.uuid4().hex
            done_q: queue.Queue[Optional[BaseException]] = queue.Queue()
            with captures_lock:
                pending_captures[capture_id] = (filename, done_q)
            try:
                proxy = serve.JSProxy(self.send, "window.multiviewer.capturePNG")
                proxy(int(size[0]), int(size[1]), f"multi.html?capture_id={capture_id}")
                err = done_q.get(timeout=60.0)
            finally:
                with captures_lock:
                    pending_captures.pop(capture_id, None)
            if err is not None:
                raise err
            return filename

        def setMix(self, mix: float) -> Any:
            """Set surface unfold mix across all yoked panels."""
            return serve.JSProxy(self.send, "window.multiviewer.setMix")(float(mix))

        def setInflateMode(self) -> Any:
            """Unfold panels to the inflated surface state."""
            return serve.JSProxy(self.send, "window.multiviewer.setInflateMode")()

        def setFlatMode(self) -> Any:
            """Unfold panels to the 2D flatmap state."""
            return serve.JSProxy(self.send, "window.multiviewer.setFlatMode")()

        def setViewPreset(self, preset: str) -> Any:
            """Apply a named camera preset (``dorsal``, ``ventral``, ``left``, etc.)."""
            return serve.JSProxy(self.send, "window.multiviewer.applyViewPreset")(
                str(preset)
            )

        def setCamera(
            self,
            azimuth: Optional[float] = None,
            altitude: Optional[float] = None,
            radius: Optional[float] = None,
            panel_idx: int = 0,
        ) -> Any:
            """Set camera azimuth/altitude/radius on ``panel_idx`` (yoked if enabled)."""
            return serve.JSProxy(self.send, "window.multiviewer.setCamera")(
                azimuth, altitude, radius, int(panel_idx)
            )

        def setYoke(self, enabled: bool) -> Any:
            """Enable or disable camera/unfold yoking."""
            return serve.JSProxy(self.send, "window.multiviewer.setYoke")(bool(enabled))

        def pickVertex(self, panel_idx: int, hemi: str, fs_vertex: int) -> Any:
            """Programmatically pick a FreeSurfer vertex on panel ``panel_idx``."""
            norm_hemi = {"lh": "left", "rh": "right"}.get(hemi, hemi)
            if norm_hemi not in ("left", "right"):
                raise ValueError(f"hemi must be 'lh'/'left' or 'rh'/'right', got {hemi!r}")
            self._ensure_loaded()
            res = serve.JSProxy(self.send, "window.multiviewer.pickFSVertex")(
                int(panel_idx), norm_hemi, int(fs_vertex)
            )
            return res[0] if isinstance(res, list) and len(res) == 1 else res

        def close(self) -> None:
            """Stop the underlying multi-viewer WebApp server."""
            srv = getattr(self, "server", None)
            if srv is not None:
                srv.stop()

    class MultiWebApp(serve.WebApp):
        disconnect_on_close = bool(autoclose)

        def get_client(self) -> JSMultiMixer[Any]:
            self.connect.wait()
            self.connect.clear()
            client = JSMultiMixer(self.send, "window.multiviewer")
            client.server = self
            return client

    if port is None:
        port = 0

    server = MultiWebApp(
        [
            (r"/ctm/(.*)", CTMHandler),
            (r"/surfmap/(.*)", SurfmapHandler),
            (r"/data/(.*)", DataHandler),
            (r"/stim/(.*)", StimHandler),
            (r"/picker", PickerHandler),
            (r"/multi.html", MultiMixerHandler),
            (r"/", MultiMixerHandler),
        ],
        port,
    )
    server.start()
    local_url, network_url = _multiview_urls(server.port)
    print("Started multi-viewer on port %d" % server.port)
    print("Open multi-viewer at %s" % local_url)
    if network_url != local_url:
        print("(from another machine: %s)" % network_url)
    if display_url and not open_browser:
        try:
            from IPython.display import HTML, display

            link = 'Open multi-viewer: <a href="{0}" target="_blank">{0}</a>'.format(
                local_url
            )
            if network_url != local_url:
                link += ' (from another machine: <a href="{0}" target="_blank">{0}</a>)'.format(
                    network_url
                )
            display(HTML(link))
        except Exception:
            pass

    try:
        _prepare()
    except BaseException as exc:
        _prepare_failure.append(exc)
        _ready.set()
        server.stop()
        raise
    _ready.set()

    if open_browser:
        webbrowser.open(local_url)
        client = server.get_client()
        client.server = server
        return client
    return server


def make_static_multi(
    outpath: str,
    views: Union[Sequence[Any], Mapping[str, Any], dataset.Dataset],
    layout: Optional[tuple[int, int]] = None,
    yoke: bool = True,
    sync_cursor: bool = True,
    reference: Optional[Any] = None,
    reference_label: Optional[str] = None,
    reference_position: str = "top",
    labels: Optional[Sequence[str]] = None,
    freesurfer_subject_dir: Optional[str] = None,
    fs_subjects: Optional[Mapping[str, str]] = None,
    template: str = "multi.html",
    anonymize: bool = False,
    html_embed: bool = True,
    copy_ctmfiles: bool = True,
    copy_resources: bool = True,
    title: str = "Brain (multi)",
    overlays_available: Optional[Sequence[str]] = None,
    overlays_visible: Optional[Sequence[str]] = ("rois", "sulci"),
    labels_visible: Optional[Sequence[str]] = ("rois",),
    types: Optional[Sequence[str]] = ("inflated",),
    overlay_file: Optional[Union[str, Mapping[str, str]]] = None,
    curvature_brightness: Optional[float] = None,
    curvature_contrast: Optional[float] = None,
    curvature_smoothness: Optional[float] = None,
    surface_specularity: Optional[float] = None,
    recache: bool = False,
    **kwargs: Any,
) -> str:
    """Export a self-contained static multi-viewer directory to ``outpath``.

    Parameters
    ----------
    outpath : str
        Destination directory where ``index.html``, ``data/``, ``surfmap/``,
        and (optionally) ``ctm/``, ``stim/``, and ``resources/`` are written.
    views, layout, yoke, sync_cursor, reference, reference_label, reference_position, labels, freesurfer_subject_dir, fs_subjects
        See :func:`show_multi`.

    Other Parameters
    ----------------
    template : str, optional
        HTML template filename or path. Default ``"multi.html"``.
    anonymize : bool, optional
        Rename all subject IDs to ``S0``, ``S1``, ... across exported files and
        HTML metadata. Default False.
    html_embed : bool, optional
        Inline JS, CSS, workers, and colormaps into ``index.html``. Default True.
    copy_ctmfiles : bool, optional
        Copy per-subject CTM/JSON/SVG packs into ``outpath/ctm/``. Default True.
    copy_resources : bool, optional
        Copy static ``resources/`` when ``html_embed=False``. Default True.
    title : str, optional
        HTML document title. Default ``"Brain (multi)"``.
    overlays_available, overlays_visible, labels_visible, types, overlay_file
        See :func:`show_multi`.
    curvature_brightness, curvature_contrast, curvature_smoothness, surface_specularity
        Override curvature/lighting view defaults.
    recache : bool, optional
        Force regeneration of CTM packs and surfmap caches. Default False.
    **kwargs
        Extra template keyword arguments.

    Returns
    -------
    outpath : str
        Absolute path to the exported static viewer directory.

    Notes
    -----
    Serve ``outpath`` over HTTP (e.g. ``python -m http.server``) rather than
    opening ``index.html`` via ``file://``, since browsers restrict XHR loads
    of CTM, ``surfmap/*.bin``, and ``.npy`` payloads on ``file://`` URLs.
    """
    outpath = os.path.abspath(os.path.expanduser(outpath))
    os.makedirs(os.path.join(outpath, "data"), exist_ok=True)
    os.makedirs(os.path.join(outpath, "surfmap"), exist_ok=True)
    resolved_types: tuple[str, ...] = ("inflated",) if types is None else tuple(types)
    default_cmap = kwargs.pop("default_cmap", "RdBu_r")

    panel_specs, (nrows, ncols), effective_ref_pos = _normalize_multi_inputs(
        views,
        labels=labels,
        reference=reference,
        reference_label=reference_label,
        reference_position=reference_position,
        layout=layout,
    )

    (
        panels_payload,
        ctms,
        surfmaps,
        mapping_mode,
        hub_subject,
        all_subjects,
        brain_to_pkg,
        stims,
        submap,
    ) = _prepare_multi_bundle(
        panel_specs,
        types=resolved_types,
        recache=recache,
        overlay_file=overlay_file,
        overlays_available=overlays_available,
        freesurfer_subject_dir=freesurfer_subject_dir,
        fs_subjects=fs_subjects,
        lazy=False,
        data_fmt="data/{name}_{frame}.png",
        anonymize=anonymize,
    )

    subject_urls: dict[str, str] = {}
    for subj, ctmfile in ctms.items():
        disp_subj = submap.get(subj, subj) if submap else subj
        oldpath, fname = os.path.split(ctmfile)
        stem = os.path.splitext(fname)[0]
        out_stem = disp_subj if anonymize else stem
        if copy_ctmfiles:
            subj_dir = os.path.join(outpath, "ctm", disp_subj)
            os.makedirs(subj_dir, exist_ok=True)
            for ext in ("json", "ctm", "svg"):
                srcfile = os.path.join(oldpath, f"{stem}.{ext}")
                dstfile = os.path.join(subj_dir, f"{out_stem}.{ext}")
                if os.path.exists(dstfile):
                    os.unlink(dstfile)
                if os.path.exists(srcfile):
                    if ext == "json" and anonymize:
                        with open(srcfile, "r") as rfp:
                            jscontent = rfp.read()
                        with open(dstfile, "w") as wfp:
                            wfp.write(jscontent.replace(stem, out_stem))
                    else:
                        shutil.copy2(srcfile, dstfile)
        subject_urls[disp_subj] = f"ctm/{disp_subj}/{out_stem}.json"

    for subj, blob in surfmaps.items():
        disp_subj = submap.get(subj, subj) if submap else subj
        with open(os.path.join(outpath, "surfmap", f"{disp_subj}.bin"), "wb") as fp:
            fp.write(blob)

    for bname, pkg in brain_to_pkg.items():
        imgs = pkg.images[bname]
        for frame_idx, img in enumerate(imgs):
            with open(
                os.path.join(outpath, "data", f"{bname}_{frame_idx}.png"), "wb"
            ) as fp:
                fp.write(bytes(img))

    if stims:
        stim_dir = os.path.join(outpath, "stim")
        os.makedirs(stim_dir, exist_ok=True)
        for sname, spath in stims.items():
            dst_stim = os.path.join(stim_dir, sname)
            if os.path.exists(dst_stim):
                os.unlink(dst_stim)
            shutil.copy2(spath, dst_stim)

    my_viewopts = _build_viewopts(
        overlays_visible=overlays_visible,
        labels_visible=labels_visible,
        curvature_brightness=curvature_brightness,
        curvature_contrast=curvature_contrast,
        curvature_smoothness=curvature_smoothness,
        surface_specularity=surface_specularity,
        subjects=all_subjects,
        sync_cursor=sync_cursor,
        mapping_mode=mapping_mode,
        hub_subject=hub_subject,
        submap=submap,
    )

    if os.path.exists(template):
        templatedir, templatefile = os.path.split(os.path.abspath(template))
        rootdirs = [templatedir, serve.cwd]
    else:
        templatefile = template
        rootdirs = [serve.cwd]
    tpl = FallbackLoader(rootdirs).load(templatefile)

    rendered = tpl.generate(
        colormaps=_colormaps,
        default_cmap=default_cmap,
        python_interface=False,
        leapmotion=False,
        subjects=_json_for_html_script(subject_urls),
        panels_json=_json_for_html_script(panels_payload),
        nrows=nrows,
        ncols=ncols,
        yoke=("true" if yoke else "false"),
        sync_cursor=("true" if sync_cursor else "false"),
        reference_position=_json_for_html_script(effective_ref_pos),
        viewopts=_json_for_html_script(my_viewopts),
        title=html_mod.escape(str(title)),
        **kwargs,
    )

    desthtml = os.path.join(outpath, "index.html")
    if html_embed:
        from . import htmlembed

        htmlembed.embed(rendered, desthtml, rootdirs)
    else:
        if copy_resources:
            shutil.copytree(
                os.path.join(serve.cwd, "resources"),
                os.path.join(outpath, "resources"),
                dirs_exist_ok=True,
            )
            tpl_res = os.path.join(rootdirs[0], "resources")
            if rootdirs[0] != serve.cwd and os.path.isdir(tpl_res):
                shutil.copytree(
                    tpl_res,
                    os.path.join(outpath, "resources"),
                    dirs_exist_ok=True,
                )
        with open(desthtml, "wb") as fp:
            fp.write(rendered)
    return outpath
