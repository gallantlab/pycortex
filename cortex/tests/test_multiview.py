"""Tests for the single-context multi-subject WebGL viewer (`show_multi`)."""

import functools
import http.server
import io
import os
import struct
import threading
import time

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import ConvexHull

import cortex
import cortex.database
import cortex.export
import cortex.freesurfer as fs
from cortex import formats, utils
from cortex.export.headless import SWIFTSHADER_CHROMIUM_ARGS, filter_webgl_failures
from cortex.tests.testing_utils import has_playwright
from cortex.webgl import make_static_multi, show_multi
from cortex.webgl.multiview import (
    _normalize_multi_inputs,
    build_surfmaps,
    pack_surfmap_bin,
)

SUBJ = "S1"
XFMNAME = "fullhead"
VOLSHAPE = (31, 100, 100)


# ---------------------------------------------------------------------------
# Synthetic spherical subject helpers
# ---------------------------------------------------------------------------


def _fibonacci_sphere(n: int, permute_seed: int | None = None) -> np.ndarray:
    """Return ``n`` well-distributed unit vectors on S^2."""
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    pts = np.column_stack(
        [
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ]
    )
    if permute_seed is not None:
        rng = np.random.RandomState(permute_seed)
        pts = pts[rng.permutation(n)]
    return pts.astype(np.float32)


def _sphere_mesh(unit_pts: np.ndarray) -> np.ndarray:
    """Build outward-wound triangle faces on ``unit_pts`` via ConvexHull."""
    hull = ConvexHull(unit_pts)
    polys = hull.simplices.copy()
    v0 = unit_pts[polys[:, 0]]
    v1 = unit_pts[polys[:, 1]]
    v2 = unit_pts[polys[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    dots = (normals * v0).sum(axis=1)
    flip = dots < 0
    polys[flip, 1], polys[flip, 2] = polys[flip, 2], polys[flip, 1]
    return polys.astype(np.int32)


def _create_synthetic_subject(
    filestore_db: str,
    name: str,
    n_lh: int,
    n_rh: int,
    ffa_dir: np.ndarray,
    permute_seed: int | None = None,
    scale: float = 55.0,
    include_flat: bool = True,
) -> dict[str, int]:
    """Create a complete synthetic pycortex subject with known FFA vertex."""
    subj_dir = os.path.join(filestore_db, name)
    for sub in ("surfaces", "transforms", "anatomicals", "surface-info", "views", "cache"):
        os.makedirs(os.path.join(subj_dir, sub), exist_ok=True)

    sph_lh = _fibonacci_sphere(n_lh, permute_seed=permute_seed)
    sph_rh = _fibonacci_sphere(
        n_rh, permute_seed=(permute_seed + 100) if permute_seed is not None else None
    )

    # Pin vertex closest to ffa_dir so we know the exact ground-truth FFA vertex.
    ffa_lh = int(np.argmax(sph_lh @ ffa_dir))
    ffa_rh = int(np.argmax(sph_rh @ ffa_dir))
    sph_lh[ffa_lh] = ffa_dir / np.linalg.norm(ffa_dir)
    sph_rh[ffa_rh] = ffa_dir / np.linalg.norm(ffa_dir)

    polys_lh = _sphere_mesh(sph_lh)
    polys_rh = _sphere_mesh(sph_rh)

    # Shift hemispheres laterally into brain-like coordinates; keep pia/wm/inflated/flat.
    for hemi_name, sph, polys, x_off in (
        ("lh", sph_lh, polys_lh, -scale * 0.75),
        ("rh", sph_rh, polys_rh, scale * 0.75),
    ):
        wm_pts = sph * (scale * 0.92)
        wm_pts[:, 0] += x_off
        pia_pts = sph * (scale * 1.0)
        pia_pts[:, 0] += x_off
        fid_pts = 0.5 * (wm_pts + pia_pts)
        inf_pts = sph * (scale * 1.15)
        inf_pts[:, 0] += x_off

        # Flatmap: project onto (y, z) plane, removing the medial cap so flat != full.
        flat_pts = np.column_stack(
            [
                sph[:, 1] * (scale * 1.4) + x_off * 1.6,
                sph[:, 2] * (scale * 1.4),
                np.zeros(len(sph), dtype=np.float32),
            ]
        ).astype(np.float32)
        medial_cut = sph[:, 0] > 0.75 if hemi_name == "lh" else sph[:, 0] < -0.75
        flat_keep = ~medial_cut[polys].any(axis=1)
        flat_polys = polys[flat_keep]

        sdir = os.path.join(subj_dir, "surfaces")
        formats.write_gii(os.path.join(sdir, f"wm_{hemi_name}.gii"), pts=wm_pts, polys=polys)
        formats.write_gii(os.path.join(sdir, f"pia_{hemi_name}.gii"), pts=pia_pts, polys=polys)
        formats.write_gii(os.path.join(sdir, f"fiducial_{hemi_name}.gii"), pts=fid_pts, polys=polys)
        formats.write_gii(os.path.join(sdir, f"inflated_{hemi_name}.gii"), pts=inf_pts, polys=polys)
        if include_flat:
            formats.write_gii(
                os.path.join(sdir, f"flat_{hemi_name}.gii"), pts=flat_pts, polys=flat_polys
            )

    np.savez(
        os.path.join(subj_dir, "surface-info", "sphere_reg.npz"),
        sphere_left=sph_lh,
        sphere_right=sph_rh,
    )
    return {"ffa_lh": ffa_lh, "ffa_rh": ffa_rh, "n_lh": n_lh, "n_rh": n_rh}


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Point the shared ``cortex.database.db`` singleton at a temporary filestore."""
    db_root = tmp_path / "filestore_db"
    db_root.mkdir()
    db_obj = cortex.database.db
    orig_filestore = db_obj.filestore
    orig_default = cortex.database.default_filestore
    orig_memo = getattr(db_obj, "_memocache", None)
    had_cache_opt = cortex.options.config.has_option("basic", "cache")
    orig_cache_opt = (
        cortex.options.config.get("basic", "cache") if had_cache_opt else None
    )

    monkeypatch.setattr(cortex.database, "default_filestore", str(db_root))
    if had_cache_opt:
        cortex.options.config.remove_option("basic", "cache")
    db_obj.filestore = str(db_root)
    db_obj._subjects = None
    db_obj._memocache = {}
    try:
        yield db_root, db_obj
    finally:
        if had_cache_opt and orig_cache_opt is not None:
            cortex.options.config.set("basic", "cache", orig_cache_opt)
        db_obj.filestore = orig_filestore
        db_obj._subjects = None
        db_obj._memocache = orig_memo if orig_memo is not None else {}
        monkeypatch.setattr(cortex.database, "default_filestore", orig_default)


# ---------------------------------------------------------------------------
# Unit tests: FreeSurfer sphere.reg & surfmap binary mapping
# ---------------------------------------------------------------------------


def test_import_and_read_sphere_reg_without_subjects_dir(tmp_path, temp_db, monkeypatch):
    """import_sphere_reg stores sphere_reg.npz so read_subject_sphere_reg works offline."""
    db_root, new_db = temp_db
    ffa_dir = np.array([0.3, -0.7, 0.65], dtype=np.float32)
    _create_synthetic_subject(str(db_root), "SubImport", 120, 130, ffa_dir)
    # Remove sphere_reg.npz and place ?h.sphere.reg in a temporary SUBJECTS_DIR.
    npz_path = db_root / "SubImport" / "surface-info" / "sphere_reg.npz"
    with np.load(npz_path) as data:
        assert "sphere_left" in data and "sphere_right" in data
        lh_sph, rh_sph = data["sphere_left"].copy(), data["sphere_right"].copy()
    npz_path.unlink()

    fs_dir = tmp_path / "fs_subjects"
    (fs_dir / "SubImport" / "surf").mkdir(parents=True)
    lh_polys = _sphere_mesh(lh_sph)
    rh_polys = _sphere_mesh(rh_sph)
    fs.write_surf(str(fs_dir / "SubImport" / "surf" / "lh.sphere.reg"), lh_sph * 100.0, lh_polys)
    fs.write_surf(str(fs_dir / "SubImport" / "surf" / "rh.sphere.reg"), rh_sph * 100.0, rh_polys)

    new_db.reload_subjects()
    assert fs.import_sphere_reg("SubImport", freesurfer_subject_dir=str(fs_dir)) is True
    assert npz_path.exists()

    monkeypatch.delenv("SUBJECTS_DIR", raising=False)
    loaded = fs.read_subject_sphere_reg("SubImport")
    assert loaded is not None
    got_lh, got_rh = loaded
    assert got_lh.shape == (120, 3)
    assert got_rh.shape == (130, 3)
    np.testing.assert_allclose(np.linalg.norm(got_lh, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(got_lh, lh_sph, atol=1e-5)


def test_read_subject_sphere_reg_external_freesurfer_template(tmp_path, temp_db, monkeypatch):
    """An external template in $SUBJECTS_DIR (not in pycortex db) can act as hub."""
    fs_dir = tmp_path / "fs_subjects"
    (fs_dir / "fsaverage_ext" / "surf").mkdir(parents=True)
    lh_sph = _fibonacci_sphere(90, permute_seed=1)
    rh_sph = _fibonacci_sphere(95, permute_seed=2)
    fs.write_surf(
        str(fs_dir / "fsaverage_ext" / "surf" / "lh.sphere.reg"),
        lh_sph * 100.0,
        _sphere_mesh(lh_sph),
    )
    fs.write_surf(
        str(fs_dir / "fsaverage_ext" / "surf" / "rh.sphere.reg"),
        rh_sph * 100.0,
        _sphere_mesh(rh_sph),
    )

    monkeypatch.setenv("SUBJECTS_DIR", str(fs_dir))
    loaded = fs.read_subject_sphere_reg("fsaverage_ext")
    assert loaded is not None
    got_lh, got_rh = loaded
    assert got_lh.shape == (90, 3)
    assert got_rh.shape == (95, 3)


def test_sphere_reg_legacy_keys_get_surfinfo_and_missing(tmp_path, temp_db, monkeypatch):
    """Legacy left/right keys, shifted spheres, db.get_surfinfo guard, and missing files work."""
    db_root, new_db = temp_db
    ffa_dir = np.array([0.2, -0.8, 0.55], dtype=np.float32)
    _create_synthetic_subject(str(db_root), "SubLegacy", 80, 85, ffa_dir)
    npz_path = db_root / "SubLegacy" / "surface-info" / "sphere_reg.npz"
    with np.load(npz_path) as data:
        lh_sph, rh_sph = data["sphere_left"].copy(), data["sphere_right"].copy()
    np.savez(npz_path, left=lh_sph, right=rh_sph)
    new_db.reload_subjects()

    # Legacy left/right keys still load via read_subject_sphere_reg.
    loaded = fs.read_subject_sphere_reg("SubLegacy")
    assert loaded is not None
    np.testing.assert_allclose(loaded[0], lh_sph, atol=1e-5)
    np.testing.assert_allclose(loaded[1], rh_sph, atol=1e-5)

    # Database.get_surfinfo must not crash trying to build a 1D Vertex from 2D coords.
    surfinfo_res = new_db.get_surfinfo("SubLegacy", type="sphere_reg")
    try:
        assert not isinstance(surfinfo_res, cortex.Vertex)
        assert surfinfo_res["left"].shape == (80, 3)
    finally:
        if hasattr(surfinfo_res, "close"):
            surfinfo_res.close()

    # import_sphere_reg returns False when sphere.reg files are missing.
    empty_fs = tmp_path / "empty_fs"
    empty_fs.mkdir()
    assert fs.import_sphere_reg("SubLegacy", freesurfer_subject_dir=str(empty_fs)) is False

    # Shifted (e.g. --to-scanner) sphere coordinates are re-centered onto the unit sphere.
    fs_shifted = tmp_path / "fs_shifted"
    (fs_shifted / "SubShifted" / "surf").mkdir(parents=True)
    _create_synthetic_subject(str(db_root), "SubShifted", 80, 85, ffa_dir)
    (db_root / "SubShifted" / "surface-info" / "sphere_reg.npz").unlink()
    lh_shifted = lh_sph * 100.0 + np.array([15.0, -25.0, 10.0], dtype=np.float32)
    rh_shifted = rh_sph * 100.0 + np.array([-10.0, 18.0, -12.0], dtype=np.float32)
    fs.write_surf(str(fs_shifted / "SubShifted" / "surf" / "lh.sphere.reg"), lh_shifted, _sphere_mesh(lh_sph))
    fs.write_surf(str(fs_shifted / "SubShifted" / "surf" / "rh.sphere.reg"), rh_shifted, _sphere_mesh(rh_sph))
    monkeypatch.setattr(cortex.database, "default_filestore", str(tmp_path / "unused_default"))
    new_db.reload_subjects()
    assert fs.import_sphere_reg("SubShifted", freesurfer_subject_dir=str(fs_shifted)) is True
    assert (db_root / "SubShifted" / "surface-info" / "sphere_reg.npz").exists()
    with pytest.warns(UserWarning, match="not centered"):
        reloaded = fs.read_subject_sphere_reg("SubShifted")
    assert reloaded is not None
    np.testing.assert_allclose(reloaded[0], lh_sph, atol=1e-4)


def _unpack_surfmap(blob: bytes) -> dict:
    magic, ver, has_hub, nl, nr, nhl, nhr, _ = struct.unpack("<4s7I", blob[:32])
    assert magic == b"CXSM"
    assert ver == 1
    off = 32

    def take(n: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(blob, dtype="<u4", count=n, offset=off)
        off += n * 4
        return arr

    res = {"has_hub": bool(has_hub), "ctm2fs": (take(nl), take(nr))}
    if has_hub:
        res["to_hub"] = (take(nl), take(nr))
        res["from_hub"] = (take(nhl), take(nhr))
    assert off == len(blob)
    return res


def test_build_surfmaps_ffa_correspondence(temp_db):
    """FFA vertex on SubA maps through hub sphere to exact FFA on TemplateFS and SubB."""
    db_root, new_db = temp_db
    ffa_dir = np.array([0.25, -0.75, 0.61], dtype=np.float32)
    ffa_dir /= np.linalg.norm(ffa_dir)

    info_ref = _create_synthetic_subject(str(db_root), "TemplateFS", 200, 200, ffa_dir, permute_seed=1)
    info_a = _create_synthetic_subject(str(db_root), "SubA", 180, 185, ffa_dir, permute_seed=7)
    info_b = _create_synthetic_subject(str(db_root), "SubB", 210, 195, ffa_dir, permute_seed=19)
    new_db.reload_subjects()

    # Ensure each subject has different FFA indices so correspondence isn't trivial identity.
    assert len({info_ref["ffa_lh"], info_a["ffa_lh"], info_b["ffa_lh"]}) >= 2

    ctms = {
        subj: utils.get_ctmpack(subj, ("inflated",), method="mg2", level=9)
        for subj in ("TemplateFS", "SubA", "SubB")
    }
    blobs, mode, hub = build_surfmaps(
        ["TemplateFS", "SubA", "SubB"], ctms, preferred_hub="TemplateFS"
    )
    assert mode == "freesurfer"
    assert hub == "TemplateFS"

    maps = {s: _unpack_surfmap(b) for s, b in blobs.items()}
    assert all(m["has_hub"] for m in maps.values())

    # Find SubA's CTM index corresponding to its FreeSurfer FFA vertex.
    ctm_a_lh = int(np.where(maps["SubA"]["ctm2fs"][0] == info_a["ffa_lh"])[0][0])
    hub_lh = int(maps["SubA"]["to_hub"][0][ctm_a_lh])

    ctm_ref_lh = int(maps["TemplateFS"]["from_hub"][0][hub_lh])
    ctm_b_lh = int(maps["SubB"]["from_hub"][0][hub_lh])

    assert int(maps["TemplateFS"]["ctm2fs"][0][ctm_ref_lh]) == info_ref["ffa_lh"]
    assert int(maps["SubB"]["ctm2fs"][0][ctm_b_lh]) == info_b["ffa_lh"]


def test_reversed_surf2surf_cache_lookup_and_missing_reference(temp_db):
    """Reversed hub->subject surf2surf cache is found under hub, and missing ref raises ValueError."""
    from scipy.sparse import csr_matrix
    from cortex import utils as cx_utils
    from cortex.webgl.multiview import _reference_dataset_from_subject

    with pytest.raises(ValueError, match="import_subj"):
        _reference_dataset_from_subject("MissingRefSubject")

    db_root, new_db = temp_db
    ffa_dir = np.array([0.2, -0.7, 0.65], dtype=np.float32)
    info_hub = _create_synthetic_subject(str(db_root), "HubS2S", 90, 95, ffa_dir, permute_seed=2)
    info_sub = _create_synthetic_subject(str(db_root), "SubS2S", 90, 95, ffa_dir, permute_seed=2)
    # Remove SubS2S sphere_reg.npz so build_surfmaps must use cached surf2surf.
    (db_root / "SubS2S" / "surface-info" / "sphere_reg.npz").unlink()
    new_db.reload_subjects()

    # Save reversed surf2surf matrix under HubS2S's cache directory (as Database.get_mri_surf2surf_matrix does).
    s2s_path = new_db.get_paths("HubS2S")["surf2surf"].format(
        source="HubS2S", target="SubS2S", surface_type="inflated"
    )
    os.makedirs(os.path.dirname(s2s_path), exist_ok=True)
    cx_utils.save_sparse_array(
        s2s_path,
        csr_matrix(np.eye(info_hub["n_lh"], dtype=np.float32)),
        "lh",
    )
    cx_utils.save_sparse_array(
        s2s_path,
        csr_matrix(np.eye(info_hub["n_rh"], dtype=np.float32)),
        "rh",
    )

    ctms = {
        subj: utils.get_ctmpack(subj, ("inflated",), method="mg2", level=9)
        for subj in ("HubS2S", "SubS2S")
    }
    blobs, mode, hub = build_surfmaps(["HubS2S", "SubS2S"], ctms, preferred_hub="HubS2S")
    assert hub == "HubS2S"
    assert mode == "freesurfer"
    assert _unpack_surfmap(blobs["SubS2S"])["has_hub"] is True


def test_pack_surfmap_bin_without_hub():
    c2f_l = np.array([2, 0, 1], dtype=np.uint32)
    c2f_r = np.array([1, 0], dtype=np.uint32)
    blob = pack_surfmap_bin(c2f_l, c2f_r)
    parsed = _unpack_surfmap(blob)
    assert parsed["has_hub"] is False
    np.testing.assert_array_equal(parsed["ctm2fs"][0], c2f_l)
    np.testing.assert_array_equal(parsed["ctm2fs"][1], c2f_r)


# ---------------------------------------------------------------------------
# Unit tests: input normalization, collision-free packaging, static export
# ---------------------------------------------------------------------------


def test_normalize_multi_inputs_validation_and_reference():
    np.random.seed(0)
    v1 = cortex.Volume(np.random.randn(*VOLSHAPE), SUBJ, XFMNAME)
    v2 = cortex.Volume(np.random.randn(*VOLSHAPE), SUBJ, XFMNAME)

    with pytest.raises(ValueError, match="non-empty"):
        _normalize_multi_inputs([])
    with pytest.raises(ValueError, match="at least one view"):
        _normalize_multi_inputs({})
    with pytest.raises(ValueError, match="layout"):
        _normalize_multi_inputs([v1, v2], layout=(1, 1))
    with pytest.raises(ValueError, match="reference_position"):
        _normalize_multi_inputs([v1], reference=SUBJ, reference_position="bottom")

    panels, (nr, nc), ref_pos = _normalize_multi_inputs(
        {"Sub 1": v1, "Sub 2": v2},
        reference=SUBJ,
        reference_position="top",
    )
    assert ref_pos == "top"
    assert (nr, nc) == (1, 2)
    assert len(panels) == 3
    assert panels[0]["is_reference"] is True
    assert panels[0]["subject"] == SUBJ
    assert panels[1]["label"] == "Sub 1"
    assert panels[2]["label"] == "Sub 2"


def test_make_static_multi_raw_and_embedded(tmp_path):
    np.random.seed(1)
    # Use byte-identical Vertex arrays across two panels to verify namespace isolation.
    shared = np.zeros(304380, dtype=np.float32)
    v1 = cortex.Vertex(shared.copy(), SUBJ)
    v2 = cortex.Vertex(shared.copy(), SUBJ)

    raw_dir = tmp_path / "static_raw"
    make_static_multi(str(raw_dir), [v1, v2], html_embed=False)
    assert (raw_dir / "index.html").is_file()
    assert (raw_dir / "surfmap" / f"{SUBJ}.bin").is_file()
    assert (raw_dir / "resources" / "js" / "multiview.js").is_file()
    html_raw = (raw_dir / "index.html").read_text()
    assert "multiview.MultiViewer" in html_raw

    emb_dir = tmp_path / "static_emb"
    make_static_multi(str(emb_dir), [v1, v2], html_embed=True)
    assert (emb_dir / "index.html").is_file()
    assert (emb_dir / "surfmap" / f"{SUBJ}.bin").is_file()
    html_emb = (emb_dir / "index.html").read_text()
    assert "multiview.MultiViewer" in html_emb
    assert "CXSM" in html_emb  # embedded multiview.js


def test_dataset_input_types_empty_and_anonymize(tmp_path):
    """Dataset direct input, types=(), and anonymize=True all export cleanly."""
    np.random.seed(2)
    v1 = cortex.Volume(np.random.randn(*VOLSHAPE).astype(np.float32), SUBJ, XFMNAME)
    v2 = cortex.Volume(np.random.randn(*VOLSHAPE).astype(np.float32), SUBJ, XFMNAME)
    ds = cortex.Dataset(alpha=v1, beta=v2)

    panels, (nr, nc), ref_pos = _normalize_multi_inputs(ds)
    assert (nr, nc) == (1, 2)
    assert ref_pos == "none"
    assert [p["label"] for p in panels] == ["alpha", "beta"]

    out_empty = tmp_path / "static_types_empty"
    make_static_multi(str(out_empty), ds, types=())
    assert (out_empty / "index.html").is_file()
    import json

    ctm_jsons = list((out_empty / "ctm" / SUBJ).glob("*.json"))
    assert len(ctm_jsons) == 1
    ctm_meta = json.loads(ctm_jsons[0].read_text())
    assert ctm_meta.get("names") == []
    assert "inflated" not in ctm_meta.get("names", [])
    assert "flat" not in ctm_meta.get("names", [])

    out_anon = tmp_path / "static_anon"
    xss_label = "S1 Contrast</script><script>window.__xss=1</script>"
    make_static_multi(
        str(out_anon),
        {xss_label: v1, SUBJ: v2},
        reference=SUBJ,
        reference_label=f"{SUBJ} Template",
        types=(),
        anonymize=True,
    )
    anon_html = (out_anon / "index.html").read_text()
    assert '"S1"' not in anon_html
    assert "S1 Contrast" not in anon_html
    assert "S1 Template" not in anon_html
    assert "</script><script>" not in anon_html
    assert "\\u003c/script\\u003e\\u003cscript\\u003e" in anon_html
    assert '"S0"' in anon_html
    assert (out_anon / "surfmap" / "S0.bin").is_file()
    assert not (out_anon / "surfmap" / "S1.bin").exists()


# ---------------------------------------------------------------------------
# Headless Playwright WebGL tests
# ---------------------------------------------------------------------------


class _MultiViewerHandle:
    """Launch ``show_multi`` + Playwright Chromium on a dedicated worker thread."""

    def __init__(self, views, **kwargs):
        self.views = views
        self.kwargs = kwargs
        self.pageerrors = []
        self.console_errors = []

    def __enter__(self):
        from concurrent.futures import ThreadPoolExecutor
        from playwright.sync_api import sync_playwright

        self.server = show_multi(
            self.views,
            port=0,
            open_browser=False,
            autoclose=False,
            display_url=False,
            **self.kwargs,
        )
        self._exec = ThreadPoolExecutor(max_workers=1)

        def _start():
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(
                headless=True, args=SWIFTSHADER_CHROMIUM_ARGS
            )
            self._page = self._browser.new_page(viewport={"width": 1280, "height": 800})
            self._page.on("pageerror", lambda err: self.pageerrors.append(str(err)))
            self._page.on(
                "console",
                lambda msg: self.console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )
            self._page.goto(
                f"http://localhost:{self.server.port}/multi.html",
                wait_until="domcontentloaded",
                timeout=45000,
            )
            self._page.wait_for_function(
                "() => window.multiviewer && window.multiviewer.loaded && window.multiviewer.loaded.state() === 'resolved'",
                timeout=45000,
            )
            self._page.wait_for_timeout(500)

        try:
            self._exec.submit(_start).result()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def evaluate(self, expr: str):
        return self._exec.submit(self._page.evaluate, expr).result()

    def assert_clean(self):
        assert self.pageerrors == [], f"JS pageerrors: {self.pageerrors}"
        assert self.console_errors == [], f"JS console errors: {self.console_errors}"
        failures = filter_webgl_failures(self.console_errors)
        assert failures == [], f"WebGL failures: {failures}"

    def screenshot_png(self, width=800, height=500) -> Image.Image:
        import base64

        data_url = self.evaluate(
            f"() => window.multiviewer.getImageDataURL({width}, {height})"
        )
        prefix = "data:image/png;base64,"
        assert data_url.startswith(prefix)
        raw = base64.b64decode(data_url[len(prefix) :])
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def __exit__(self, *exc):
        def _stop():
            try:
                if hasattr(self, "_browser") and self._browser is not None:
                    self._browser.close()
            finally:
                if hasattr(self, "_pw") and self._pw is not None:
                    self._pw.stop()

        try:
            self._exec.submit(_stop).result()
        finally:
            self._exec.shutdown(wait=True)
            self.server.stop()


def _assert_img_not_blank(img: Image.Image) -> None:
    rgb = np.asarray(img).reshape(-1, 3).astype(np.uint32)
    ncolors = len(np.unique((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]))
    assert ncolors > 20, f"Expected rich brain render, got only {ncolors} colors"


def _assert_all_panels_rendered(h, img: Image.Image) -> None:
    """Assert every visible panel interior in ``img`` renders non-background mesh pixels."""
    rects = h.evaluate(
        """() => {
            const sr = document.getElementById('mv-stage').getBoundingClientRect();
            return window.viewers.map((p) => {
                const r = p.el.getBoundingClientRect();
                return {
                    label: p.label,
                    x0: (r.left - sr.left) / sr.width,
                    y0: (r.top - sr.top) / sr.height,
                    x1: (r.right - sr.left) / sr.width,
                    y1: (r.bottom - sr.top) / sr.height,
                };
            });
        }"""
    )
    w, h_px = img.size
    bg = np.array([8, 9, 12], dtype=np.uint8)
    for rect in rects:
        x0 = max(0, int(rect["x0"] * w) + 4)
        y0 = max(0, int(rect["y0"] * h_px) + 32)
        x1 = min(w, int(rect["x1"] * w) - 4)
        y1 = min(h_px, int(rect["y1"] * h_px) - 28)
        assert x1 > x0 and y1 > y0, f"Invalid panel crop for {rect}"
        crop = np.asarray(img.crop((x0, y0, x1, y1)))
        non_bg = int(np.any(crop != bg, axis=-1).sum())
        total = crop.shape[0] * crop.shape[1]
        assert non_bg > max(500, int(0.05 * total)), (
            f"Panel {rect['label']} rendered too few foreground pixels: "
            f"{non_bg}/{total}"
        )


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_show_multi_20_panels_single_webgl_context():
    """20 panels share 1 WebGL canvas/context (exceeding Chrome's 16-context cap)."""
    np.random.seed(0)
    base = np.random.randn(*VOLSHAPE).astype(np.float32)
    views = [cortex.Volume(base + i * 0.1, SUBJ, XFMNAME) for i in range(20)]

    with _MultiViewerHandle(views, layout=(4, 5), yoke=True) as h:
        info = h.evaluate(
            """() => ({
                canvases: document.querySelectorAll('canvas').length,
                nViewers: window.viewers.length,
                panelBoxes: document.querySelectorAll('.mv-panel').length
            })"""
        )
        assert info["canvases"] == 1
        assert info["nViewers"] == 20
        assert info["panelBoxes"] == 20
        img = h.screenshot_png(1000, 640)
        _assert_img_not_blank(img)
        h.assert_clean()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_show_multi_yoke_lockstep_and_independent():
    """Yoke ON syncs azimuth + mix; Yoke OFF keeps panels independent."""
    np.random.seed(1)
    v1 = cortex.Volume(np.random.randn(*VOLSHAPE), SUBJ, XFMNAME)
    v2 = cortex.Volume(np.random.randn(*VOLSHAPE), SUBJ, XFMNAME)

    with _MultiViewerHandle([v1, v2], layout=(1, 2), yoke=True) as h:
        res = h.evaluate(
            """() => {
                window.viewers[1].controls.setAzimuth(45);
                window.viewers[0].controls.setAzimuth(215);
                window.viewers[0].controls.dispatchEvent({type:'change'});
                const azAfterRotate0 = window.viewers[0].controls.azimuth;
                const azAfterRotate1 = window.viewers[1].controls.azimuth;
                window.viewers[0].setMix(0.5);
                const infMix0 = window.viewers[0].mix;
                const infMix1 = window.viewers[1].mix;
                window.viewers[0].setMix(1.0);
                const flatState = {
                    azRot0: azAfterRotate0,
                    azRot1: azAfterRotate1,
                    infMix0: infMix0,
                    infMix1: infMix1,
                    flatMix0: window.viewers[0].mix,
                    flatMix1: window.viewers[1].mix,
                    ctrlMix0: window.viewers[0].controls.mix,
                    ctrlMix1: window.viewers[1].controls.mix,
                };
                // Partial unfold zoom/pan must preserve each panel's folded azimuth/altitude.
                window.viewers[0].setMix(0.9);
                window.viewers[0].controls.setRadius(250);
                window.viewers[0].controls.dispatchEvent({type:'change'});
                window.viewers[0].setMix(0.0);
                flatState.refoldedAz1 = window.viewers[1].controls.azimuth;
                flatState.refoldedAlt1 = window.viewers[1].controls.altitude;
                return flatState;
            }"""
        )
        assert res["azRot0"] == pytest.approx(215.0)
        assert res["azRot1"] == pytest.approx(215.0)
        assert res["infMix0"] == pytest.approx(0.5)
        assert res["infMix1"] == pytest.approx(0.5)
        assert res["flatMix0"] == pytest.approx(1.0)
        assert res["flatMix1"] == pytest.approx(1.0)
        assert res["ctrlMix0"] == pytest.approx(1.0)
        assert res["ctrlMix1"] == pytest.approx(1.0)
        assert res["refoldedAz1"] == pytest.approx(215.0)
        assert res["refoldedAlt1"] == pytest.approx(75.0)
        h.assert_clean()

    with _MultiViewerHandle([v1, v2], layout=(1, 2), yoke=False) as h:
        res = h.evaluate(
            """() => {
                window.viewers[1].controls.setAzimuth(45);
                window.viewers[0].controls.setAzimuth(215);
                window.viewers[0].controls.dispatchEvent({type:'change'});
                return {
                    az0: window.viewers[0].controls.azimuth,
                    az1: window.viewers[1].controls.azimuth,
                };
            }"""
        )
        assert res["az0"] == pytest.approx(215.0)
        assert res["az1"] == pytest.approx(45.0)
        h.assert_clean()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_show_multi_mixed_vertex_and_volume_cursor_sync():
    """Picking on a Vertex panel syncs and reads voxel values on a shared-subject Volume panel."""
    np.random.seed(2)
    v_vert = cortex.Vertex(np.random.randn(304380).astype(np.float32), SUBJ)
    v_vol = cortex.Volume(np.full(VOLSHAPE, 4.25, dtype=np.float32), SUBJ, XFMNAME)

    with _MultiViewerHandle(
        [v_vert, v_vol], layout=(1, 2), yoke=True, sync_cursor=True
    ) as h:
        res = h.evaluate(
            """() => {
                window.multiviewer.pickFSVertex(0, "left", 1000);
                window.multiviewer.draw();
                return {
                    p0Text: window.viewers[0].pickedEl.textContent,
                    p0Visible: window.viewers[0].pickedEl.style.display,
                    p1Text: window.viewers[1].pickedEl.textContent,
                    p1Visible: window.viewers[1].pickedEl.style.display,
                    p1HasVoxel: !!(window.viewers[1].marker && window.viewers[1].marker.voxel),
                };
            }"""
        )
        assert res["p0Visible"] == "block"
        assert res["p1Visible"] == "block"
        assert res["p1HasVoxel"] is True
        val = float(res["p1Text"].split()[0])
        assert abs(val - 4.25) < 0.1
        h.assert_clean()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_show_multi_two_subjects_flatmap_and_cursor_sync(temp_db):
    """Template + 2 participants: flatmap culling works on all subjects and FFA pick syncs."""
    db_root, new_db = temp_db
    ffa_dir = np.array([0.0, -0.45, 0.89], dtype=np.float32)
    ffa_dir /= np.linalg.norm(ffa_dir)

    info_ref = _create_synthetic_subject(str(db_root), "TemplateFS", 160, 160, ffa_dir, permute_seed=3)
    info_a = _create_synthetic_subject(str(db_root), "SubA", 145, 150, ffa_dir, permute_seed=11)
    info_b = _create_synthetic_subject(str(db_root), "SubB", 175, 165, ffa_dir, permute_seed=29)
    new_db.reload_subjects()

    # Give SubA and SubB distinct scalar peaks at their respective FFA vertices.
    data_a = np.zeros(info_a["n_lh"] + info_a["n_rh"], dtype=np.float32)
    data_a[info_a["ffa_lh"]] = 9.5
    data_b = np.zeros(info_b["n_lh"] + info_b["n_rh"], dtype=np.float32)
    data_b[info_b["ffa_lh"]] = -7.25

    v_a = cortex.Vertex(data_a, "SubA", vmin=-10, vmax=10)
    v_b = cortex.Vertex(data_b, "SubB", vmin=-10, vmax=10)

    with _MultiViewerHandle(
        {"Participant A": v_a, "Participant B": v_b},
        reference="TemplateFS",
        reference_position="top",
        yoke=True,
        sync_cursor=True,
    ) as h:
        # 1. Verify reference hero panel layout.
        layout_info = h.evaluate(
            """() => ({
                nPanels: window.viewers.length,
                refIsTop: !!document.querySelector('#mv-ref-pane .mv-panel.mv-ref'),
                gridCount: document.querySelectorAll('#mv-grid-pane .mv-panel').length,
                mode: window.viewopts.mapping_mode
            })"""
        )
        assert layout_info["nPanels"] == 3
        assert layout_info["refIsTop"] is True
        assert layout_info["gridCount"] == 2
        assert layout_info["mode"] == "freesurfer"

        # 2. Pick SubA's FFA vertex and verify TemplateFS + SubB sync to their exact FFA vertices.
        pick_info = h.evaluate(
            f"""() => {{
                window.multiviewer.pickFSVertex(1, "left", {info_a["ffa_lh"]});
                window.multiviewer.draw();
                return window.viewers.map((p) => {{
                    const map = window.multiviewer.surfmaps[p.subject];
                    const fsVert = p.marker ? map.ctm2fs[p.marker.hemi][p.marker.ctmIdx] : null;
                    return {{
                        hasMarker: !!p.marker,
                        hemi: p.marker ? p.marker.hemi : null,
                        fsVert: fsVert,
                        pickedText: p.pickedEl.textContent,
                        pickedVisible: p.pickedEl.style.display,
                    }};
                }});
            }}"""
        )
        assert pick_info[0]["hasMarker"] and pick_info[0]["fsVert"] == info_ref["ffa_lh"]
        assert pick_info[1]["hasMarker"] and pick_info[1]["fsVert"] == info_a["ffa_lh"]
        assert pick_info[2]["hasMarker"] and pick_info[2]["fsVert"] == info_b["ffa_lh"]
        assert "9.5" in pick_info[1]["pickedText"]
        assert "-7.25" in pick_info[2]["pickedText"]

        img_3d = h.screenshot_png(960, 700)
        _assert_img_not_blank(img_3d)
        _assert_all_panels_rendered(h, img_3d)

        # 3. Morph all 3 subjects to flatmap and verify per-Surface _last_clipped + flat pick/hover!
        flat_info = h.evaluate(
            """() => {
                window.multiviewer.setMix(1.0);
                window.multiviewer.draw();
                const clippedStates = {};
                for (const s of Object.keys(window.subjects)) {
                    clippedStates[s] = window.subjects[s]._last_clipped;
                }
                // Hover and click the center of Participant A's flatmap panel to test GPU picking.
                const p1 = window.viewers[1];
                const r = p1.el.getBoundingClientRect();
                window.multiviewer.handlePanelHover(1, r.width * 0.5, r.height * 0.5);
                window.multiviewer.handlePanelPick(1, r.width * 0.5, r.height * 0.5);
                window.multiviewer.draw();
                return {
                    clippedStates: clippedStates,
                    mixes: window.viewers.map((p) => p.mix),
                };
            }"""
        )
        assert flat_info["clippedStates"]["TemplateFS"] == pytest.approx(1.0)
        assert flat_info["clippedStates"]["SubA"] == pytest.approx(1.0)
        assert flat_info["clippedStates"]["SubB"] == pytest.approx(1.0)
        assert all(m == pytest.approx(1.0) for m in flat_info["mixes"])

        img_flat = h.screenshot_png(960, 700)
        _assert_img_not_blank(img_flat)
        _assert_all_panels_rendered(h, img_flat)
        h.assert_clean()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_show_multi_shared_subject_vertex_color_isolation():
    """Two Vertex panels sharing S1 isolate their own vertex attributes and colormaps."""
    v_red = cortex.Vertex(np.ones(304380, dtype=np.float32), SUBJ, cmap="Reds", vmin=0, vmax=1)
    v_blue = cortex.Vertex(np.ones(304380, dtype=np.float32), SUBJ, cmap="Blues", vmin=0, vmax=1)

    with _MultiViewerHandle([v_red, v_blue], layout=(1, 2), yoke=True) as h:
        img = h.screenshot_png(900, 480)
        _assert_all_panels_rendered(h, img)
        w, h_px = img.size
        left_crop = np.asarray(img.crop((20, 40, w // 2 - 20, h_px - 30))).astype(np.float32)
        right_crop = np.asarray(img.crop((w // 2 + 20, 40, w - 20, h_px - 30))).astype(np.float32)
        left_rb = float((left_crop[:, :, 0] - left_crop[:, :, 2]).mean())
        right_rb = float((right_crop[:, :, 0] - right_crop[:, :, 2]).mean())
        assert left_rb > 5.0 and right_rb < -5.0, (
            f"Expected Reds > 0 on left and Blues < 0 on right, got {(left_rb, right_rb)}"
        )
        h.assert_clean()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_show_multi_all_dataview_types_and_4d_movie():
    """Volume, Vertex, Volume2D, Vertex2D, VolumeRGB, VertexRGB, and 4D movie render cleanly."""
    np.random.seed(4)
    nverts = 304380
    v_vol4d = cortex.Volume(np.random.randn(3, *VOLSHAPE).astype(np.float32), SUBJ, XFMNAME)
    v_vert = cortex.Vertex(np.random.randn(nverts).astype(np.float32), SUBJ)
    v_vol2d = cortex.Volume2D(
        np.random.randn(*VOLSHAPE).astype(np.float32),
        np.random.randn(*VOLSHAPE).astype(np.float32),
        SUBJ,
        XFMNAME,
    )
    v_vert2d = cortex.Vertex2D(
        np.random.randn(nverts).astype(np.float32),
        np.random.randn(nverts).astype(np.float32),
        SUBJ,
    )
    rgb_vol = (np.random.rand(*VOLSHAPE) * 255).astype(np.uint8)
    v_vrgb = cortex.VolumeRGB(rgb_vol, rgb_vol, rgb_vol, SUBJ, XFMNAME)
    rgb_vert = (np.random.rand(nverts) * 255).astype(np.uint8)
    v_xrgb = cortex.VertexRGB(rgb_vert, rgb_vert, rgb_vert, SUBJ)

    views = [v_vol4d, v_vert, v_vol2d, v_vert2d, v_vrgb, v_xrgb]
    with _MultiViewerHandle(views, layout=(2, 3), yoke=True) as h:
        movie_info = h.evaluate(
            """() => {
                const mv = window.multiviewer;
                const movieDisplay = mv.movieGroupEl.style.display;
                const sliderMax = parseFloat(mv.frameSlider.max);
                mv.setFrame(1.0);
                mv.draw();
                // Also inspect 2D colorbar presence on panel 2 (Volume2D) and 3 (Vertex2D).
                return {
                    movieDisplay: movieDisplay,
                    sliderMax: sliderMax,
                    playFrame: mv._playFrame,
                    cbar2d: window.viewers[2].colorbarEl.classList.contains('mv-colorbar-2d'),
                    cbarRGB: window.viewers[4].colorbarEl.style.display,
                };
            }"""
        )
        assert movie_info["movieDisplay"] == "flex"
        assert movie_info["sliderMax"] == pytest.approx(3.0)
        assert movie_info["playFrame"] == pytest.approx(1.0)
        assert movie_info["cbar2d"] is True
        assert movie_info["cbarRGB"] == "none"

        img = h.screenshot_png(1200, 720)
        _assert_all_panels_rendered(h, img)
        h.assert_clean()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_show_multi_missing_flatmap_yoked_with_flatmap(temp_db):
    """Yoking to flatmap keeps a flatmap-less reference in 3D without error or NaN camera."""
    db_root, new_db = temp_db
    ffa_dir = np.array([0.0, -0.45, 0.89], dtype=np.float32)
    ffa_dir /= np.linalg.norm(ffa_dir)

    _create_synthetic_subject(
        str(db_root), "TemplateNoFlat", 140, 140, ffa_dir, permute_seed=5, include_flat=False
    )
    info_a = _create_synthetic_subject(
        str(db_root), "SubFlat", 145, 150, ffa_dir, permute_seed=12, include_flat=True
    )
    new_db.reload_subjects()

    data_a = np.ones(info_a["n_lh"] + info_a["n_rh"], dtype=np.float32)
    v_a = cortex.Vertex(data_a, "SubFlat", vmin=0, vmax=2)

    with _MultiViewerHandle(
        [v_a], reference="TemplateNoFlat", reference_position="top", yoke=True
    ) as h:
        state = h.evaluate(
            """() => {
                const pRef = window.viewers[0];
                const pSub = window.viewers[1];
                pRef.controls.setAzimuth(120);
                pRef.controls.setAltitude(60);
                // Canonical inflate: pRef (no flatmap) goes to mix=1 (inflated), pSub goes to mix=0.5.
                window.multiviewer.setInflateMode();
                // Rotating pRef must keep pSub at inflated (0.5), NOT jump pSub to flat (1.0).
                pRef.controls.dispatchEvent({type: 'change'});
                const subMixAfterRefRotate = pSub.mix;
                // Rotating pSub must keep pRef at inflated (1.0), NOT pull pRef back to 0.5.
                pSub.controls.dispatchEvent({type: 'change'});
                const refMixAfterSubRotate = pRef.mix;

                window.multiviewer.setFlatMode();
                // Trigger a drag/pan-style change from the flatmap panel back to pRef.
                pSub.controls.dispatchEvent({type: 'change'});
                window.multiviewer.draw();
                return {
                    subMixAfterRefRotate: subMixAfterRefRotate,
                    refMixAfterSubRotate: refMixAfterSubRotate,
                    refCtrlMix: pRef.controls.mix,
                    subCtrlMix: pSub.controls.mix,
                    refAz: pRef.controls.azimuth,
                    refAlt: pRef.controls.altitude,
                    refRadFinite: Number.isFinite(pRef.controls.radius),
                    refTargetFinite: pRef.controls.target.toArray().every(Number.isFinite),
                };
            }"""
        )
        assert state["subMixAfterRefRotate"] == pytest.approx(0.5)
        assert state["refMixAfterSubRotate"] == pytest.approx(1.0)
        assert state["refCtrlMix"] == pytest.approx(0.0)
        assert state["subCtrlMix"] == pytest.approx(1.0)
        assert state["refRadFinite"] is True
        assert state["refTargetFinite"] is True
        img = h.screenshot_png(900, 650)
        _assert_all_panels_rendered(h, img)
        h.assert_clean()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_show_multi_jsmixer_rpc_and_mouse_pickerfun(tmp_path):
    """JSMultiMixer RPC (setMix/setYoke/pickVertex/getImage) + mouse pick invoke pickerfun cleanly."""
    from concurrent.futures import ThreadPoolExecutor
    from playwright.sync_api import sync_playwright

    picked = []
    bad_statuses = []

    def on_pick(voxel, vertex, hemi, panel_idx, subj):
        picked.append((voxel, vertex, hemi, panel_idx, subj))

    v1 = cortex.Vertex(np.linspace(0, 1, 304380, dtype=np.float32), SUBJ)
    v2 = cortex.Vertex(np.linspace(1, 0, 304380, dtype=np.float32), SUBJ)
    server = show_multi(
        [v1, v2],
        layout=(1, 2),
        port=0,
        open_browser=False,
        autoclose=False,
        display_url=False,
        pickerfun=on_pick,
    )

    pageerrors = []
    console_errors = []
    pw_exec = ThreadPoolExecutor(max_workers=1)
    page_holder = {}
    try:
        def _open_page():
            pw = sync_playwright().start()
            browser = pw.chromium.launch(headless=True, args=SWIFTSHADER_CHROMIUM_ARGS)
            page = browser.new_page(viewport={"width": 960, "height": 540})
            page.on("pageerror", lambda err: pageerrors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on(
                "response",
                lambda resp: bad_statuses.append((resp.status, resp.url))
                if resp.status >= 400
                else None,
            )
            page.goto(f"http://localhost:{server.port}/multi.html", wait_until="domcontentloaded", timeout=45000)
            page.wait_for_function(
                "() => window.multiviewer && window.multiviewer.loaded && window.multiviewer.loaded.state() === 'resolved'",
                timeout=45000,
            )
            page.wait_for_timeout(300)
            page_holder.update({"pw": pw, "browser": browser, "page": page})

        pw_exec.submit(_open_page).result()
        client = server.get_client()

        client.setMix(0.4)
        client.setYoke(True)
        pick_res = client.pickVertex(0, "lh", 100)
        assert pick_res["hemi"] == "left"
        assert pick_res["fsVertex"] == 100

        out_png = tmp_path / "rpc_capture.png"
        saved = client.getImage(str(out_png), size=(480, 320))
        assert saved == str(out_png)
        with Image.open(out_png) as cap_img:
            assert cap_img.size == (480, 320)
            _assert_img_not_blank(cap_img.convert("RGB"))

        # Real mouse click in panel 0 center triggers handlePanelPick -> /picker?fs=1,
        # and hover still works afterwards (capture-phase mouseup clears _dragging).
        def _click_and_hover():
            page = page_holder["page"]
            box = page.locator(".mv-panel[data-panel-index='0']").bounding_box()
            assert box is not None
            cx = box["x"] + box["width"] * 0.5
            cy = box["y"] + box["height"] * 0.5
            page.mouse.click(cx, cy)
            page.wait_for_timeout(400)
            page.mouse.move(cx + 2.0, cy + 2.0)
            page.wait_for_timeout(150)
            return page.evaluate("() => window.viewers[0].hoverEl.style.display")

        hover_display = pw_exec.submit(_click_and_hover).result()
        deadline = time.time() + 5.0
        while len(picked) < 2 and time.time() < deadline:
            time.sleep(0.05)

        assert len(picked) >= 2
        voxel0, vert0, hemi0, panel0, subj0 = picked[0]
        assert voxel0 is None
        assert vert0 == 100
        assert hemi0 == "left"
        assert panel0 == 0
        assert subj0 == SUBJ

        voxel1, vert1, hemi1, panel1, subj1 = picked[1]
        assert voxel1 is None
        assert 0 <= vert1 < 304380
        assert hemi1 in ("left", "right")
        assert panel1 == 0
        assert subj1 == SUBJ
        assert hover_display == "block"

        # /static/ must not be exposed by MultiWebApp.
        import urllib.error
        import urllib.request

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://localhost:{server.port}/static/pyproject.toml")
        assert exc_info.value.code == 404

        assert bad_statuses == [], f"Unexpected HTTP >= 400 responses: {bad_statuses}"
        assert pageerrors == []
        assert filter_webgl_failures(console_errors) == []
        client.close()
    finally:
        def _close_page():
            try:
                if "browser" in page_holder:
                    page_holder["browser"].close()
            finally:
                if "pw" in page_holder:
                    page_holder["pw"].stop()

        try:
            pw_exec.submit(_close_page).result()
        finally:
            pw_exec.shutdown(wait=True)
            server.stop()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_make_static_multi_http_server_renders(tmp_path):
    """Static html_embed=True bundle renders over a standard HTTP 200 static file server."""
    from concurrent.futures import ThreadPoolExecutor
    from playwright.sync_api import sync_playwright

    v1 = cortex.Vertex(np.ones(304380, dtype=np.float32), SUBJ, cmap="Reds", vmin=0, vmax=1)
    v2 = cortex.Volume(np.ones(VOLSHAPE, dtype=np.float32), SUBJ, XFMNAME, cmap="Blues", vmin=0, vmax=1)
    static_dir = tmp_path / "static_http"
    make_static_multi(str(static_dir), [v1, v2], layout=(1, 2), html_embed=True)

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

    handler = functools.partial(_QuietHandler, directory=str(static_dir))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    pageerrors = []
    console_errors = []
    pw_exec = ThreadPoolExecutor(max_workers=1)
    try:
        port = httpd.server_address[1]

        def _load():
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True, args=SWIFTSHADER_CHROMIUM_ARGS)
                try:
                    page = browser.new_page(viewport={"width": 960, "height": 540})
                    page.on("pageerror", lambda err: pageerrors.append(str(err)))
                    page.on(
                        "console",
                        lambda msg: console_errors.append(msg.text)
                        if msg.type == "error"
                        else None,
                    )
                    page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="domcontentloaded", timeout=45000)
                    page.wait_for_function(
                        "() => window.multiviewer && window.multiviewer.loaded && window.multiviewer.loaded.state() === 'resolved'",
                        timeout=45000,
                    )
                    page.wait_for_timeout(400)
                    data_url = page.evaluate("() => window.multiviewer.getImageDataURL(800, 480)")
                    return data_url
                finally:
                    browser.close()

        import base64

        data_url = pw_exec.submit(_load).result()
        raw = base64.b64decode(data_url.split(",", 1)[1])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        _assert_img_not_blank(img)
        w_px, h_px = img.size
        left_crop = np.asarray(img.crop((20, 40, w_px // 2 - 20, h_px - 30))).astype(np.float32)
        right_crop = np.asarray(img.crop((w_px // 2 + 20, 40, w_px - 20, h_px - 30))).astype(np.float32)
        left_rb = float((left_crop[:, :, 0] - left_crop[:, :, 2]).mean())
        right_rb = float((right_crop[:, :, 0] - right_crop[:, :, 2]).mean())
        assert left_rb > 5.0 and right_rb < -5.0, (
            f"Expected Vertex Reds on left and Volume Blues on right over HTTP 200, got {(left_rb, right_rb)}"
        )
        assert pageerrors == []
        assert console_errors == []
    finally:
        pw_exec.shutdown(wait=True)
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.skipif(not has_playwright, reason="playwright and chromium are required")
def test_headless_multiviewer_context_manager(tmp_path):
    """cortex.export.headless_multiviewer drives inflate, camera, pickVertex, flat, and PNG capture."""
    v1 = cortex.Vertex(np.linspace(0, 1, 304380, dtype=np.float32), SUBJ, cmap="Reds", vmin=0, vmax=1)
    v2 = cortex.Vertex(np.linspace(1, 0, 304380, dtype=np.float32), SUBJ, cmap="Blues", vmin=0, vmax=1)
    inflated_png = tmp_path / "headless_inflated.png"
    flat_png = tmp_path / "headless_flat.png"

    with cortex.export.headless_multiviewer(
        {"Map A": v1, "Map B": v2},
        viewer_params=dict(yoke=True, sync_cursor=True),
        windowsize=(960, 540),
    ) as viewer:
        viewer.setInflateMode()
        viewer.setCamera(azimuth=135, altitude=130)
        pick_res = viewer.pickVertex(0, "lh", 100)
        assert pick_res["hemi"] == "left"
        assert pick_res["fsVertex"] == 100
        viewer.getImage(str(inflated_png), size=(800, 460))
        viewer.setFlatMode()
        viewer.getImage(str(flat_png), size=(800, 460))
        assert filter_webgl_failures(viewer._pw_thread.browser_errors) == []

    for png_path in (inflated_png, flat_png):
        assert png_path.is_file()
        with Image.open(png_path) as cap_img:
            assert cap_img.size == (800, 460)
            _assert_img_not_blank(cap_img.convert("RGB"))
