"""Contains functions for interfacing with freesurfer
"""

import copy
import functools
import os
import shlex
import struct
import subprocess as sp
import sys
import warnings
from collections.abc import Mapping
from tempfile import NamedTemporaryFile
from typing import Optional, cast

import nibabel
import numpy as np
import numpy.typing as npt
from nibabel import gifti
from scipy.sparse import coo_matrix
from scipy.spatial import KDTree

from . import appdirs, database
# autoflatten_subject is re-exported here as the public name for it
from ._autoflatten import autoflatten_subject, check_autoflatten_available


def get_paths(fs_subject, hemi, type="patch", freesurfer_subject_dir=None):
    """Retrieve paths for all surfaces for a subject processed by freesurfer

    Parameters
    ----------
    subject : string
        Subject ID for freesurfer subject
    hemi : string ['lh'|'rh']
        Left ('lh') or right ('rh') hemisphere
    type : string ['patch'|'surf'|'curv']
        Which type of files to return
    freesurfer_subject_dir : string | None
        Directory of freesurfer subjects. Defaults to the value for
        the environment variable 'SUBJECTS_DIR' (which should be set
        by freesurfer)

    Returns
    -------
    path : str
        Path template (with an unfilled `{name}` field) for the requested
        file type. Raises `ValueError` if `type` does not match any of
        'patch', 'surf', 'curv', or 'slim'.
    """
    if freesurfer_subject_dir is None:
        freesurfer_subject_dir = os.environ['SUBJECTS_DIR']
    base = os.path.join(freesurfer_subject_dir, fs_subject)
    if type == "patch":
        return os.path.join(base, "surf", hemi+".{name}.patch.3d")
    elif type == "surf":
        return os.path.join(base, "surf", hemi+".{name}")
    elif type == "curv":
        return os.path.join(base, "surf", hemi+".curv{name}")
    elif type == "slim":
        return os.path.join(base, "surf", hemi+".{name}_slim.obj")
    else:
        raise ValueError("Unknown type: {}. Must be one of 'patch', 'surf', 'curv', or 'slim'.".format(type))


def autorecon(fs_subject, type="all", parallel=True, n_cores=None):
    """Run Freesurfer's autorecon-all command for a given freesurfer subject

    Parameters
    ----------
    fs_subject : string
        Freesurfer subject ID (should be a folder in your freesurfer $SUBJECTS_DIR)
    type : string
        Which steps of autorecon-all to perform. {'all', '1','2','3','cp','wm', 'pia'}
    parallel : bool
        Whether to parallelize the recon. Only has an effect for the '2', 'wm',
        and 'all' steps, which are the only ones freesurfer can parallelize.
    n_cores : int
        Number of cores to use when `parallel` is True. None (default) uses
        all available cores.

    """
    types = {
        'all': 'autorecon-all',
        '1': "autorecon1",
        '2': "autorecon2",
        '3': "autorecon3",
        'cp': "autorecon2-cp",
        'wm': "autorecon2-wm",
        'pia': "autorecon-pial"}

    times = {
        'all': "12 hours",
        '2': "6 hours",
        'cp': "8 hours",
        'wm': "4 hours"
        }
    if str(type) in times:
        resp = input("recon-all will take approximately %s to run! Continue? "%times[str(type)])
        if resp.lower() not in ("yes", "y"):
            return

    cmd = "recon-all -s {subj} -{cmd}".format(subj=fs_subject, cmd=types[str(type)])
    if parallel and type in ('2', 'wm', 'all'):
        # Parallelization only works for autorecon2 or autorecon2-wm
        if n_cores is None:
            import multiprocessing as mp
            n_cores = mp.cpu_count()
        cmd += ' -parallel -openmp {n_cores:d}'.format(n_cores=n_cores)
    print("Calling:\n{cmd}".format(cmd=cmd))
    sp.check_call(shlex.split(cmd))


def flatten(fs_subject, hemi, patch, freesurfer_subject_dir=None, save_every=None):
    """Perform flattening of a brain using freesurfer

    Parameters
    ----------
    fs_subject : str
        Freesurfer subject ID
    hemi : str ['lh' | 'rh']
        hemisphere to flatten
    patch : str
        name for freesurfer patch (used as `name` argument to format output
        of `get_paths()`)
    freesurfer_subject_dir : str
        Freesurfer subjects directory location. None defaults to $SUBJECTS_DIR
    save_every: int
        If not None, this saves a version of the mesh every `save_every` iterations
        of the flattening process. Useful for determining why a flattening fails.

    Returns
    -------
    success : bool
        True if the user confirmed and `mris_flatten` was run. False if the
        user declined the confirmation prompt (in which case nothing is run).

    Notes
    -----
    To look into: link below shows how to give continuous output for a subprocess.
    There maybe indications that a flattening is going badly that we could detect
    in the stdout; perhaps even continuously update a visualization of the generated
    files using segment.show_surface() with the outputs (triggered to update once stdout
    shows that a flattening iteration has completed)
    https://stackoverflow.com/questions/4417546/constantly-print-subprocess-output-while-process-is-running
    """
    resp = input('Flattening takes approximately 2 hours! Continue? ')
    if resp.lower() in ('y', 'yes'):
        inpath = get_paths(fs_subject, hemi, freesurfer_subject_dir=freesurfer_subject_dir).format(name=patch)
        outpath = get_paths(fs_subject, hemi, freesurfer_subject_dir=freesurfer_subject_dir).format(name=patch+".flat")
        if save_every is None:
            save_every_str = ''
        else:
            save_every_str = ' -w %d'%save_every
        cmd = "mris_flatten -O fiducial{save_every_str} {inpath} {outpath}".format(inpath=inpath, outpath=outpath, save_every_str=save_every_str)
        print("Calling: ")
        print(cmd)
        sp.check_call(shlex.split(cmd))
        return True
    else:
        print("Not going to flatten...")
        return False


def _get_freesurfer_subject_dir(
    freesurfer_subject_dir: Optional[str] = None,
) -> str:
    """Resolve the freesurfer subjects directory.

    Parameters
    ----------
    freesurfer_subject_dir : str or None
        Freesurfer subjects directory. If None, the value of the environment
        variable ``$SUBJECTS_DIR`` is used.

    Returns
    -------
    freesurfer_subject_dir : str
        The resolved directory. Raises `ValueError` if it is None and
        ``$SUBJECTS_DIR`` is not set.
    """
    if freesurfer_subject_dir is not None:
        return freesurfer_subject_dir
    if "SUBJECTS_DIR" in os.environ:
        return os.environ["SUBJECTS_DIR"]
    raise ValueError(
        "Please source freesurfer before running this function, "
        "or pass a path to the freesurfer subjects directory in "
        "`freesurfer_subject_dir`"
    )


def import_subj(
    freesurfer_subject,
    pycortex_subject=None,
    freesurfer_subject_dir=None,
    whitematter_surf="smoothwm",
    autoflatten=True,
    autoflatten_args=None,
):
    """Imports a subject from freesurfer

    This will overwrite (after giving a warning and an option to continue) the 
    pre-existing subject, including all blender cuts, masks, transforms, etc., and
    re-generate surface info files (curvature, sulcal depth, thickness) stored in 
    the surfinfo/ folder for the subject. All cached files for the subject will be 
    deleted. 

    Parameters
    ----------
    freesurfer_subject : str
        Freesurfer subject name
    pycortex_subject : str, optional
        Pycortex subject name. By default it uses the freesurfer subject name. 
        It is advised to stick to that convention, if possible 
        (your life will go more smoothly.)
    freesurfer_subject_dir : str, optional
        Freesurfer subject directory to pull data from. By default uses the directory
        given by the environment variable $SUBJECTS_DIR.
    whitematter_surf : str, optional
        Which whitematter surface to import as 'wm'. By default uses 'smoothwm', but 
        that surface is smoothed and may not be appropriate. 
        A good alternative is 'white'.
    autoflatten : bool, optional
        Whether to automatically cut and flatten the surfaces with `autoflatten`
        after importing them (True by default), see `autoflatten_subject`. This
        step takes a while, typically 15-30 minutes for both hemispheres; set it
        to False to skip it and cut and flatten the surfaces yourself (or run
        `autoflatten_subject` later). `autoflatten` is an optional dependency; if
        it is not installed, a warning is issued and this step is skipped.
    autoflatten_args : list of str, optional
        Extra command line arguments passed to ``autoflatten run``, for example
        ``["--backend", "freesurfer"]``. Ignored if `autoflatten` is False.
    
    Notes
    -----
    This function uses command line functions from freesurfer, so you should make sure
    to have freesurfer sourced before running this function.

    This function will also generate the fiducial surfaces for the subject, which are
    halfway between the white matter and pial surfaces. The surfaces will be stored
    in the freesurfer subject's directory. These fiducial surfaces are used for 
    cutting and flattening.

    **Imported files**

    Only the files listed below are copied over. They are read from the freesurfer
    subject directory, ``{freesurfer_subject_dir}/{freesurfer_subject}/``, and written
    into the pycortex filestore entry for the subject,
    ``{pycortex_filestore}/{pycortex_subject}/``. Flat surfaces are created and
    imported by `autoflatten_subject` at the end of this function, unless
    `autoflatten` is False; to import flat surfaces that were cut and flattened by
    hand, use `import_flat`. Labels and annotations are not imported; use
    `get_label` for those.

    Anatomical volumes, converted with ``mri_convert``:

    ======================  =============================  ==========================
    freesurfer file         pycortex file                  contents
    ======================  =============================  ==========================
    ``mri/T1.mgz``          ``anatomicals/raw.nii.gz``     T1-weighted anatomical
    ``mri/aseg.mgz``        ``anatomicals/aseg.nii.gz``    automatic segmentation
    ``mri/wm.mgz``          ``anatomicals/raw_wm.nii.gz``  white matter segmentation
    ======================  =============================  ==========================

    Surfaces, for both hemispheres (``lh`` and ``rh``), converted with
    ``mris_convert --to-scanner`` so that they share the coordinate system of the
    anatomical volumes rather than freesurfer's TKR coordinate system:

    ==========================  =============================  ======================
    freesurfer file             pycortex file                  contents
    ==========================  =============================  ======================
    ``surf/?h.smoothwm``        ``surfaces/wm_?h.gii``         white matter surface
    ``surf/?h.pial``            ``surfaces/pia_?h.gii``        pial surface
    ``surf/?h.inflated``        ``surfaces/inflated_?h.gii``   inflated surface
    ==========================  =============================  ======================

    The white matter surface that is imported as ``wm`` is whichever surface is named
    by the `whitematter_surf` parameter (``smoothwm`` by default), so the first row
    above reads ``surf/?h.{whitematter_surf}``.

    Surface info, where both hemispheres are stored together in a single ``.npz`` file
    with the keys ``left`` and ``right``. Note that the values are stored **negated**
    with respect to the freesurfer values:

    ==========================  ================================  ==================
    freesurfer files            pycortex file                     contents
    ==========================  ================================  ==================
    ``surf/?h.sulc``            ``surface-info/sulcaldepth.npz``  sulcal depth
    ``surf/?h.thickness``       ``surface-info/thickness.npz``    cortical thickness
    ``surf/?h.curv``            ``surface-info/curvature.npz``    curvature
    ``surf/?h.sphere.reg``      ``surface-info/sphere_reg.npz``   spherical reg.
    ==========================  ================================  ==================

    ``surf/?h.sphere.reg`` is imported un-negated under ``sphere_left`` /
    ``sphere_right`` keys when both hemisphere registration files exist.
    """
    # Check if freesurfer is sourced or if subjects dir is passed
    freesurfer_subject_dir = _get_freesurfer_subject_dir(freesurfer_subject_dir)
    # Check that autoflatten is importable before doing any work, so that we do not
    # import the subject only to fail at the very last (and slowest) step.
    if autoflatten and not check_autoflatten_available():
        autoflatten = False
    fs_mri_path = os.path.join(freesurfer_subject_dir, freesurfer_subject, "mri")
    fs_surf_path = os.path.join(freesurfer_subject_dir, freesurfer_subject, "surf")
    fs_anat_template = os.path.join(fs_mri_path, "{name}.mgz")
    fs_surf_template = os.path.join(fs_surf_path, "{hemi}.{name}")

    # Now deal with pycortex
    if pycortex_subject is None:
        pycortex_subject = freesurfer_subject
    # Create and/or replace extant subject. Throws a warning that this will happen.
    database.db.make_subj(pycortex_subject)

    filestore = os.path.join(database.default_filestore, pycortex_subject)
    anat_template = os.path.join(filestore, "anatomicals", "{name}.nii.gz")
    surf_template = os.path.join(filestore, "surfaces", "{name}_{hemi}.gii")
    surfinfo_template = os.path.join(filestore, "surface-info", "{name}.npz")

    # Dictionary mapping for volumes to be imported over from freesurfer
    volumes_fs2pycortex = {"T1": "raw", "aseg": "aseg", "wm": "raw_wm"}
    # Import volumes
    for fsname, name in volumes_fs2pycortex.items():
        in_volume = fs_anat_template.format(name=fsname)
        out_volume = anat_template.format(name=name)
        cmd = "mri_convert {path} {out}".format(path=in_volume, out=out_volume)
        sp.check_output(shlex.split(cmd))

    # (Re-)Make the fiducial files
    # NOTE: these are IN THE FREESURFER $SUBJECTS_DIR !! which can cause confusion.
    make_fiducial(freesurfer_subject, freesurfer_subject_dir=freesurfer_subject_dir)

    # Dictionary mapping for surfaces to be imported over from freesurfer
    surfaces_fs2pycortex = {
        whitematter_surf: "wm",
        "pial": "pia",
        "inflated": "inflated",
    }
    # Import surfaces
    for fsname, name in surfaces_fs2pycortex.items():
        for hemi in ("lh", "rh"):
            in_surface = fs_surf_template.format(hemi=hemi, name=fsname)
            out_surface = surf_template.format(name=name, hemi=hemi)
            # Use the --to-scanner flag to store the surfaces with the same coordinate
            # system as the volume data, rather than the TKR coordinate system, which
            # has the center set to FOV/2.
            # NOTE: the resulting gifti surfaces will look misaligned with respect to
            # the anatomical volumes when visualized in freeview, because freeview 
            # expects the surfaces to be in TKR coordinates (with center set to FOV/2).
            # But the surfaces stored in the pycortex database are only to be used by
            # pycortex, so that's fine.
            cmd = f"mris_convert --to-scanner {in_surface} {out_surface}"
            sp.check_output(shlex.split(cmd))

    # Dictionary mapping for curvature and extra info to be imported 
    info_fs2pycortex = {
        "sulc": "sulcaldepth",
        "thickness": "thickness",
        "curv": "curvature",
    }
    # Import curvature and extra information
    for fsname, name in info_fs2pycortex.items():
        in_info_lhrh = [
            fs_surf_template.format(hemi=hemi, name=fsname) for hemi in ["lh", "rh"]
        ]
        lh, rh = [parse_curv(in_info) for in_info in in_info_lhrh]
        np.savez(
            surfinfo_template.format(name=name), 
            left=-lh, 
            right=-rh
        )
    import_sphere_reg(
        freesurfer_subject,
        pycortex_subject=pycortex_subject,
        freesurfer_subject_dir=freesurfer_subject_dir,
    )
    # Update the database by re-initializing it
    database.db = database.Database()

    # Automatically cut and flatten the surfaces. This is by far the slowest step,
    # so it is done last, once everything else has been imported successfully.
    if autoflatten:
        autoflatten_subject(
            freesurfer_subject,
            pycortex_subject=pycortex_subject,
            freesurfer_subject_dir=freesurfer_subject_dir,
            autoflatten_args=autoflatten_args,
        )


def import_flat(fs_subject, patch, hemis=['lh', 'rh'], cx_subject=None,
                flat_type='freesurfer', auto_overwrite=False,
                freesurfer_subject_dir=None, clean=True):
    """Imports a flat brain from freesurfer

    NOTE: This will delete the overlays.svg file for this subject, since THE
    FLATMAPS WILL CHANGE, as well as all cached information (e.g. old flatmap 
    boundaries, roi svg intermediate renders, etc). 

    Parameters
    ----------
    fs_subject : str
        Freesurfer subject name
    patch : str
        Name of flat.patch.3d file; e.g., "flattenv01"
    hemis : list
        List of hemispheres to import. Defaults to both hemispheres.
    cx_subject : str
        Pycortex subject name
    flat_type : str
        Type of flatmap to import. Defaults to 'freesurfer'.
        Can be 'freesurfer', 'slim', or 'blender'.
    freesurfer_subject_dir : str
        directory for freesurfer subjects. None defaults to environment variable
        $SUBJECTS_DIR
    clean : bool
        If True, the flat surface is cleaned to remove the disconnected polys.

    Returns
    -------
    """
    if not auto_overwrite:
        proceed = input(('Warning: This is intended to over-write .gii files storing\n'
                         'flatmap vertex locations for this subject, and will result\n'
                         'in deletion of the overlays.svg file and all cached info\n'
                         'for this subject (because flatmaps will fundamentally change).\n'
                         'Proceed? [y]/n: '))
        if proceed.lower() not in ['y', 'yes', '']:
            print(">>> Elected to quit rather than delete & overwrite files.")
            return

    if cx_subject is None:
        cx_subject = fs_subject
    surfs = os.path.join(database.default_filestore, cx_subject, "surfaces", "flat_{hemi}.gii")

    from . import formats
    for hemi in hemis:
        if flat_type in ['freesurfer', 'blender']:
            surf_path = (patch + ".flat") if (flat_type == 'freesurfer') else (patch + ".flat.blender")
            pts, polys, _ = get_surf(fs_subject, hemi, "patch", surf_path, freesurfer_subject_dir=freesurfer_subject_dir)

            if flat_type == 'freesurfer':
                # Reorder axes: X, Y, Z instead of Y, X, Z
                flat = pts[:, [1, 0, 2]]
                # Flip Y axis upside down
                flat[:, 1] = -flat[:, 1]
            else:
                flat = pts
        elif flat_type == 'slim':
            flat_file = get_paths(fs_subject, hemi, type='slim', freesurfer_subject_dir=freesurfer_subject_dir)
            flat_file = flat_file.format(name=patch + ".flat")
            flat, polys = formats.read_obj(flat_file)

        if clean:
            polys = _remove_disconnected_polys(polys)
            flat = _move_disconnect_points_to_zero(flat, polys)

        fname = surfs.format(hemi=hemi)
        print("saving to %s"%fname)
        formats.write_gii(fname, pts=flat, polys=polys)

    # clear the cache, per #81
    database.db.clear_cache(cx_subject)
    # Remove overlays.svg file (FLATMAPS HAVE CHANGED)
    overlays_file = database.db.get_paths(cx_subject)['overlays']
    if os.path.exists(overlays_file):
        os.unlink(overlays_file)
    # Regenerate it? 

    # clear_cache only empties the cache/ directory, but surface-info/ holds
    # derived data too, and some of it is computed from the flatmap that has
    # just been replaced. Those files would otherwise stay stale forever.
    _clear_flat_surfinfo(cx_subject)


def _clear_flat_surfinfo(cx_subject):
    """Delete the surface info files that are derived from the flatmap.

    Called when a flatmap is (re)imported. Anything computed from the flat
    surface -- distortion, the flatmap border, the bumpy flatmap --
    describes the *old* flatmap once a new one is imported.
    """
    surfiform = database.db.get_paths(cx_subject)['surfinfo']
    directory = os.path.dirname(surfiform)
    if not os.path.isdir(directory):
        return
    flat_derived = ("distortion", "flat_border", "bumpy_flatmap")
    for fname in os.listdir(directory):
        # Options are appended to the type as "type[opt=val].npz", so match on
        # the leading type name rather than the whole filename.
        stem = fname.split("[")[0].rsplit(".", 1)[0]
        if stem in flat_derived:
            os.unlink(os.path.join(directory, fname))


def _remove_disconnected_polys(polys):
    """Remove polygons that are not in the main connected component.

    This function creates a sparse graph based on edges in the input.
    Then it computes the connected components, and returns only the polygons
    that are in the largest component.

    This filtering is useful to remove disconnected vertices resulting from a
    poor surface cut.

    Parameters
    ----------
    polys : ndarray
        Triangle faces of the mesh, as vertex indices.

    Returns
    -------
    polys : ndarray
        The subset of `polys` belonging to the largest connected component.
    """
    n_points = np.max(polys) + 1
    import scipy.sparse as sp

    # create the sparse graph
    row = np.concatenate([
        polys[:, 0], polys[:, 1], polys[:, 0],
        polys[:, 2], polys[:, 1], polys[:, 2]
    ])
    col = np.concatenate([
        polys[:, 1], polys[:, 0], polys[:, 2],
        polys[:, 0], polys[:, 2], polys[:, 1]
    ])
    data = np.ones(len(col), dtype=bool)
    graph = sp.coo_matrix((data, (row, col)), shape=(n_points, n_points),
                          dtype=bool)
    
    # compute connected components
    n_components, labels = sp.csgraph.connected_components(graph)
    unique_labels, counts = np.unique(labels, return_counts=True)
    non_trivial_components = unique_labels[np.where(counts > 1)[0]]
    main_component = unique_labels[np.argmax(counts)]
    extra_components = non_trivial_components[non_trivial_components != main_component]

    # filter all components not in the largest component
    disconnected_pts = np.where(np.isin(labels, extra_components))[0]
    disconnected_polys_mask = np.isin(polys[:, 0], disconnected_pts)
    return polys[~disconnected_polys_mask]


def _move_disconnect_points_to_zero(pts, polys):
    """Change coordinates of points not in polygons to zero.

    This cleaning step is useful after _remove_disconnected_polys, to
    avoid using this points in boundaries computations (through pts.max(axis=0)
    here and there).

    Parameters
    ----------
    pts : ndarray
        Vertex coordinates of the mesh.
    polys : ndarray
        Triangle faces of the mesh, used to determine which vertices are
        referenced.

    Returns
    -------
    pts : ndarray
        `pts`, with the coordinates of any point not referenced by `polys`
        set to zero.
    """
    mask = np.zeros(len(pts), dtype=bool)
    mask[np.unique(polys)] = True
    pts[~mask] = 0
    return pts


def make_fiducial(fs_subject, freesurfer_subject_dir=None):
    """Make fiducial surface (halfway between white matter and pial surfaces)

    Parameters
    ----------
    fs_subject : str
        Freesurfer subject identifier.
    freesurfer_subject_dir : str, optional
        Directory for Freesurfer subjects (defaults to the value of the
        environment variable $SUBJECTS_DIR if None).
    """
    for hemi in ['lh', 'rh']:
        spts, polys, _ = get_surf(fs_subject, hemi, "smoothwm", freesurfer_subject_dir=freesurfer_subject_dir)
        ppts, _, _ = get_surf(fs_subject, hemi, "pial", freesurfer_subject_dir=freesurfer_subject_dir)
        fname = get_paths(fs_subject, hemi, "surf", freesurfer_subject_dir=freesurfer_subject_dir).format(name="fiducial")
        write_surf(fname, (spts + ppts) / 2, polys)


def parse_surf(filename):
    """Parse a freesurfer binary surface file.

    Parameters
    ----------
    filename : str
        Path to a freesurfer surface file (e.g. `lh.smoothwm`).

    Returns
    -------
    pts : ndarray, shape (n_verts, 3)
        Vertex coordinates.
    polys : ndarray, shape (n_faces, 3)
        Triangle faces, as vertex indices into `pts`.
    """
    with open(filename, 'rb') as fp:
        #skip magic
        fp.seek(3)
        comment = fp.readline()
        fp.readline()
        print(comment)
        verts, faces = struct.unpack('>2I', fp.read(8))
        pts = np.frombuffer(fp.read(4*3*verts), dtype='f4').byteswap()
        polys = np.frombuffer(fp.read(4*3*faces), dtype='i4').byteswap()

        return pts.reshape(-1, 3), polys.reshape(-1, 3)


def write_surf(filename, pts, polys, comment=''):
    """Write freesurfer surface file

    Parameters
    ----------
    filename : str
        Path to write the freesurfer surface file to.
    pts : ndarray
        Vertex coordinates.
    polys : ndarray
        Triangle faces, as vertex indices into `pts`.
    comment : str, optional
        Comment string to store in the file header. Default is ''.
    """
    with open(filename, 'wb') as fp:
        fp.write(b'\xff\xff\xfe')
        fp.write((comment+'\n\n').encode())
        fp.write(struct.pack('>2I', len(pts), len(polys)))
        fp.write(pts.astype(np.float32).byteswap().tobytes())
        fp.write(polys.astype(np.uint32).byteswap().tobytes())
        fp.write(b'\n')


def write_patch(filename, pts, edges=None):
    """Writes a patch file that is readable by freesurfer.

    Note this function is duplicated here and in blendlib. This function
    writes freesurfer format, so seems natural to place here, but it
    also needs to be called from blender, and the blendlib functions are
    the only ones currently that can easily be called in a running
    blender session.

    Parameters
    ----------
    filename : name for patch to write. Should be of the form
        <subject>.flatten.3d
    pts : array-like
        points in the mesh
    edges : array-like
        edges in the mesh.

    """
    if edges is None:
        edges = set()

    with open(filename, 'wb') as fp:
        fp.write(struct.pack('>2i', -1, len(pts)))
        for i, pt in pts:
            if i in edges:
                fp.write(struct.pack('>i3f', -i-1, *pt))
            else:
                fp.write(struct.pack('>i3f', i+1, *pt))


def parse_curv(filename):
    """Parse a freesurfer binary curvature file.

    Parameters
    ----------
    filename : str
        Path to a freesurfer curvature file (e.g. `lh.curv`).

    Returns
    -------
    curv : ndarray, shape (n_verts,)
        Per-vertex scalar value stored in the file (e.g. curvature, sulcal
        depth, or thickness, depending on which file was read).
    """
    with open(filename, 'rb') as fp:
        fp.seek(15)
        return np.frombuffer(fp.read(), dtype='>f4').byteswap().view(np.dtype('>f4').newbyteorder('='))


def parse_patch(filename):
    """Parse a freesurfer binary patch file.

    Parameters
    ----------
    filename : str
        Path to a freesurfer patch file (e.g. `lh.flatten.patch.3d`).

    Returns
    -------
    data : structured ndarray
        One record per vertex in the patch, with fields 'vert' (1-indexed
        vertex number; negative for boundary/edge vertices), 'x', 'y', 'z'
        (the vertex's coordinates in the patch).
    """
    with open(filename, 'rb') as fp:
        header, = struct.unpack('>i', fp.read(4))
        nverts, = struct.unpack('>i', fp.read(4))
        data = np.frombuffer(fp.read(), dtype=[('vert', '>i4'), ('x', '>f4'),
                                               ('y', '>f4'), ('z', '>f4')])
        assert len(data) == nverts
        return data


def get_surf(subject, hemi, type, patch=None, flatten_step=None, freesurfer_subject_dir=None):
    """Read freesurfer surface file

    Parameters
    ----------
    subject : str
        Freesurfer subject identifier.
    hemi : str
        'lh' or 'rh' for left or right hemisphere, respectively.
    type : str
        Which surface to load, e.g. 'smoothwm', 'pial', 'inflated', or
        'fiducial'. Use 'patch' to load a flattened patch instead (in which
        case `patch` must also be given; the surface underlying the patch is
        always 'smoothwm').
    patch : str, optional
        Name of the patch file to load (e.g. 'flatten'), used only when
        `type` is "patch".
    flatten_step : int, optional
        If given, selects one of the intermediate patch snapshots saved
        during flattening (see the `save_every` argument to `flatten`),
        appended as a zero-padded 4-digit suffix to the patch filename.
    freesurfer_subject_dir : str, optional
        Directory for Freesurfer subjects (defaults to the value of the
        environment variable $SUBJECTS_DIR if None).

    Returns
    -------
    pts : ndarray
        Vertex coordinates for this surface (or patch, if `patch` is given).
    polys : ndarray
        Triangle faces for this surface (or patch).
    idx : ndarray
        If `type` is "patch", a per-vertex flag array (1 for interior
        vertices, -1 for boundary/edge vertices, 0 for vertices not in the
        patch). Otherwise, the curvature values for this surface/hemisphere,
        as returned by `get_curv`.
    """
    if type == "patch":
        assert patch is not None
        surf_file = get_paths(subject, hemi, 'surf', freesurfer_subject_dir=freesurfer_subject_dir).format(name='smoothwm')
    else:
        surf_file = get_paths(subject, hemi, 'surf', freesurfer_subject_dir=freesurfer_subject_dir).format(name=type)

    pts, polys = parse_surf(surf_file)

    if patch is not None:
        patch_file = get_paths(subject, hemi, 'patch', freesurfer_subject_dir=freesurfer_subject_dir).format(name=patch)
        if flatten_step is not None:
            patch_file += '%04d'%flatten_step
        patch = parse_patch(patch_file)
        verts = patch[patch['vert'] > 0]['vert'] - 1
        edges = -patch[patch['vert'] < 0]['vert'] - 1

        idx = np.zeros((len(pts),), dtype=bool)
        idx[verts] = True
        idx[edges] = True
        valid = idx[polys.ravel()].reshape(-1, 3).all(1)
        polys = polys[valid]
        idx = np.zeros((len(pts),))
        idx[verts] = 1
        idx[edges] = -1

    if type == "patch":
        for i, x in enumerate(['x', 'y', 'z']):
            pts[verts, i] = patch[patch['vert'] > 0][x]
            pts[edges, i] = patch[patch['vert'] < 0][x]
        return pts, polys, idx

    return pts, polys, get_curv(subject, hemi, freesurfer_subject_dir=freesurfer_subject_dir)


def _move_labels(subject, label, hemisphere=('lh','rh'), fs_dir=None, src_subject='fsaverage'):
    """Move a label file from another freesurfer subject to this subject's
    label directory, via freesurfer's `mri_label2label`.

    Parameters
    ----------
    subject : str
        Freesurfer subject ID to move the label to.
    label : str
        Label name (without hemisphere prefix or `.label` suffix).
    hemisphere : tuple or list, optional
        Hemispheres to move the label for. Default is ('lh', 'rh').
    fs_dir : str, optional
        Freesurfer subjects directory. Defaults to the environment variable
        $SUBJECTS_DIR if None.
    src_subject : str, optional
        Freesurfer subject ID to move the label from. Default is 'fsaverage'.
    """
    if fs_dir is None:
        fs_dir = os.environ['SUBJECTS_DIR']
    for hemi in hemisphere:
        srclabel = os.path.join(fs_dir, src_subject, 'label',
                                '{hemi}.{label}.label'.format(hemi=hemi, label=label))
        trglabel = os.path.join(fs_dir, subject, 'label',
                                '{hemi}.{label}.label'.format(hemi=hemi, label=label))
        if not os.path.exists(srclabel):
            raise ValueError("Label {} doesn't exist!".format(srclabel))
        fs_sub_dir = os.path.join(fs_dir, subject, 'label')
        if not os.path.exists(fs_sub_dir):
            raise ValueError("Freesurfer subject directory for subject ({}) does not exist!".format(fs_sub_dir))
        cmd = ("mri_label2label --srcsubject {src_subject} --trgsubject {subject} "
               "--srclabel {srclabel} --trglabel {trglabel} "
               "--regmethod surface --hemi {hemi}")
        cmd_f = cmd.format(hemi=hemi, subject=subject, src_subject=src_subject,
                           srclabel=srclabel, trglabel=trglabel)
        print("Calling: ")
        print(cmd_f)
        to_call = shlex.split(cmd_f)
        proc = sp.Popen(to_call,
                           stdin=sp.PIPE,
                           stdout=sp.PIPE,
                           stderr=sp.PIPE)
        stdout, stderr = proc.communicate()
        if stderr not in ('', b''):
            raise Exception("Error in freesurfer function call:\n{}".format(stderr))
    print("Labels transferred")


def _parse_labels(label_files, cx_subject):
    """Extract values from freesurfer label file(s) and map to vertices

    Parameters
    ----------
    label_files : str or list
        full paths to label file or files to load
    cx_subject : str
        pycortex subject ID

    Returns
    -------
    verts : ndarray
        Vertex indices (into the pycortex fiducial surface) that have label
        values, with right-hemisphere indices (identified by an '/rh.' path
        component) offset by the number of left-hemisphere vertices.
    values : ndarray
        Label value for each vertex in `verts`.
    """
    if not isinstance(label_files, (list, tuple)):
        label_files = [label_files]
    verts = []
    values = []
    lh_surf, _ = database.db.get_surf(cx_subject, 'fiducial', 'left')
    for fname in label_files:
        with open(fname) as fid:
            lines = fid.readlines()
            lines = [[float(xx.strip()) for xx in x.split(' ') if xx.strip()] for x in lines[2:]]
            vals = np.array(lines)
            if '/lh.' in fname:
                verts.append(vals[:,0])
            elif '/rh.' in fname:
                verts.append(vals[:,0] + lh_surf.shape[0])
            values.append(vals[:,-1])
    verts = np.hstack(verts)
    values = np.hstack(values)
    return verts, values

def get_label(cx_subject, label, fs_subject=None, fs_dir=None, src_subject='fsaverage', hemisphere=('lh', 'rh'), **kwargs):
    """Get data from a label file for fsaverage subject

    Parameters
    ----------
    cx_subject : str
        A pycortex subject ID
    label : str
        Label name
    fs_subject : str
        Freesurfer subject ID, if different from pycortex subject ID
    src_subject : str
        Freesurfer subject ID from which to transfer the label.
    fs_dir : str
        Freesurfer subject directory; None defaults to OS environment variable
    hemisphere : list | tuple

    Returns
    -------
    idx : ndarray
        Vertex indices (into the pycortex fiducial surface) that have label
        values, with right-hemisphere indices offset by the number of left-
        hemisphere vertices.
    values : ndarray
        Label value for each vertex in `idx`.
    """
    if fs_dir is None:
        fs_dir = os.environ['SUBJECTS_DIR']
    else:
        os.environ['SUBJECTS_DIR'] = fs_dir
    if fs_subject is None:
        fs_subject = cx_subject
    label_files = [os.path.join(fs_dir, fs_subject, 'label', '{}.{}.label'.format(h, label)) for h in hemisphere]
    if cx_subject not in ['fsaverage', 'MNI']:
        # If label file doesn't exist, try to move it there
        print('looking for {}'.format(label_files))
        if not all([os.path.exists(f) for f in label_files]):
            print("Transforming label file to subject's freesurfer directory...")
            _move_labels(fs_subject, label, hemisphere=hemisphere, fs_dir=fs_dir, src_subject=src_subject)
    verts, values = _parse_labels(label_files, cx_subject)
    idx = verts.astype(int)
    return idx, values


def _mri_surf2surf_command(src_subj, trg_subj, input_file, output_file, hemi):
    """Build the `mri_surf2surf` command-line argument list.

    Parameters
    ----------
    src_subj : str
        Freesurfer name of the source subject.
    trg_subj : str
        Freesurfer name of the target subject.
    input_file : str
        Path to the source `.gii` file to resample.
    output_file : str
        Path to write the resampled `.gii` file to.
    hemi : str in ("lh", "rh")
        Hemisphere.

    Returns
    -------
    cmd : list of str
        Argument list suitable for `subprocess`, e.g. `sp.Popen(cmd)`.
    """
    # mri_surf2surf --srcsubject <source subject name> --srcsurfval
    # <sourcefile> --trgsubject <target suhject name> --trgsurfval <target
    # file> --hemi <hemifield>

    cmd = ["mri_surf2surf", "--srcsubject", src_subj,
                            "--sval", input_file,
                            "--trgsubject", trg_subj,
                            "--tval", output_file,
                            "--hemi", hemi,
          ]
    return cmd


def _check_datatype(data):
    """Downcast 64-bit dtypes to their 32-bit equivalent for gifti export.

    Parameters
    ----------
    data : ndarray
        Array whose dtype should be checked.

    Returns
    -------
    dtype : numpy dtype
        `np.int32` if `data` is `int64`, `np.float32` if `data` is
        `float64`, otherwise `data`'s own dtype unchanged.
    """
    dtype = data.dtype
    if dtype == np.int64:
        return np.int32
    elif dtype == np.float64:
        return np.float32
    else:
        return dtype


def mri_surf2surf(data, source_subj, target_subj, hemi, subjects_dir=None):
    """Uses freesurfer mri_surf2surf to transfer vertex data between
        two freesurfer subjects
    
    Parameters
    ==========
    data: ndarray, shape=(n_imgs, n_verts)
        data arrays representing vertex data
    
    source_subj: str
        freesurfer subject name of source subject
    
    target_subj: str
        freesurfer subject name of target subject
    
    hemi: str in ("lh", "rh")
        string indicating hemisphere.

    Returns
    =======
    output_data : ndarray, shape=(n_imgs, n_target_verts)
        `data` resampled onto the target subject's vertices.

    Notes
    =====
    Requires path to mri_surf2surf or freesurfer environment to be active.
    """
    datatype = _check_datatype(data)
    data_arrays = [gifti.GiftiDataArray(d, datatype=datatype) for d in data]
    gifti_image = gifti.GiftiImage(darrays=data_arrays)

    tf_in = NamedTemporaryFile(suffix=".gii", delete = False)
    tf_in.close()
    nibabel.save(gifti_image, tf_in.name)

    tf_out = NamedTemporaryFile(suffix='.gii', delete = False)
    tf_out.close()
    cmd = _mri_surf2surf_command(source_subj, target_subj,
                                   tf_in.name, tf_out.name, hemi)
    if subjects_dir is not None:
        env = os.environ.copy()
        env['SUBJECTS_DIR'] = subjects_dir
    else:
        env = None

    print('Calling:')
    print(' '.join(cmd))
    p = sp.Popen(cmd, env=env)
    exit_code = p.wait()
    if exit_code != 0:
        if exit_code == 255:
            raise Exception(("Missing file (see above). "
                             "If lh.sphere.reg is missing,\n"
                             "you likely need to run the 3rd "
                             "stage of freesurfer autorecon\n"
                             "(sphere registration) for this subject:\n"
                             ">>> cortex.freesurfer.autorecon('{fs_subject}', type='3')"
                             ).format(fs_subject=source_subj))
        #from subprocess import CalledProcessError # handle with this, maybe?
        raise Exception(("Exit code {exit_code} means that "
            "mri_surf2surf failed").format(exit_code=exit_code))

    os.unlink(tf_in.name)
    output_img = nibabel.load(tf_out.name)
    output_data = np.array([da.data for da in output_img.darrays])
    os.unlink(tf_out.name)
    return output_data


def _sphere_reg_npz_path(subject: str) -> str:
    """Resolve the path to ``surface-info/sphere_reg.npz`` for ``subject``."""
    subjects = getattr(database.db, "subjects", None)
    if isinstance(subjects, dict) and subject in subjects:
        return database.db.get_paths(subject)["surfinfo"].format(
            type="sphere_reg", opts=""
        )
    filestore_root = (
        getattr(database.db, "filestore", None) or database.default_filestore
    )
    return os.path.join(filestore_root, subject, "surface-info", "sphere_reg.npz")


def import_sphere_reg(
    freesurfer_subject: str,
    pycortex_subject: Optional[str] = None,
    freesurfer_subject_dir: Optional[str] = None,
) -> bool:
    """Import ``?h.sphere.reg`` coordinates into a pycortex subject's ``surface-info``.

    Stores ``sphere_left`` and ``sphere_right`` spherical registration
    coordinates in ``<filestore>/<pycortex_subject>/surface-info/sphere_reg.npz``
    so cross-subject vertex mapping (e.g., synchronized multi-subject cursors
    in WebGL) works without requiring ``$SUBJECTS_DIR`` at visualization time.

    Parameters
    ----------
    freesurfer_subject : str
        FreeSurfer subject name.
    pycortex_subject : str, optional
        Target pycortex subject name. Defaults to ``freesurfer_subject``.
    freesurfer_subject_dir : str, optional
        FreeSurfer subjects directory. Defaults to ``$SUBJECTS_DIR``.

    Returns
    -------
    imported : bool
        True if both ``lh.sphere.reg`` and ``rh.sphere.reg`` were found and
        saved; False if either file was missing.
    """
    freesurfer_subject_dir = _get_freesurfer_subject_dir(freesurfer_subject_dir)
    if pycortex_subject is None:
        pycortex_subject = freesurfer_subject

    lh_file = get_paths(
        freesurfer_subject, "lh", "surf", freesurfer_subject_dir=freesurfer_subject_dir
    ).format(name="sphere.reg")
    rh_file = get_paths(
        freesurfer_subject, "rh", "surf", freesurfer_subject_dir=freesurfer_subject_dir
    ).format(name="sphere.reg")
    if not (os.path.exists(lh_file) and os.path.exists(rh_file)):
        return False

    lh_pts, _ = parse_surf(lh_file)
    rh_pts, _ = parse_surf(rh_file)
    npz_path = _sphere_reg_npz_path(pycortex_subject)
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    # Stored under sphere_left/sphere_right rather than left/right so 1-D-only
    # readers like db.get_surfinfo do not treat (N, 3) arrays as scalars.
    np.savez_compressed(
        npz_path,
        sphere_left=np.asarray(lh_pts, dtype=np.float32),
        sphere_right=np.asarray(rh_pts, dtype=np.float32),
    )
    return True


def _normalize_sphere_pts(pts: np.ndarray) -> npt.NDArray[np.float32]:
    """Normalize spherical coordinates onto the unit sphere."""
    arr = np.asarray(pts, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1)
    med = float(np.median(norms)) if len(norms) > 0 else 0.0
    if len(arr) > 10 and med > 0 and np.ptp(norms) > 0.01 * med:
        A = np.column_stack([2.0 * arr, np.ones(len(arr), dtype=np.float64)])
        b = np.sum(arr * arr, axis=1)
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        warnings.warn(
            "Registered sphere coordinates are not centered at (0, 0, 0); "
            "re-centering before unit normalization.",
            UserWarning,
        )
        arr = arr - sol[:3]
        norms = np.linalg.norm(arr, axis=1)
    safe_norms = np.where(norms > 0, norms, 1.0)[:, None]
    return (arr / safe_norms).astype(np.float32)


def read_subject_sphere_reg(
    cx_subject: str,
    freesurfer_subject_dir: Optional[str] = None,
    fs_subject: Optional[str] = None,
) -> Optional[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]:
    """Load unit-normalized ``?h.sphere.reg`` coordinates for a pycortex subject.

    Resolution order:
    1. ``<filestore>/<cx_subject>/surface-info/sphere_reg.npz``
    2. ``sphere_reg`` / ``sphere.reg`` surfaces in the subject's ``surfaces/`` dir
    3. FreeSurfer ``{freesurfer_subject_dir or $SUBJECTS_DIR}/{fs_subject or cx_subject}/surf/{lh,rh}.sphere.reg``
    4. Cached HCP/standard spheres for ``32k_fs_LR``, ``fsaverage5``, ``fsaverage6``

    Vertex counts are validated against the subject's ``pia`` (or ``fiducial``)
    surface so mismatched meshes are never mis-indexed.

    Returns
    -------
    spheres : tuple of (lh_pts, rh_pts) or None
        Unit-sphere ``float32`` arrays of shape ``(n_left, 3)`` and
        ``(n_right, 3)``, or None if no valid registration is available.
    """
    expected_n: Optional[tuple[int, int]] = None
    if cx_subject in database.db.subjects:
        try:
            lpts, _ = database.db.get_surf(cx_subject, "pia", hemisphere="lh")
            rpts, _ = database.db.get_surf(cx_subject, "pia", hemisphere="rh")
            expected_n = (len(lpts), len(rpts))
        except (IOError, KeyError, FileNotFoundError):
            try:
                lpts, _ = database.db.get_surf(cx_subject, "fiducial", hemisphere="lh")
                rpts, _ = database.db.get_surf(cx_subject, "fiducial", hemisphere="rh")
                expected_n = (len(lpts), len(rpts))
            except (IOError, KeyError, FileNotFoundError):
                return None

    def _valid(lh: np.ndarray, rh: np.ndarray) -> bool:
        if expected_n is None:
            return len(lh) > 0 and len(rh) > 0
        return len(lh) == expected_n[0] and len(rh) == expected_n[1]

    # 1. Filestore surface-info/sphere_reg.npz
    npz_path = _sphere_reg_npz_path(cx_subject)
    if os.path.exists(npz_path):
        try:
            with np.load(npz_path) as data:
                lh_key = "sphere_left" if "sphere_left" in data else "left"
                rh_key = "sphere_right" if "sphere_right" in data else "right"
                lh = np.asarray(data[lh_key])
                rh = np.asarray(data[rh_key])
            if _valid(lh, rh):
                return _normalize_sphere_pts(lh), _normalize_sphere_pts(rh)
        except Exception:
            pass

    # 2. Surfaces directory GIFTI (sphere_reg or sphere.reg)
    try:
        surfs = database.db.get_paths(cx_subject)["surfs"]
        for key in ("sphere_reg", "sphere.reg"):
            if key in surfs and "lh" in surfs[key] and "rh" in surfs[key]:
                lh, _ = database.db.get_surf(cx_subject, key, hemisphere="lh")
                rh, _ = database.db.get_surf(cx_subject, key, hemisphere="rh")
                if _valid(lh, rh):
                    return _normalize_sphere_pts(lh), _normalize_sphere_pts(rh)
    except Exception:
        pass

    # 3. FreeSurfer $SUBJECTS_DIR
    fs_dir = freesurfer_subject_dir or os.environ.get("SUBJECTS_DIR")
    fs_name = fs_subject or cx_subject
    if fs_dir:
        lh_file = get_paths(fs_name, "lh", "surf", freesurfer_subject_dir=fs_dir).format(
            name="sphere.reg"
        )
        rh_file = get_paths(fs_name, "rh", "surf", freesurfer_subject_dir=fs_dir).format(
            name="sphere.reg"
        )
        if os.path.exists(lh_file) and os.path.exists(rh_file):
            try:
                lh, _ = parse_surf(lh_file)
                rh, _ = parse_surf(rh_file)
                if _valid(lh, rh):
                    return _normalize_sphere_pts(lh), _normalize_sphere_pts(rh)
            except Exception:
                pass

    # 4. Cached HCP / fsaverage standard spheres (never downloads implicitly)
    space_map = {
        "32k_fs_LR": "fs_LR_32k",
        "fsaverage5": "fsaverage5",
        "fsaverage6": "fsaverage6",
    }
    if cx_subject in space_map:
        try:
            from . import hcp

            lh_file = hcp.ensure_sphere_files(space_map[cx_subject], "L", download=False)
            rh_file = hcp.ensure_sphere_files(space_map[cx_subject], "R", download=False)
            lh_gii: Any = nibabel.load(str(lh_file))
            rh_gii: Any = nibabel.load(str(rh_file))
            lh_pts = lh_gii.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
            rh_pts = rh_gii.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
            lh = lh_pts[0].data if lh_pts else lh_gii.darrays[0].data
            rh = rh_pts[0].data if rh_pts else rh_gii.darrays[0].data
            if _valid(lh, rh):
                return _normalize_sphere_pts(lh), _normalize_sphere_pts(rh)
        except Exception:
            pass

    return None


def _read_sphere_reg(subject, hemi, subjects_dir=None):
    """Read the registered sphere (``?h.sphere.reg``) vertex coordinates.

    These are the coordinates on which freesurfer's spherical registration
    defines the cross-subject vertex correspondence used by ``mri_surf2surf``.

    Parameters
    ----------
    subject : str
        Freesurfer (or pycortex) subject name.
    hemi : str in ("lh", "rh")
        Hemisphere.
    subjects_dir : str, optional
        Freesurfer subjects directory. Defaults to the environment variable
        $SUBJECTS_DIR if None. Falls back to the pycortex filestore when
        ``subjects_dir`` is not passed and ``?h.sphere.reg`` is not found in
        ``$SUBJECTS_DIR``.

    Returns
    -------
    pts : ndarray, shape (n_verts, 3)
        Registered sphere vertex coordinates for this subject/hemisphere.
    """
    if subjects_dir is not None or "SUBJECTS_DIR" in os.environ:
        surf_file = get_paths(subject, hemi, 'surf',
                              freesurfer_subject_dir=subjects_dir).format(
                                  name='sphere.reg')
        if os.path.exists(surf_file) or subjects_dir is not None:
            pts, _ = parse_surf(surf_file)
            return _normalize_sphere_pts(pts)

    npz_path = _sphere_reg_npz_path(subject)
    if os.path.exists(npz_path):
        with np.load(npz_path) as data:
            pref_key = "sphere_left" if hemi == "lh" else "sphere_right"
            alt_key = "left" if hemi == "lh" else "right"
            key = pref_key if pref_key in data else alt_key
            return _normalize_sphere_pts(np.asarray(data[key]))

    try:
        surfs = database.db.get_paths(subject)["surfs"]
        for surf_key in ("sphere_reg", "sphere.reg"):
            if surf_key in surfs and hemi in surfs[surf_key]:
                pts, _ = database.db.get_surf(subject, surf_key, hemisphere=hemi)
                return _normalize_sphere_pts(pts)
    except Exception:
        pass

    surf_file = get_paths(subject, hemi, 'surf',
                          freesurfer_subject_dir=subjects_dir).format(
                              name='sphere.reg')
    pts, _ = parse_surf(surf_file)
    return _normalize_sphere_pts(pts)


def _surf2surf_nnfr_matrix(src_sphere, trg_sphere):
    """Build the freesurfer ``nnfr`` surf2surf matrix from sphere coordinates.

    Implements freesurfer's nearest-neighbor, forward-and-reverse (``nnfr``)
    mapping directly from the registered-sphere geometry:

    * **Forward**: every target vertex draws its value from its single nearest
      source vertex on the sphere. This guarantees every target gets a value.
    * **Reverse**: any source vertex that was *not* selected by some target in
      the forward pass (an "orphan") is folded into its nearest target vertex,
      so that no source vertex's data is silently dropped. This is the
      "forward and reverse" part of ``nnfr`` and is what makes downsampling
      (e.g. to a coarser subject) an average rather than a subsampling.

    Each target row is then renormalized so that it is the *mean* of its
    contributing source vertices.

    Parameters
    ----------
    src_sphere : ndarray, shape (n_src, 3)
        Source ``sphere.reg`` vertex coordinates.
    trg_sphere : ndarray, shape (n_trg, 3)
        Target ``sphere.reg`` vertex coordinates.

    Returns
    -------
    matrix : scipy.sparse.csr_matrix, shape (n_trg, n_src)
        Linear operator mapping source vertex data to target vertex data via
        ``target_data = matrix.dot(source_data)``.

    Notes
    -----
    For ordinary subjects (and full-resolution ``fsaverage``), the resulting
    matrix reproduces ``mri_surf2surf`` bit-for-bit, because the spheres are
    irregular enough that nearest-neighbor assignment is unambiguous.

    The icosahedrally-subsampled targets (``fsaverage6``/``5``/``4``/``3``)
    are the one exception: their meshes are perfectly regular, so a sizeable
    number of fine vertices land *exactly* equidistant between two coarse
    target vertices. Freesurfer breaks these exact ties using its internal
    vertex ordering, which this implementation does not reproduce. The result
    is that a small fraction (~0.3-2%) of coarse vertices average a different,
    equidistant neighbor, giving correlations of ~0.997-0.9999 rather than an
    exact match. The numerical difference is tiny (the alternative neighbor is
    the same distance away) and not worth chasing freesurfer's tie-breaking
    bookkeeping to eliminate.
    """
    src_sphere = np.asarray(src_sphere)
    trg_sphere = np.asarray(trg_sphere)
    n_src = len(src_sphere)
    n_trg = len(trg_sphere)

    # Forward: each target vertex -> its nearest source vertex.
    _, fwd_src = KDTree(src_sphere).query(trg_sphere, k=1)
    # Reverse: each source vertex -> its nearest target vertex.
    _, rev_trg = KDTree(trg_sphere).query(src_sphere, k=1)

    # Orphan source vertices are those not chosen by any target's forward
    # mapping; fold them into their nearest target so their data is preserved.
    used = np.zeros(n_src, dtype=bool)
    used[fwd_src] = True
    orphan = np.flatnonzero(~used)

    rows = np.concatenate([np.arange(n_trg), rev_trg[orphan]])
    cols = np.concatenate([fwd_src, orphan])
    matrix = coo_matrix((np.ones(len(rows)), (rows, cols)),
                        shape=(n_trg, n_src)).tocsr()
    # A target/source pair can be added by both passes; collapse duplicates.
    matrix.sum_duplicates()

    # Renormalize each row so the target value is the mean of its sources.
    # Done in place on the CSR data array (which is laid out row by row) to
    # avoid building a diagonal matrix and a sparse matmul.
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    matrix.data /= np.repeat(row_sums, np.diff(matrix.indptr))
    return matrix


# Legacy keyword arguments accepted by the old (regression-based)
# implementation of ``get_mri_surf2surf_matrix``; kept only so existing
# callers do not break.
_SURF2SURF_LEGACY_KWARGS = frozenset(
    ('n_neighbors', 'random_state', 'n_test_images', 'coef_threshold',
     'renormalize'))


def get_mri_surf2surf_matrix(source_subj, hemi, surface_type=None,
                             target_subj='fsaverage', subjects_dir=None,
                             **kwargs):
    """Create a sparse matrix implementing freesurfer's ``mri_surf2surf``.

    A surface-to-surface resampling is a linear, highly localized transform
    between two subjects' vertex spaces. Freesurfer defines this mapping
    entirely from the spherical registration (``?h.sphere.reg``): for each
    target vertex it takes the value of its nearest source vertex, and it
    additionally averages in any source vertex that no target selected, so
    that no source data is lost (the ``nnfr`` -- nearest-neighbor,
    forward-and-reverse -- method).

    This implementation builds that matrix directly from the registered-sphere
    geometry with two nearest-neighbor queries (see
    :func:`_surf2surf_nnfr_matrix`). It is exact for ordinary subjects and
    full-resolution ``fsaverage``, requires no calls to the ``mri_surf2surf``
    binary, and is deterministic. (The previous implementation reverse
    -engineered the matrix by probing ``mri_surf2surf`` with random test images
    and solving a per-vertex least-squares problem.)

    Parameters
    ----------
    source_subj : str
        Freesurfer name of the source subject.
    hemi : str in ("lh", "rh")
        Hemisphere.
    surface_type : str, optional
        Ignored. Retained for backwards compatibility with the previous
        signature. The surf2surf correspondence depends only on the spherical
        registration and is therefore identical for every surface
        (``white``/``pial``/``inflated``/...) of a given subject.
    target_subj : str, default "fsaverage"
        Freesurfer name of the target subject.
    subjects_dir : str, default os.environ["SUBJECTS_DIR"]
        The freesurfer subjects directory.

    Returns
    -------
    matrix : scipy.sparse.csr_matrix, shape (n_target_verts, n_source_verts)
        Apply with ``target_data = matrix.dot(source_data)``.

    Notes
    -----
    See :func:`_surf2surf_nnfr_matrix` for the algorithm and for the one known
    caveat (exact tie-breaking on the regular icosahedral targets such as
    ``fsaverage6``).
    """
    legacy = _SURF2SURF_LEGACY_KWARGS.intersection(kwargs)
    if legacy:
        warnings.warn(
            "get_mri_surf2surf_matrix no longer uses the regression-based "
            "parameters {}; they are ignored. The matrix is now built "
            "directly from the spherical registration.".format(sorted(legacy)),
            DeprecationWarning, stacklevel=2)
    unexpected = set(kwargs) - _SURF2SURF_LEGACY_KWARGS
    if unexpected:
        raise TypeError(
            "get_mri_surf2surf_matrix got unexpected keyword argument(s) "
            "{}".format(sorted(unexpected)))

    src_sphere = _read_sphere_reg(source_subj, hemi, subjects_dir)
    trg_sphere = _read_sphere_reg(target_subj, hemi, subjects_dir)
    return _surf2surf_nnfr_matrix(src_sphere, trg_sphere)


def get_curv(fs_subject, hemi, type='wm', freesurfer_subject_dir=None):
    """Load freesurfer curv file for a freesurfer subject

    Parameters
    ----------
    fs_subject : str
        freesurfer subject identifier
    hemi : str
        'lh' or 'rh' for left or right hemisphere, respectively
    type : str
        'wm' or other type of surface (e.g. 'fiducial' or 'pial')
    freesurfer_subject_dir : str
        directory for Freesurfer subjects (defaults to value for the
        environment variable $SUBJECTS_DIR if None)

    Returns
    -------
    curv : ndarray
        Per-vertex curvature (or other surface-info) values for this subject
        and hemisphere.
    """
    if type == "wm":
        curv_file = get_paths(fs_subject, hemi, 'curv', freesurfer_subject_dir=freesurfer_subject_dir).format(name='')
    else:
        curv_file = get_paths(fs_subject, hemi, 'curv', freesurfer_subject_dir=freesurfer_subject_dir).format(name='.'+type)

    return parse_curv(curv_file)


def show_surf(subject, hemi, type, patch=None, curv=True, freesurfer_subject_dir=None):
    """Show a surface from a Freesurfer subject directory

    Parameters
    ----------
    subject : str
        Freesurfer subject name
    hemi : str ['lh' | 'rh']
        Left or right hemisphere
    type :

    patch :

    curv : bool

    freesurfer_subject_dir :

    Returns
    -------
    fig : mayavi figure
        The mayavi figure the surface was plotted into.
    surf : mayavi surface object
        The rendered surface object within `fig`.
    """
    warnings.warn(('Deprecated and probably broken! Try `cortex.segment.show_surf()`\n'
                  'which uses a third-party program (meshlab, available for linux & mac\n'
                  'instead of buggy mayavi code!'))
    from mayavi import mlab
    from tvtk.api import tvtk

    pts, polys, idx = get_surf(subject, hemi, type, patch, freesurfer_subject_dir=freesurfer_subject_dir)
    if curv:
        curv = get_curv(subject, hemi, freesurfer_subject_dir=freesurfer_subject_dir)
    else:
        curv = idx

    fig = mlab.figure()
    src = mlab.pipeline.triangular_mesh_source(pts[:,0], pts[:,1], pts[:,2], polys, scalars=curv, figure=fig)
    norms = mlab.pipeline.poly_data_normals(src, figure=fig)
    norms.filter.splitting = False
    surf = mlab.pipeline.surface(norms, figure=fig)
    surf.parent.scalar_lut_manager.set(lut_mode='RdBu', data_range=[-1,1], use_default_range=False)

    cursors = mlab.pipeline.scalar_scatter([0], [0], [0])
    glyphs = mlab.pipeline.glyph(cursors, figure=fig)
    glyphs.glyph.glyph_source.glyph_source = glyphs.glyph.glyph_source.glyph_dict['axes']

    fig.scene.background = (0,0,0)
    fig.scene.interactor.interactor_style = tvtk.InteractorStyleTerrain()

    path = os.path.join(os.environ['SUBJECTS_DIR'], subject)
    def picker_callback(picker):
        if picker.actor in surf.actor.actors:
            npts = np.append(cursors.data.points.to_array(), [pts[picker.point_id]], axis=0)
            cursors.data.points = npts
            print(picker.point_id)
            x, y, z = pts[picker.point_id]
            with open(os.path.join(path, 'tmp', 'edit.dat'), 'w') as fp:
                fp.write('%f %f %f\n'%(x, y, z))

    picker = fig.on_mouse_pick(picker_callback)
    picker.tolerance = 0.01
    mlab.show()
    return fig, surf

def write_dot(fname, pts, polys, name="test"):
    """Write a mesh's edge graph out as a Graphviz .dot file.

    Parameters
    ----------
    fname : str
        Path to write the .dot file to.
    pts : ndarray
        Vertex coordinates, used to compute edge lengths.
    polys : ndarray
        Triangle faces defining the mesh's edges.
    name : str, optional
        Name to give the graph in the .dot file. Default is "test".

    Returns
    -------
    None
    """
    
    import networkx as nx
    def iter_surfedges(tris):
        for a,b,c in tris:
            yield a,b
            yield b,c
            yield a,c
    graph = nx.Graph()
    graph.add_edges_from(iter_surfedges(polys))
    lengths = []
    with open(fname, "w") as fp:
        fp.write("graph %s {\n"%name)
        fp.write('node [shape=point,label=""];\n')
        for a, b in graph.edges_iter():
            l = np.sqrt(((pts[a] - pts[b])**2).sum(-1))
            lengths.append(l)
            fp.write("%s -- %s [len=%f];\n"%(a, b, l))
        fp.write("maxiter=1000000;\n")
        fp.write("}")


def read_dot(fname, pts):
    """Read 2D vertex layout positions back out of a Graphviz .dot file.

    Parameters
    ----------
    fname : str
        Path to a .dot file previously written by `write_dot` and laid out
        by Graphviz.
    pts : array-like
        Only used for its length, to preallocate the output array.

    Returns
    -------
    data : ndarray, shape (len(pts), 2)
        2D (x, y) layout position for each vertex.
    """
    import re
    parse = re.compile(r'\s(\d+)\s\[label="", pos="([\d\.]+),([\d\.]+)".*];')
    data = np.zeros((len(pts), 2))
    with open(fname) as fp:
        fp.readline()
        fp.readline()
        fp.readline()
        fp.readline()
        el = fp.readline().split(' ')
        while el[1] != '--':
            x, y = el[2][5:-2].split(',')
            data[int(el[0][1:])] = float(x), float(y)
            el = fp.readline().split(' ')
    return data


def write_decimated(path, pts, polys):
    """Decimate a surface mesh and write it out as a freesurfer surface plus
    a matching full-resolution patch file.

    Parameters
    ----------
    path : str
        Path prefix to write to; `.smoothwm` and `.full.patch.3d` suffixes
        are appended for the surface and patch files, respectively.
    pts : ndarray
        Vertex coordinates of the mesh to decimate.
    polys : ndarray
        Triangle faces of the mesh to decimate.

    Returns
    -------
    None
        Writes `path + '.smoothwm'` and `path + '.full.patch.3d'` as a side
        effect; has no return value.
    """
    from .polyutils import boundary_edges, decimate
    dpts, dpolys = decimate(pts, polys)
    write_surf(path+'.smoothwm', dpts, dpolys)
    edges = boundary_edges(dpolys)
    data = np.zeros((len(dpts),), dtype=[('vert', '>i4'), ('x', '>f4'), ('y', '>f4'), ('z', '>f4')])
    data['vert'] = np.arange(len(dpts))+1
    data['vert'][edges] *= -1
    data['x'] = dpts[:,0]
    data['y'] = dpts[:,1]
    data['z'] = dpts[:,2]
    with open(path+'.full.patch.3d', 'w') as fp:
        fp.write(struct.pack('>i', -1))
        fp.write(struct.pack('>i', len(dpts)))
        fp.write(data.tobytes())


class SpringLayout:
    """Relaxes a mesh's vertex positions using a spring-force model, where
    each edge acts as a spring with its rest length set by the distance
    between the corresponding vertices in a (possibly different) reference
    mesh `dpts`.

    Parameters
    ----------
    pts : ndarray
        Initial vertex coordinates to relax.
    polys : ndarray
        Triangle faces defining the mesh's edges/springs.
    dpts : ndarray, optional
        Vertex coordinates used to set each spring's rest (target) length.
        Defaults to `pts`, i.e. the mesh starts at its own rest lengths.
    pins : array-like, optional
        Indices of vertices that should remain fixed (not moved) during
        relaxation.
    stepsize : float, optional
        Step size used to scale vertex movement at each iteration. Default 1.
    neighborhood : int, optional
        Number of times to expand each vertex's neighbor set by one more hop,
        widening the set of springs attached to it. Default 0 (immediate
        mesh neighbors only).
    """
    def __init__(self, pts, polys, dpts=None, pins=None, stepsize=1, neighborhood=0):
        self.pts = pts
        self.polys = polys
        self.stepsize = stepsize
        pinmask = np.zeros((len(pts),), dtype=bool)
        if isinstance(pins, (list, set, np.ndarray)):
            pinmask[pins] = True
        self.pins = pinmask
        self.neighbors = [set() for _ in range(len(pts))]

        for i, j, k in polys:
            self.neighbors[i].add(j)
            self.neighbors[i].add(k)
            self.neighbors[j].add(i)
            self.neighbors[j].add(k)
            self.neighbors[k].add(i)
            self.neighbors[k].add(j)

        for _ in range(neighborhood):
            _neighbors = copy.deepcopy(self.neighbors)
            for v, neighbors in enumerate(self.neighbors):
                for n in neighbors:
                    _neighbors[v] |= self.neighbors[n]
            self.neighbors = _neighbors

        for i in range(len(self.neighbors)):
            self.neighbors[i] = list(self.neighbors[i] - set([i]))

        if dpts is None:
            dpts = pts

        #self.kdt = cKDTree(self.pts)
        self._next = self.pts.copy()

        width = max(len(n) for n in self.neighbors)
        self._mask = np.zeros((len(pts), width), dtype=bool)
        self._move = np.zeros((len(pts), width, 3))
        #self._mean = np.zeros((len(pts), width))
        self._num = np.zeros((len(pts),))
        self._dists = []
        self._idx = []
        for i, n in enumerate(self.neighbors):
            self._mask[i, :len(n)] = True
            self._dists.append(np.sqrt(((dpts[n] - dpts[i])**2).sum(-1)))
            self._idx.append(np.ones((len(n),))*i)
            self._num[i] = len(n)
        self._dists = np.hstack(self._dists)
        self._idx = np.hstack(self._idx).astype(np.uint)
        self._neigh = np.hstack(self.neighbors).astype(np.uint)
        self.figure = None

    def _spring(self):
        svec = self.pts[self._neigh] - self.pts[self._idx]
        slen = np.sqrt((svec**2).sum(-1))
        force = (slen - self._dists) # / self._dists
        svec /= slen[:,np.newaxis]
        fvec = force[:, np.newaxis] * svec
        self._move[self._mask] = self.stepsize * fvec
        return self._move.sum(1) / self._num[:, np.newaxis]

    def _estatic(self, idx):
        dist, neighbors = self.kdt.query(self.pts[idx], k=20)
        valid = dist > 0
        mag = self.stepsize * (1 / dist)
        diff = self.pts[neighbors] - self.pts[idx]
        return (mag[valid] * diff[valid].T).T.mean(0)

    def step(self):
        move = self._spring()[~self.pins]
        self._next[~self.pins] += move #+ self._estatic(i)
        self.pts = self._next.copy()
        return dict(x=self.pts[:,0],y=self.pts[:, 1], z=self.pts[:,2]), move
        #self.kdt = cKDTree(self.pts)

    def run(self, n=1000):
        for _ in range(n):
            self.step()
            print(_)

    def view_step(self):
        from mayavi import mlab
        if self.figure is None:
            self.figure = mlab.triangular_mesh(self.pts[:,0], self.pts[:,1], self.pts[:,2], self.polys, representation='wireframe')
        self.step()
        self.figure.mlab_source.set(x=self.pts[:,0], y=self.pts[:,1], z=self.pts[:,2])

def stretch_mwall(pts, polys, mwall):
    """Stretch the medial wall vertices of an inflated surface out into a
    flat disc, as a starting point for flattening.

    Parameters
    ----------
    pts : ndarray
        Vertex coordinates of the (typically inflated) surface.
    polys : ndarray
        Triangle faces of the surface.
    mwall : array-like
        Indices of the medial wall vertices to stretch out.

    Returns
    -------
    layout : SpringLayout
        A `SpringLayout` initialized with the medial wall vertices pinned at
        their new, stretched-out positions and the original `pts` as the
        rest-length reference, ready to be relaxed with `.run()`.
    """
    inflated = pts.copy()
    center = pts[mwall].mean(0)
    radius = max((pts.max(0) - pts.min(0))[1:])
    angles = np.arctan2(pts[mwall][:,2], pts[mwall][:,1])
    pts[mwall, 0] = center[0]
    pts[mwall, 1] = radius * np.cos(angles) + center[1]
    pts[mwall, 2] = radius * np.sin(angles) + center[2]
    return SpringLayout(pts, polys, inflated, pins=mwall)


def _n_vertices_ico(icoorder: int) -> int:
    return 4 ** icoorder * 10 + 2


# Precomputed upsampling neighbor arrays bundled with pycortex (see
# ``_get_upsample_neighbors``). ``NpzFile`` keyed by ``"{hemi}_ico{order}"``.
_UPSAMPLE_NEIGHBORS_FILE = os.path.join(
    os.path.dirname(__file__), "data", "upsample_fsaverage_neighbors.npz")


@functools.lru_cache(maxsize=1)
def _load_upsample_neighbors_bundle() -> Mapping[str, npt.NDArray]:
    """Load (once) the neighbor arrays bundled with pycortex, or {} if absent."""
    if os.path.exists(_UPSAMPLE_NEIGHBORS_FILE):
        return np.load(_UPSAMPLE_NEIGHBORS_FILE)
    return {}


def _get_upsample_neighbors(
        hemi: str, ico_order: int, freesurfer_subjects_dir: Optional[str] = None
) -> npt.NDArray[np.integer]:
    """Nearest low-res neighbor index for each extra fsaverage vertex.

    Maps every full-``fsaverage`` vertex beyond the first ``n_ico`` (i.e. the
    ones absent from ``fsaverage{ico_order}``) to its nearest ``fsaverage``
    -sphere neighbor among those first ``n_ico`` vertices. This index array is a
    fixed property of the standard fsaverage tessellation -- it depends only on
    ``(hemi, ico_order)``, never on the data -- so it is precomputed.

    Resolution order:

    1. the arrays bundled with pycortex (covers the common fsaverage5/6 case, so
       no FreeSurfer install or ``$SUBJECTS_DIR`` is required);
    2. a previously cached array in the pycortex user cache dir;
    3. otherwise it is computed from the fsaverage ``?h.sphere.reg`` (which needs
       ``freesurfer_subjects_dir``/``$SUBJECTS_DIR``) and cached for next time.
    """
    key = f"{hemi}_ico{ico_order}"

    # 1. Bundled with the package.
    bundle = _load_upsample_neighbors_bundle()
    if key in bundle:
        return np.asarray(bundle[key])

    # 2. User cache.
    cache_dir = os.path.join(appdirs.user_cache_dir("pycortex"),
                             "upsample_fsaverage")
    cache_path = os.path.join(cache_dir, key + ".npy")
    if os.path.exists(cache_path):
        return np.load(cache_path)

    # 3. Compute from the fsaverage sphere and cache.
    if freesurfer_subjects_dir is None:
        freesurfer_subjects_dir = os.environ.get("SUBJECTS_DIR", None)
    if freesurfer_subjects_dir is None:
        raise ValueError(
            f"Upsampling neighbors for fsaverage{ico_order} are not bundled "
            "with pycortex and have not been cached yet. Set $SUBJECTS_DIR (or "
            "pass freesurfer_subjects_dir) so they can be computed from the "
            "fsaverage ?h.sphere.reg.")
    n_ico = _n_vertices_ico(ico_order)
    pts, _ = nibabel.freesurfer.read_geometry(
        os.path.join(freesurfer_subjects_dir, "fsaverage", "surf",
                     f"{hemi}.sphere.reg"))
    _, neighbors = KDTree(pts[:n_ico]).query(pts[n_ico:], k=1)
    neighbors = cast(npt.NDArray[np.integer], neighbors)
    dtype: type[np.integer] = np.uint16 if neighbors.max() < 65536 else np.int64
    neighbors = neighbors.astype(dtype)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(cache_path, neighbors)
    return neighbors


def upsample_to_fsaverage(
        data: npt.NDArray,
        data_space: str = "fsaverage6",
        freesurfer_subjects_dir: Optional[str] = None,
) -> npt.NDArray:
    """Project data from fsaverage6 (or other fsaverage surface) to fsaverage to
    visualize it in pycortex.

    Parameters
    ----------
    data : array (n_samples, n_vertices)
        Data in space `space`. The first n_vertices/2 vertices correspond to the left
        hemisphere, and the last n_vertices/2 vertices correspond to the right
        hemisphere.
    data_space : str
        One of fsaverage[1-6], corresponding to the source template space of `data`.
    freesurfer_subjects_dir : str or None
        Path to Freesurfer subjects directory. Only needed for source spaces
        whose neighbor arrays are neither bundled with pycortex (fsaverage5 and
        fsaverage6 are) nor already cached; in that case it defaults to the
        ``$SUBJECTS_DIR`` environment variable.

    Returns
    -------
    projected_data : array (n_samples, 327684)
        Data projected to fsaverage(7).

    Notes
    -----
    Data in the lower resolution fsaverage template is upsampled to the full resolution
    fsaverage template by nearest-neighbor interpolation. To project the data from a
    lower resolution version of fsaverage, this code exploits the structure of fsaverage
    surfaces. (That is, each hemisphere in fsaverage6 corresponds to the first
    40,962 vertices of fsaverage; fsaverage5 corresponds to the first 10,242 vertices of
    fsaverage, etc.)

    The per-vertex nearest-neighbor mapping is a fixed property of the fsaverage
    tessellation, so it is precomputed (see :func:`_get_upsample_neighbors`).
    For the common fsaverage5/fsaverage6 sources the arrays ship with pycortex,
    so neither FreeSurfer nor ``$SUBJECTS_DIR`` is required.
    """
    ico_order = int(data_space[-1])
    n_ico_vertices = _n_vertices_ico(ico_order)
    ndim = data.ndim
    data = np.atleast_2d(data)
    _, n_vertices = data.shape
    if n_vertices != 2 * n_ico_vertices:
        raise ValueError(
            f"data has {n_vertices} vertices, but {2 * n_ico_vertices} "
            f"are expected for both hemispheres in {data_space}"
        )

    data_hemi = np.split(data, 2, axis=-1)
    hemis = ["lh", "rh"]
    projected_data = []
    for hemi, dt in zip(hemis, data_hemi):
        neighbors = _get_upsample_neighbors(
            hemi, ico_order, freesurfer_subjects_dir)
        # Fill the extra fsaverage vertices from their nearest low-res neighbor.
        projected_data.append(
            np.concatenate([dt, dt[:, neighbors]], axis=-1)
        )
    projected_data = np.hstack(projected_data)
    if ndim == 1:
        projected_data = projected_data[0]
    return projected_data


# aseg partition labels (up to 256 only)
fs_aseg_dict = {'Unknown': 0,
                'Left-Cerebral-Exterior': 1,
                'Left-Cerebral-White-Matter': 2,
                'Left-Cerebral-Cortex': 3,
                'Left-Lateral-Ventricle': 4,
                'Left-Inf-Lat-Vent': 5,
                'Left-Cerebellum-Exterior': 6,
                'Left-Cerebellum-White-Matter': 7,
                'Left-Cerebellum-Cortex': 8,
                'Left-Thalamus': 9,
                'Left-Thalamus-Proper': 10,
                'Left-Caudate': 11,
                'Left-Putamen': 12,
                'Left-Pallidum': 13,
                '3rd-Ventricle': 14,
                '4th-Ventricle': 15,
                'Brain-Stem': 16,
                'Left-Hippocampus': 17,
                'Left-Amygdala': 18,
                'Left-Insula': 19,
                'Left-Operculum': 20,
                'Line-1': 21,
                'Line-2': 22,
                'Line-3': 23,
                'CSF': 24,
                'Left-Lesion': 25,
                'Left-Accumbens-area': 26,
                'Left-Substancia-Nigra': 27,
                'Left-VentralDC': 28,
                'Left-undetermined': 29,
                'Left-vessel': 30,
                'Left-choroid-plexus': 31,
                'Left-F3orb': 32,
                'Left-lOg': 33,
                'Left-aOg': 34,
                'Left-mOg': 35,
                'Left-pOg': 36,
                'Left-Stellate': 37,
                'Left-Porg': 38,
                'Left-Aorg': 39,
                'Right-Cerebral-Exterior': 40,
                'Right-Cerebral-White-Matter': 41,
                'Right-Cerebral-Cortex': 42,
                'Right-Lateral-Ventricle': 43,
                'Right-Inf-Lat-Vent': 44,
                'Right-Cerebellum-Exterior': 45,
                'Right-Cerebellum-White-Matter': 46,
                'Right-Cerebellum-Cortex': 47,
                'Right-Thalamus': 48,
                'Right-Thalamus-Proper': 49,
                'Right-Caudate': 50,
                'Right-Putamen': 51,
                'Right-Pallidum': 52,
                'Right-Hippocampus': 53,
                'Right-Amygdala': 54,
                'Right-Insula': 55,
                'Right-Operculum': 56,
                'Right-Lesion': 57,
                'Right-Accumbens-area': 58,
                'Right-Substancia-Nigra': 59,
                'Right-VentralDC': 60,
                'Right-undetermined': 61,
                'Right-vessel': 62,
                'Right-choroid-plexus': 63,
                'Right-F3orb': 64,
                'Right-lOg': 65,
                'Right-aOg': 66,
                'Right-mOg': 67,
                'Right-pOg': 68,
                'Right-Stellate': 69,
                'Right-Porg': 70,
                'Right-Aorg': 71,
                '5th-Ventricle': 72,
                'Left-Interior': 73,
                'Right-Interior': 74,
                'Left-Lateral-Ventricles': 75,
                'Right-Lateral-Ventricles': 76,
                'WM-hypointensities': 77,
                'Left-WM-hypointensities': 78,
                'Right-WM-hypointensities': 79,
                'non-WM-hypointensities': 80,
                'Left-non-WM-hypointensities': 81,
                'Right-non-WM-hypointensities': 82,
                'Left-F1': 83,
                'Right-F1': 84,
                'Optic-Chiasm': 85,
                'Corpus_Callosum': 86,
                'Left-Amygdala-Anterior': 96,
                'Right-Amygdala-Anterior': 97,
                'Dura': 98,
                'Left-wm-intensity-abnormality': 100,
                'Left-caudate-intensity-abnormality': 101,
                'Left-putamen-intensity-abnormality': 102,
                'Left-accumbens-intensity-abnormality': 103,
                'Left-pallidum-intensity-abnormality': 104,
                'Left-amygdala-intensity-abnormality': 105,
                'Left-hippocampus-intensity-abnormality': 106,
                'Left-thalamus-intensity-abnormality': 107,
                'Left-VDC-intensity-abnormality': 108,
                'Right-wm-intensity-abnormality': 109,
                'Right-caudate-intensity-abnormality': 110,
                'Right-putamen-intensity-abnormality': 111,
                'Right-accumbens-intensity-abnormality': 112,
                'Right-pallidum-intensity-abnormality': 113,
                'Right-amygdala-intensity-abnormality': 114,
                'Right-hippocampus-intensity-abnormality': 115,
                'Right-thalamus-intensity-abnormality': 116,
                'Right-VDC-intensity-abnormality': 117,
                'Epidermis': 118,
                'Conn-Tissue': 119,
                'SC-Fat/Muscle': 120,
                'Cranium': 121,
                'CSF-SA': 122,
                'Muscle': 123,
                'Ear': 124,
                'Adipose': 125,
                'Spinal-Cord': 126,
                'Soft-Tissue': 127,
                'Nerve': 128,
                'Bone': 129,
                'Air': 130,
                'Orbital-Fat': 131,
                'Tongue': 132,
                'Nasal-Structures': 133,
                'Globe': 134,
                'Teeth': 135,
                'Left-Caudate/Putamen': 136,
                'Right-Caudate/Putamen': 137,
                'Left-Claustrum': 138,
                'Right-Claustrum': 139,
                'Cornea': 140,
                'Diploe': 142,
                'Vitreous-Humor': 143,
                'Lens': 144,
                'Aqueous-Humor': 145,
                'Outer-Table': 146,
                'Inner-Table': 147,
                'Periosteum': 148,
                'Endosteum': 149,
                'R/C/S': 150,
                'Iris': 151,
                'SC-Adipose/Muscle': 152,
                'SC-Tissue': 153,
                'Orbital-Adipose': 154,
                'Left-IntCapsule-Ant': 155,
                'Right-IntCapsule-Ant': 156,
                'Left-IntCapsule-Pos': 157,
                'Right-IntCapsule-Pos': 158,
                'Left-Cerebral-WM-unmyelinated': 159,
                'Right-Cerebral-WM-unmyelinated': 160,
                'Left-Cerebral-WM-myelinated': 161,
                'Right-Cerebral-WM-myelinated': 162,
                'Left-Subcortical-Gray-Matter': 163,
                'Right-Subcortical-Gray-Matter': 164,
                'Skull': 165,
                'Posterior-fossa': 166,
                'Scalp': 167,
                'Hematoma': 168,
                'Left-Cortical-Dysplasia': 180,
                'Right-Cortical-Dysplasia': 181,
                'Left-hippocampal_fissure': 193,
                'Left-CADG-head': 194,
                'Left-subiculum': 195,
                'Left-fimbria': 196,
                'Right-hippocampal_fissure': 197,
                'Right-CADG-head': 198,
                'Right-subiculum': 199,
                'Right-fimbria': 200,
                'alveus': 201,
                'perforant_pathway': 202,
                'parasubiculum': 203,
                'presubiculum': 204,
                'subiculum': 205,
                'CA1': 206,
                'CA2': 207,
                'CA3': 208,
                'CA4': 209,
                'GC-DG': 210,
                'HATA': 211,
                'fimbria': 212,
                'lateral_ventricle': 213,
                'molecular_layer_HP': 214,
                'hippocampal_fissure': 215,
                'entorhinal_cortex': 216,
                'molecular_layer_subiculum': 217,
                'Amygdala': 218,
                'Cerebral_White_Matter': 219,
                'Cerebral_Cortex': 220,
                'Inf_Lat_Vent': 221,
                'Perirhinal': 222,
                'Cerebral_White_Matter_Edge': 223,
                'Background': 224,
                'Ectorhinal': 225,
                'Fornix': 250,
                'CC_Posterior': 251,
                'CC_Mid_Posterior': 252,
                'CC_Central': 253,
                'CC_Mid_Anterior': 254,
                'CC_Anterior': 255}

if __name__ == "__main__":
    import sys
    show_surf(sys.argv[1], sys.argv[2], sys.argv[3])
