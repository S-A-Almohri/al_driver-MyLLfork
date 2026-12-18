#!/usr/bin/env python
"""
Compute-node entry point for D-optimality maxvol + pseudo-inverse.

Builds A_atomic from the training design matrix, then:
  1. Drops exact-zero columns (energy offsets on force-only A)
  2. If still rank-deficient (np.linalg.matrix_rank, production default tol),
     drops extra dependent columns via QR with column pivoting
  3. Runs plain maxvol on the full-rank column subset

Writes:
  - A_atomic.txt
  - kept_columns.txt          (original A_atomic column indices to keep)
  - dropped_qr_dependent.txt  (optional; QR-dropped original indices)
  - inverse_A_subset.npy      (n_kept x n_kept)
  - maxvol_pivots.txt
  - dopt_maxvol.log

No SVD feature truncation: dropped columns stay in the original basis.
Candidates must apply the same kept_columns mask before scoring gamma.
"""

from __future__ import print_function

import argparse
import gc
import os
import sys

import numpy as np

# Allow "import gen_selections" / "import helpers" when launched from any CWD.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import gen_selections  # noqa: E402


def run_maxvol(amat_path, fm_setup, traj_list_path, component, rcond, outdir):
    """
    Stream-build A_atomic, drop null/dependent columns, maxvol, write inverse.

    Returns
    -------
    int
        Number of pivot rows selected.
    """
    if not os.path.isdir(outdir):
        os.makedirs(outdir)

    log_path = os.path.join(outdir, "dopt_maxvol.log")
    log = open(log_path, "w")

    def say(msg):
        print(msg)
        log.write(msg + "\n")
        log.flush()

    say("run_dopt_maxvol: amat_path={}".format(amat_path))
    say("run_dopt_maxvol: fm_setup={}".format(fm_setup))
    say("run_dopt_maxvol: component={}, rcond={}".format(component, rcond))
    say("run_dopt_maxvol: mode=zero-column-drop + QR rank-drop + plain maxvol "
        "(no SVD basis)")

    # A_comb at ALC>0 needs cumulative traj_list layout (ALC-0..N), not the
    # short current-only traj_list.dat that gen_ff writes for new frames.
    frame_natoms = gen_selections._frame_natoms_for_reference_amat(
        amat_path,
        fm_setup if fm_setup else None,
        traj_list_path if traj_list_path else None)
    if frame_natoms is not None:
        say("run_dopt_maxvol: FITENER layout frames = {} (expected A rows = {})"
            .format(len(frame_natoms),
                    gen_selections._expected_a_row_count(frame_natoms, True)))

    A_atomic_ref, n_feat = gen_selections._build_a_atomic_from_file(
        amat_path,
        fm_setup_path=fm_setup if fm_setup else None,
        traj_list_path=traj_list_path if traj_list_path else None,
        frame_natoms=frame_natoms,
        label="reference",
        component=component)

    say("run_dopt_maxvol: A_atomic_ref shape: {}".format(A_atomic_ref.shape))
    np.savetxt(os.path.join(outdir, "A_atomic.txt"), A_atomic_ref)

    try:
        from maxvolpy.maxvol import maxvol
    except ImportError:
        say("ERROR: maxvolpy not found. Install with: pip install maxvolpy")
        log.close()
        sys.exit(1)

    n_rows_atomic, n_cols_atomic = A_atomic_ref.shape
    if n_rows_atomic < n_cols_atomic:
        say("ERROR: A_atomic_ref is fat ({} rows < {} cols). "
            "maxvol requires a tall matrix.".format(n_rows_atomic, n_cols_atomic))
        log.close()
        sys.exit(1)

    # Drop exact-zero columns so A_work matches FITENER=false candidate width.
    col_norm = np.linalg.norm(A_atomic_ref, axis=0)
    keep = col_norm >= 1.0e-14
    drop_cols = np.where(~keep)[0]
    keep_cols = np.where(keep)[0]
    if len(drop_cols) > 0:
        say("run_dopt_maxvol: dropping {} exact-zero columns "
            "(typical: energy offsets): {}".format(
                len(drop_cols), drop_cols.tolist()))
    else:
        say("run_dopt_maxvol: no exact-zero columns to drop.")

    A_work = np.ascontiguousarray(A_atomic_ref[:, keep])
    del A_atomic_ref
    gc.collect()

    n_kept_cols = A_work.shape[1]
    say("run_dopt_maxvol: A_work shape after zero-drop: {}".format(A_work.shape))

    if n_rows_atomic < n_kept_cols:
        say("ERROR: A_work is fat after column drop ({} rows < {} cols)."
            .format(n_rows_atomic, n_kept_cols))
        log.close()
        sys.exit(1)

    # Same rank API / default tol as the previous hard abort.
    ref_rank = int(np.linalg.matrix_rank(A_work))
    say("run_dopt_maxvol: matrix_rank = {} / {}".format(ref_rank, n_kept_cols))

    if ref_rank < n_kept_cols:
        # QR pivoting selects which ref_rank columns to keep (original basis).
        try:
            from scipy.linalg import qr as scipy_qr
        except ImportError:
            say("ERROR: scipy.linalg.qr required to drop {} rank-deficient "
                "columns.".format(n_kept_cols - ref_rank))
            log.close()
            sys.exit(1)

        say("run_dopt_maxvol: rank deficiency {}; QR column pivoting to keep "
            "{} columns...".format(n_kept_cols - ref_rank, ref_rank))
        _Q, _R, piv = scipy_qr(A_work, mode="economic", pivoting=True)
        del _Q, _R
        gc.collect()

        keep_local = np.sort(np.asarray(piv[:ref_rank], dtype=int))
        drop_local = np.sort(np.asarray(piv[ref_rank:], dtype=int))
        drop_qr_orig = keep_cols[drop_local]
        keep_cols = keep_cols[keep_local]

        say("run_dopt_maxvol: QR-dropped original columns ({}): {}".format(
            len(drop_qr_orig), drop_qr_orig.tolist()))
        np.savetxt(os.path.join(outdir, "dropped_qr_dependent.txt"),
                   drop_qr_orig, fmt="%d")

        A_work = np.ascontiguousarray(A_work[:, keep_local])
        n_kept_cols = A_work.shape[1]
        say("run_dopt_maxvol: A_work shape after QR-drop: {}".format(A_work.shape))

        rank_check = int(np.linalg.matrix_rank(A_work))
        if rank_check != n_kept_cols:
            say("ERROR: still rank-deficient after QR-drop "
                "(rank {} < {} cols).".format(rank_check, n_kept_cols))
            log.close()
            sys.exit(1)
    else:
        say("run_dopt_maxvol: A_work full column rank "
            "({} == {}).".format(ref_rank, n_kept_cols))
        # Remove stale QR-drop list from a prior run in the same outdir
        stale = os.path.join(outdir, "dropped_qr_dependent.txt")
        if os.path.isfile(stale):
            os.remove(stale)

    np.savetxt(os.path.join(outdir, "kept_columns.txt"), keep_cols, fmt="%d")

    say("run_dopt_maxvol: running maxvol on A_work ({})...".format(A_work.shape))
    try:
        piv, _ = maxvol(A_work, 1.05)
    except ValueError as exc:
        say("ERROR: maxvol failed: {}".format(exc))
        log.close()
        sys.exit(1)

    piv = np.asarray(piv, dtype=int)
    a_subset = A_work[piv]
    say("run_dopt_maxvol: pivot block shape: {}".format(a_subset.shape))
    if a_subset.shape[0] != a_subset.shape[1]:
        say("ERROR: expected square D-optimal block, got {}.".format(
            a_subset.shape))
        log.close()
        sys.exit(1)

    cond_subset = np.linalg.cond(a_subset)
    say("run_dopt_maxvol: D-optimal submatrix condition number = {:.3e}".format(
        cond_subset))
    if not np.isfinite(cond_subset) or cond_subset > 1.0e14:
        say("WARNING: D-optimal submatrix is near-singular "
            "(cond = {:.3e}).".format(cond_subset))
    elif cond_subset > 1.0e10:
        say("WARNING: D-optimal submatrix is ill-conditioned "
            "(cond = {:.3e}).".format(cond_subset))

    try:
        inverse_a_subset = np.linalg.pinv(a_subset, rcond=rcond)
    except np.linalg.LinAlgError:
        say("ERROR: pseudo-inverse of D-optimal submatrix failed.")
        log.close()
        sys.exit(1)

    say("run_dopt_maxvol: inverse_A_subset shape: {} (square={})".format(
        inverse_a_subset.shape,
        inverse_a_subset.shape[0] == inverse_a_subset.shape[1]))

    del a_subset
    del A_work
    gc.collect()

    inv_path = os.path.join(outdir, "inverse_A_subset.npy")
    np.save(inv_path, inverse_a_subset)
    np.savetxt(os.path.join(outdir, "maxvol_pivots.txt"),
               piv, fmt="%d")

    say("run_dopt_maxvol: wrote {} ({} pivot rows).".format(
        inv_path, len(piv)))
    log.close()
    return len(piv)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="D-optimality maxvol job (compute-node entry point)")
    parser.add_argument("--amat", required=True,
                        help="Path to training A.txt / A_comb.txt")
    parser.add_argument("--fm-setup", default="",
                        help="Path to GEN_FF/fm_setup.in (for FITENER layout)")
    parser.add_argument("--traj-list", default="",
                        help="Path to traj_list.dat (FITENER force-row layout)")
    parser.add_argument("--component", action="store_true",
                        help="Keep fx/fy/fz as separate rows (DO_COMPONENT)")
    parser.add_argument("--rcond", type=float, default=1.0e-12,
                        help="pinv relative singular-value cutoff")
    parser.add_argument("--outdir", default=".",
                        help="Directory for A_atomic.txt and inverse_A_subset.npy")
    args = parser.parse_args(argv)

    amat = os.path.abspath(args.amat)
    fm_setup = os.path.abspath(args.fm_setup) if args.fm_setup else ""
    traj_list = os.path.abspath(args.traj_list) if args.traj_list else ""
    outdir = os.path.abspath(args.outdir)

    if not os.path.isfile(amat):
        print("ERROR: A matrix not found:", amat)
        sys.exit(1)

    run_maxvol(amat, fm_setup, traj_list, args.component, args.rcond, outdir)


if __name__ == "__main__":
    main()
