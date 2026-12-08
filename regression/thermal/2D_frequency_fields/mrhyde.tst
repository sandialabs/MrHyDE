#!/usr/bin/env python3
#TESTING active
#TESTING -n 2
#TESTING -k thermal,transient,exodus

import sys
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

sys.path.append("../../scripts")
from mrhyde_test_support import mrhyde_test_support


def check(frequency):
    # The linear finite-element solution is T(x,t) = x+t.
    times = np.arange(1, 9) / 8
    phases = np.arange(4) * 90
    with netcdf_file(f"results/FD_{frequency}Hz.exo", "r", mmap=False) as db:
        v = db.variables
        np.testing.assert_array_equal(v["time_whole"][:], phases)
        np.testing.assert_allclose(v["vals_glo_var"][:], np.tile([frequency, 1.0], (4, 1)))
        np.testing.assert_equal(db.dimensions["num_el_blk"], 2)
        for block, expected_points in [(1, 32), (2, 4)]:
            nodes = v[f"connect{block}"][:, 0] - 1
            x = v["coordx"][:][nodes]
            np.testing.assert_equal(len(x), expected_points)
            if block == 2:
                np.testing.assert_allclose(x, 0.0, atol=1e-12)
            samples = x[None, :] + times[:, None]
            dft = np.exp(-2j * np.pi * frequency * times) @ samples / 8
            names = [row.tobytes().split(b"\0")[0].decode() for row in v[f"attrib_name{block}"][:]]
            attrs = v[f"attrib{block}"][:]
            np.testing.assert_allclose(attrs[:, names.index("T_real")], dft.real, atol=1e-8)
            np.testing.assert_allclose(attrs[:, names.index("T_imag")], dft.imag, atol=1e-8)
            angles = np.deg2rad(phases) if frequency else np.zeros(4)
            fields = (2 if frequency else 1) * (np.exp(1j * angles)[:, None] * dft).real
            np.testing.assert_allclose(v[f"vals_elem_var1eb{block}"][:], fields, atol=1e-8)


test = mrhyde_test_support("Frequency-domain fields on volume and boundary quadrature points.")
if test.opts.execute:
    for frequency in (0, 1):
        file = Path(f"results/FD_{frequency}Hz.exo")
        if file.exists():
            file.unlink()
    test.call("mpiexec -n 2 ../../mrhyde > mrhyde.log 2>&1")
if test.opts.diff:
    for frequency in (0, 1):
        check(frequency)
