# -*- coding: utf-8 -*-
#
"""This module implements the loader for CP2K log files"""

import numpy as np
from tips.io.utils import list_loader
from ase.units import create_units

# This is to follow the CP2K standard to use CODATA 2006, which differs from the
# the defaults of ASE (as of ASE ver 3.23 and CP2K v2022.1, Sep 2022)
units = create_units("2006")


def _index_pattern(fname, pattern):
    import mmap, re

    f = open(fname, "r")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    locs = [match.span()[0] for match in re.finditer(pattern, m)]
    return locs


def _index_energy(fname):
    import mmap, re

    regex = r"(?m)^\s*ENERGY\| Total FORCE_EVAL[^\n]*?\]\s*:?\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)\s*$"
    with open(fname, "r") as stream:
        return [float(e.replace("D", "E").replace("d", "e")) * units["Hartree"]
                for e in re.findall(regex, stream.read())]


def _load_cell(fname, loc):
    f = open(fname, "r")
    cell = []
    f.seek(loc)
    assert f.readline().startswith(
        " CELL| Volume [angstrom^3]:"
    ), "Unknown format of CP2K log, aborting"
    for i in range(3):
        l = f.readline().strip()
        cell.append(l.split()[4:7])
    return {"cell": np.array(cell, float)}


def _load_coord(fname, loc):
    f = open(fname, "r")
    coord, elem = [], []
    f.seek(loc)
    assert (
        f.readline().startswith(" MODULE QUICKSTEP: ATOMIC COORDINATES IN ANGSTROM")
        & f.readline().startswith("\n")
        & f.readline().startswith("   Atom Kind Element")
    ), "Unknown format of CP2K log, aborting"
    l = f.readline().strip()
    while l:
        coord.append(l.split()[4:7])
        elem.append(l.split()[3])
        l = f.readline().strip()
    f.close()
    return {"coord": np.array(coord, float), "elem": np.array(elem, int)}


def _load_force(fname, loc):
    """Read both legacy CP2K 2025 and FORCES|-prefixed 2026 tables."""
    with open(fname, "r") as stream:
        stream.seek(loc)
        header = stream.readline()
        modern = header.startswith(" FORCES| Atomic forces [hartree/bohr]")
        legacy = "ATOMIC FORCES in [a.u.]" in header
        if not (modern or legacy):
            raise ValueError("Unknown CP2K force table")
        data = []
        for line in stream:
            if line.lstrip().startswith(("FORCES| Sum", "SUM OF ATOMIC FORCES")):
                if not data:
                    raise ValueError("Empty CP2K force table")
                return {"force": np.array(data, float) * units["Hartree"] / units["Bohr"]}
            fields = line.split()
            if modern and len(fields) >= 2 and fields[0] == "FORCES|" and fields[1].isdigit():
                atom, values = int(fields[1]), fields[2:5]
            elif legacy and fields and fields[0].isdigit():
                atom, values = int(fields[0]), fields[3:6]
            else:
                continue
            if atom != len(data) + 1 or len(values) != 3:
                raise ValueError("Incomplete or unordered CP2K force table")
            data.append([float(v.replace("D", "E")) for v in values])
    raise ValueError("Truncated CP2K force table")


def _load_stress(fname, loc):
    f = open(fname, "r")
    data = []
    f.seek(loc)
    assert f.readline().startswith(
        " STRESS| Analytical stress tensor [bar]"
    ) & f.readline().startswith(
        " STRESS|                        x"
    ), "Unknown format of CP2K log, aborting"
    for i in range(3):
        l = f.readline().strip()
        data.append(l.split()[2:])
    f.close()
    return {"stress": -np.array(data, float) * units["bar"]}


@list_loader
def load_cp2klog(fname):
    """Loads cp2k-formatted logs

    Args:
        fname (str): the path to CP2K log file

    Returns:
        Dataset: a TIPS dataset

    """
    from os.path import exists
    from ase.data import atomic_numbers
    from tips.io.dataset import Dataset

    specs = {
        "cell": {"cell": {"dtype": "float", "shape": [3, 3]}},
        "coord": {
            "elem": {"dtype": "int", "shape": [None]},
            "coord": {"dtype": "float", "shape": [None, 3]},
        },
        "energy": {"energy": {"dtype": "float", "shape": []}},
        "force": {"force": {"dtype": "float", "shape": [None, 3]}},
        "stress": {"stress": {"dtype": "float", "shape": [3, 3]}},
    }
    
    print(fname)

    indexers = {
        "cell": lambda fname: _index_pattern(fname, b" CELL\| Volume \[angstrom\^3\]"),
        "coord": lambda fname: _index_pattern(
            fname, b" MODULE QUICKSTEP: ATOMIC COORDINATES IN ANGSTROM"
        ),
        "energy": _index_energy,
        "force": lambda fname: _index_pattern(fname, rb"(?: FORCES\| Atomic forces \[hartree/bohr\]| ATOMIC FORCES in \[a.u.\])"),
        "stress": lambda fname: _index_pattern(
            fname, b" STRESS\| Analytical stress tensor \[bar\]"
        ),
    }

    indices, spec = {}, {}
    for k, v in indexers.items():
        idx = v(fname)
        if len(idx) == 0:
            continue
        else:
            indices[k] = idx
            spec.update(specs[k])

    missing = {"cell", "coord", "energy", "force"} - set(indices)
    if missing:
        raise ValueError("CP2K log is missing " + ", ".join(sorted(missing)) +
                         "; enable SUBSYS/PRINT/CELL and ATOMIC_COORDINATES, and FORCE_EVAL/PRINT/FORCES")
    sizes = {k: len(idx) for k, idx in indices.items()}
    assert len(set(sizes.values())) == 1, f"Inconsistent sizes {sizes}"
    size = list(sizes.values())[0]
    keys = list(sizes.keys())

    loaders = {
        "cell": _load_cell,
        "coord": _load_coord,
        "energy": lambda fname, energy: {"energy": energy},
        "force": _load_force,
        "stress": _load_stress,
    }

    def loader(i):
        data = {}
        for k in keys:
            data.update(loaders[k](fname, indices[k][i]))
        if data['force'].shape != data['coord'].shape:
            raise ValueError("CP2K force and coordinate counts differ")
        if not np.isfinite(data['force']).all() or not np.isfinite(data['energy']):
            raise ValueError("Non-finite CP2K energy or forces")
        return data

    meta = {
        "fmt": "CP2K log",
        "size": size,
        "spec": spec,
    }

    return Dataset(meta=meta, indexer=loader)
