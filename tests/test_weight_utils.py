"""Weighting regression on the H3O+ example; PiNN inference/I/O are mocked.

Run with NumPy, PyYAML and ASE: python -m unittest discover -s tests -p test_weight_utils.py
"""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ase.io import read
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bin"))
from weight_utils import add_weight_to_ds, compute_weight


class WeightTests(unittest.TestCase):
    def check_weights(self, options, expected):
        atoms = read(REPO / "input/geo/wat64_h3o+.xyz")
        frames = []
        # Errors below, exactly at, and above 2*fmaxtol. Use a negative
        # component on the last atom to exercise the absolute maximum.
        for error in (0.99, 1.0, 1.01):
            forces = np.zeros((len(atoms), 3))
            forces[-1, -1] = -error
            data = dict(elems=atoms.numbers, coord=atoms.positions,
                        cell=atoms.cell.array, e_data=np.array(0.0), f_data=forces)
            frames.append({k: SimpleNamespace(numpy=lambda v=v: v)
                           for k, v in data.items()})
        calc = Mock()
        calc.get_potential_energy.return_value = 0.0
        calc.get_forces.return_value = np.zeros((len(atoms), 3))
        io = SimpleNamespace(load_tfrecord=Mock(return_value=frames),
                             load_numpy=lambda data: data, write_tfrecord=Mock())
        modules = {"pinn": SimpleNamespace(get_calc=lambda path: calc), "pinn.io": io}
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            for split in ("train", "eval"):
                with self.subTest(split=split, options=options):
                    compute_weight("unused-model", directory, split,
                                   {"fmaxtol": 0.5}, **options)
                    weights = np.loadtxt(Path(directory) / f"weight-{split}.csv",
                                         delimiter=";")[:, 1]
                    np.testing.assert_array_equal(weights, expected)
                    add_weight_to_ds(directory, split)
                    output, weighted = io.write_tfrecord.call_args.args
                    self.assertEqual(Path(output).name, f"{split}-weight.yml")
                    np.testing.assert_array_equal(weighted["e_weight"], expected)
                    np.testing.assert_array_equal(
                        weighted["f_weights"],
                        np.broadcast_to(np.array(expected)[:, None, None],
                                        (3, len(atoms), 3)))

    def test_default_and_enabled_exclude_only_above_threshold(self):
        self.check_weights({}, [1.0, 1.0, 0.0])
        self.check_weights({"exclude_outliers": True}, [1.0, 1.0, 0.0])

    def test_disabled_retains_all_energy_and_force_labels(self):
        self.check_weights({"exclude_outliers": False}, [1.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
