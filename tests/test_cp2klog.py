"""CP2K 2025/2026 TIPS compatibility; run in the PiNN environment."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('cp2klog_under_test', Path(__file__).resolve().parents[1] / 'tips_modified/io/cp2klog.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
GEOMETRY = ''' CELL| Volume [angstrom^3]: 8.0
 CELL| Vector a [angstrom]: 2.0 0.0 0.0
 CELL| Vector b [angstrom]: 0.0 2.0 0.0
 CELL| Vector c [angstrom]: 0.0 0.0 2.0
 MODULE QUICKSTEP: ATOMIC COORDINATES IN ANGSTROM

   Atom Kind Element X Y Z
      1 1 H 1 0.0 0.0 0.0
      2 1 H 1 0.0 0.0 0.8

 ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]: -1.0
'''
LEGACY = ''' ATOMIC FORCES in [a.u.]

 # Atom   Kind   Element          X              Y              Z
      1      1      H          0.1           -0.2            0.3
      2      1      H         -0.1            0.2           -0.3
 SUM OF ATOMIC FORCES 0 0 0
'''
MODERN = ''' FORCES| Atomic forces [hartree/bohr]
 FORCES|   Atom          X              Y              Z           |F|
 FORCES|      1          0.1           -0.2            0.3           0.4
 FORCES|      2         -0.1            0.2           -0.3           0.4
 FORCES| Sum 0 0 0
'''
STRESS = ''' STRESS| Analytical stress tensor [bar]
 STRESS|                        x            y            z
 STRESS|      x              1.0          0.0          0.0
 STRESS|      y              0.0          2.0          0.0
 STRESS|      z              0.0          0.0          3.0
'''

class CP2KLogs(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cp2k.log';path.write_text(text)
            return list(reader.load_cp2klog(str(path)))

    def test_both_formats_without_optional_stress(self):
        for table in (LEGACY, MODERN):
            with self.subTest(table=table.splitlines()[0]):
                frames=self.load(GEOMETRY+table)
                self.assertEqual(len(frames),1)
                data=frames[0]
                np.testing.assert_array_equal(data['elem'],[1,1])
                np.testing.assert_allclose(data['cell'],np.eye(3)*2)
                np.testing.assert_allclose(data['force'],np.array([[.1,-.2,.3],[-.1,.2,-.3]])*reader.units['Hartree']/reader.units['Bohr'])
                self.assertEqual(data['energy'],-reader.units['Hartree'])
                self.assertNotIn('stress',data)

    def test_optional_stress(self):
        data=self.load(GEOMETRY+MODERN+STRESS)[0]
        np.testing.assert_allclose(data['stress'],-np.diag([1.,2.,3.])*reader.units['bar'])

    def test_missing_force_and_nonfinite_values_fail(self):
        for table in (MODERN.replace(' FORCES|      2         -0.1            0.2           -0.3           0.4\n',''),
                      LEGACY.replace('0.1','nan')):
            with self.assertRaises(ValueError):self.load(GEOMETRY+table)

    def test_missing_geometry_is_actionable(self):
        with self.assertRaisesRegex(ValueError,'missing.*cell'):
            self.load(' ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]: -1.0\n'+LEGACY)

    def test_truncated_or_unordered_forces_fail(self):
        for table in (LEGACY.split(' SUM OF')[0],MODERN.split(' FORCES| Sum')[0],MODERN.replace('FORCES|      2','FORCES|      3')):
            with self.assertRaises(ValueError):self.load(GEOMETRY+table)

if __name__=='__main__':unittest.main()
