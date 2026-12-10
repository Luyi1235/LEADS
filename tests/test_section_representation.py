import unittest
from dataclasses import replace
import numpy as np
from cross_layout_morphing import SectionLayout, blend_layouts, evaluate_reference_surface, validate_blend, validate_layout

def make_layout(chord, span=20.0):
    eta = np.linspace(0, 1, 5)
    return SectionLayout(eta, np.full(5, chord), np.full(5, 0.1), np.zeros(5),
        np.zeros(5), np.zeros(5), np.full(5, 0.12), span, 5.0)

class TestSectionRepresentation(unittest.TestCase):
    def test_blend_endpoints_and_midpoint(self):
        a, b = make_layout(1.0), make_layout(0.5, 30.0)
        self.assertTrue(np.allclose(blend_layouts(a, b, 0).chord_ratio, a.chord_ratio))
        mid = blend_layouts(a, b, 0.5)
        self.assertTrue(np.allclose(mid.chord_ratio, 0.75))
        self.assertAlmostEqual(float(mid.span), 25.0)
        self.assertTrue(np.allclose(blend_layouts(a, b, 1).chord_ratio, b.chord_ratio))

    def test_surface_shape(self):
        le, te = evaluate_reference_surface(make_layout(1.0))
        self.assertEqual(le.shape, (5, 3))
        self.assertEqual(te.shape, (5, 3))
        self.assertGreater(te[-1, 0], le[-1, 0])

    def test_invalid_chord(self):
        bad = replace(make_layout(1), chord_ratio=np.array([1, .8, 0, .4, .2]))
        self.assertTrue(any("chord ratio" in x for x in validate_layout(bad)))

    def test_incompatible_symmetry(self):
        a = make_layout(1)
        b = replace(a, symmetric=True)
        self.assertTrue(validate_blend(a, b, .5))

if __name__ == "__main__":
    unittest.main()
