# SPDX-License-Identifier: Apache-2.0
"""The optional W4A4 path must preserve FP8 block maxima and nibble order."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'sparkle'), *sys.path]):
    from pack_nemotron import fp8_to_fp4
    from pack_sparkscore import FP8_E4M3_LUT


class Repack(unittest.TestCase):
    def test_scale_and_rounding(self):
        # 6 is the block max so that each input here is in E2M1 units.
        values = [0, .25, .5, .75, 1.25, 1.75, 2.5, 3.5, 5, 6, -.5, -1, -2, -3, -4, -6]
        data = np.array([[np.flatnonzero(FP8_E4M3_LUT == x)[0] for x in values]], np.uint8)
        raw, sf = fp8_to_fp4(data)
        np.testing.assert_array_equal(raw[0], [0x00, 0x21, 0x42, 0x64, 0x76, 0xa9, 0xdc, 0xfe])
        self.assertEqual(FP8_E4M3_LUT[sf[0]], 6)
        self.assertEqual(np.count_nonzero(sf), 1)

    def test_swizzle_and_zero(self):
        data = np.zeros((129, 80), np.uint8)
        data[128, -1] = 0xfe
        raw, sf = fp8_to_fp4(data)
        self.assertEqual(np.count_nonzero(raw), 1)
        self.assertEqual(raw[-1, -1], 0xf0)
        self.assertEqual(np.count_nonzero(sf), 1)
        self.assertEqual(sf[3 * 512], 126)

    def test_nan(self):
        for code in (127, 255):
            with self.assertRaises(ValueError):
                fp8_to_fp4(np.full((1, 16), code, np.uint8))
