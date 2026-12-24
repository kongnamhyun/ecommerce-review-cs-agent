import unittest

from .boundary_subgroup_eval import boundary_reason


class BoundarySubgroupTests(unittest.TestCase):
    def test_primary_reason_groups(self):
        offsets = [(0, 0), (1, 4), (5, 8), (0, 0)]
        self.assertEqual(
            boundary_reason(offsets, 0, 4), "whitespace_or_uncovered_boundary"
        )
        self.assertEqual(boundary_reason(offsets, 2, 4), "inside_token_boundary")
        self.assertEqual(boundary_reason(offsets, 1, 9), "other_offset_boundary")
        self.assertEqual(boundary_reason(offsets, 1, 8), "token_boundary_exact")


if __name__ == "__main__":
    unittest.main()
