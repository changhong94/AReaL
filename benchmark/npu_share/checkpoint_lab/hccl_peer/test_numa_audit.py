import unittest

from numa_audit import expand, pages, verdict


class TestPlacement(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(expand("0,2-3,9"), {0, 2, 3, 9})

    def test_anon_only(self):
        self.assertEqual(pages("a anon=3 N0=1 N1=2\nb file=/lib anon=2 N0=2"), {0: 1, 1: 2})

    def test_decisions(self):
        for selected, nodes, mems, counts, expected in [
            (4, [5], [4], {4: 100}, "ERROR"),
            (None, [5], [4], {4: 100}, "ERROR"),
            (None, [5], [0, 5], {0: 78, 5: 22}, "ERROR"),
            (5, [5], [5], {5: 100}, "OK"),
            (5, [4, 5], [5], {5: 100}, "WARN"),
            (5, [5], [5], {}, "WARN"),
            (None, [5], [0, 5], {0: 1, 5: 99}, "WARN"),
        ]:
            with self.subTest(selected=selected, counts=counts):
                self.assertEqual(verdict(selected, nodes, mems, counts)[0], expected)


if __name__ == "__main__":
    unittest.main()
