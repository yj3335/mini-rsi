import numpy as np

from minirsi.task.data import split_indices


def test_splits_disjoint_complete_stable():
    a, b = split_indices()
    assert len(a) == len(b) == 5000
    assert len(np.intersect1d(a, b)) == 0
    assert np.array_equal(np.union1d(a, b), np.arange(10000))
    a2, _ = split_indices()
    assert np.array_equal(a, a2)


def test_matches_noise_analysis_split():
    # pilot/analyze_noise.py uses perm[:5000] as dev-A; same set, sorted
    perm = np.random.default_rng(20261214).permutation(10000)
    a, _ = split_indices()
    assert np.array_equal(a, np.sort(perm[:5000]))
