from itertools import permutations

import numpy as np

from scoreplace.evaluation.metrics import Measurement, PostRoute, Record
from scoreplace.evaluation.selection import select_candidate
from scoreplace.training.acquisition import maximin
from scoreplace.training.archive import replay_weights


def test_ties_and_constant_objectives_ignore_insertion_order():
    values = np.array([[1, 4, 0, 0], [2, 2, 0, 0], [2, 2, 0, 0], [3, 1, 0, 0], [4, 3, 0, 0]])
    weights, ranks, _ = replay_weights(values)
    np.testing.assert_array_equal(ranks, [0, 0, 0, 0, 1])
    assert weights[1] == weights[2]
    assert weights[4] < weights[:4].min()
    for order in permutations(range(len(values))):
        ids = list(order)
        np.testing.assert_allclose(replay_weights(values[ids])[0], weights[ids])
    np.testing.assert_allclose(replay_weights(np.ones((5, 4)))[0], 0.2)


def record(index, slack):
    return Record(
        np.array([[index, 0.0]]),
        np.arange(5.0),
        Measurement(slack, 2 * slack, 10, 0, 0, 1.0),
        index,
    )


def test_selection_uses_measured_front_and_stable_ties():
    assert select_candidate([]) is None
    records = [record(i, s) for i, s in [(1, -4), (3, -1), (2, -1)]]
    for call, r in enumerate(records, 1):
        r.call = call
    assert select_candidate(records[::-1]).attempt == 3


def test_congestion_and_overflow_can_select_different_placements():
    a, b = record(1, -1), record(2, -1)
    a.measurement.overflow = 1
    assert select_candidate([a, b]) is b
    a.measurement = PostRoute(-1, -2, 10, 10, 100)
    b.measurement = PostRoute(-1, -2, 10, 80, 100)
    assert select_candidate([a, b]) is a


def test_diversity_starts_on_the_front():
    proxy = np.array([[0, 1, 0], [1, 0, 0], [1, 1, 1]])
    assert sorted(maximin(proxy, 2)) == [0, 1]
    assert maximin(proxy, 1, previous=proxy[:1]) == [1]


def test_front_condition_excludes_dominated_and_unmapped_records():
    from scoreplace.training.archive import Archive

    archive = Archive(3)
    rows = [record(1, -1), record(2, -2), record(3, -0.1)]
    rows[0].measurement.paths = (0, 1)
    rows[1].measurement.paths = (2,)
    assert archive.add(rows)
    np.testing.assert_array_equal(archive.paths, [1.0, 1.0, 0.0])
    assert len(archive.history) == 3 and len(archive.records) == 2
    expected = np.exp([0.0, -1.0])
    np.testing.assert_allclose(archive.weights, expected / expected.sum())
    assert not archive.add([record(4, -0.3)])
    assert len(archive.history) == 4
    assert len(archive.records) == 2


def test_acquisition_fallback_and_ehvi_keep_shared_start(monkeypatch):
    from scoreplace.training import acquisition as acq

    starts = np.array([1, 1, 2, 2])
    features = np.array(
        [[0.9, 0.9, 0, 0, 0], [0.7, 0.7, 0, 0, 0], [0.0, 0.0, 0, 0, 0], [1.0, 1.0, 0, 0, 0]]
    )
    i, j, policy = acq.acquire_pair(features, starts, [], 0)
    assert (i, j, policy) == (2, 3, "pareto_maximin")
    past = [record(i, -i) for i in range(1, 5)]
    for k, r in enumerate(past):
        r.features = np.array([k, 0.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(acq, "calibrated", lambda *args: False)
    assert acq.acquire_pair(features, starts, past, 0)[2] == "pareto_maximin"
    monkeypatch.setattr(acq, "calibrated", lambda *args: True)
    i, j, policy = acq.acquire_pair(features, starts, past, 0)
    assert policy == "gp_ehvi" and i != j and starts[i] == starts[j]


def test_ehvi_is_deterministic_and_prefers_joint_improvement():
    from scoreplace.training.acquisition import calibrated, expected_improvement

    history = np.array([[0.0, 1.0, 2.0, 1.0], [1.0, 0.0, 1.0, 2.0]])
    candidates = np.array([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0]])
    scores = expected_improvement(candidates, np.zeros_like(candidates), history, 10)
    assert scores[0] > scores[1]
    np.testing.assert_array_equal(
        scores, expected_improvement(candidates, np.zeros_like(candidates), history, 10)
    )
    assert not calibrated(np.arange(4)[:, None], np.ones((4, 4)), 10)
