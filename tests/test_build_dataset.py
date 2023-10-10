import pytest

from classifier.dataset_setup import build_dataset


@pytest.mark.parametrize(
    "expected, test_split",
    [
        [
            [
                ["a.txt", "c.txt"],
                ["b.txt", "d.txt"],
                ["a.txt", "c.txt"],
                ["b.txt", "d.txt"],
            ],
            0.3,
        ],
        [
            [
                ["d.txt", "a.txt", "c.txt"],
                ["b.txt"],
                ["d.txt", "a.txt", "c.txt"],
                ["b.txt"],
            ],
            0.25,
        ],
    ],
)
def test_build_dataset(expected, test_split):
    file_pairs = [
        ["a.txt", "a.txt"],
        ["b.txt", "b.txt"],
        ["c.txt", "c.txt"],
        ["d.txt", "d.txt"],
    ]

    tr1, ts1, tr2, ts2 = build_dataset(
        file_pairs=file_pairs, test_split=test_split
    )
    res = [tr1.tolist(), ts1.tolist(), tr2.tolist(), ts2.tolist()]
    assert res == expected
