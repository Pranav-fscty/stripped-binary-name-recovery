import pytest

from namerec.split import make_split, remove_cross_split_duplicates

FR = {"train": 0.70, "val": 0.15, "test": 0.15}


def test_split_is_partition_without_overlap():
    projects = [f"p{i}" for i in range(20)]
    s = make_split(projects, FR, 1234)
    assert sorted(s["train"] + s["val"] + s["test"]) == sorted(projects)
    assert not set(s["train"]) & set(s["val"])
    assert not set(s["train"]) & set(s["test"])
    assert not set(s["val"]) & set(s["test"])
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (14, 3, 3)


def test_split_deterministic_and_order_independent():
    a = make_split(["c", "a", "b", "d", "e"], FR, 7)
    b = make_split(["e", "d", "c", "b", "a"], FR, 7)
    assert a == b
    assert make_split([f"p{i}" for i in range(30)], FR, 1) != make_split([f"p{i}" for i in range(30)], FR, 2)


def test_three_projects_give_one_each():
    s = make_split(["a", "b", "c"], FR, 1234)
    assert [len(s[k]) for k in ("train", "val", "test")] == [1, 1, 1]


def test_too_few_projects():
    with pytest.raises(ValueError):
        make_split(["a", "b"], FR, 1)


def test_cross_split_duplicates_removed():
    by = {
        "train": [{"dedupe_hash": "h1"}, {"dedupe_hash": "h1"}, {"dedupe_hash": "h2"}],
        "val": [{"dedupe_hash": "h2"}, {"dedupe_hash": "h3"}],
        "test": [{"dedupe_hash": "h1"}, {"dedupe_hash": "h3"}, {"dedupe_hash": "h4"}, {"dedupe_hash": "h4"}],
    }
    removed = remove_cross_split_duplicates(by)
    hashes = {k: {r["dedupe_hash"] for r in v} for k, v in by.items()}
    assert hashes == {"train": {"h1", "h2"}, "val": {"h3"}, "test": {"h4"}}
    assert [len(by[k]) for k in ("train", "val", "test")] == [2, 1, 1]
    assert removed["val_in_train"] == 1 and removed["test_in_train_or_val"] == 2


def test_bucket_by_length_is_a_permutation_sorted_inside_chunks():
    from namerec.train import bucket_by_length

    lengths = [5, 1, 9, 3, 7, 2]
    out = bucket_by_length([0, 1, 2, 3, 4, 5], lengths, 3)
    assert sorted(out) == [0, 1, 2, 3, 4, 5]
    assert out == [2, 0, 1, 4, 3, 5]
