"""7.12 check 4: option orders are deterministic, distinct and shared across systems."""
from common.dataset import select_items
from common.orders import option_orders
from runners.run_experiment import build_tasks


def test_canonical_only_by_default(items, cfg):
    for item in items:
        assert option_orders(item, cfg["run"]["order_seed"]) == [("canonical", item["options"])]


def test_extra_orders(items, cfg):
    run = cfg["run"]
    for item in select_items(items, "C"):
        orders = option_orders(item, run["order_seed"], run["extra_orders"])
        again = option_orders(item, run["order_seed"], run["extra_orders"])
        assert orders == again
        ids = [o[0] for o in orders]
        perms = [tuple(o[1]) for o in orders]
        assert ids[0] == "canonical" and perms[0] == tuple(item["options"])
        if item["test"] == "T1":
            assert ids == ["canonical", "rev"]
            assert list(perms[1]) == item["options"][::-1]
        else:
            assert ids == ["canonical", "shuf1", "shuf2"]
        assert len(set(perms)) == len(perms)
        assert all(sorted(p) == sorted(item["options"]) for p in perms)


def test_run_c_call_count(items, cfg):
    tasks = build_tasks(select_items(items, "C"), "C", ["jev"], cfg)
    assert len(tasks) == 880
    assert all(t[2] != "canonical" for t in tasks)


def test_orders_identical_across_systems(items, cfg):
    tasks = build_tasks(select_items(items, "C"), "C", ["jev", "claude-opus"], cfg)
    by_key = {}
    for item, r, order_id, presented, system in tasks:
        by_key.setdefault((item["id"], r, order_id), {})[system] = presented
    assert all(v["jev"] == v["claude-opus"] for v in by_key.values())


def test_interleaving(items, cfg):
    tasks = build_tasks(select_items(items, "A"), "A", ["jev", "claude-opus"], cfg)
    assert len(tasks) == 500 * cfg["run"]["repeats_main"] * 2
    for a, b in zip(tasks[::2], tasks[1::2]):
        assert (a[0]["id"], a[1], a[2]) == (b[0]["id"], b[1], b[2])
        assert (a[4], b[4]) == ("jev", "claude-opus")
    first_tests = [t[0]["test"] for t in tasks[:200:10]]
    assert len(set(first_tests)) > 1, "items should be shuffled, not sorted by test"
