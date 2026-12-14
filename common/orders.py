"""Reproducible option orders (design doc 7.4)."""
from __future__ import annotations

import random

CANONICAL = "canonical"


def option_orders(
    item: dict,
    seed: int,
    extra_orders: dict[str, int] | None = None,
) -> list[tuple[str, list[str]]]:
    """Return [(order_id, route ids)]: canonical, plus run-C orders when extra_orders is given.

    Two-option items get one reversed order ("rev"); others get seeded shuffles
    ("shuf1", "shuf2", ...) that differ from canonical and from each other.
    """
    canonical = list(item["options"])
    orders = [(CANONICAL, canonical)]
    if not extra_orders:
        return orders

    n_extra = extra_orders.get(item["test"], 0)
    if n_extra == 0:
        return orders
    if len(canonical) == 2:
        if n_extra != 1:
            raise ValueError(f"{item['id']}: two options allow only one extra order")
        return orders + [("rev", canonical[::-1])]

    seen = [tuple(canonical)]
    for k in range(1, n_extra + 1):
        rng = random.Random(f"{seed}:{item['id']}:{k}")
        perm = canonical[:]
        for _ in range(1000):
            rng.shuffle(perm)
            if tuple(perm) not in seen:
                break
        else:
            raise ValueError(f"{item['id']}: could not find a distinct shuffle {k}")
        seen.append(tuple(perm))
        orders.append((f"shuf{k}", perm[:]))
    return orders
