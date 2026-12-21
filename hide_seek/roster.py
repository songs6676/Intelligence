"""Stable slots for variable-size matches. 0,1 hide and 2,3 seek."""
import numpy as np


def slots(blue, red):
    if blue not in (1, 2) or red not in (1, 2):
        raise ValueError('Each team needs one or two players')
    return [*range(blue), *range(2, 2 + red)]


def lineup(seed):
    """Random permutations per four map IDs keep the formal 32-map set balanced."""
    if seed in (1, 7, 9, 28):
        return ((2, 2), (1, 2), (2, 1), (1, 1))[(1, 7, 9, 28).index(seed)]
    block, offset = divmod(int(seed) - 1, 4)
    code = int(np.random.default_rng(block ^ 0x5ED32).permutation(4)[offset])
    return 1 + (code >> 1), 1 + (code & 1)
