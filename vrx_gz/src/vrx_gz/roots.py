"""Roots of a function for whole arrays at once."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def find_root(function: Callable, low: np.ndarray, high: np.ndarray, at_low: np.ndarray,
              at_high: np.ndarray, steps: int) -> np.ndarray:
    """Where `function` is zero, between low and high, for every element of the arrays.

    Regula falsi with the Illinois algorithm: the next place is where a straight line through
    the values at both ends is zero, and it replaces the end with the same sign. When the
    same end is replaced twice, the value at the other one is halved, otherwise that end
    would hardly move.

    at_low, at_high   values of the function at both ends, of different signs
    steps             evaluations of the function

    Returns the place with the smallest value of all that were tried, the last one of several.
    """
    root = np.where(np.abs(at_low) < np.abs(at_high), low, high)
    smallest = np.minimum(np.abs(at_low), np.abs(at_high))
    before = np.zeros(np.shape(low), int)               # which end was replaced: -1 low, 1 high
    for _ in range(steps):
        span = at_high - at_low
        flat = span == 0.0
        middle = low - np.where(flat, 0.0, at_low / np.where(flat, 1.0, span)) * (high - low)
        value = function(middle)
        better = np.abs(value) <= smallest
        root, smallest = np.where(better, middle, root), np.where(better, np.abs(value), smallest)
        now = np.where(np.sign(value) == np.sign(at_low), -1, 1)
        half = np.where(now == before, 0.5, 1.0)
        at_low, at_high = (np.where(now < 0, value, half * at_low),
                           np.where(now < 0, half * at_high, value))
        low, high = np.where(now < 0, middle, low), np.where(now < 0, high, middle)
        before = now
    return root
