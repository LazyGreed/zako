#!/usr/bin/env python3
"""Quality Benchmark Suite for zako v0.1.0 Evaluation Gate.

20 deterministic, self-contained executable Python coding problems (HumanEval /
MBPP-style with hidden assert test suites executed in a timeout-bounded isolated
subprocess) measuring pass@1 across `nospec` vs `hybrid` vs custom `--dflash`
to verify speculative decoding preserves task quality.

Use `--dry-run-reference` to verify all 20 reference solutions offline on CPU.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent


@dataclass(frozen=True)
class QualityProblem:
    task_id: str
    name: str
    entry_point: str
    prompt: str
    reference_solution: str
    test_code: str


QUALITY_PROBLEMS: List[QualityProblem] = [
    QualityProblem(
        task_id="HQ01",
        name="run_length_encode",
        entry_point="rle_encode",
        prompt=(
            "Write a Python function `rle_encode(s: str) -> str` that performs run-length encoding: "
            "each consecutive run of character `c` of length `k` becomes `f'{c}{k}'`. Return `''` for empty input. "
            "Return only Python code."
        ),
        reference_solution=(
            "def rle_encode(s: str) -> str:\n"
            "    if not s:\n"
            "        return ''\n"
            "    out = []\n"
            "    cur = s[0]\n"
            "    cnt = 1\n"
            "    for ch in s[1:]:\n"
            "        if ch == cur:\n"
            "            cnt += 1\n"
            "        else:\n"
            "            out.append(f'{cur}{cnt}')\n"
            "            cur, cnt = ch, 1\n"
            "    out.append(f'{cur}{cnt}')\n"
            "    return ''.join(out)\n"
        ),
        test_code=(
            "assert rle_encode('') == ''\n"
            "assert rle_encode('a') == 'a1'\n"
            "assert rle_encode('aaabbcdddd') == 'a3b2c1d4'\n"
            "assert rle_encode('abab') == 'a1b1a1b1'\n"
        ),
    ),
    QualityProblem(
        task_id="HQ02",
        name="balanced_brackets",
        entry_point="is_balanced_brackets",
        prompt=(
            "Write a Python function `is_balanced_brackets(s: str) -> bool` that ignores non-bracket characters "
            "and returns `True` iff all `()`, `[]`, and `{}` brackets are properly nested and balanced. "
            "Return only Python code."
        ),
        reference_solution=(
            "def is_balanced_brackets(s: str) -> bool:\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    opens = set(pairs.values())\n"
            "    st = []\n"
            "    for ch in s:\n"
            "        if ch in opens:\n"
            "            st.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not st or st[-1] != pairs[ch]:\n"
            "                return False\n"
            "            st.pop()\n"
            "    return len(st) == 0\n"
        ),
        test_code=(
            "assert is_balanced_brackets('') is True\n"
            "assert is_balanced_brackets('fn(a[0], {x: 1})') is True\n"
            "assert is_balanced_brackets('([)]') is False\n"
            "assert is_balanced_brackets('(((') is False\n"
            "assert is_balanced_brackets(']') is False\n"
        ),
    ),
    QualityProblem(
        task_id="HQ03",
        name="merge_overlapping_intervals",
        entry_point="merge_intervals",
        prompt=(
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges all overlapping or touching closed intervals `[start, end]` and returns them sorted ascending. "
            "Return only Python code."
        ),
        reference_solution=(
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    pts = sorted(intervals)\n"
            "    merged = [pts[0]]\n"
            "    for s, e in pts[1:]:\n"
            "        ps, pe = merged[-1]\n"
            "        if s <= pe:\n"
            "            merged[-1] = (ps, max(pe, e))\n"
            "        else:\n"
            "            merged.append((s, e))\n"
            "    return merged\n"
        ),
        test_code=(
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(1, 3), (2, 6), (8, 10), (10, 12)]) == [(1, 6), (8, 12)]\n"
            "assert merge_intervals([(5, 7), (1, 2), (2, 5)]) == [(1, 7)]\n"
        ),
    ),
    QualityProblem(
        task_id="HQ04",
        name="longest_unique_substring",
        entry_point="longest_unique_len",
        prompt=(
            "Write a Python function `longest_unique_len(s: str) -> int` that returns the length of the longest "
            "contiguous substring of `s` without any repeated characters. Return only Python code."
        ),
        reference_solution=(
            "def longest_unique_len(s: str) -> int:\n"
            "    last = {}\n"
            "    left = 0\n"
            "    best = 0\n"
            "    for i, ch in enumerate(s):\n"
            "        if ch in last and last[ch] >= left:\n"
            "            left = last[ch] + 1\n"
            "        last[ch] = i\n"
            "        if i - left + 1 > best:\n"
            "            best = i - left + 1\n"
            "    return best\n"
        ),
        test_code=(
            "assert longest_unique_len('') == 0\n"
            "assert longest_unique_len('bbbbb') == 1\n"
            "assert longest_unique_len('abcabcbb') == 3\n"
            "assert longest_unique_len('pwwkew') == 3\n"
            "assert longest_unique_len('dvdf') == 3\n"
        ),
    ),
    QualityProblem(
        task_id="HQ05",
        name="coin_change_min",
        entry_point="min_coins",
        prompt=(
            "Write a Python function `min_coins(coins: list[int], amount: int) -> int` that returns the minimum "
            "number of coins needed to sum to `amount`, or `-1` if impossible. `amount == 0` returns `0`. "
            "Return only Python code."
        ),
        reference_solution=(
            "def min_coins(coins, amount: int) -> int:\n"
            "    if amount == 0:\n"
            "        return 0\n"
            "    inf = amount + 1\n"
            "    dp = [inf] * (amount + 1)\n"
            "    dp[0] = 0\n"
            "    for c in coins:\n"
            "        if c <= 0:\n"
            "            continue\n"
            "        for a in range(c, amount + 1):\n"
            "            if dp[a - c] + 1 < dp[a]:\n"
            "                dp[a] = dp[a - c] + 1\n"
            "    return -1 if dp[amount] == inf else dp[amount]\n"
        ),
        test_code=(
            "assert min_coins([1, 2, 5], 11) == 3\n"
            "assert min_coins([2], 3) == -1\n"
            "assert min_coins([1, 3, 4], 6) == 2\n"
            "assert min_coins([5], 0) == 0\n"
        ),
    ),
    QualityProblem(
        task_id="HQ06",
        name="roman_to_int",
        entry_point="roman_to_int",
        prompt=(
            "Write a Python function `roman_to_int(s: str) -> int` converting a standard uppercase Roman numeral "
            "(1..3999) into an integer. Return only Python code."
        ),
        reference_solution=(
            "def roman_to_int(s: str) -> int:\n"
            "    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n"
            "    total = 0\n"
            "    prev = 0\n"
            "    for ch in reversed(s):\n"
            "        v = vals[ch]\n"
            "        total += -v if v < prev else v\n"
            "        prev = v\n"
            "    return total\n"
        ),
        test_code=(
            "assert roman_to_int('III') == 3\n"
            "assert roman_to_int('LVIII') == 58\n"
            "assert roman_to_int('MCMXCIV') == 1994\n"
            "assert roman_to_int('XLII') == 42\n"
        ),
    ),
    QualityProblem(
        task_id="HQ07",
        name="matrix_rotate_90_cw",
        entry_point="rotate_matrix_cw",
        prompt=(
            "Write a Python function `rotate_matrix_cw(mat: list[list[int]]) -> list[list[int]]` that returns a new "
            "matrix rotated 90 degrees clockwise without mutating `mat`. Handle empty matrices by returning `[]`. "
            "Return only Python code."
        ),
        reference_solution=(
            "def rotate_matrix_cw(mat):\n"
            "    if not mat or not mat[0]:\n"
            "        return []\n"
            "    rows, cols = len(mat), len(mat[0])\n"
            "    return [[mat[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]\n"
        ),
        test_code=(
            "assert rotate_matrix_cw([]) == []\n"
            "orig = [[1, 2, 3], [4, 5, 6]]\n"
            "assert rotate_matrix_cw(orig) == [[4, 1], [5, 2], [6, 3]]\n"
            "assert orig == [[1, 2, 3], [4, 5, 6]]\n"
            "assert rotate_matrix_cw([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]\n"
        ),
    ),
    QualityProblem(
        task_id="HQ08",
        name="kth_smallest_bst_list",
        entry_point="spiral_order",
        prompt=(
            "Write a Python function `spiral_order(mat: list[list[int]]) -> list[int]` that returns all elements of "
            "an `m x n` matrix in clockwise spiral order. Return `[]` for empty input. Return only Python code."
        ),
        reference_solution=(
            "def spiral_order(mat):\n"
            "    if not mat or not mat[0]:\n"
            "        return []\n"
            "    top, bot = 0, len(mat) - 1\n"
            "    left, right = 0, len(mat[0]) - 1\n"
            "    out = []\n"
            "    while top <= bot and left <= right:\n"
            "        for c in range(left, right + 1):\n"
            "            out.append(mat[top][c])\n"
            "        top += 1\n"
            "        for r in range(top, bot + 1):\n"
            "            out.append(mat[r][right])\n"
            "        right -= 1\n"
            "        if top <= bot:\n"
            "            for c in range(right, left - 1, -1):\n"
            "                out.append(mat[bot][c])\n"
            "            bot -= 1\n"
            "        if left <= right:\n"
            "            for r in range(bot, top - 1, -1):\n"
            "                out.append(mat[r][left])\n"
            "            left += 1\n"
            "    return out\n"
        ),
        test_code=(
            "assert spiral_order([]) == []\n"
            "assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]\n"
            "assert spiral_order([[1, 2, 3, 4], [5, 6, 7, 8]]) == [1, 2, 3, 4, 8, 7, 6, 5]\n"
        ),
    ),
    QualityProblem(
        task_id="HQ09",
        name="edit_distance",
        entry_point="levenshtein_distance",
        prompt=(
            "Write a Python function `levenshtein_distance(a: str, b: str) -> int` computing the minimum number of "
            "single-character insertions, deletions, or substitutions to transform `a` into `b`. Return only Python code."
        ),
        reference_solution=(
            "def levenshtein_distance(a: str, b: str) -> int:\n"
            "    m, n = len(a), len(b)\n"
            "    prev = list(range(n + 1))\n"
            "    for i in range(1, m + 1):\n"
            "        cur = [i] + [0] * n\n"
            "        for j in range(1, n + 1):\n"
            "            cost = 0 if a[i - 1] == b[j - 1] else 1\n"
            "            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)\n"
            "        prev = cur\n"
            "    return prev[n]\n"
        ),
        test_code=(
            "assert levenshtein_distance('', '') == 0\n"
            "assert levenshtein_distance('kitten', 'sitting') == 3\n"
            "assert levenshtein_distance('flaw', 'lawn') == 2\n"
            "assert levenshtein_distance('abc', '') == 3\n"
        ),
    ),
    QualityProblem(
        task_id="HQ10",
        name="sieve_primes",
        entry_point="primes_up_to",
        prompt=(
            "Write a Python function `primes_up_to(n: int) -> list[int]` returning all prime numbers `<= n` "
            "in ascending order. Return `[]` if `n < 2`. Return only Python code."
        ),
        reference_solution=(
            "def primes_up_to(n: int):\n"
            "    if n < 2:\n"
            "        return []\n"
            "    sieve = [True] * (n + 1)\n"
            "    sieve[0] = sieve[1] = False\n"
            "    p = 2\n"
            "    while p * p <= n:\n"
            "        if sieve[p]:\n"
            "            for m in range(p * p, n + 1, p):\n"
            "                sieve[m] = False\n"
            "        p += 1\n"
            "    return [i for i, ok in enumerate(sieve) if ok]\n"
        ),
        test_code=(
            "assert primes_up_to(1) == []\n"
            "assert primes_up_to(2) == [2]\n"
            "assert primes_up_to(20) == [2, 3, 5, 7, 11, 13, 17, 19]\n"
            "assert len(primes_up_to(100)) == 25\n"
        ),
    ),
    QualityProblem(
        task_id="HQ11",
        name="rpn_eval",
        entry_point="eval_rpn",
        prompt=(
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating a Reverse Polish Notation "
            "expression with operators `+`, `-`, `*`, `/` where integer division truncates toward zero. "
            "Return only Python code."
        ),
        reference_solution=(
            "def eval_rpn(tokens) -> int:\n"
            "    st = []\n"
            "    for t in tokens:\n"
            "        if t in {'+', '-', '*', '/'}:\n"
            "            b = st.pop()\n"
            "            a = st.pop()\n"
            "            if t == '+': st.append(a + b)\n"
            "            elif t == '-': st.append(a - b)\n"
            "            elif t == '*': st.append(a * b)\n"
            "            else: st.append(int(a / b))\n"
            "        else:\n"
            "            st.append(int(t))\n"
            "    return st[-1]\n"
        ),
        test_code=(
            "assert eval_rpn(['2', '1', '+', '3', '*']) == 9\n"
            "assert eval_rpn(['4', '13', '5', '/', '+']) == 6\n"
            "assert eval_rpn(['-7', '3', '/']) == -2\n"
        ),
    ),
    QualityProblem(
        task_id="HQ12",
        name="group_anagrams",
        entry_point="group_anagrams_sorted",
        prompt=(
            "Write a Python function `group_anagrams_sorted(words: list[str]) -> list[list[str]]` that groups "
            "anagrams together, sorts each group alphabetically, and sorts the list of groups by their first word. "
            "Return only Python code."
        ),
        reference_solution=(
            "def group_anagrams_sorted(words):\n"
            "    buckets = {}\n"
            "    for w in words:\n"
            "        k = ''.join(sorted(w))\n"
            "        buckets.setdefault(k, []).append(w)\n"
            "    groups = [sorted(g) for g in buckets.values()]\n"
            "    groups.sort(key=lambda g: g[0])\n"
            "    return groups\n"
        ),
        test_code=(
            "assert group_anagrams_sorted(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]\n"
            "assert group_anagrams_sorted([]) == []\n"
        ),
    ),
    QualityProblem(
        task_id="HQ13",
        name="subarray_sum_equals_k",
        entry_point="count_subarrays_with_sum",
        prompt=(
            "Write a Python function `count_subarrays_with_sum(nums: list[int], k: int) -> int` returning the "
            "total number of contiguous subarrays whose sum equals `k` (elements may be negative or zero). "
            "Return only Python code."
        ),
        reference_solution=(
            "def count_subarrays_with_sum(nums, k: int) -> int:\n"
            "    counts = {0: 1}\n"
            "    pref = 0\n"
            "    ans = 0\n"
            "    for x in nums:\n"
            "        pref += x\n"
            "        ans += counts.get(pref - k, 0)\n"
            "        counts[pref] = counts.get(pref, 0) + 1\n"
            "    return ans\n"
        ),
        test_code=(
            "assert count_subarrays_with_sum([1, 1, 1], 2) == 2\n"
            "assert count_subarrays_with_sum([1, 2, 3], 3) == 2\n"
            "assert count_subarrays_with_sum([1, -1, 0], 0) == 3\n"
            "assert count_subarrays_with_sum([], 0) == 0\n"
        ),
    ),
    QualityProblem(
        task_id="HQ14",
        name="dijkstra_shortest_dist",
        entry_point="shortest_path_cost",
        prompt=(
            "Write a Python function `shortest_path_cost(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` "
            "that computes the minimum non-negative weighted directed path cost from `src` to `dst` in a graph with nodes `0..n-1`. "
            "Return `-1` if unreachable. Return only Python code."
        ),
        reference_solution=(
            "import heapq\n"
            "def shortest_path_cost(n: int, edges, src: int, dst: int) -> int:\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, w))\n"
            "    dist = [float('inf')] * n\n"
            "    dist[src] = 0\n"
            "    pq = [(0, src)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d > dist[u]:\n"
            "            continue\n"
            "        if u == dst:\n"
            "            return int(d)\n"
            "        for v, w in adj[u]:\n"
            "            nd = d + w\n"
            "            if nd < dist[v]:\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    return -1\n"
        ),
        test_code=(
            "assert shortest_path_cost(4, [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1)], 0, 3) == 4\n"
            "assert shortest_path_cost(3, [(0, 1, 5)], 0, 2) == -1\n"
            "assert shortest_path_cost(2, [], 1, 1) == 0\n"
        ),
    ),
    QualityProblem(
        task_id="HQ15",
        name="longest_increasing_subsequence",
        entry_point="lis_length",
        prompt=(
            "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest "
            "strictly increasing subsequence in `O(n log n)` time. Return `0` for empty input. Return only Python code."
        ),
        reference_solution=(
            "from bisect import bisect_left\n"
            "def lis_length(nums) -> int:\n"
            "    tails = []\n"
            "    for x in nums:\n"
            "        i = bisect_left(tails, x)\n"
            "        if i == len(tails):\n"
            "            tails.append(x)\n"
            "        else:\n"
            "            tails[i] = x\n"
            "    return len(tails)\n"
        ),
        test_code=(
            "assert lis_length([]) == 0\n"
            "assert lis_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4\n"
            "assert lis_length([7, 7, 7, 7]) == 1\n"
            "assert lis_length([1, 2, 3, 4, 5]) == 5\n"
        ),
    ),
    QualityProblem(
        task_id="HQ16",
        name="flatten_nested_dict",
        entry_point="flatten_dict",
        prompt=(
            "Write a Python function `flatten_dict(d: dict, sep: str = '.') -> dict` that flattens nested dicts "
            "by joining keys with `sep`. Empty sub-dicts should be omitted. Return only Python code."
        ),
        reference_solution=(
            "def flatten_dict(d: dict, sep: str = '.') -> dict:\n"
            "    out = {}\n"
            "    def _walk(obj, prefix):\n"
            "        for k, v in obj.items():\n"
            "            nk = f'{prefix}{sep}{k}' if prefix else str(k)\n"
            "            if isinstance(v, dict):\n"
            "                _walk(v, nk)\n"
            "            else:\n"
            "                out[nk] = v\n"
            "    _walk(d, '')\n"
            "    return out\n"
        ),
        test_code=(
            "assert flatten_dict({'a': {'b': 1, 'c': {'d': 2}}, 'e': 3}) == {'a.b': 1, 'a.c.d': 2, 'e': 3}\n"
            "assert flatten_dict({'x': {}, 'y': 10}, sep='/') == {'y': 10}\n"
            "assert flatten_dict({}) == {}\n"
        ),
    ),
    QualityProblem(
        task_id="HQ17",
        name="bit_reverse_u32",
        entry_point="reverse_bits_u32",
        prompt=(
            "Write a Python function `reverse_bits_u32(n: int) -> int` that reverses the 32 bits of an unsigned "
            "32-bit integer `n`. Return only Python code."
        ),
        reference_solution=(
            "def reverse_bits_u32(n: int) -> int:\n"
            "    res = 0\n"
            "    for _ in range(32):\n"
            "        res = (res << 1) | (n & 1)\n"
            "        n >>= 1\n"
            "    return res\n"
        ),
        test_code=(
            "assert reverse_bits_u32(0) == 0\n"
            "assert reverse_bits_u32(1) == (1 << 31)\n"
            "assert reverse_bits_u32(43261596) == 964176192\n"
            "assert reverse_bits_u32(0xFFFFFFFF) == 0xFFFFFFFF\n"
        ),
    ),
    QualityProblem(
        task_id="HQ18",
        name="word_break_check",
        entry_point="can_segment_word",
        prompt=(
            "Write a Python function `can_segment_word(s: str, word_dict: list[str]) -> bool` returning `True` iff "
            "`s` can be segmented into a sequence of one or more dictionary words (words may be reused). "
            "Return only Python code."
        ),
        reference_solution=(
            "def can_segment_word(s: str, word_dict) -> bool:\n"
            "    words = set(word_dict)\n"
            "    n = len(s)\n"
            "    dp = [False] * (n + 1)\n"
            "    dp[0] = True\n"
            "    for i in range(1, n + 1):\n"
            "        for j in range(i):\n"
            "            if dp[j] and s[j:i] in words:\n"
            "                dp[i] = True\n"
            "                break\n"
            "    return dp[n]\n"
        ),
        test_code=(
            "assert can_segment_word('leetcode', ['leet', 'code']) is True\n"
            "assert can_segment_word('applepenapple', ['apple', 'pen']) is True\n"
            "assert can_segment_word('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False\n"
        ),
    ),
    QualityProblem(
        task_id="HQ19",
        name="lru_cache_class",
        entry_point="SimpleLRU",
        prompt=(
            "Write a Python class `SimpleLRU(capacity: int)` with `get(key) -> int` (returns `-1` if missing) "
            "and `put(key, value) -> None` implementing O(1) Least Recently Used eviction. Return only Python code."
        ),
        reference_solution=(
            "from collections import OrderedDict\n"
            "class SimpleLRU:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.cap = capacity\n"
            "        self.od = OrderedDict()\n"
            "    def get(self, key):\n"
            "        if key not in self.od:\n"
            "            return -1\n"
            "        self.od.move_to_end(key)\n"
            "        return self.od[key]\n"
            "    def put(self, key, value) -> None:\n"
            "        if key in self.od:\n"
            "            self.od.move_to_end(key)\n"
            "        self.od[key] = value\n"
            "        if len(self.od) > self.cap:\n"
            "            self.od.popitem(last=False)\n"
        ),
        test_code=(
            "c = SimpleLRU(2)\n"
            "c.put(1, 10)\n"
            "c.put(2, 20)\n"
            "assert c.get(1) == 10\n"
            "c.put(3, 30)\n"
            "assert c.get(2) == -1\n"
            "assert c.get(3) == 30\n"
            "c.put(1, 15)\n"
            "assert c.get(1) == 15\n"
        ),
    ),
    QualityProblem(
        task_id="HQ20",
        name="canonical_unix_path",
        entry_point="simplify_unix_path",
        prompt=(
            "Write a Python function `simplify_unix_path(path: str) -> str` converting an absolute Unix path "
            "to its canonical form (collapsing multiple slashes, resolving `.` and `..`, no trailing slash except `/`). "
            "Return only Python code."
        ),
        reference_solution=(
            "def simplify_unix_path(path: str) -> str:\n"
            "    st = []\n"
            "    for part in path.split('/'):\n"
            "        if not part or part == '.':\n"
            "            continue\n"
            "        if part == '..':\n"
            "            if st:\n"
            "                st.pop()\n"
            "        else:\n"
            "            st.append(part)\n"
            "    return '/' + '/'.join(st)\n"
        ),
        test_code=(
            "assert simplify_unix_path('/home//foo/') == '/home/foo'\n"
            "assert simplify_unix_path('/../') == '/'\n"
            "assert simplify_unix_path('/a/./b/../../c/') == '/c'\n"
            "assert simplify_unix_path('/a/../../b/../c//.//') == '/c'\n"
        ),
    ),
]

QUALITY_BY_ID: Dict[str, QualityProblem] = {p.task_id: p for p in QUALITY_PROBLEMS}


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fenced blocks or return stripped raw text."""
    pattern = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(text or "")
    if matches:
        return matches[0].strip()
    return (text or "").strip()


def evaluate_solution(problem: QualityProblem, response_text: str, timeout_s: float = 5.0) -> Dict[str, Any]:
    """Execute candidate solution against problem.test_code in a timeout-bounded isolated subprocess."""
    code = extract_python_code(response_text)
    if not code:
        return {"passed": False, "reason": "empty_code", "elapsed_ms": 0.0}
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"passed": False, "reason": f"syntax_error: {exc}", "elapsed_ms": 0.0}

    script = f"{code}\n\n{problem.test_code}\nprint('__QUALITY_PASS__')\n"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
        )
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "reason": f"timeout_after_{timeout_s}s",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ok = proc.returncode == 0 and "__QUALITY_PASS__" in proc.stdout
    reason = "ok" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit_code={proc.returncode}")
    return {"passed": ok, "reason": reason, "elapsed_ms": elapsed_ms}


def summarize_quality_results(rows: List[Dict[str, Any]], max_allowed_drop: float = 0.05) -> Dict[str, Any]:
    """Compute per-mode pass@1 and delta vs nospec."""
    by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)

    summary: Dict[str, Any] = {}
    nospec_rate: Optional[float] = None
    if "nospec" in by_mode and by_mode["nospec"]:
        nospec_rate = sum(1 for r in by_mode["nospec"] if r["passed"]) / len(by_mode["nospec"])

    for mode, m_rows in by_mode.items():
        passed_n = sum(1 for r in m_rows if r["passed"])
        rate = passed_n / len(m_rows) if m_rows else 0.0
        delta = round(rate - nospec_rate, 4) if nospec_rate is not None else None
        dec_vals = [r["decode_tps"] for r in m_rows if isinstance(r.get("decode_tps"), (int, float))]
        summary[mode] = {
            "passed": passed_n,
            "total": len(m_rows),
            "pass_at_1": round(rate, 4),
            "delta_vs_nospec": delta,
            "quality_preserved": (delta >= -max_allowed_drop) if delta is not None else True,
            "mean_decode_tps": round(statistics.mean(dec_vals), 2) if dec_vals else None,
        }
    return summary


def run_dry_reference_check(task_ids: Optional[List[str]] = None, timeout_s: float = 5.0) -> Dict[str, Any]:
    selected = [QUALITY_BY_ID[tid] for tid in task_ids] if task_ids else list(QUALITY_PROBLEMS)
    rows = []
    for prob in selected:
        res = evaluate_solution(prob, prob.reference_solution, timeout_s=timeout_s)
        rows.append(
            {
                "mode": "reference",
                "task_id": prob.task_id,
                "name": prob.name,
                "passed": res["passed"],
                "reason": res["reason"],
                "elapsed_ms": res["elapsed_ms"],
            }
        )
    return {
        "suite": "quality_pass_at_1_v1",
        "summary_by_mode": summarize_quality_results(rows),
        "results": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="20-Problem Quality Benchmark Suite (pass@1)")
    ap.add_argument("--track", choices=["core", "lamq14"], default="core")
    ap.add_argument("--dflash", default=None, help="Override DFlash2 drafter .q4iq path")
    ap.add_argument("--modes", default="nospec,hybrid", help="Comma-separated modes (e.g. nospec,hybrid,dflash2)")
    ap.add_argument("--tasks", default=None, help="Comma-separated subset of HQ01..HQ20")
    ap.add_argument("--profile", choices=["256k", "16k"], default="16k")
    ap.add_argument("--max-seq", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout-s", type=float, default=5.0)
    ap.add_argument("--tokenizer", default="models/LookAtMyQuant-5.3-13.5GB/tokenizer.json")
    ap.add_argument("--out", default="docs/quality_pass_at_1.json")
    ap.add_argument("--dry-run-reference", action="store_true", help="Run all 20 reference solutions offline on CPU")
    args = ap.parse_args()

    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    if args.dry_run_reference:
        rep = run_dry_reference_check(task_ids=task_ids, timeout_s=args.timeout_s)
        print(json.dumps(rep, indent=2))
        s = rep["summary_by_mode"]["reference"]
        return 0 if s["passed"] == s["total"] else 1

    sys.path.insert(0, str(SCRIPTS_DIR))
    sys.path.insert(0, str(REPO_ROOT / "engines" / "zako" / "tools"))
    import bench_p2_matrix as bpm
    from zako_serving import native as srv

    max_seq = args.max_seq if args.max_seq is not None else (262144 if args.profile == "256k" else 16384)
    tok = bpm.PureQwen4Tokenizer(Path(args.tokenizer))
    dflash_path = bpm.resolve_dflash_path(args.track, cli_dflash=args.dflash)
    cmd = bpm.build_bench_engine_cmd(args.track, max_seq, cli_dflash=args.dflash)

    os.environ["ZAKO_PREFIX_CACHE"] = "0"
    worker = srv.EngineWorker(cmd, default_mode="hybrid", startup_timeout_s=180.0, request_timeout_s=300.0)
    stop_ids = [248046, 248044]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    selected = [QUALITY_BY_ID[tid] for tid in task_ids] if task_ids else list(QUALITY_PROBLEMS)
    sampling = {"temperature": args.temperature}

    rows: List[Dict[str, Any]] = []
    try:
        warm_ids = bpm.format_prompt(tok, "Say ok.")
        list(worker.stream_tokens(warm_ids, 4, stop_ids, mode="hybrid", sampling={"temperature": 0.0}))

        for mode in modes:
            for prob in selected:
                pids = bpm.format_prompt(tok, prob.prompt)
                t0 = time.perf_counter()
                gen_ids: List[int] = []
                stats: Dict[str, Any] = {}
                for ev, payload in worker.stream_tokens(pids, args.max_new, stop_ids, mode=mode, sampling=sampling):
                    if ev == "tok":
                        gen_ids.append(payload)
                    elif ev == "tokens":
                        gen_ids.extend(payload)
                    elif ev == "done":
                        stats = payload or {}
                total_s = max(time.perf_counter() - t0, 1e-6)
                text = tok.decode(gen_ids, skip_special_tokens=True)
                ev_res = evaluate_solution(prob, text, timeout_s=args.timeout_s)
                rec = {
                    "mode": mode,
                    "task_id": prob.task_id,
                    "name": prob.name,
                    "completion_tokens": len(gen_ids),
                    "decode_tps": round(float(stats.get("decode_tps", 0.0)), 2),
                    "e2e_tps": round(len(gen_ids) / total_s, 2),
                    "avg_accept": round(float(stats.get("avg_accept", 1.0)), 3),
                    "passed": ev_res["passed"],
                    "reason": ev_res["reason"],
                    "eval_ms": ev_res["elapsed_ms"],
                }
                rows.append(rec)
                print(
                    f"[{mode:7s}][{prob.task_id} {prob.name:26s}] tok={rec['completion_tokens']:3d} "
                    f"dec={rec['decode_tps']:5.1f} pass={rec['passed']}",
                    flush=True,
                )
    finally:
        worker.stop()

    out_doc = {
        "suite": "quality_pass_at_1_v1",
        "track": args.track,
        "dflash": dflash_path,
        "max_seq": max_seq,
        "max_new": args.max_new,
        "temperature": args.temperature,
        "summary_by_mode": summarize_quality_results(rows),
        "results": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
