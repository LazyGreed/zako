"""Non-trivial 8-task verifiable benchmark suite for SEAMS harness evolution."""
from __future__ import annotations

from .evolve import TaskSpec

EIGHT_TASK_SUITE: list[TaskSpec] = [
    TaskSpec(
        task_id="mod_pow_chain",
        prompt=(
            "Compute ((7^5 mod 97) * 13 + 42) mod 89. Show no extra guesses and wrap the final integer "
            "exactly in <ans>...</ans>."
        ),
        expected_substr="<ans>24</ans>",
    ),
    TaskSpec(
        task_id="py_slice_bug",
        prompt=(
            "What exact string does Python print for:\n"
            "s = 'abcdefghij'\n"
            "print(s[1:8:2][::-1])\n"
            "Wrap ONLY the printed string in <ans>...</ans>."
        ),
        expected_substr="<ans>hfdb</ans>",
    ),
    TaskSpec(
        task_id="json_canonical_keys",
        prompt=(
            "Sort the keys of {'z': 1, 'a': [3, 2], 'm': True} alphabetically and emit compact JSON "
            "with no spaces after ':' or ',', wrapped in <ans>...</ans>."
        ),
        expected_substr='<ans>{"a":[3,2],"m":true,"z":1}</ans>',
    ),
    TaskSpec(
        task_id="bitmask_xor",
        prompt=(
            "Evaluate (0b11010110 ^ 0b01101101) & 0x7F in decimal and wrap ONLY the decimal integer "
            "in <ans>...</ans>."
        ),
        expected_substr="<ans>59</ans>",
    ),
    TaskSpec(
        task_id="regex_match_count",
        prompt=(
            "How many non-overlapping matches does Python re.findall(r'\\b[a-z]{3}\\b', 'the cat sat on a mat 123 dog') "
            "return? Wrap ONLY the integer in <ans>...</ans>."
        ),
        expected_substr="<ans>5</ans>",
    ),
    TaskSpec(
        task_id="fib_mod",
        prompt=(
            "With F(0)=0, F(1)=1, F(n)=F(n-1)+F(n-2), compute F(15) mod 100. "
            "Wrap ONLY the integer in <ans>...</ans>."
        ),
        expected_substr="<ans>10</ans>",
    ),
    TaskSpec(
        task_id="base36_encode",
        prompt=(
            "Convert decimal 1295 to uppercase base-36 (digits 0-9, A-Z) and wrap ONLY the result in <ans>...</ans>."
        ),
        expected_substr="<ans>ZZ</ans>",
    ),
    TaskSpec(
        task_id="py_dict_order",
        prompt=(
            "What exact output does Python print for:\n"
            "d = {'b': 2, 'a': 1, 'c': 3}\n"
            "d['a'] = 9\n"
            "d.pop('b')\n"
            "d['b'] = 4\n"
            "print(','.join(f'{k}={v}' for k, v in d.items()))\n"
            "Wrap ONLY the printed line in <ans>...</ans>."
        ),
        expected_substr="<ans>a=9,c=3,b=4</ans>",
    ),
]


def get_default_tasks() -> list[TaskSpec]:
    return list(EIGHT_TASK_SUITE)
