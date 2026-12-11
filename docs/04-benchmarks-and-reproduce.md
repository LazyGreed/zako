# Benchmarks & Reproduction

## Unit & Contract Verification

```bash
make -C engines/zako test
```

Runs `tests/test_contracts.cpp` (both `rtx3050-6gb` and `rtx5070ti-16gb` hardware contracts, speculative epoch guard, and confidence verify policy) and `tests/test_cold_moe.cpp` (AVX-VNNI cold MoE bit-exact parity & 20x concurrency stress).

## Non-Degradation Quality Gates

```bash
# HumanEval+ (164 problems, evalplus)
python3 scripts/eval_humaneval_plus.py --base-url http://127.0.0.1:8080/v1 --output /tmp/he_zako.jsonl

# LiveCodeBench v6
python3 scripts/eval_lcb_v6.py --base-url http://127.0.0.1:8080/v1
```

## Immutable Receipts

- RTX 3050 6GB (`sm_86`): [`docs/receipts/rtx3050/`](receipts/rtx3050/)
- RTX 5070 Ti 16GB (`sm_120a`): [`docs/receipts/rtx5070ti/`](receipts/rtx5070ti/)
