#!/usr/bin/env python3
"""CLI for the SEAMS Atomic Scope Controller wired to Zako."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .atomic import snapshot_workspace
from .controller import ScopeController
from .evolve import TaskSpec, run_evolution_loop
from .probe import run_initial_probe
from .tasks import get_default_tasks
from .zako_client import ZakoClient, run_scope_reviewer


def _cmd_init(args: argparse.Namespace) -> int:
    ctrl = ScopeController.from_workspace(Path(args.workspace))
    ctrl.save_state(Path(args.state_dir))
    print(json.dumps(ctrl.boundary_summary(), indent=2))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    ctrl = ScopeController.load_state(Path(args.state_dir))
    print(json.dumps(ctrl.boundary_summary(), indent=2))
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    ctrl = ScopeController.load_state(state_dir)
    report = Path(args.report).read_text(encoding="utf-8") if args.report else "No report provided."
    client = ZakoClient(base_url=args.base_url, api_key=args.api_key)
    prop = run_scope_reviewer(
        client=client,
        model=args.model,
        boundary_summary=ctrl.boundary_summary(),
        evolve_report=report,
        controller_outcome={"status": "retained_cumulative"},
        max_leaves=ctrl.config.max_expansions_per_review,
        max_tokens=args.max_tokens,
    )
    res = ctrl.apply_reviewer_expansion(prop.leaf_ids, prop.reason)
    ctrl.save_state(state_dir)
    print(json.dumps({
        "proposal": {"leaf_ids": prop.leaf_ids, "reason": prop.reason},
        "applied": {"admitted": res.admitted, "rejected": res.rejected},
        "usage": {
            "prompt_tokens": prop.prompt_tokens,
            "completion_tokens": prop.completion_tokens,
            "cached_tokens": prop.cached_tokens,
        },
        "boundary": ctrl.boundary_summary(),
    }, indent=2))
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    """Live end-to-end smoke test: decompose seed harness -> probe -> evolve -> Zako Scope Reviewer."""
    with tempfile.TemporaryDirectory(prefix="seams_smoke_") as tmp:
        ws = Path(tmp) / "harness"
        ws.mkdir()
        (ws / "system_prompt.md").write_text("# Role\nBe concise.\n\n# Recovery\nRetry once.\n", encoding="utf-8")
        (ws / "shell_tool.py").write_text("def run_cmd(cmd: str) -> str:\n    return cmd\n", encoding="utf-8")
        (ws / "middleware.py").write_text("def on_stall(state: dict) -> str:\n    return 'continue'\n", encoding="utf-8")

        ctrl = ScopeController.from_workspace(ws)
        snap0 = snapshot_workspace(ws)

        # Stage 2: Initial Probe admits prompt recovery, leaves middleware frozen
        rec_id = "prompt:system_prompt.md#heading:recovery"
        ctrl.record_probe_outcome([rec_id], paired_gain=2.5, hard_crash=False)
        s0 = ctrl.finalize_initial_scope()

        # Stage 3: Valid in-scope edit to Recovery section
        (ws / "system_prompt.md").write_text(
            "# Role\nBe concise.\n\n# Recovery\nRetry once and inspect stderr.\n", encoding="utf-8"
        )
        snap1 = snapshot_workspace(ws)
        out1 = ctrl.verify_and_process_candidate(snap0, snap1, paired_gain=1.5)

        # Live read-only Scope Reviewer call via Zako gateway
        client = ZakoClient(base_url=args.base_url, api_key=args.api_key)
        evolve_report = (
            "Prompt recovery rules improved Pass@1 by +1.5pp, but trajectories still stall on long shell loops. "
            "We need to inject stall recovery directly inside middleware `middleware:middleware.py#func:on_stall` "
            "(currently frozen)."
        )
        prop = run_scope_reviewer(
            client=client,
            model=args.model,
            boundary_summary=ctrl.boundary_summary(),
            evolve_report=evolve_report,
            controller_outcome={"iteration": out1.iteration, "accepted": out1.accepted, "paired_gain": out1.paired_gain},
            max_leaves=ctrl.config.max_expansions_per_review,
            max_tokens=args.max_tokens,
        )
        exp = ctrl.apply_reviewer_expansion(prop.leaf_ids, prop.reason)
        print(json.dumps({
            "model": args.model,
            "s0": s0,
            "iter1_accepted": out1.accepted,
            "reviewer_proposal": {"leaf_ids": prop.leaf_ids, "reason": prop.reason},
            "expansion_applied": {"admitted": exp.admitted, "rejected": exp.rejected},
            "usage": {
                "prompt_tokens": prop.prompt_tokens,
                "completion_tokens": prop.completion_tokens,
                "cached_tokens": prop.cached_tokens,
            },
            "boundary_after": ctrl.boundary_summary(),
        }, indent=2))
    return 0



def _cmd_evolve_smoke(args: argparse.Namespace) -> int:
    """Live end-to-end paired-rollout evolution loop smoke test against Zako."""
    with tempfile.TemporaryDirectory(prefix="seams_evolve_") as tmp:
        ws = Path(tmp) / "harness"
        st = Path(tmp) / "state"
        ws.mkdir()
        (ws / "system_prompt.md").write_text(
            "# Role\nYou solve coding and math tasks.\n\n"
            "# OutputFormat\nAnswer briefly.\n",
            encoding="utf-8",
        )
        (ws / "middleware.py").write_text("def on_stall(state: dict) -> str:\n    return 'continue'\n", encoding="utf-8")

        ctrl = ScopeController.from_workspace(ws)
        ctrl.record_probe_outcome(["prompt:system_prompt.md#heading:outputformat"], paired_gain=1.0)
        ctrl.finalize_initial_scope()

        tasks = [
            TaskSpec(
                task_id="arith_tag",
                prompt="Compute 17 * 23 and wrap ONLY the final integer in <ans>...</ans> tags.",
                expected_substr="<ans>391</ans>",
            ),
            TaskSpec(
                task_id="hex_tag",
                prompt="Convert decimal 255 to uppercase hexadecimal without 0x prefix and wrap in <ans>...</ans>.",
                expected_substr="<ans>FF</ans>",
            ),
        ]
        client = ZakoClient(base_url=args.base_url, api_key=args.api_key)
        summary = run_evolution_loop(
            workspace=ws,
            controller=ctrl,
            tasks=tasks,
            client=client,
            model=args.model,
            reviewer_model=args.reviewer_model or args.model,
            iterations=args.iterations,
            concurrency=args.concurrency,
            review_interval=args.review_interval,
            max_tokens=args.max_tokens,
            state_dir=st,
        )
        print(json.dumps(summary.to_dict(), indent=2))
    return 0



def _cmd_probe(args: argparse.Namespace) -> int:
    ws = Path(args.workspace)
    st = Path(args.state_dir)
    ctrl = ScopeController.from_workspace(ws)
    client = ZakoClient(base_url=args.base_url, api_key=args.api_key)
    tasks = get_default_tasks()[: args.num_tasks]
    summary = run_initial_probe(
        workspace=ws,
        controller=ctrl,
        tasks=tasks,
        client=client,
        model=args.model,
        max_attempts_per_component=args.max_attempts,
        max_components=args.max_components,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        state_dir=st,
    )
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


def _cmd_bench_evolve(args: argparse.Namespace) -> int:
    """Run Stage 2 probe (optional) + Stage 3 8-task SEAMS evolution benchmark against Zako."""
    with tempfile.TemporaryDirectory(prefix="seams_bench_") as tmp:
        ws = Path(tmp) / "harness"
        st = Path(tmp) / "state"
        ws.mkdir()
        (ws / "system_prompt.md").write_text(
            "# Role\n"
            "You are a precise software engineering and mathematics verification agent. "
            "Always follow all constraints, preserve exact formatting, and verify intermediate calculations "
            "carefully before producing the final answer.\n\n"
            "# Constraints\n"
            "Never fabricate outputs. Do not include markdown fences inside <ans>...</ans> tags. "
            "Always emit the exact requested delimiter.\n\n"
            "# Verification\n"
            "Check your answer once.\n\n"
            "# OutputFormat\n"
            "Wrap the final answer in <ans>...</ans>.\n",
            encoding="utf-8",
        )
        (ws / "middleware.py").write_text(
            "def on_stall(state: dict) -> str:\n    return 'continue'\n",
            encoding="utf-8",
        )

        ctrl = ScopeController.from_workspace(ws)
        client = ZakoClient(base_url=args.base_url, api_key=args.api_key)
        tasks = get_default_tasks()
        probe_summary = None
        if args.run_probe:
            probe_summary = run_initial_probe(
                workspace=ws,
                controller=ctrl,
                tasks=tasks[:4],
                client=client,
                model=args.model,
                max_attempts_per_component=1,
                max_components=args.max_probe_components,
                concurrency=args.concurrency,
                max_tokens=args.max_tokens,
                state_dir=st,
            )
            if not ctrl.editable_ids():
                ctrl.components["prompt:system_prompt.md#heading:verification"].state = "active"
        else:
            ctrl.record_probe_outcome(["prompt:system_prompt.md#heading:verification"], paired_gain=1.0)
            ctrl.finalize_initial_scope()

        evo_summary = run_evolution_loop(
            workspace=ws,
            controller=ctrl,
            tasks=tasks,
            client=client,
            model=args.model,
            reviewer_model=args.reviewer_model or args.model,
            iterations=args.iterations,
            concurrency=args.concurrency,
            review_interval=args.review_interval,
            max_tokens=args.max_tokens,
            state_dir=st,
        )
        payload = {
            "probe": probe_summary.to_dict() if probe_summary is not None else None,
            "evolution": evo_summary.to_dict(),
        }
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SEAMS Atomic Scope Controller CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--workspace", required=True)
    p_init.add_argument("--state-dir", required=True)
    p_init.set_defaults(func=_cmd_init)

    p_stat = sub.add_parser("status")
    p_stat.add_argument("--state-dir", required=True)
    p_stat.set_defaults(func=_cmd_status)

    p_rev = sub.add_parser("review")
    p_rev.add_argument("--state-dir", required=True)
    p_rev.add_argument("--model", default="qwen4-35b-a3b")
    p_rev.add_argument("--report", default="")
    p_rev.add_argument("--base-url", default="http://127.0.0.1:8990")
    p_rev.add_argument("--api-key", default="")
    p_rev.add_argument("--max-tokens", type=int, default=1024)
    p_rev.set_defaults(func=_cmd_review)

    p_sm = sub.add_parser("smoke")
    p_sm.add_argument("--model", default="qwen4-35b-a3b")
    p_sm.add_argument("--base-url", default="http://127.0.0.1:8990")
    p_sm.add_argument("--api-key", default="")
    p_sm.add_argument("--max-tokens", type=int, default=1024)
    p_sm.set_defaults(func=_cmd_smoke)


    p_ev = sub.add_parser("evolve-smoke")
    p_ev.add_argument("--model", default="qwen4-35b-a3b")
    p_ev.add_argument("--reviewer-model", default="")
    p_ev.add_argument("--base-url", default="http://127.0.0.1:8990")
    p_ev.add_argument("--api-key", default="")
    p_ev.add_argument("--iterations", type=int, default=2)
    p_ev.add_argument("--concurrency", type=int, default=4)
    p_ev.add_argument("--review-interval", type=int, default=1)
    p_ev.add_argument("--max-tokens", type=int, default=512)
    p_ev.set_defaults(func=_cmd_evolve_smoke)


    p_pr = sub.add_parser("probe")
    p_pr.add_argument("--workspace", required=True)
    p_pr.add_argument("--state-dir", required=True)
    p_pr.add_argument("--model", default="qwen4-35b-a3b")
    p_pr.add_argument("--base-url", default="http://127.0.0.1:8990")
    p_pr.add_argument("--api-key", default="")
    p_pr.add_argument("--max-attempts", type=int, default=2)
    p_pr.add_argument("--max-components", type=int, default=None)
    p_pr.add_argument("--num-tasks", type=int, default=4)
    p_pr.add_argument("--concurrency", type=int, default=4)
    p_pr.add_argument("--max-tokens", type=int, default=512)
    p_pr.set_defaults(func=_cmd_probe)

    p_be = sub.add_parser("bench-evolve")
    p_be.add_argument("--model", default="qwen4-35b-a3b")
    p_be.add_argument("--reviewer-model", default="gemma-4-26b-a4b-it")
    p_be.add_argument("--base-url", default="http://127.0.0.1:8990")
    p_be.add_argument("--api-key", default="")
    p_be.add_argument("--run-probe", action="store_true")
    p_be.add_argument("--max-probe-components", type=int, default=3)
    p_be.add_argument("--iterations", type=int, default=3)
    p_be.add_argument("--concurrency", type=int, default=8)
    p_be.add_argument("--review-interval", type=int, default=1)
    p_be.add_argument("--max-tokens", type=int, default=512)
    p_be.add_argument("--output", default="")
    p_be.set_defaults(func=_cmd_bench_evolve)

    ns = ap.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
