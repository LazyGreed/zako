"""Stage 1: Atomic component decomposition & independent diff verification."""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

ComponentState = Literal["active", "probationary", "frozen", "fixed"]

DEFAULT_NAMESPACES = ("prompt", "tool", "middleware", "memory", "skill")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class AtomicComponent:
    component_id: str
    namespace: str
    rel_path: str
    selector: str
    fingerprint: str
    state: ComponentState = "frozen"
    dependencies: list[str] = field(default_factory=list)
    cooldown_remaining: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AtomicComponent":
        return cls(
            component_id=d["component_id"],
            namespace=d["namespace"],
            rel_path=d["rel_path"],
            selector=d["selector"],
            fingerprint=d["fingerprint"],
            state=d.get("state", "frozen"),
            dependencies=list(d.get("dependencies", [])),
            cooldown_remaining=int(d.get("cooldown_remaining", 0)),
        )


@dataclass(frozen=True)
class DiffReport:
    modified_ids: list[str]
    created_paths: list[str]
    deleted_paths: list[str]
    unmapped_paths: list[str]
    content_fingerprints: dict[str, tuple[str, str]]  # component_id -> (before_fp, after_fp)


def _infer_namespace(rel_path: str) -> str:
    low = rel_path.lower()
    if "prompt" in low or low.endswith(".md"):
        return "prompt"
    if "middleware" in low:
        return "middleware"
    if "memory" in low:
        return "memory"
    if "skill" in low:
        return "skill"
    if "tool" in low or low.endswith(".py"):
        return "tool"
    return "prompt"


def _extract_markdown_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str, list[str]]] = []
    cur_title = "root"
    cur_buf: list[str] = []
    for line in lines:
        m = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if m:
            if cur_buf:
                sections.append((cur_title, cur_buf))
            slug = re.sub(r"[^a-z0-9]+", "_", m.group(2).lower()).strip("_") or "section"
            cur_title = f"heading:{slug}"
            cur_buf = [line]
        else:
            cur_buf.append(line)
    if cur_buf or not sections:
        sections.append((cur_title, cur_buf))
    return [(sel, "".join(buf)) for sel, buf in sections]


def _extract_python_units(text: str) -> list[tuple[str, str]]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [("module:raw", text)]
    lines = text.splitlines(keepends=True)
    units: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = max(0, node.lineno - 1)
            end = node.end_lineno or (start + 1)
            kind = "class" if isinstance(node, ast.ClassDef) else "func"
            units.append((f"{kind}:{node.name}", "".join(lines[start:end])))
    if not units:
        units.append(("module:body", text))
    return units


def _extract_yaml_domains(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines(keepends=True)
    domains: list[tuple[str, list[str]]] = []
    cur_key = "root"
    cur_buf: list[str] = []
    for line in lines:
        m = re.match(r"^([A-Za-z0-9_-]+)\s*:", line)
        if m:
            if cur_buf:
                domains.append((cur_key, cur_buf))
            cur_key = f"yaml:{m.group(1)}"
            cur_buf = [line]
        else:
            cur_buf.append(line)
    if cur_buf or not domains:
        domains.append((cur_key, cur_buf))
    return [(sel, "".join(buf)) for sel, buf in domains]


def _extract_units_for_file(rel_path: str, text: str) -> list[tuple[str, str]]:
    suffix = Path(rel_path).suffix.lower()
    if suffix == ".md":
        return _extract_markdown_sections(text)
    if suffix == ".py":
        return _extract_python_units(text)
    if suffix in (".yaml", ".yml"):
        return _extract_yaml_domains(text)
    return [("file:full", text)]


def snapshot_workspace(root: Path) -> dict[str, str]:
    """Capture text contents of all tracked harness files under root."""
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(root).parts):
            continue
        try:
            out[rel] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
    return out


def decompose_workspace(
    root: Path,
    include_create_permissions: bool = True,
) -> dict[str, AtomicComponent]:
    """Build stable atomic component inventory from seed harness H_0."""
    snap = snapshot_workspace(root)
    index: dict[str, AtomicComponent] = {}
    for rel, text in snap.items():
        ns = _infer_namespace(rel)
        for selector, chunk in _extract_units_for_file(rel, text):
            cid = f"{ns}:{rel}#{selector}"
            index[cid] = AtomicComponent(
                component_id=cid,
                namespace=ns,
                rel_path=rel,
                selector=selector,
                fingerprint=sha256_text(chunk),
                state="frozen",
            )
    if include_create_permissions:
        for ns in DEFAULT_NAMESPACES:
            cid = f"create:{ns}"
            index[cid] = AtomicComponent(
                component_id=cid,
                namespace="create",
                rel_path="",
                selector=ns,
                fingerprint="create_perm",
                state="frozen",
            )
    return index


def diff_workspace(
    before: dict[str, str],
    after: dict[str, str],
    index: dict[str, AtomicComponent],
) -> DiffReport:
    """Independently map before/after file snapshots to modified atomic component IDs."""
    modified_ids: list[str] = []
    created_paths: list[str] = []
    deleted_paths: list[str] = []
    unmapped_paths: list[str] = []
    fps: dict[str, tuple[str, str]] = {}

    all_paths = sorted(set(before.keys()) | set(after.keys()))
    for rel in all_paths:
        b_txt = before.get(rel)
        a_txt = after.get(rel)
        if b_txt == a_txt:
            continue
        if b_txt is None and a_txt is not None:
            created_paths.append(rel)
            ns = _infer_namespace(rel)
            create_id = f"create:{ns}"
            if create_id in index:
                modified_ids.append(create_id)
                fps[create_id] = ("absent", sha256_text(a_txt))
            else:
                unmapped_paths.append(rel)
            continue
        if b_txt is not None and a_txt is None:
            deleted_paths.append(rel)
            ns = _infer_namespace(rel)
            create_id = f"create:{ns}"
            if create_id in index:
                modified_ids.append(create_id)
                fps[create_id] = (sha256_text(b_txt), "deleted")
            else:
                unmapped_paths.append(rel)
            continue

        assert b_txt is not None and a_txt is not None
        b_units = dict(_extract_units_for_file(rel, b_txt))
        a_units = dict(_extract_units_for_file(rel, a_txt))
        ns = _infer_namespace(rel)
        matched_any = False
        # If a modified Python file has a syntax error, attribute the breakage to its indexed leaves
        if rel.endswith(".py") and list(a_units.keys()) == ["module:raw"]:
            file_leaves = [cid for cid, comp in index.items() if comp.rel_path == rel]
            if file_leaves:
                for cid in file_leaves:
                    modified_ids.append(cid)
                    fps[cid] = (sha256_text(b_txt), sha256_text(a_txt))
                continue
        for sel in sorted(set(b_units.keys()) | set(a_units.keys())):
            if b_units.get(sel) == a_units.get(sel):
                continue
            cid = f"{ns}:{rel}#{sel}"
            if cid in index:
                modified_ids.append(cid)
                fps[cid] = (sha256_text(b_units.get(sel, "")), sha256_text(a_units.get(sel, "")))
                matched_any = True
            else:
                # Structural change outside mapped atomic leaves (e.g. new top-level function)
                create_id = f"create:{ns}"
                if create_id in index:
                    if create_id not in modified_ids:
                        modified_ids.append(create_id)
                        fps[create_id] = (sha256_text(b_units.get(sel, "")), sha256_text(a_units.get(sel, "")))
                    matched_any = True
                else:
                    unmapped_paths.append(f"{rel}#{sel}")
        if not matched_any:
            unmapped_paths.append(rel)

    return DiffReport(
        modified_ids=sorted(set(modified_ids)),
        created_paths=created_paths,
        deleted_paths=deleted_paths,
        unmapped_paths=unmapped_paths,
        content_fingerprints=fps,
    )
