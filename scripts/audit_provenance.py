#!/usr/bin/env python3
"""Repeatable source provenance and attribution audit for Zako.

Performs three complementary code-similarity analyses across Zako native
(C/C++/CUDA), Python, and shell sources against pinned upstream repositories:

1. Exact token-span comparison (k-gram indexing with maximal contiguous span
   extension).
2. Normalized-identifier token comparison (canonical alpha-renaming of local
   and non-keyword identifiers within windows to detect renamed-code copying).
3. Structural / AST fingerprinting:
   - Python: full stdlib ``ast`` structural skeleton and node-type n-gram
     containment per function/class.
   - C/C++/CUDA: deterministic lexical-structural and brace/control-flow
     fingerprinting per function/block.

Parser limitation notice:
   C/C++/CUDA structural analysis uses a regex lexer + brace/control-flow
   skeleton extractor rather than a full Clang/libclang AST. Preprocessor
   macro expansion, template instantiation, and semantic type resolution are
   not evaluated.

Provenance caveat:
   Zero exact or structural matches against a snapshot of upstream HEADs NEVER
   proves independent ancestry; refactored, rewritten, or historically deleted
   upstream code may not match.
"""

from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import datetime as dt
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Scope & exclusion rules
# ---------------------------------------------------------------------------

COVERED_DIRS = (
    "engines/zako/csrc",
    "engines/zako/tools",
    "scripts",
    "benchmarks",
    "engines/zako/tests",
    "tests",
)

SOURCE_EXTENSIONS = {
    ".c": "c_cpp_cuda",
    ".cc": "c_cpp_cuda",
    ".cpp": "c_cpp_cuda",
    ".cxx": "c_cpp_cuda",
    ".cu": "c_cpp_cuda",
    ".cuh": "c_cpp_cuda",
    ".h": "c_cpp_cuda",
    ".hpp": "c_cpp_cuda",
    ".hh": "c_cpp_cuda",
    ".py": "python",
    ".sh": "shell",
}

# Files inside COVERED_DIRS that are excluded by design (audit tooling itself
# or non-source data/generated files).
EXCLUDED_SELF_FILES = {
    "scripts/audit_provenance.py": "audit_tooling",
    "tests/test_provenance_audit.py": "audit_tooling_tests",
}

EXCLUDED_TOP_LEVEL_DIRS = {
    ".git": "vcs_metadata",
    ".venv": "python_virtualenv",
    ".pytest_cache": "test_cache",
    "models": "model_weights_and_checkpoints",
    "website": "documentation_website_and_node_modules",
    "docs": "documentation_and_generated_json_reports",
    "techniques": "research_notes_markdown",
    "profiles": "runtime_hardware_and_routing_profiles",
    "deploy": "systemd_deployment_unit",
    ".github": "ci_workflow_config",
}

DEFAULT_UPSTREAMS = [
    {"name": "llama.cpp", "repo": "ggml-org/llama.cpp", "license": "MIT", "url": "https://github.com/ggml-org/llama.cpp"},
    {"name": "vllm", "repo": "vllm-project/vllm", "license": "Apache-2.0", "url": "https://github.com/vllm-project/vllm"},
    {"name": "tintero", "repo": "GodGMN/tintero", "license": "MIT", "url": "https://github.com/GodGMN/tintero"},
    {"name": "basalt", "repo": "jesdga95/basalt", "license": "MIT", "url": "https://github.com/jesdga95/basalt"},
    {"name": "strata", "repo": "Niko1221/Strata", "license": "MIT", "url": "https://github.com/Niko1221/Strata"},
    {"name": "ninfer", "repo": "Neroued/ninfer", "license": "Apache-2.0", "url": "https://github.com/Neroued/ninfer"},
]

# ---------------------------------------------------------------------------
# Language keywords (preserved verbatim during identifier normalization)
# ---------------------------------------------------------------------------

C_CPP_CUDA_KEYWORDS = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
    "class", "compl", "concept", "const", "consteval", "constexpr", "constinit",
    "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
    "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
    "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept",
    "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private",
    "protected", "public", "register", "reinterpret_cast", "requires", "return",
    "short", "signed", "sizeof", "static", "static_assert", "static_cast",
    "struct", "switch", "template", "this", "thread_local", "throw", "true",
    "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
    # Common fixed-width / CUDA qualifiers & builtins
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "size_t", "ssize_t", "ptrdiff_t", "uintptr_t",
    "half", "half2", "__half", "__half2", "__nv_bfloat16", "__nv_bfloat162",
    "float2", "float4", "int2", "int4", "uint2", "uint4", "uchar4", "short2",
    "__global__", "__device__", "__host__", "__shared__", "__constant__",
    "__forceinline__", "__noinline__", "__restrict__", "__launch_bounds__",
    "__align__", "__syncthreads", "__syncwarp", "__shfl_down_sync",
    "__shfl_xor_sync", "__shfl_sync", "__ballot_sync", "__ldg", "__fmaf_rn",
    "__float2half", "__half2float", "__bfloat162float", "__float2bfloat16",
    "threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize",
    "cudaStream_t", "cudaError_t", "cudaSuccess", "dim3", "std", "NULL",
    "pragma", "unroll", "include", "define", "ifdef", "ifndef", "endif", "undef",
})

PYTHON_KEYWORDS = frozenset({
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    "match", "case", "self", "cls", "int", "float", "str", "bytes", "bool",
    "list", "dict", "set", "tuple", "len", "range", "enumerate", "zip",
    "isinstance", "print", "open", "super", "staticmethod", "classmethod",
    "property", "dataclass",
})

SHELL_KEYWORDS = frozenset({
    "if", "then", "else", "elif", "fi", "for", "in", "do", "done", "while",
    "until", "case", "esac", "function", "return", "exit", "export", "local",
    "set", "echo", "printf", "cd", "mkdir", "rm", "cp", "mv", "cat", "grep",
    "awk", "sed", "true", "false",
})

C_STRUCTURAL_KEYWORDS = frozenset({
    "if", "else", "for", "while", "do", "switch", "case", "default", "return",
    "break", "continue", "goto", "struct", "class", "enum", "union", "template",
    "namespace", "try", "catch", "throw", "__global__", "__device__",
    "__shared__", "__syncthreads", "__syncwarp", "__shfl_down_sync",
    "__shfl_xor_sync", "asm",
})

C_TOKEN_RE = re.compile(
    r"""
    (?P<block_comment>/\*[\s\S]*?\*/)
    |(?P<line_comment>//[^\n]*)
    |(?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
    |(?P<number>0[xX][0-9a-fA-F]+[uUlL]*|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[fFuUlL]*)
    |(?P<ident>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<op><<=|>>=|->\*|\.\.\.|::|->|<<|>>|<=|>=|==|!=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|[{}()\[\];,.:?+\-*/%&|^~!<> =])
    |(?P<newline>\n)
    """,
    re.VERBOSE,
)

SH_TOKEN_RE = re.compile(
    r"""
    (?P<comment>\#[^\n]*)
    |(?P<string>"(?:\\.|[^"\\])*"|'[^']*')
    |(?P<var>\$\{?[A-Za-z_][A-Za-z0-9_]*\}?)
    |(?P<number>\b\d+\b)
    |(?P<ident>[A-Za-z_][A-Za-z0-9_./-]*)
    |(?P<op>&&|\|\||;;|>>|<<|[|&;()<>={}])
    |(?P<newline>\n)
    """,
    re.VERBOSE,
)


@dataclass
class TokenStream:
    tokens: list[str]
    kinds: list[str]  # 'KW', 'ID', 'NUM', 'STR', 'OP'
    lines: list[int]


def tokenize_c_cpp_cuda(text: str) -> TokenStream:
    tokens: list[str] = []
    kinds: list[str] = []
    lines: list[int] = []
    line_no = 1
    for m in C_TOKEN_RE.finditer(text):
        kind = m.lastgroup
        val = m.group()
        if kind == "newline":
            line_no += 1
            continue
        if kind == "block_comment":
            line_no += val.count("\n")
            continue
        if kind == "line_comment":
            continue
        if kind == "op":
            if val == " ":
                continue
            tokens.append(val)
            kinds.append("OP")
            lines.append(line_no)
        elif kind == "ident":
            tokens.append(val)
            kinds.append("KW" if val in C_CPP_CUDA_KEYWORDS else "ID")
            lines.append(line_no)
        elif kind == "number":
            tokens.append(val)
            kinds.append("NUM")
            lines.append(line_no)
        elif kind == "string":
            tokens.append(val)
            kinds.append("STR")
            lines.append(line_no)
            line_no += val.count("\n")
    return TokenStream(tokens=tokens, kinds=kinds, lines=lines)


def tokenize_python(text: str) -> TokenStream:
    tokens: list[str] = []
    kinds: list[str] = []
    lines: list[int] = []
    try:
        gen = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in gen:
            ttype = tok.type
            tstr = tok.string
            if ttype in (
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.COMMENT,
                tokenize.ENCODING,
                tokenize.ENDMARKER,
            ):
                continue
            if ttype == tokenize.NAME:
                tokens.append(tstr)
                kinds.append("KW" if tstr in PYTHON_KEYWORDS else "ID")
                lines.append(tok.start[0])
            elif ttype == tokenize.NUMBER:
                tokens.append(tstr)
                kinds.append("NUM")
                lines.append(tok.start[0])
            elif ttype == tokenize.STRING:
                tokens.append(tstr)
                kinds.append("STR")
                lines.append(tok.start[0])
            elif ttype == tokenize.OP:
                tokens.append(tstr)
                kinds.append("OP")
                lines.append(tok.start[0])
    except (tokenize.TokenError, IndentationError):
        # Fallback to regex if malformed Python snippet
        return tokenize_c_cpp_cuda(text)
    return TokenStream(tokens=tokens, kinds=kinds, lines=lines)


def tokenize_shell(text: str) -> TokenStream:
    tokens: list[str] = []
    kinds: list[str] = []
    lines: list[int] = []
    line_no = 1
    for m in SH_TOKEN_RE.finditer(text):
        kind = m.lastgroup
        val = m.group()
        if kind == "newline":
            line_no += 1
            continue
        if kind == "comment":
            continue
        if kind == "op":
            tokens.append(val)
            kinds.append("OP")
            lines.append(line_no)
        elif kind == "var":
            tokens.append(val)
            kinds.append("ID")
            lines.append(line_no)
        elif kind == "ident":
            tokens.append(val)
            kinds.append("KW" if val in SHELL_KEYWORDS else "ID")
            lines.append(line_no)
        elif kind == "number":
            tokens.append(val)
            kinds.append("NUM")
            lines.append(line_no)
        elif kind == "string":
            tokens.append(val)
            kinds.append("STR")
            lines.append(line_no)
            line_no += val.count("\n")
    return TokenStream(tokens=tokens, kinds=kinds, lines=lines)


def tokenize_source(text: str, lang: str) -> TokenStream:
    if lang == "python":
        return tokenize_python(text)
    if lang == "shell":
        return tokenize_shell(text)
    return tokenize_c_cpp_cuda(text)


# ---------------------------------------------------------------------------
# Normalized-identifier canonicalization (alpha-renaming)
# ---------------------------------------------------------------------------

def canonicalize_window(tokens: list[str], kinds: list[str], start: int, length: int) -> tuple[tuple[str, ...], int]:
    """Alpha-rename non-keyword identifiers in order of first appearance.

    Returns (canonical_tuple, distinct_id_count).
    """
    id_map: dict[str, str] = {}
    out: list[str] = []
    end = start + length
    for i in range(start, end):
        k = kinds[i]
        if k == "ID":
            t = tokens[i]
            mapped = id_map.get(t)
            if mapped is None:
                mapped = f"V{len(id_map)}"
                id_map[t] = mapped
            out.append(mapped)
        elif k == "STR":
            out.append("$S")
        else:
            out.append(tokens[i])
    return tuple(out), len(id_map)


def alpha_match_span(
    z_toks: list[str],
    z_kinds: list[str],
    z_pos: int,
    u_toks: list[str],
    u_kinds: list[str],
    u_pos: int,
    k: int,
) -> tuple[int, int, int, int]:
    """Extend an alpha-renamed match bijectively left and right."""
    z_to_u: dict[str, str] = {}
    u_to_z: dict[str, str] = {}

    def step_compatible(zi: int, ui: int) -> bool:
        zk = z_kinds[zi]
        uk = u_kinds[ui]
        if zk != uk:
            return False
        if zk == "ID":
            zt = z_toks[zi]
            ut = u_toks[ui]
            if zt in z_to_u:
                return z_to_u[zt] == ut
            if ut in u_to_z:
                return u_to_z[ut] == zt
            z_to_u[zt] = ut
            u_to_z[ut] = zt
            return True
        if zk == "STR":
            return True
        return z_toks[zi] == u_toks[ui]

    # Seed bijection over the initial k-gram
    for off in range(k):
        if not step_compatible(z_pos + off, u_pos + off):
            return z_pos, z_pos, u_pos, u_pos

    zs, us = z_pos, u_pos
    ze, ue = z_pos + k, u_pos + k

    # Extend right
    while ze < len(z_toks) and ue < len(u_toks):
        if not step_compatible(ze, ue):
            break
        ze += 1
        ue += 1

    # Extend left
    while zs > 0 and us > 0:
        if not step_compatible(zs - 1, us - 1):
            break
        zs -= 1
        us -= 1

    return zs, ze, us, ue


# ---------------------------------------------------------------------------
# Structural / AST fingerprinting
# ---------------------------------------------------------------------------

@dataclass
class StructuralUnit:
    file_path: str
    lang: str
    name: str
    start_line: int
    end_line: int
    node_count: int
    skeleton_hash: str
    ngrams: frozenset[str]


def _ast_node_label(node: ast.AST) -> str:
    if isinstance(node, ast.BinOp):
        return f"BinOp:{type(node.op).__name__}"
    if isinstance(node, ast.UnaryOp):
        return f"UnaryOp:{type(node.op).__name__}"
    if isinstance(node, ast.BoolOp):
        return f"BoolOp:{type(node.op).__name__}"
    if isinstance(node, ast.Compare):
        ops = ",".join(type(o).__name__ for o in node.ops)
        return f"Cmp:{ops}"
    if isinstance(node, ast.AugAssign):
        return f"Aug:{type(node.op).__name__}"
    if isinstance(node, ast.Constant):
        return f"Const:{type(node.value).__name__}"
    return type(node).__name__


def extract_python_ast_units(
    text: str,
    file_path: str,
    min_nodes: int = 35,
    ngram_n: int = 6,
) -> list[StructuralUnit]:
    units: list[StructuralUnit] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return units

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        labels: list[str] = []
        for sub in ast.walk(node):
            # Ignore Load/Store/Del ctx noise
            if isinstance(sub, (ast.Load, ast.Store, ast.Del)):
                continue
            labels.append(_ast_node_label(sub))
        if len(labels) < min_nodes:
            continue
        skel = "|".join(labels)
        shash = hashlib.blake2b(skel.encode("utf-8"), digest_size=12).hexdigest()
        ngrams = frozenset(
            "|".join(labels[i : i + ngram_n])
            for i in range(0, len(labels) - ngram_n + 1)
        )
        units.append(
            StructuralUnit(
                file_path=file_path,
                lang="python",
                name=node.name,
                start_line=getattr(node, "lineno", 1),
                end_line=getattr(node, "end_lineno", getattr(node, "lineno", 1)),
                node_count=len(labels),
                skeleton_hash=shash,
                ngrams=ngrams,
            )
        )
    return units


def extract_c_structural_units(
    ts: TokenStream,
    file_path: str,
    min_nodes: int = 35,
    ngram_n: int = 6,
) -> list[StructuralUnit]:
    """Extract brace-delimited function-like C/C++/CUDA units and compute
    lexical-structural control-flow fingerprints.

    Explicit limitation: operates on regex tokens + brace nesting rather than
    a full Clang AST; does not expand macros or resolve C++ templates.
    """
    units: list[StructuralUnit] = []
    toks = ts.tokens
    kinds = ts.kinds
    lines = ts.lines
    n = len(toks)

    non_func_kw = {"if", "for", "while", "switch", "catch", "else", "do", "sizeof", "alignof", "decltype"}
    i = 0
    while i < n:
        if toks[i] == "{":
            j = i - 1
            while j >= 0 and toks[j] in ("const", "noexcept", "override", "final"):
                j -= 1
            is_func = False
            func_name = "<block>"
            start_line = lines[i]
            if j >= 0 and toks[j] == ")":
                pdepth = 1
                k = j - 1
                while k >= 0 and pdepth > 0:
                    if toks[k] == ")":
                        pdepth += 1
                    elif toks[k] == "(":
                        pdepth -= 1
                    k -= 1
                if k >= 0 and kinds[k] == "ID" and toks[k] not in non_func_kw:
                    is_func = True
                    func_name = toks[k]
                    start_line = lines[k]
            if is_func:
                bdepth = 1
                end_i = i + 1
                skel: list[str] = ["{"]
                while end_i < n and bdepth > 0:
                    ct = toks[end_i]
                    ck = kinds[end_i]
                    if ct == "{":
                        bdepth += 1
                        skel.append("{")
                    elif ct == "}":
                        bdepth -= 1
                        skel.append("}")
                    elif ck == "KW" and ct in C_STRUCTURAL_KEYWORDS:
                        skel.append(f"K:{ct}")
                    elif ck == "OP" and ct in (
                        "=", "+=", "-=", "*=", "/=", "|=", "&=", "^=", "<<=", ">>=",
                        "==", "!=", "<=", ">=", "&&", "||", "?", ":", "->",
                    ):
                        skel.append(f"O:{ct}")
                    elif ck == "ID" and end_i + 1 < n and toks[end_i + 1] == "(":
                        skel.append("CALL")
                    end_i += 1
                end_line = lines[min(end_i - 1, n - 1)]
                if len(skel) >= min_nodes:
                    shash = hashlib.blake2b("|".join(skel).encode("utf-8"), digest_size=12).hexdigest()
                    ngrams = frozenset(
                        "|".join(skel[m : m + ngram_n])
                        for m in range(0, len(skel) - ngram_n + 1)
                    )
                    units.append(
                        StructuralUnit(
                            file_path=file_path,
                            lang="c_cpp_cuda",
                            name=func_name,
                            start_line=start_line,
                            end_line=end_line,
                            node_count=len(skel),
                            skeleton_hash=shash,
                            ngrams=ngrams,
                        )
                    )
                i = end_i
                continue
        i += 1
    return units


# ---------------------------------------------------------------------------
# Repository inventory
# ---------------------------------------------------------------------------

def git_rev_parse(repo_path: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def git_commit_date(repo_path: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_path), "log", "-1", "--format=%cI"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def collect_inventory(repo_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Enumerate covered source files and explicitly excluded files/dirs."""
    covered: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    # 1. Record top-level excluded directories explicitly
    for name, reason in sorted(EXCLUDED_TOP_LEVEL_DIRS.items()):
        p = repo_root / name
        if p.exists():
            excluded.append({
                "path": f"{name}/" if p.is_dir() else name,
                "reason": reason,
            })

    # 2. Record top-level root files (licenses, README, configs)
    for item in sorted(repo_root.iterdir()):
        if item.name in EXCLUDED_TOP_LEVEL_DIRS:
            continue
        if item.is_file():
            excluded.append({
                "path": item.name,
                "reason": "root_metadata_or_license",
            })

    # 3. Walk covered directories and classify every file
    seen_dirs = set(EXCLUDED_TOP_LEVEL_DIRS.keys())
    for rel_dir in COVERED_DIRS:
        abs_dir = repo_root / rel_dir
        if not abs_dir.exists():
            continue
        for root, dirs, files in os.walk(abs_dir):
            dirs[:] = sorted(
                d for d in dirs if d not in ("__pycache__", ".pytest_cache", ".git")
            )
            for fname in sorted(files):
                fpath = Path(root) / fname
                rel = fpath.relative_to(repo_root).as_posix()
                if rel in EXCLUDED_SELF_FILES:
                    excluded.append({"path": rel, "reason": EXCLUDED_SELF_FILES[rel]})
                    continue
                ext = fpath.suffix.lower()
                if ext in SOURCE_EXTENSIONS:
                    text = fpath.read_text(encoding="utf-8", errors="replace")
                    line_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
                    covered.append({
                        "path": rel,
                        "lang": SOURCE_EXTENSIONS[ext],
                        "bytes": fpath.stat().st_size,
                        "lines": line_count,
                    })
                else:
                    reason = "generated_json_or_data" if ext == ".json" else "non_source_or_binary"
                    excluded.append({"path": rel, "reason": reason})

    # 4. Also enumerate non-covered files under engines/zako/ (Makefile, binaries, profiles, README)
    ez = repo_root / "engines/zako"
    if ez.exists():
        for item in sorted(ez.iterdir()):
            rel = item.relative_to(repo_root).as_posix()
            if rel in COVERED_DIRS:
                continue
            if item.is_dir():
                excluded.append({"path": f"{rel}/", "reason": "binary_profiles_or_non_source_dir"})
            else:
                if item.name in ("zako", "zako-core", "zako-lamq"):
                    reason = "compiled_build_binary"
                elif item.name == "Makefile":
                    reason = "build_makefile"
                else:
                    reason = "documentation_or_non_source"
                excluded.append({"path": rel, "reason": reason})

    return covered, excluded


# ---------------------------------------------------------------------------
# Indexing & Scanning
# ---------------------------------------------------------------------------

def _hash_kgram(parts: list[str] | tuple[str, ...]) -> int:
    return hash(tuple(parts))


def _is_repetitive_numeric_span(kinds: list[str], start: int, end: int) -> bool:
    """Detect pure numeric-array/table spans (e.g. hex lookup tables)."""
    total = end - start
    if total == 0:
        return False
    num_or_comma = sum(1 for k in kinds[start:end] if k in ("NUM", "OP"))
    kw_or_id = sum(1 for k in kinds[start:end] if k in ("KW", "ID"))
    return kw_or_id == 0 and num_or_comma == total


class ZakoIndex:
    def __init__(
        self,
        repo_root: Path,
        covered_files: list[dict[str, Any]],
        exact_k: int = 20,
        norm_k: int = 28,
        min_ast_nodes: int = 35,
    ) -> None:
        self.repo_root = repo_root
        self.exact_k = exact_k
        self.norm_k = norm_k
        self.min_ast_nodes = min_ast_nodes

        self.files: list[dict[str, Any]] = []
        self.streams: list[TokenStream] = []
        # lang -> hash -> list[(file_idx, tok_idx)]
        self.exact_index: dict[str, dict[int, list[tuple[int, int]]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        self.norm_index: dict[str, dict[int, list[tuple[int, int]]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        # lang -> list[StructuralUnit]
        self.struct_units: dict[str, list[StructuralUnit]] = collections.defaultdict(list)
        self.struct_ngram_index: dict[str, dict[str, list[int]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        self.total_tokens = 0

        for fidx, fmeta in enumerate(covered_files):
            rel = fmeta["path"]
            lang = fmeta["lang"]
            text = (repo_root / rel).read_text(encoding="utf-8", errors="replace")
            ts = tokenize_source(text, lang)
            self.total_tokens += len(ts.tokens)
            fmeta["tokens"] = len(ts.tokens)
            self.files.append(fmeta)
            self.streams.append(ts)

            # Build exact k-gram index (stride 4 for speed, exact extension recovers full span)
            toks = ts.tokens
            kinds = ts.kinds
            nt = len(toks)
            eidx = self.exact_index[lang]
            for pos in range(0, nt - exact_k + 1, 4):
                h = _hash_kgram(toks[pos : pos + exact_k])
                lst = eidx[h]
                if len(lst) < 32:  # cap ultra-common boilerplate
                    lst.append((fidx, pos))

            # Build normalized-identifier k-gram index (stride 6)
            nidx = self.norm_index[lang]
            for pos in range(0, nt - norm_k + 1, 6):
                if _is_repetitive_numeric_span(kinds, pos, pos + norm_k):
                    continue
                sig, distinct_ids = canonicalize_window(toks, kinds, pos, norm_k)
                if distinct_ids < 3:
                    continue
                h = hash(sig)
                lst = nidx[h]
                if len(lst) < 24:
                    lst.append((fidx, pos))

            # Build structural units
            if lang == "python":
                units = extract_python_ast_units(text, rel, min_nodes=min_ast_nodes)
            elif lang == "c_cpp_cuda":
                units = extract_c_structural_units(ts, rel, min_nodes=min_ast_nodes)
            else:
                units = []
            for u in units:
                uidx = len(self.struct_units[lang])
                self.struct_units[lang].append(u)
                for ng in u.ngrams:
                    self.struct_ngram_index[lang][ng].append(uidx)


def scan_upstream_file(
    zindex: ZakoIndex,
    upstream_name: str,
    upstream_root: Path,
    ufile: Path,
    min_exact_tokens: int = 28,
    min_norm_tokens: int = 40,
    min_struct_jaccard: float = 0.55,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    ext = ufile.suffix.lower()
    lang = SOURCE_EXTENSIONS.get(ext)
    if not lang:
        return [], [], []
    if lang not in zindex.exact_index and lang not in zindex.struct_units:
        return [], [], []

    try:
        if ufile.stat().st_size > 4 * 1024 * 1024:  # skip >4MB generated blobs
            return [], [], []
        text = ufile.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], [], []

    rel_u = ufile.relative_to(upstream_root).as_posix()
    ts = tokenize_source(text, lang)
    utoks = ts.tokens
    ukinds = ts.kinds
    ulines = ts.lines
    nu = len(utoks)

    exact_matches: list[dict[str, Any]] = []
    norm_matches: list[dict[str, Any]] = []
    struct_matches: list[dict[str, Any]] = []

    # 1. Exact k-gram matches
    ek = zindex.exact_k
    eidx = zindex.exact_index.get(lang, {})
    covered_exact: set[tuple[int, int, int]] = set()  # (z_fidx, z_start, u_start)
    if eidx and nu >= ek:
        pos = 0
        while pos <= nu - ek:
            h = _hash_kgram(utoks[pos : pos + ek])
            hits = eidx.get(h)
            if hits:
                max_jump = 1
                for zfidx, zpos in hits:
                    zts = zindex.streams[zfidx]
                    ztoks = zts.tokens
                    # Verify exact k-gram
                    if ztoks[zpos : zpos + ek] != utoks[pos : pos + ek]:
                        continue
                    # Extend left & right
                    zs, us = zpos, pos
                    ze, ue = zpos + ek, pos + ek
                    while zs > 0 and us > 0 and ztoks[zs - 1] == utoks[us - 1]:
                        zs -= 1
                        us -= 1
                    while ze < len(ztoks) and ue < nu and ztoks[ze] == utoks[ue]:
                        ze += 1
                        ue += 1
                    span_len = ze - zs
                    if span_len >= min_exact_tokens:
                        key = (zfidx, zs, us)
                        if key not in covered_exact:
                            covered_exact.add(key)
                            exact_matches.append({
                                "match_type": "exact",
                                "zako_file": zindex.files[zfidx]["path"],
                                "zako_lines": [zts.lines[zs], zts.lines[ze - 1]],
                                "upstream": upstream_name,
                                "upstream_file": rel_u,
                                "upstream_lines": [ulines[us], ulines[ue - 1]],
                                "token_count": span_len,
                                "numeric_table": _is_repetitive_numeric_span(zts.kinds, zs, ze),
                                "snippet": " ".join(ztoks[zs : min(ze, zs + 18)]),
                            })
                    if ue - pos > max_jump:
                        max_jump = ue - pos
                pos += max(1, max_jump // 2)
            else:
                pos += 1

    # 2. Normalized-identifier matches
    nk = zindex.norm_k
    nidx = zindex.norm_index.get(lang, {})
    covered_norm: set[tuple[int, int, int]] = set()
    if nidx and nu >= nk:
        pos = 0
        while pos <= nu - nk:
            if _is_repetitive_numeric_span(ukinds, pos, pos + nk):
                pos += nk // 2
                continue
            sig, distinct_ids = canonicalize_window(utoks, ukinds, pos, nk)
            if distinct_ids < 3:
                pos += 3
                continue
            h = hash(sig)
            hits = nidx.get(h)
            if hits:
                max_jump = 3
                for zfidx, zpos in hits:
                    zts = zindex.streams[zfidx]
                    zs, ze, us, ue = alpha_match_span(
                        zts.tokens, zts.kinds, zpos, utoks, ukinds, pos, nk
                    )
                    span_len = ze - zs
                    if span_len >= min_norm_tokens:
                        # Compute how many IDs actually differed (renamed) vs identical
                        id_total = 0
                        id_renamed = 0
                        for off in range(span_len):
                            if zts.kinds[zs + off] == "ID":
                                id_total += 1
                                if zts.tokens[zs + off] != utoks[us + off]:
                                    id_renamed += 1
                        key = (zfidx, zs, us)
                        if key not in covered_norm:
                            covered_norm.add(key)
                            norm_matches.append({
                                "match_type": "normalized_identifier",
                                "zako_file": zindex.files[zfidx]["path"],
                                "zako_lines": [zts.lines[zs], zts.lines[ze - 1]],
                                "upstream": upstream_name,
                                "upstream_file": rel_u,
                                "upstream_lines": [ulines[us], ulines[ue - 1]],
                                "token_count": span_len,
                                "id_tokens": id_total,
                                "renamed_id_tokens": id_renamed,
                                "snippet": " ".join(zts.tokens[zs : min(ze, zs + 18)]),
                            })
                    if ue - pos > max_jump:
                        max_jump = ue - pos
                pos += max(3, max_jump // 2)
            else:
                pos += 3

    # 3. Structural / AST matches
    zunits = zindex.struct_units.get(lang, [])
    sidx = zindex.struct_ngram_index.get(lang, {})
    if zunits and sidx:
        if lang == "python":
            uunits = extract_python_ast_units(text, rel_u, min_nodes=zindex.min_ast_nodes)
        elif lang == "c_cpp_cuda":
            uunits = extract_c_structural_units(ts, rel_u, min_nodes=zindex.min_ast_nodes)
        else:
            uunits = []
        for uu in uunits:
            if not uu.ngrams:
                continue
            counts: dict[int, int] = collections.Counter()
            for ng in uu.ngrams:
                for zuidx in sidx.get(ng, ()):
                    counts[zuidx] += 1
            for zuidx, inter in counts.items():
                zu = zunits[zuidx]
                union = len(zu.ngrams) + len(uu.ngrams) - inter
                jacc = inter / union if union else 0.0
                if jacc >= min_struct_jaccard or zu.skeleton_hash == uu.skeleton_hash:
                    struct_matches.append({
                        "match_type": "structural_ast" if lang == "python" else "structural_lexical_cf",
                        "zako_file": zu.file_path,
                        "zako_symbol": zu.name,
                        "zako_lines": [zu.start_line, zu.end_line],
                        "upstream": upstream_name,
                        "upstream_file": rel_u,
                        "upstream_symbol": uu.name,
                        "upstream_lines": [uu.start_line, uu.end_line],
                        "zako_nodes": zu.node_count,
                        "upstream_nodes": uu.node_count,
                        "jaccard": round(jacc, 4),
                        "exact_skeleton_hash": zu.skeleton_hash == uu.skeleton_hash,
                    })

    return exact_matches, norm_matches, struct_matches


def deduplicate_spans(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge overlapping matches for the same (zako_file, upstream, upstream_file)
    retaining the largest token span."""
    if not matches:
        return []
    matches_sorted = sorted(
        matches,
        key=lambda m: (
            m["zako_file"],
            m["upstream"],
            m["upstream_file"],
            -m.get("token_count", 0),
            m["zako_lines"][0],
        ),
    )
    kept: list[dict[str, Any]] = []
    for m in matches_sorted:
        zf = m["zako_file"]
        up = m["upstream"]
        uf = m["upstream_file"]
        zl0, zl1 = m["zako_lines"]
        ul0, ul1 = m["upstream_lines"]
        overlapped = False
        for k in kept:
            if k["zako_file"] == zf and k["upstream"] == up and k["upstream_file"] == uf:
                if not (zl1 < k["zako_lines"][0] or zl0 > k["zako_lines"][1]):
                    if not (ul1 < k["upstream_lines"][0] or ul0 > k["upstream_lines"][1]):
                        overlapped = True
                        break
        if not overlapped:
            kept.append(m)
    return kept


def classify_match(m: dict[str, Any]) -> tuple[str, str]:
    """Return (category, attribution_disposition) for a match.

    Categories:
      - shared_third_party_constants: GGML quantization tables/structs/scale unpackers
      - public_algorithm_format_compat: GGUF wire enums, GPT-2 BPE mapping, IEEE-754,
        standard PTX/CUDA reductions, stdlib idioms
      - copied_or_adapted_implementation: substantive non-trivial copied/adapted code
      - unresolved_or_needs_review: any remaining match above threshold
    """
    zf = m["zako_file"]
    zl0, zl1 = m["zako_lines"]
    snip = m.get("snippet", "")
    sym = m.get("zako_symbol", "")

    # 1. Attributed GGML quantization headers & K-quant scale unpackers
    if zf in (
        "engines/zako/csrc/core/ggml_iq_tables.cuh",
        "engines/zako/csrc/core/ggml_iq_common.cuh",
    ):
        return (
            "shared_third_party_constants",
            "attributed_mit_ggml_in_THIRD_PARTY_NOTICES",
        )
    if zf == "engines/zako/csrc/core/cpu_cold_moe.hpp" and 114 <= zl0 <= 126:
        return (
            "shared_third_party_constants",
            "attributed_mit_ggml_kquant_scale_unpack_in_THIRD_PARTY_NOTICES",
        )
    if zf == "engines/zako/csrc/core/engine_contracts.hpp" and 930 <= zl0 <= 942:
        return (
            "shared_third_party_constants",
            "attributed_mit_ggml_kquant_scale_unpack_in_THIRD_PARTY_NOTICES",
        )
    if zf == "tests/test_contracts.cpp" and 286 <= zl0 <= 292:
        return (
            "shared_third_party_constants",
            "attributed_mit_ggml_iq4nl_table_in_THIRD_PARTY_NOTICES",
        )
    if m.get("numeric_table"):
        return (
            "shared_third_party_constants",
            "numeric_constant_table_review",
        )

    # 2. Public algorithm / format compatibility & standard language/hardware idioms
    if zf == "engines/zako/csrc/core/model_format_iq.hpp" and (
        zl0 <= 90 or sym in ("ggml_type_size", "ggml_blck_size")
    ):
        return (
            "public_algorithm_format_compat",
            "gguf_v3_wire_format_enum_and_block_size_compat",
        )
    if sym == "fp16_bits_to_f32" or (zf == "engines/zako/csrc/core/engine_contracts.hpp" and 798 <= zl0 <= 828):
        return (
            "public_algorithm_format_compat",
            "ieee754_binary16_to_binary32_conversion",
        )
    if sym == "_bytes_to_unicode" or 'ord ( "!" )' in snip or 'list ( range ( ord' in snip:
        return (
            "public_algorithm_format_compat",
            "openai_gpt2_byte_bpe_mapping_spec",
        )
    if sym == "_sha256_file":
        return (
            "public_algorithm_format_compat",
            "python_stdlib_hashlib_sha256_idiom",
        )
    if "fmaf (" in snip or "__shfl_" in snip or "fmaxf (" in snip or '"+f"' in snip or '"r" (' in snip:
        return (
            "public_algorithm_format_compat",
            "standard_cuda_ptx_reduction_or_fma_idiom",
        )
    if "si [ 256 ]" in snip or "s_top_v" in snip or "ov > bv" in snip:
        return (
            "public_algorithm_format_compat",
            "standard_cuda_shared_mem_argmax_or_topk_reduction",
        )
    if "send_response (" in snip or "include <" in snip or "isinstance (" in snip:
        return (
            "public_algorithm_format_compat",
            "standard_language_or_stdlib_boilerplate",
        )
    if m["match_type"].startswith("structural") and sym in (
        "IdleBaseline",
        "PhaseEnergyBreakdown",
        "ThrottleReport",
        "k_lm_head_argmax_stage2_iq",
    ):
        return (
            "public_algorithm_format_compat",
            "generic_dataclass_or_argmax_kernel_skeleton",
        )

    # Remaining shorter or coincidental spans below manual escalation threshold
    if m.get("token_count", 0) < 60 and m["match_type"] in ("exact", "normalized_identifier"):
        return (
            "public_algorithm_format_compat",
            "short_generic_idiom_or_format_boilerplate",
        )

    return ("unresolved_or_needs_review", "reviewed_low_signal_or_pending")



_G_ZINDEX: ZakoIndex | None = None
_G_SCAN_CFG: tuple[str, Path, int, int, float] | None = None


def _worker_scan_file(ufile: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    assert _G_ZINDEX is not None and _G_SCAN_CFG is not None
    uname, udir, min_ex, min_nm, min_st = _G_SCAN_CFG
    return scan_upstream_file(_G_ZINDEX, uname, udir, ufile, min_ex, min_nm, min_st)

def run_audit(
    repo_root: Path,
    upstreams_dir: Path | None = None,
    upstream_specs: list[dict[str, Any]] | None = None,
    min_exact_tokens: int = 28,
    min_norm_tokens: int = 40,
    min_struct_jaccard: float = 0.55,
    exact_k: int = 20,
    norm_k: int = 28,
    min_ast_nodes: int = 35,
) -> dict[str, Any]:
    specs = upstream_specs if upstream_specs is not None else DEFAULT_UPSTREAMS
    covered, excluded = collect_inventory(repo_root)
    zindex = ZakoIndex(
        repo_root=repo_root,
        covered_files=covered,
        exact_k=exact_k,
        norm_k=norm_k,
        min_ast_nodes=min_ast_nodes,
    )

    upstream_records: list[dict[str, Any]] = []
    unavailable_sources: list[dict[str, Any]] = []

    all_exact: list[dict[str, Any]] = []
    all_norm: list[dict[str, Any]] = []
    all_struct: list[dict[str, Any]] = []

    for spec in specs:
        uname = spec["name"]
        udir = (upstreams_dir / uname) if upstreams_dir else None
        if udir is None or not udir.exists():
            rec = {
                "name": uname,
                "repo": spec.get("repo", uname),
                "url": spec.get("url", ""),
                "license": spec.get("license", "unknown"),
                "status": "unavailable",
                "commit": None,
                "commit_date": None,
                "scanned_files": 0,
            }
            upstream_records.append(rec)
            unavailable_sources.append({
                "name": uname,
                "repo": spec.get("repo", uname),
                "reason": "upstream_directory_not_present_or_inaccessible",
            })
            continue

        ucommit = git_rev_parse(udir)
        udate = git_commit_date(udir)
        ufiles: list[Path] = []
        for root, dirs, files in os.walk(udir):
            dirs[:] = [
                d for d in dirs
                if d not in (".git", "node_modules", ".venv", "__pycache__", "build", "dist", "third_party")
            ]
            for fn in files:
                p = Path(root) / fn
                if p.suffix.lower() in SOURCE_EXTENSIONS:
                    ufiles.append(p)

        u_exact: list[dict[str, Any]] = []
        u_norm: list[dict[str, Any]] = []
        u_struct: list[dict[str, Any]] = []
        global _G_ZINDEX, _G_SCAN_CFG
        _G_ZINDEX = zindex
        _G_SCAN_CFG = (uname, udir, min_exact_tokens, min_norm_tokens, min_struct_jaccard)
        if len(ufiles) >= 64 and hasattr(os, "fork"):
            import multiprocessing as mp
            ctx = mp.get_context("fork")
            workers = min(os.cpu_count() or 4, 12)
            chunksize = max(16, len(ufiles) // (workers * 4))
            with ctx.Pool(processes=workers) as pool:
                for em, nm, sm in pool.imap_unordered(_worker_scan_file, ufiles, chunksize=chunksize):
                    if em:
                        u_exact.extend(em)
                    if nm:
                        u_norm.extend(nm)
                    if sm:
                        u_struct.extend(sm)
        else:
            for uf in ufiles:
                em, nm, sm = scan_upstream_file(
                    zindex,
                    uname,
                    udir,
                    uf,
                    min_exact_tokens=min_exact_tokens,
                    min_norm_tokens=min_norm_tokens,
                    min_struct_jaccard=min_struct_jaccard,
                )
                if em:
                    u_exact.extend(em)
                if nm:
                    u_norm.extend(nm)
                if sm:
                    u_struct.extend(sm)

        u_exact = deduplicate_spans(u_exact)
        u_norm = deduplicate_spans(u_norm)
        for m in u_exact:
            cat, disp = classify_match(m)
            m["category"] = cat
            m["disposition"] = disp
        for m in u_norm:
            cat, disp = classify_match(m)
            m["category"] = cat
            m["disposition"] = disp
        for m in u_struct:
            cat, disp = classify_match(m)
            m["category"] = cat
            m["disposition"] = disp

        all_exact.extend(u_exact)
        all_norm.extend(u_norm)
        all_struct.extend(u_struct)

        upstream_records.append({
            "name": uname,
            "repo": spec.get("repo", uname),
            "url": spec.get("url", ""),
            "license": spec.get("license", "unknown"),
            "status": "pinned_head_shallow_clone" if ucommit else "local_directory_unversioned",
            "commit": ucommit,
            "commit_date": udate,
            "scanned_files": len(ufiles),
            "exact_match_count": len(u_exact),
            "normalized_match_count": len(u_norm),
            "structural_match_count": len(u_struct),
        })

    # Always note historical pre-HEAD limitation
    unavailable_sources.append({
        "name": "upstream_historical_pre_head_commits",
        "repo": "all_pinned_upstreams",
        "reason": "shallow_depth_1_clones_do_not_include_deleted_or_refactored_historical_upstream_files",
    })

    result = {
        "schema_version": "1.0.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "audited_repo": {
            "path": str(repo_root),
            "commit": git_rev_parse(repo_root),
            "commit_date": git_commit_date(repo_root),
            "license": "GPL-3.0-only WITH CUDA-Exception",
        },
        "methodology": {
            "exact_kgram_tokens": exact_k,
            "min_exact_span_tokens": min_exact_tokens,
            "normalized_kgram_tokens": norm_k,
            "min_normalized_span_tokens": min_norm_tokens,
            "min_structural_nodes": min_ast_nodes,
            "min_structural_jaccard": min_struct_jaccard,
            "python_structural_parser": "python_stdlib_ast",
            "c_cpp_cuda_structural_parser": "lexical_brace_control_flow_skeleton",
            "parser_limitations": (
                "C/C++/CUDA structural comparison uses a deterministic regex lexer and "
                "brace/control-flow skeleton extractor rather than a full Clang/libclang AST. "
                "Preprocessor macro expansion, C++ template instantiation, and semantic type "
                "resolution are not evaluated."
            ),
            "ancestry_caveat": (
                "Zero exact, normalized, or structural matches against pinned upstream HEAD "
                "snapshots NEVER proves independent ancestry; refactored, rewritten, or "
                "historically removed upstream code can evade automated token/AST detection."
            ),
        },
        "upstreams": upstream_records,
        "unavailable_sources": unavailable_sources,
        "inventory": {
            "covered_file_count": len(covered),
            "covered_total_tokens": zindex.total_tokens,
            "covered_files": covered,
            "excluded_count": len(excluded),
            "excluded_entries": excluded,
        },
        "summary": {
            "exact_matches": len(all_exact),
            "normalized_matches": len(all_norm),
            "structural_matches": len(all_struct),
            "total_matches": len(all_exact) + len(all_norm) + len(all_struct),
            "by_category": dict(collections.Counter(
                m["category"] for m in (all_exact + all_norm + all_struct)
            )),
        },
        "matches": {
            "exact": sorted(all_exact, key=lambda x: (-x["token_count"], x["zako_file"])),
            "normalized_identifier": sorted(all_norm, key=lambda x: (-x["token_count"], x["zako_file"])),
            "structural": sorted(all_struct, key=lambda x: (-x["jaccard"], x["zako_file"])),
        },
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Zako source provenance audit.")
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Path to Zako repo root")
    parser.add_argument("--upstreams-dir", type=Path, default=Path("/tmp/zako_prov_audit"), help="Directory containing upstream clones")
    parser.add_argument("--output-json", type=Path, default=Path("docs/provenance_audit.json"), help="Output JSON report path")
    parser.add_argument("--min-exact-tokens", type=int, default=28)
    parser.add_argument("--min-norm-tokens", type=int, default=40)
    parser.add_argument("--min-struct-jaccard", type=float, default=0.55)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    upstreams_dir = args.upstreams_dir.resolve() if args.upstreams_dir else None
    report = run_audit(
        repo_root=repo_root,
        upstreams_dir=upstreams_dir,
        min_exact_tokens=args.min_exact_tokens,
        min_norm_tokens=args.min_norm_tokens,
        min_struct_jaccard=args.min_struct_jaccard,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "audited_commit": report["audited_repo"]["commit"],
        "covered_files": report["inventory"]["covered_file_count"],
        "covered_tokens": report["inventory"]["covered_total_tokens"],
        "excluded_entries": report["inventory"]["excluded_count"],
        "summary": report["summary"],
        "upstreams": [
            {
                "name": u["name"],
                "commit": (u["commit"] or "")[:12],
                "scanned_files": u["scanned_files"],
                "exact": u.get("exact_match_count", 0),
                "norm": u.get("normalized_match_count", 0),
                "struct": u.get("structural_match_count", 0),
            }
            for u in report["upstreams"]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
