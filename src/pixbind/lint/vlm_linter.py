"""Non-executing Python AST linter for VLM multimodal glue anti-patterns.

Static rules (zero code execution, safe on arbitrary untrusted Python repos):
  - PB000 (error):   Parse / encoding error on a `.py` file (never silently counted clean!).
  - PB001 (error):   Non-boolean mask cast (`.long()` / `.int()` / `dtype=torch.long` / `int64`,
                     even through chained `.unsqueeze()` / `.expand_as()` / `.view()`) passed into
                     `masked_scatter` / `torch.masked_scatter` OR used in subscript assignment
                     `inputs_embeds[int_mask] = ...` (tracked per function scope, killed on `.bool()`).
  - PB002 (warning): Direct `.repeat_interleave(...)` on packed multimodal image/video tensors
                     (`pixel_values`, `pixel_values_videos`, `image_grid_thw`, `video_grid_thw`,
                     `image_embeds`, `image_features`) — error severity inside beam/expand contexts
                     (cf. `transformers#49274`).
  - PB003 (warning): Stateful `self.rope_deltas` cached continuation branch without guarding
                     against new `image_grid_thw`/`video_grid_thw`/`pixel_values` (causes Turn-2
                     images to be flattened to 1D text positions).
  - PB004 (warning): `grid_thw.prod(...)` used without dividing by `spatial_merge_size`
                     (cf. `vllm#23371`).
  - PB005 (error):   `position_ids.repeat_interleave(..., dim=0)` inside a multimodal/3D M-RoPE
                     function (3D M-RoPE shape is `(3, B, S)` — batch axis is `dim=1`, NOT `dim=0`!).
  - PB006 (warning): `attention_mask.cumsum(-1)` used for `position_ids` without `masked_fill`
                     guarding padded zero positions on left-padded multimodal sequences.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Literal

from pixbind.models import LintFinding, LintReport

MULTIMODAL_IMAGE_TENSOR_NAMES: frozenset[str] = frozenset(
    {
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "image_embeds",
        "image_features",
    }
)

NON_BOOL_CAST_METHODS: frozenset[str] = frozenset({"long", "int", "short", "byte", "float", "half"})
NON_BOOL_DTYPES: frozenset[str] = frozenset(
    {"long", "int", "int32", "int64", "int16", "uint8", "float32", "float16", "bfloat16"}
)
SHAPE_PRESERVING_METHODS: frozenset[str] = frozenset(
    {"unsqueeze", "squeeze", "expand", "expand_as", "view", "reshape", "contiguous", "clone", "detach"}
)
BOOL_CAST_METHODS: frozenset[str] = frozenset({"bool"})


def _node_snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _expr_mentions_name(node: ast.AST, names: frozenset[str]) -> str | None:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in names:
            return sub.id
        if isinstance(sub, ast.Attribute) and sub.attr in names:
            return sub.attr
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in names:
            return sub.value
    return None


def _is_bool_cast_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in BOOL_CAST_METHODS:
            return True
        if node.func.attr in ("to", "type", "astype"):
            for arg in node.args:
                if _expr_mentions_name(arg, frozenset({"bool"})):
                    return True
            for kw in node.keywords:
                if kw.arg == "dtype" and _expr_mentions_name(kw.value, frozenset({"bool"})):
                    return True
    return False


def _is_non_bool_mask_expr(node: ast.AST, tainted_vars: set[str]) -> bool:
    """Flow-sensitive check unwrapping shape-preserving chains like `.long().unsqueeze(-1).expand_as(e)`."""
    if _is_bool_cast_expr(node):
        return False
    if isinstance(node, ast.Name):
        return node.id in tainted_vars
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in NON_BOOL_CAST_METHODS:
                return True
            if attr in ("to", "type", "astype"):
                for arg in node.args:
                    if _expr_mentions_name(arg, NON_BOOL_DTYPES):
                        return True
                for kw in node.keywords:
                    if kw.arg == "dtype" and _expr_mentions_name(kw.value, NON_BOOL_DTYPES):
                        return True
                # `.to(device)` without dtype preserves receiver taint
                return _is_non_bool_mask_expr(node.func.value, tainted_vars)
            if attr in SHAPE_PRESERVING_METHODS:
                return _is_non_bool_mask_expr(node.func.value, tainted_vars)
        if isinstance(node.func, ast.Name) and node.func.id in ("int", "long"):
            # Only consider int(x) as a mask cast if x is not a plain scalar literal
            return bool(node.args) and not isinstance(node.args[0], ast.Constant)
    return False


def _is_direct_tensor_ref(node: ast.AST, names: frozenset[str]) -> str | None:
    """Match direct variable/attribute/subscript reference to a packed multimodal tensor."""
    if isinstance(node, ast.Name) and node.id in names:
        return node.id
    if isinstance(node, ast.Attribute) and node.attr in names:
        return node.attr
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
        and node.slice.value in names
    ):
        return node.slice.value
    return None


_PB006_GUARD_ATTRS: frozenset[str] = frozenset(
    {"masked_fill", "masked_fill_", "where", "clamp", "clamp_", "clip", "clip_"}
)


class _VLMLintVisitor(ast.NodeVisitor):
    """Scope-aware, flow-sensitive AST visitor for PB001-PB006."""

    def __init__(self, lines: list[str], file_path: str) -> None:
        self.lines = lines
        self.file_path = file_path
        self.findings: list[LintFinding] = []
        self._seen_keys: set[tuple[str, int, int]] = set()
        self._taint_stack: list[set[str]] = [set()]
        self._guard_stack: list[set[str]] = [set()]
        self._func_stack: list[tuple[str, bool]] = []  # (func_name, accepts_vision)
        self._ndim_guard: int = 0

    @staticmethod
    def _guarded_names(fn: ast.AST) -> set[str]:
        out: set[str] = set()
        for sub in ast.walk(fn):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in _PB006_GUARD_ATTRS
            ):
                out.update(n.id for n in ast.walk(sub) if isinstance(n, ast.Name))
        return out

    def _emit(
        self,
        rule_id: str,
        severity: str,
        node: ast.AST,
        message: str,
        remediation: str,
    ) -> None:
        line = int(getattr(node, "lineno", 1))
        col = int(getattr(node, "col_offset", 0))
        key = (rule_id, line, col)
        if key in self._seen_keys:
            return
        self._seen_keys.add(key)
        sev: Literal["error", "warning"] = "error" if severity == "error" else "warning"
        self.findings.append(
            LintFinding(
                rule_id=rule_id,
                severity=sev,
                file_path=self.file_path,
                line=line,
                col=col,
                message=message,
                snippet=_node_snippet(self.lines, line),
                remediation=remediation,
            )
        )

    @property
    def _tainted(self) -> set[str]:
        return self._taint_stack[-1]

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        arg_names = {a.arg for a in all_args}
        has_kwargs = node.args.kwarg is not None
        accepts_vision = bool(
            arg_names & {"image_grid_thw", "video_grid_thw", "pixel_values", "pixel_values_videos"}
        ) or (
            has_kwargs
            and _expr_mentions_name(
                node, frozenset({"image_grid_thw", "video_grid_thw", "pixel_values"})
            )
            is not None
        )
        self._taint_stack.append(set())
        self._guard_stack.append(self._guarded_names(node))
        self._func_stack.append((node.name, accepts_vision))
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._func_stack.pop()
            self._guard_stack.pop()
            self._taint_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def _update_taint_for_target(self, target: ast.AST, value: ast.AST) -> None:
        if isinstance(target, ast.Name):
            if _is_non_bool_mask_expr(value, self._tainted):
                self._tainted.add(target.id)
            else:
                # Kill taint on reassignment (e.g., `mask = mask.bool()`)
                self._tainted.discard(target.id)

    def _check_pb004_in_node(self, node: ast.AST) -> None:
        has_grid_prod = False
        prod_node: ast.AST = node
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "prod"
                and _expr_mentions_name(
                    sub.func.value, frozenset({"image_grid_thw", "video_grid_thw", "grid_thw"})
                )
                is not None
            ):
                has_grid_prod = True
                prod_node = sub
                break
        if not has_grid_prod:
            return
        mentions_merge = _expr_mentions_name(
            node, frozenset({"spatial_merge_size", "merge_size", "spatial_merge_unit"})
        )
        if mentions_merge is None:
            self._emit(
                "PB004",
                "warning",
                prod_node,
                "grid_thw.prod() computes raw vision patch counts without referencing "
                "spatial_merge_size (causes 4x position/feature slicing mismatch, cf. vllm#23371).",
                "Divide by `spatial_merge_size ** 2` when converting raw vision patches to merged LLM tokens.",
            )

    def visit_Assign(self, node: ast.Assign) -> None:
        # Check PB001 on subscript assignment: `inputs_embeds[int_mask] = ...`
        for target in node.targets:
            if isinstance(target, ast.Subscript) and _is_non_bool_mask_expr(
                target.slice, self._tainted
            ):
                self._emit(
                    "PB001",
                    "error",
                    node,
                    "Non-boolean mask used in subscript assignment `tensor[mask] = ...`; "
                    "integer indexing selects rows 0/1 instead of boolean slots (silent row-0 cloning).",
                    "Convert the mask explicitly with `.bool()` before indexing into `inputs_embeds`.",
                )
        self.visit(node.value)
        for target in node.targets:
            self._update_taint_for_target(target, node.value)
        self._check_pb004_in_node(node)
        self._check_pb006_in_assign(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            self._update_taint_for_target(node.target, node.value)
        self._check_pb004_in_node(node)

    def visit_Return(self, node: ast.Return) -> None:
        self.generic_visit(node)
        self._check_pb004_in_node(node)

    def visit_Call(self, node: ast.Call) -> None:
        # PB001: masked_scatter / masked_scatter_ (both method and functional `torch.masked_scatter`)
        if isinstance(node.func, ast.Attribute) and node.func.attr in (
            "masked_scatter",
            "masked_scatter_",
        ):
            is_functional = (
                isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
            )
            mask_arg: ast.AST | None = None
            for kw in node.keywords:
                if kw.arg == "mask":
                    mask_arg = kw.value
                    break
            if mask_arg is None:
                if is_functional and len(node.args) >= 2:
                    mask_arg = node.args[1]
                elif not is_functional and len(node.args) >= 1:
                    mask_arg = node.args[0]
            if mask_arg is not None and _is_non_bool_mask_expr(mask_arg, self._tainted):
                self._emit(
                    "PB001",
                    "error",
                    node,
                    "Non-boolean mask passed to masked_scatter(); PyTorch requires a strictly "
                    "torch.bool mask (non-bool masks raise or corrupt indexing).",
                    "Cast the placeholder mask explicitly with `.bool()` before calling `masked_scatter`.",
                )

        # PB002: direct repeat_interleave on packed multimodal tensors (avoid cu_seqlens FP!)
        target_tensor: str | None = None
        if isinstance(node.func, ast.Attribute) and node.func.attr == "repeat_interleave":
            if isinstance(node.func.value, ast.Name) and node.func.value.id in ("torch", "np"):
                if node.args:
                    target_tensor = _is_direct_tensor_ref(
                        node.args[0], MULTIMODAL_IMAGE_TENSOR_NAMES
                    )
            else:
                target_tensor = _is_direct_tensor_ref(
                    node.func.value, MULTIMODAL_IMAGE_TENSOR_NAMES
                )
        elif isinstance(node.func, ast.Name) and node.func.id == "repeat_interleave" and node.args:
            target_tensor = _is_direct_tensor_ref(node.args[0], MULTIMODAL_IMAGE_TENSOR_NAMES)

        if target_tensor is not None:
            in_beam_ctx = bool(
                self._func_stack
                and any(k in self._func_stack[-1][0].lower() for k in ("beam", "expand", "generate", "vlm", "glue"))
            )
            sev = "error" if (target_tensor in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw") or in_beam_ctx) else "warning"
            self._emit(
                "PB002",
                sev,
                node,
                f"Direct repeat_interleave() on packed multimodal tensor `{target_tensor}` "
                "scrambles multi-image groups under beam search ([A, B] -> [A, A, B, B], "
                "cf. transformers#49274).",
                "Group visual features/grids per sample before repeating each sample's full multi-image slice across beams.",
            )

        # PB005: position_ids.repeat_interleave(..., dim=0/None) or torch.repeat_interleave(position_ids, ...)
        # inside a multimodal function (suppressed inside explicit position_ids.ndim/shape guard!)
        if self._func_stack and self._func_stack[-1][1] and not self._ndim_guard:
            fn = node.func
            is_method_pos = (
                isinstance(fn, ast.Attribute)
                and fn.attr == "repeat_interleave"
                and _is_direct_tensor_ref(fn.value, frozenset({"position_ids"})) is not None
            )
            is_func_pos = (
                isinstance(fn, ast.Attribute)
                and fn.attr == "repeat_interleave"
                and isinstance(fn.value, ast.Name)
                and fn.value.id in ("torch", "np")
                and bool(node.args)
                and _is_direct_tensor_ref(node.args[0], frozenset({"position_ids"})) is not None
            )
            if is_method_pos or is_func_pos:
                dim_pos = 2 if is_func_pos else 1
                dim_node: ast.AST | None = next(
                    (kw.value for kw in node.keywords if kw.arg == "dim"), None
                )
                if dim_node is None and len(node.args) > dim_pos:
                    dim_node = node.args[dim_pos]
                dim_is_bad = dim_node is None or (
                    isinstance(dim_node, ast.Constant) and dim_node.value in (0, None)
                )
                if dim_is_bad:
                    self._emit(
                        "PB005",
                        "error",
                        node,
                        "position_ids.repeat_interleave(..., dim=0/None) inside a multimodal function corrupts "
                        "3D M-RoPE shape (3, B, S) by flattening or duplicating axes instead of batch dim=1.",
                        "Check `batch_dim = 1 if position_ids.ndim == 3 else 0` before calling `repeat_interleave`.",
                    )

        self.generic_visit(node)

    def _check_pb006_in_assign(self, node: ast.Assign) -> None:
        if not (self._func_stack and self._func_stack[-1][1]):
            return
        target_names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        if not any("position_ids" in name for name in target_names):
            return
        # Suppress if the variable is guarded by masked_fill/where/clamp anywhere in the function
        if target_names & self._guard_stack[-1]:
            return
        val_src = ast.unparse(node.value)
        if "attention_mask" in val_src and ".cumsum(" in val_src and "masked_fill" not in val_src:
            self._emit(
                "PB006",
                "warning",
                node,
                "position_ids built from attention_mask.cumsum() without masked_fill guard; "
                "ensure padded positions are masked so left-padding never corrupts M-RoPE offsets.",
                "Apply `.masked_fill(attention_mask == 0, 0)` (or `1`) before using `position_ids`.",
            )

    def visit_IfExp(self, node: ast.IfExp) -> None:
        test_src = ast.unparse(node.test)
        g = int(
            "position_ids" in test_src
            and any(k in test_src for k in (".ndim", ".dim(", ".shape"))
        )
        self._ndim_guard += g
        try:
            self.generic_visit(node)
        finally:
            self._ndim_guard -= g

    def visit_If(self, node: ast.If) -> None:
        # PB003: stateful self.rope_deltas cached continuation without guarding new visual inputs
        test_src = ast.unparse(node.test)
        if (
            self._func_stack
            and self._func_stack[-1][1]
            and "rope_deltas" in test_src
            and "is not None" in test_src
            and ("cache" in test_src or "past_key_values" in test_src)
            and "image_grid_thw is None" not in test_src
            and "pixel_values is None" not in test_src
        ):
            body_src = "\n".join(ast.unparse(s) for s in node.body)
            if "image_grid_thw is not None" not in body_src and "get_rope_index" not in body_src:
                self._emit(
                    "PB003",
                    "warning",
                    node,
                    "Cached `rope_deltas` continuation branch does not guard against new "
                    "`image_grid_thw`/`pixel_values` in the current turn; Turn-2 images "
                    "will be silently flattened to 1D text positions.",
                    "Recompute 3D M-RoPE via `get_rope_index` whenever the current turn introduces new visual tokens, even if `cache_length > 0`.",
                )
        g = int(
            "position_ids" in test_src
            and any(k in test_src for k in (".ndim", ".dim(", ".shape"))
        )
        self._ndim_guard += g
        try:
            self.generic_visit(node)
        finally:
            self._ndim_guard -= g


def lint_source(source: str | bytes, file_path: str = "<string>") -> list[LintFinding]:
    """Lint Python source text or raw bytes (honoring PEP 263 encoding cookies) without executing."""
    try:
        tree = ast.parse(source, filename=file_path)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        line = int(getattr(exc, "lineno", 1) or 1)
        col = int(getattr(exc, "offset", 0) or 0)
        return [
            LintFinding(
                rule_id="PB000",
                severity="error",
                file_path=file_path,
                line=max(1, line),
                col=max(0, col),
                message=f"Failed to parse Python file: {type(exc).__name__}: {exc}",
                remediation="Fix syntax or file encoding so pixbind can audit this file.",
            )
        ]

    text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else source
    visitor = _VLMLintVisitor(text.splitlines(), file_path)
    visitor.visit(tree)
    visitor.findings.sort(key=lambda f: (f.file_path, f.line, f.col, f.rule_id))
    return visitor.findings


def lint_path(path: Path) -> LintReport:
    """Lint a single Python file or recursively lint all `.py` files in a directory.

    Only ignores dot-prefixed directories *relative* to `path` (never skips `../repo` or
    hidden ancestor paths like `/Users/x/.worktrees/repo`!).
    """
    files: list[Path] = []
    if path.is_file():
        if path.suffix == ".py":
            files.append(path)
    elif path.is_dir():
        for p in sorted(path.rglob("*.py")):
            rel_parts = p.relative_to(path).parts
            if any(part.startswith(".") or part == "__pycache__" for part in rel_parts[:-1]):
                continue
            files.append(p)
    else:
        raise FileNotFoundError(f"Path not found: {path}")

    all_findings: list[LintFinding] = []
    parse_errors = 0
    for f in files:
        try:
            raw = f.read_bytes()
        except OSError as exc:
            parse_errors += 1
            all_findings.append(
                LintFinding(
                    rule_id="PB000",
                    severity="error",
                    file_path=str(f),
                    line=1,
                    col=0,
                    message=f"Failed to read file: {exc}",
                    remediation="Ensure file is readable.",
                )
            )
            continue
        file_findings = lint_source(raw, str(f))
        if any(ff.rule_id == "PB000" for ff in file_findings):
            parse_errors += 1
        all_findings.extend(file_findings)

    return LintReport(
        files_scanned=len(files),
        parse_errors=parse_errors,
        findings=all_findings,
    )
