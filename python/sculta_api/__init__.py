"""Typed, immutable Python CAD API for Sculta (#886).

Compiles composable Python shape trees into Sculta-Pipe and evaluates them via the
native `sculta` CLI (with zero external Python dependencies).

Example:
    from sculta_api import box, cylinder

    plate = box(40, 30, 6, unit="mm")
    for i, x in enumerate((-12, 12)):
        plate = plate.cut(
            cylinder(radius=3, height=10).translated(x, 0, 0),
            label=f"bore_{i}",
        )
    bores = plate.bores(axis="z")
    assert len(bores) == 2
    plate.export_step("plate.step")
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


class ScultaOperationError(RuntimeError):
    """Raised when a Sculta evaluation fails, identifying the failing operation label."""

    def __init__(self, message: str, *, operation: str | None = None, script: str = "") -> None:
        super().__init__(message)
        self.operation = operation
        self.script = script


@dataclass(frozen=True)
class Bore:
    """Cylindrical bore or boss detected on a Shape."""

    kind: str
    radius: float
    diameter: float
    axis: tuple[float, float, float]
    center: tuple[float, float, float]


@dataclass(frozen=True)
class PartStats:
    """Geometric invariants reported for an evaluated part."""

    volume: float
    watertight: bool
    non_manifold_edges: int
    boundary_edges: int
    genus: int
    verts: int
    faces: int
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    size: tuple[float, float, float]


def _fmt(v: float) -> str:
    return f"{float(v):.12g}"


def _find_sculta_bin(explicit: str | os.PathLike[str] | None = None) -> str:
    if explicit is not None:
        return str(explicit)
    if env := os.environ.get("SCULTA_BIN"):
        return env
    if found := shutil.which("sculta"):
        return found
    repo_root = Path(__file__).resolve().parents[2]
    for rel in ("target/release/sculta", "target/debug/sculta"):
        cand = repo_root / rel
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(
        "Could not locate `sculta` binary. Build with `cargo build -p sculta-cli` or set SCULTA_BIN."
    )


def _run_sculta(
    script: str,
    *,
    strict: bool = True,
    scene: bool = False,
    out: str | os.PathLike[str] | None = None,
    render: str | os.PathLike[str] | None = None,
    bin_path: str | os.PathLike[str] | None = None,
    op_labels: Sequence[tuple[int, str]] = (),
) -> dict[str, Any]:
    binary = _find_sculta_bin(bin_path)
    cmd = [binary, "eval", "--json", "--strict" if strict else "--no-strict"]
    if scene:
        cmd.append("--scene")
    if out is not None:
        cmd.extend(["--out", str(out)])
    if render is not None:
        cmd.extend(["--render", str(render)])
    cmd.append("-")

    proc = subprocess.run(
        cmd,
        input=script.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace").strip()
    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
    payload: dict[str, Any] = {}
    if stdout:
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            payload = {"ok": False, "error": stdout}

    if proc.returncode != 0 or not payload.get("ok", False):
        raw_err = str(payload.get("error") or stderr or stdout or f"exit {proc.returncode}")
        failing_op: str | None = None
        m = re.search(r"line\s+(\d+)", raw_err)
        if m and op_labels:
            err_line = int(m.group(1))
            for ln, lbl in op_labels:
                if ln <= err_line:
                    failing_op = lbl
        elif op_labels:
            failing_op = op_labels[-1][1]
        prefix = f"operation '{failing_op}' failed: " if failing_op else ""
        raise ScultaOperationError(f"{prefix}{raw_err}", operation=failing_op, script=script)
    return payload


_CYL_RE = re.compile(
    r"(bore|boss)\s+axis=([^\s]+)\s+r=([0-9eE.+\-]+)\s+d=([0-9eE.+\-]+)\s+h=([0-9eE.+\-]+)\s+center=\[([^\]]+)\]"
)


def _parse_axis(tok: str) -> tuple[float, float, float]:
    named = {
        "+x": (1.0, 0.0, 0.0),
        "x": (1.0, 0.0, 0.0),
        "-x": (-1.0, 0.0, 0.0),
        "+y": (0.0, 1.0, 0.0),
        "y": (0.0, 1.0, 0.0),
        "-y": (0.0, -1.0, 0.0),
        "+z": (0.0, 0.0, 1.0),
        "z": (0.0, 0.0, 1.0),
        "-z": (0.0, 0.0, -1.0),
    }
    if tok.lower() in named:
        return named[tok.lower()]
    return _parse_vec3(tok.strip("[]()"))


def _parse_vec3(csv_str: str) -> tuple[float, float, float]:
    parts = [float(p.strip()) for p in csv_str.split(",")]
    return (parts[0], parts[1], parts[2])


def _axis_matches(axis_vec: tuple[float, float, float], axis: str | None) -> bool:
    if axis is None:
        return True
    target = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}.get(
        axis.lower().lstrip("+-")
    )
    if target is None:
        raise ValueError(f"unknown axis '{axis}' (expected 'x', 'y', or 'z')")
    dot = abs(axis_vec[0] * target[0] + axis_vec[1] * target[1] + axis_vec[2] * target[2])
    return dot > 0.98


@dataclass(frozen=True)
class _Step:
    op: str
    expr: str
    label: str | None = None


class Shape:
    """Immutable composable 3D solid expression compiled to Sculta-Pipe."""

    def __init__(
        self,
        expr: str,
        *,
        unit: str = "m",
        steps: tuple[_Step, ...] = (),
        bin_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._expr = expr
        self._unit = unit
        self._steps = steps
        self._bin_path = bin_path

    @property
    def unit(self) -> str:
        return self._unit

    def _pipe(self, op_expr: str, op_name: str, label: str | None = None) -> Shape:
        return Shape(
            f"({self._expr}) | {op_expr}",
            unit=self._unit,
            steps=self._steps + (_Step(op=op_name, expr=op_expr, label=label),),
            bin_path=self._bin_path,
        )

    def translated(self, x: float, y: float, z: float, *, label: str | None = None) -> Shape:
        return self._pipe(f"move({_fmt(x)}, {_fmt(y)}, {_fmt(z)})", "move", label)

    def rotated(self, rx: float, ry: float, rz: float, *, label: str | None = None) -> Shape:
        return self._pipe(f"rot({_fmt(rx)}, {_fmt(ry)}, {_fmt(rz)})", "rot", label)

    def scaled(
        self,
        sx: float,
        sy: float | None = None,
        sz: float | None = None,
        *,
        label: str | None = None,
    ) -> Shape:
        sy_v = sx if sy is None else sy
        sz_v = sy_v if sz is None else sz
        return self._pipe(f"scale({_fmt(sx)}, {_fmt(sy_v)}, {_fmt(sz_v)})", "scale", label)

    def cut(self, other: Shape, *, label: str | None = None) -> Shape:
        return self._pipe(f"cut({other._expr})", "cut", label or f"cut#{len(self._steps)}")

    def add(self, other: Shape, *, label: str | None = None) -> Shape:
        return self._pipe(f"add({other._expr})", "add", label or f"add#{len(self._steps)}")

    def intersect(self, other: Shape, *, label: str | None = None) -> Shape:
        return self._pipe(
            f"intersect({other._expr})", "intersect", label or f"intersect#{len(self._steps)}"
        )

    def bevel(
        self, edges: str, width: float, segs: int = 1, *, label: str | None = None
    ) -> Shape:
        return self._pipe(f'bevel("{edges}", {_fmt(width)}, segs={int(segs)})', "bevel", label)

    def shell(self, thickness: float, *, open_top: bool = True, label: str | None = None) -> Shape:
        ot = "true" if open_top else "false"
        return self._pipe(f"shell({_fmt(thickness)}, open_top={ot})", "shell", label)

    def box_uv(self, scale: float = 1.0, *, label: str | None = None) -> Shape:
        return self._pipe(f"box_uv(scale={_fmt(scale)})", "box_uv", label)

    def material(
        self,
        name: str,
        *,
        color: tuple[float, float, float] | None = None,
        metallic: float = 0.0,
        roughness: float = 0.5,
        label: str | None = None,
    ) -> Shape:
        args = [f'"{name}"']
        if color is not None:
            args.append(f"color=({_fmt(color[0])}, {_fmt(color[1])}, {_fmt(color[2])})")
        args.append(f"metallic={_fmt(metallic)}")
        args.append(f"roughness={_fmt(roughness)}")
        return self._pipe(f"mat({', '.join(args)})", "mat", label)

    def to_pipe(self, name: str = "part", *, include_units: bool = True) -> tuple[str, list[tuple[int, str]]]:
        """Compile into step-by-step Pipe statements so failing ops identify their exact step."""
        lines: list[str] = []
        labels: list[tuple[int, str]] = []
        if include_units:
            lines.append(f'units("{self._unit}")')
        if not self._steps:
            lines.append(f"{name} = {self._expr}")
            labels.append((len(lines), name))
            return "\n".join(lines) + "\n", labels

        # Reconstruct base expression before steps:
        base_expr = self._expr
        for step in reversed(self._steps):
            suffix = f") | {step.expr}"
            if base_expr.startswith("(") and base_expr.endswith(suffix):
                base_expr = base_expr[1 : -len(suffix)]
        lines.append(f"{name} = {base_expr}")
        labels.append((len(lines), f"{name}:base"))
        for idx, step in enumerate(self._steps):
            lines.append(f"{name} = {name} | {step.expr}")
            labels.append((len(lines), step.label or f"{step.op}#{idx}"))
        return "\n".join(lines) + "\n", labels

    def inspect(self, *, strict: bool = True) -> PartStats:
        script, labels = self.to_pipe("part")
        res = _run_sculta(script, strict=strict, bin_path=self._bin_path, op_labels=labels)
        p = res["parts"]["part"]
        return PartStats(
            volume=float(p["volume"]),
            watertight=bool(p["watertight"]),
            non_manifold_edges=int(p["non_manifold_edges"]),
            boundary_edges=int(p["boundary_edges"]),
            genus=int(p["genus"]),
            verts=int(p["verts"]),
            faces=int(p["faces"]),
            bbox_min=tuple(float(v) for v in p["bbox_min"]),  # type: ignore[arg-type]
            bbox_max=tuple(float(v) for v in p["bbox_max"]),  # type: ignore[arg-type]
            size=tuple(float(v) for v in p["size"]),  # type: ignore[arg-type]
        )

    def volume(self, *, strict: bool = True) -> float:
        return self.inspect(strict=strict).volume

    def bores(self, *, axis: str | None = None, strict: bool = True) -> list[Bore]:
        script, labels = self.to_pipe("part")
        script += "features(part)\n"
        res = _run_sculta(script, strict=strict, bin_path=self._bin_path, op_labels=labels)
        text = str(res.get("text", ""))
        found: list[Bore] = []
        for kind, ax_str, r_str, d_str, _h_str, cen_str in _CYL_RE.findall(text):
            if kind != "bore":
                continue
            r = float(r_str)
            d = float(d_str)
            ax = _parse_axis(ax_str)
            cen = _parse_vec3(cen_str)
            if _axis_matches(ax, axis):
                found.append(Bore(kind=kind, radius=r, diameter=d, axis=ax, center=cen))
        return found

    def export(self, path: str | os.PathLike[str], *, strict: bool = True) -> PartStats:
        script, labels = self.to_pipe("part")
        res = _run_sculta(
            script, strict=strict, out=path, bin_path=self._bin_path, op_labels=labels
        )
        p = res["parts"]["part"]
        return PartStats(
            volume=float(p["volume"]),
            watertight=bool(p["watertight"]),
            non_manifold_edges=int(p["non_manifold_edges"]),
            boundary_edges=int(p["boundary_edges"]),
            genus=int(p["genus"]),
            verts=int(p["verts"]),
            faces=int(p["faces"]),
            bbox_min=tuple(float(v) for v in p["bbox_min"]),  # type: ignore[arg-type]
            bbox_max=tuple(float(v) for v in p["bbox_max"]),  # type: ignore[arg-type]
            size=tuple(float(v) for v in p["size"]),  # type: ignore[arg-type]
        )

    def export_step(self, path: str | os.PathLike[str], *, strict: bool = True) -> PartStats:
        return self.export(path, strict=strict)

    def export_glb(self, path: str | os.PathLike[str], *, strict: bool = True) -> PartStats:
        return self.export(path, strict=strict)

    def export_stl(self, path: str | os.PathLike[str], *, strict: bool = True) -> PartStats:
        return self.export(path, strict=strict)

    def render_png(self, path: str | os.PathLike[str], *, strict: bool = True) -> PartStats:
        script, labels = self.to_pipe("part")
        res = _run_sculta(
            script, strict=strict, render=path, bin_path=self._bin_path, op_labels=labels
        )
        p = res["parts"]["part"]
        return PartStats(
            volume=float(p["volume"]),
            watertight=bool(p["watertight"]),
            non_manifold_edges=int(p["non_manifold_edges"]),
            boundary_edges=int(p["boundary_edges"]),
            genus=int(p["genus"]),
            verts=int(p["verts"]),
            faces=int(p["faces"]),
            bbox_min=tuple(float(v) for v in p["bbox_min"]),  # type: ignore[arg-type]
            bbox_max=tuple(float(v) for v in p["bbox_max"]),  # type: ignore[arg-type]
            size=tuple(float(v) for v in p["size"]),  # type: ignore[arg-type]
        )


class Assembly:
    """Named multi-part assembly exported cleanly with `--scene`."""

    def __init__(self, *, unit: str = "m", bin_path: str | os.PathLike[str] | None = None) -> None:
        self._unit = unit
        self._bin_path = bin_path
        self._parts: list[tuple[str, Shape]] = []

    def add(self, name: str, shape: Shape) -> Assembly:
        self._parts.append((name, shape))
        return self

    def to_pipe(self) -> tuple[str, list[tuple[int, str]]]:
        lines = [f'units("{self._unit}")']
        labels: list[tuple[int, str]] = []
        for name, shape in self._parts:
            sub_script, sub_labels = shape.to_pipe(name, include_units=False)
            base_ln = len(lines)
            for ln in sub_script.strip().splitlines():
                lines.append(ln)
            for sln, slbl in sub_labels:
                labels.append((base_ln + sln, f"{name}.{slbl}"))
        return "\n".join(lines) + "\n", labels

    def export(self, path: str | os.PathLike[str], *, strict: bool = True) -> dict[str, Any]:
        script, labels = self.to_pipe()
        return _run_sculta(
            script, strict=strict, scene=True, out=path, bin_path=self._bin_path, op_labels=labels
        )


def box(
    sx: float,
    sy: float,
    sz: float,
    *,
    unit: str = "m",
    z0: float | None = None,
    bin_path: str | os.PathLike[str] | None = None,
) -> Shape:
    extra = f", z0={_fmt(z0)}" if z0 is not None else ""
    return Shape(f"box({_fmt(sx)}, {_fmt(sy)}, {_fmt(sz)}{extra})", unit=unit, bin_path=bin_path)


def cylinder(
    radius: float,
    height: float,
    *,
    segs: int = 32,
    axis: str = "z",
    unit: str = "m",
    z0: float | None = None,
    bin_path: str | os.PathLike[str] | None = None,
) -> Shape:
    extra = f", z0={_fmt(z0)}" if z0 is not None else ""
    return Shape(
        f"cyl({_fmt(radius)}, {_fmt(height)}, segs={int(segs)}, axis={axis}{extra})",
        unit=unit,
        bin_path=bin_path,
    )


def sphere(
    radius: float,
    *,
    segs: int = 32,
    unit: str = "m",
    bin_path: str | os.PathLike[str] | None = None,
) -> Shape:
    return Shape(f"sphere({_fmt(radius)}, segs={int(segs)})", unit=unit, bin_path=bin_path)


def hull(*shapes: Shape, unit: str | None = None) -> Shape:
    if not shapes:
        raise ValueError("hull() requires at least one Shape")
    u = unit or shapes[0].unit
    exprs = ", ".join(s._expr for s in shapes)
    return Shape(f"hull([{exprs}])", unit=u, bin_path=shapes[0]._bin_path)


def merge(*shapes: Shape, unit: str | None = None) -> Shape:
    if not shapes:
        raise ValueError("merge() requires at least one Shape")
    u = unit or shapes[0].unit
    exprs = ", ".join(s._expr for s in shapes)
    return Shape(f"merge([{exprs}])", unit=u, bin_path=shapes[0]._bin_path)
