"""Automated test suite for lattice-simd (CI-safe Z3, benchmark invariants, and paper validation)."""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

from verify_lattice_simd import (
    verify_benchmarks_and_audit,
    verify_lean_proofs,
    verify_z3_superopt_circuits,
    verify_z3_v4_cuda_invariants,
    verify_z3_v5_and_cpu_v4_invariants,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_z3_superopt_and_gfni_equivalence() -> None:
    ops = verify_z3_superopt_circuits(REPO_ROOT)
    assert ops["H6_parity"] == 6
    assert ops["G24_parity_PT"] == 21
    assert ops["G24_dual_P"] == 20
    assert ops["G24_syndrome"] == 28


def test_z3_v4_cuda_invariants() -> None:
    checks = verify_z3_v4_cuda_invariants(REPO_ROOT)
    assert checks == 9


def test_z3_v5_and_cpu_v4_invariants() -> None:
    checks = verify_z3_v5_and_cpu_v4_invariants(REPO_ROOT)
    assert checks == 5


def test_benchmark_invariants_and_stage2_audit() -> None:
    verify_benchmarks_and_audit(REPO_ROOT)


def test_paper_latex_citations_and_structure() -> None:
    paper_dir = REPO_ROOT / "paper"
    tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    bib = (paper_dir / "references.bib").read_text(encoding="utf-8")
    assert tex.count(r"\begin{document}") == 1
    assert tex.count(r"\end{document}") == 1
    if re.search(r"\\usepackage(?:\[[^\]]*\])?\{jdendres-report\}", tex):
        sty_path = paper_dir / "jdendres-report.sty"
        assert sty_path.is_file(), "jdendres-report.sty required when loaded by main.tex"
        sty = sty_path.read_text(encoding="utf-8")
        assert re.search(r"\\RequirePackage(?:\[[^\]]*\])?\{xcolor\}", sty), (
            "xcolor required in jdendres-report.sty for hyperref/palette colors"
        )
    else:
        assert re.search(r"\\usepackage(?:\[[^\]]*\])?\{xcolor\}", tex), "xcolor required for hyperref color mixing"
    assert r"\newcommand{\E}{\mathbb{E}}" in tex, r"\E macro must be defined"
    assert "**" not in tex, "Markdown bold syntax found in LaTeX source"
    assert not re.search(r"`[^`'\n]+`", tex), "Markdown inline backticks found in LaTeX source"
    cites = {k.strip() for grp in re.findall(r"\\cite\{([^}]+)\}", tex) for k in grp.split(",")}
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    assert cites, "Paper must cite references"
    assert not (cites - bib_keys), f"Missing bibliography keys: {cites - bib_keys}"


def test_lean_files_present_and_zero_sorry_tokens() -> None:
    lean_dir = REPO_ROOT / "proofs" / "lean"
    pos = [
        "BW16LatticeProof.lean",
        "Leech24LatticeProof.lean",
        "LeechGolayGFNIProof.lean",
        "AlienSuperoptProof.lean",
        "DualBentK4Proof.lean",
        "RmsRescalingProof.lean",
        "CudaV4TrellisProof.lean",
        "CudaV5CpuV4Proof.lean",
    ]
    neg = [
        "BW16LatticeNeg.lean",
        "Leech24LatticeNeg.lean",
        "LeechGolayGFNINeg.lean",
        "AlienSuperoptNeg.lean",
        "CudaV4TrellisNeg.lean",
        "CudaV5CpuV4Neg.lean",
    ]
    for f in pos:
        txt = (lean_dir / f).read_text(encoding="utf-8")
        # Strip block comments /- ... -/ and line comments -- ... before scanning code tokens
        code = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
        code = re.sub(r"--[^\n]*", "", code)
        assert not re.search(r"\bsorry\b", code), f"Found sorry in code of {f}"
        assert not re.search(r"\bnative_decide\b", code), f"Found native_decide in code of {f}"
    for f in neg:
        assert (lean_dir / f).is_file(), f"Missing negative Lean gate {f}"


_POS_COUNTS = {
    "BW16LatticeProof.lean": 7,
    "Leech24LatticeProof.lean": 11,
    "LeechGolayGFNIProof.lean": 16,
    "AlienSuperoptProof.lean": 11,
    "DualBentK4Proof.lean": 6,
    "RmsRescalingProof.lean": 5,
    "CudaV4TrellisProof.lean": 13,
    "CudaV5CpuV4Proof.lean": 14,
}


class _FakePopen:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "", delay: float = 0.0) -> None:
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self._delay = delay
        self.terminated = False

    def communicate(self) -> tuple[str, str]:
        if self._delay > 0:
            time.sleep(self._delay)
        return self._stdout, self._stderr

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode


def _valid_pos_stdout(fname: str) -> str:
    n = _POS_COUNTS[fname]
    lines = ["'M.t0' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]"]
    lines.extend(f"'M.t{i}' does not depend on any axioms" for i in range(1, n))
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("workers", [1, 2, 6])
def test_verify_lean_proofs_deterministic_order_and_utf8(capsys: pytest.CaptureFixture[str], workers: int) -> None:
    def fake_popen(cmd: list[str], **kwargs: object) -> _FakePopen:
        assert kwargs.get("encoding") == "utf-8"
        assert kwargs.get("errors") == "replace"
        fname = Path(cmd[1]).name
        if fname.endswith("Neg.lean"):
            return _FakePopen(1, stdout="", stderr="goal ⊢ expected ← a ∧ b ≠ c\n")
        delay = 0.03 if fname == "BW16LatticeProof.lean" else 0.0
        return _FakePopen(0, stdout=_valid_pos_stdout(fname), delay=delay)

    with mock.patch("verify_lattice_simd.subprocess.Popen", side_effect=fake_popen):
        verify_lean_proofs(REPO_ROOT, max_workers=workers)

    out_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[Lean ")]
    expected_prefixes = [f"[Lean POS] {f:28s}:" for f in _POS_COUNTS] + [
        f"[Lean NEG] {f:28s}:"
        for f in (
            "BW16LatticeNeg.lean",
            "Leech24LatticeNeg.lean",
            "LeechGolayGFNINeg.lean",
            "AlienSuperoptNeg.lean",
            "CudaV4TrellisNeg.lean",
            "CudaV5CpuV4Neg.lean",
        )
    ]
    assert len(out_lines) == len(expected_prefixes) + 1
    for line, prefix in zip(out_lines[:-1], expected_prefixes, strict=True):
        assert line.startswith(prefix), f"Out-of-order output: {line!r} vs {prefix!r}"
    assert "83 positive theorems + 6 negative gates" in out_lines[-1]


def test_verify_lean_proofs_fail_fast_terminates_children() -> None:
    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[str]] = []
    started_files: list[str] = []

    def scripted_popen(cmd: list[str], **_kwargs: object) -> subprocess.Popen[str]:
        fname = Path(cmd[1]).name
        started_files.append(fname)
        if fname == "BW16LatticeProof.lean":
            py_cmd = [sys.executable, "-c", "import sys; sys.stderr.write('failed ← goal\\n'); sys.exit(1)"]
        else:
            py_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
        proc = real_popen(
            py_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        spawned.append(proc)
        return proc

    t0 = time.monotonic()
    with (
        mock.patch("verify_lattice_simd.subprocess.Popen", side_effect=scripted_popen),
        pytest.raises(AssertionError, match="BW16LatticeProof.lean failed"),
    ):
        verify_lean_proofs(REPO_ROOT, max_workers=6)
    elapsed = time.monotonic() - t0

    assert elapsed < 5.0, f"verify_lean_proofs hung for {elapsed:.2f}s instead of aborting promptly"
    assert len(started_files) < 14, f"Queued futures were not cancelled: {started_files}"
    for proc in spawned:
        assert proc.poll() is not None, "Child process leaked without termination"


@pytest.mark.parametrize(
    "bad_output",
    [
        "'M.t0' depends on axioms: [fakeCustomAxiom]\n",
        "'M.t0' depends on axioms: [propext, Lean.trustCompiler]\n",
        "'M.t0' depends on axioms: [Lean.ofReduceNat]\n",
        "'M.t0' depends on axioms: [sorryAx]\n",
    ],
)
def test_verify_lean_proofs_rejects_disallowed_and_custom_axioms(bad_output: str) -> None:
    def fake_popen(cmd: list[str], **kwargs: object) -> _FakePopen:
        fname = Path(cmd[1]).name
        if fname.endswith("Neg.lean"):
            return _FakePopen(1, stderr="rejected")
        if fname == "BW16LatticeProof.lean":
            rest = "\n".join(f"'M.t{i}' does not depend on any axioms" for i in range(1, 7))
            return _FakePopen(0, stdout=bad_output + rest + "\n")
        return _FakePopen(0, stdout=_valid_pos_stdout(fname))

    with (
        mock.patch("verify_lattice_simd.subprocess.Popen", side_effect=fake_popen),
        pytest.raises(AssertionError, match=r"(Forbidden axiom|Disallowed/custom axioms)"),
    ):
        verify_lean_proofs(REPO_ROOT, max_workers=2)


def test_verify_lean_proofs_rejects_passing_negative_gate() -> None:
    def fake_popen(cmd: list[str], **kwargs: object) -> _FakePopen:
        fname = Path(cmd[1]).name
        if fname == "CudaV4TrellisNeg.lean":
            return _FakePopen(0, stdout="")
        if fname.endswith("Neg.lean"):
            return _FakePopen(1, stderr="rejected")
        return _FakePopen(0, stdout=_valid_pos_stdout(fname))

    with (
        mock.patch("verify_lattice_simd.subprocess.Popen", side_effect=fake_popen),
        pytest.raises(AssertionError, match="CudaV4TrellisNeg.lean UNEXPECTEDLY SUCCEEDED"),
    ):
        verify_lean_proofs(REPO_ROOT, max_workers=2)


def test_verify_lean_proofs_rejects_missing_negative_file(tmp_path: Path) -> None:
    lean_dir = tmp_path / "proofs" / "lean"
    lean_dir.mkdir(parents=True)
    for fname in _POS_COUNTS:
        (lean_dir / fname).write_text("-- stub\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Missing Lean proof file"):
        verify_lean_proofs(tmp_path, max_workers=2)
