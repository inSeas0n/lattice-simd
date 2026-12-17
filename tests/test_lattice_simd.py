"""Automated test suite for lattice-simd (CI-safe Z3, benchmark invariants, and paper validation)."""

from __future__ import annotations

import re
from pathlib import Path

from verify_lattice_simd import (
    verify_benchmarks_and_audit,
    verify_z3_superopt_circuits,
    verify_z3_v4_cuda_invariants,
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
    ]
    neg = [
        "BW16LatticeNeg.lean",
        "Leech24LatticeNeg.lean",
        "LeechGolayGFNINeg.lean",
        "AlienSuperoptNeg.lean",
        "CudaV4TrellisNeg.lean",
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
