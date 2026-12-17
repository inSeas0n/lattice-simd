# lattice-simd — Agent Build & Verification Invariants
<!-- governance: audience=agent authority=normative lifecycle=current mutation=human-approved -->

- **Primary Verification:** Run `$env:ELAN_TOOLCHAIN='leanprover/lean4:v4.36.0'; $env:ELAN_NO_UPDATE='1'; uv run python verify_lattice_simd.py --check-sha256 --check-lean && uv run pytest tests/ -q` before committing changes.
- **Lean Kernel Gate (`leanprover/lean4:v4.36.0`):** Because `lattice-simd` omits `lean-toolchain` while host global `lean` may drift (e.g., `v4.37.0`), pin `ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0` for `--check-lean`, `lake build` (`LatticeSimd.lean` / `Challenge.lean`), and standalone `lean -D warningAsError=true -D warn.sorry=true proofs/lean/<File>.lean` checks; forbid `sorry`, `admit`, `native_decide`, and custom axioms.
- **Archival Checksums & Line Endings:** Keep tracked text files LF-only (`\n`) and regenerate `SHA256SUMS.txt` via `agy-verify.exe publish-audit --write-sha256sums --repo lattice-simd`.
- **Zenodo Archival Safety:** Commit README/docs/SVG polish to `main` only; never mint a new release tag unless shipping a versioned scientific or code release.
- **Machine Index:** See `llms.txt` for epistemic tiers, exact paths, and DOI metadata.
