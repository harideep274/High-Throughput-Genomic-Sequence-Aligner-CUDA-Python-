# Branch & Commit Rules (Week 1 deliverable)

## Core principle: Python orchestration and C/CUDA kernels are separate
| Area | Paths | Branch prefix | Reviewer focus |
|------|-------|---------------|----------------|
| Python orchestration | `src/genalign/`, `tests/`, `scripts/` | `feat/py-*`, `fix/py-*` | API, I/O, correctness |
| GPU / C / Cython kernels | `kernels/`, `src/genalign/_kernels/` | `kernel/*` | memory safety, launch config, numerical parity |
| Docs / CI | `docs/`, `.github/` | `docs/*`, `ci/*` | clarity |

A single commit or PR **must not touch both** `kernels/` and orchestration code.
If a kernel change needs a Python change, land the kernel PR first, then a
follow-up Python PR. This keeps reviews small and lets kernels be reverted alone.

## Branch model
- `main` - always green, protected, release-ready. No direct pushes.
- `develop` - integration branch; all feature branches merge here via PR.
- Feature branches are cut from `develop`, one task per branch, e.g.
  `feat/py-mmap-fasta-reader`, `feat/py-smith-waterman-baseline`, `kernel/sw-cuda-v1`.
- Merge `develop` -> `main` at each review milestone (end of Week 2, Week 4),
  tagged `v0.2.0-mid-review`, `v1.0.0-final`.

## Commit message format (Conventional Commits)
`<type>(<scope>): <imperative summary, <=72 chars>`

Types: `feat`, `fix`, `test`, `docs`, `refactor`, `perf`, `build`, `chore`.
Scopes: `io`, `sw`, `kernel`, `cli`, `docs`, `repo`.

Examples:
- `feat(io): add memory-mapped FASTA reader`
- `test(sw): cross-check score-only vs traceback implementation`
- `perf(kernel): pool pinned host buffers` (kernel branches only)

## Daily commit requirement
Push at least one meaningful commit **every working day**. Commit real,
reviewable progress; do not pad history with empty or whitespace commits.

## Pull request checklist
- [ ] `pytest` passes locally
- [ ] `ruff check .` clean
- [ ] Touches Python **or** kernels, not both
- [ ] No genomic data files committed (`data/` is git-ignored)
- [ ] One reviewer approval before merge (squash-merge into `develop`)

## Large-file policy
FASTA/FASTQ/BAM files are never committed. Keep them in `data/` (ignored) or
external storage; reference them by path or download script.
