# Ecosystem execution status

| ID | State | Owner / model | Worktree | Base SHA | Result SHA | Dependencies | Verification | Next action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | integrated | Terra / medium | `/rogue1_8/nunota/moasarc-ecosystem/tasks/E00/moasarc` | `2a886d6b992a80017f36d8bbb7e87718eca5fbb1` | `51c0aecda112a0df232d9870e5f1342cc674e112` | none | [baseline log](../../../../../artifacts/e00-baseline.log), [import log](../../../../../artifacts/e00-import-provenance.log) | Begin E01 only after reviewing this lock and the adopted playbook. |
| E01 | integrated | Sol / high then Terra / medium | completed MOASARC E01 worktree | `72d5b34e248ce5d13ecf26a1f157d483a23af31d` | `d0eb3b54906e708d50e60995673530265f198959` | E00 | [E01 evidence](../../../../../artifacts/E01/) — integration full `47 passed, 34 xfailed` in 14.87 s; E02 runtime and fresh contract-base focused runs each `20 passed, 34 xfailed` | Start E03 and E04 from their pinned integration dependencies. |
| E02 | integrated | Terra / medium | completed lcbinint E02 worktree | `519dbd3` | `bfa8b5e` | E00 | [E02 logs](../../../../../artifacts/E02/) — C++ 2/2, Python epoch 20/20, 48-condition value/state differences 0, deep certification 12 conditions at 1.13755x, integration rebuild + MOASARC 27/27 | Await E01; E04 may then use this integrated lcbinint result. |
| E03–E08 | todo | per playbook | not created | pending dependencies | — | see playbook | — | Do not start automatically from E00. |

## E00 evidence

The first MOASARC baseline in the dedicated environment was `20 passed, 7
failed`: all failures were the explicit autodiff-vbm error that its native FFI
had not yet been built.  The documented native build entry point was then run
in the isolated autodiff-vbm checkout.  Repeating the same baseline produced
`27 passed`; the four package imports and the autodiff-vbm native import also
succeeded.  This is environment bootstrap evidence, not numerical acceptance.

The `lcbinint` editable build initially failed before `GSL_ROOT` was set.
It succeeded with `GSL_ROOT` and `CMAKE_PREFIX_PATH` set to
`/rogue1_8/nunota/local/gsl`; the installed extension links to that GSL.

The original checkouts remain untouched.  Their observed dirty states and the
verified clean integration worktrees are retained in `ecosystem-lock.json`.
