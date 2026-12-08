# Review: step 07, round 2
Verdict: APPROVED
Summary: The R1-01 fix is correct and tested. The pack now draws its natural rows first, then picks injected rows only from sources that are not already in the pack, so no source letter appears twice. Two targeted mutants are both killed. The MINORs and SUGGESTIONs are claimed fixed in the report; per the lean policy, I did not re-review them in depth.

## Status of previous findings
| id | status | note |
|---|---|---|
| R1-01 MAJOR | resolved | `build_pack` (`human_eval.py`) seeds `used_sources` with the chosen natural `letter_id`s. It walks each type's seeded permutation, skips any used source, adds each taken source to the set, and raises "unused-source" if a type runs short. `test_pack_has_no_shared_sources` uses pools where every injection's source is a Groq eval natural letter and sources repeat across types. It asserts 25 distinct injected sources with no overlap with the natural sources. `test_pack_raises_when_a_type_runs_out_of_unused_sources` covers the short-type error. |
| R1-02 MINOR | resolved (claimed) | `wnt_ref` removed, and the disjointness test now rejects text-null test templates (report table). Not re-reviewed. |
| R1-03 MINOR | resolved (claimed) | 3 named tests added. Not re-reviewed. |
| R1-04 MINOR | resolved (claimed) | Manifest sha256 and model-name check in `offline_checker`, with a test. Not re-reviewed. |
| R1-05 MINOR | resolved (claimed) | Dev-partition guard and dev-CSV sha check, with tests. Not re-reviewed. |
| R1-06 SUGGESTION | accepted (claimed) | k → verdict table in RESULTS. |
| R1-07 SUGGESTION | accepted (claimed) | `theta_frozen.inputs_sha256`. |

## Findings
None.

## Commands run
- `.venv/Scripts/python.exe -m pytest -q` → `527 passed, 1 skipped in 83.70s`
- Mutation run on the scratchpad copy `C:\Users\vishnu\AppData\Local\Temp\claude\s\925689981261\scratchpad\rev7r2`, script `C:\Users\vishnu\AppData\Local\Temp\claude\s\925689981261\scratchpad\rev7r2_mut.py`, running `tests/test_human_eval.py`. The probe confirmed that the scratchpad copy was imported.
  - `used_sources = set()` (natural twins allowed) → KILLED (1 failed, 22 passed)
  - `used_sources.add(...)` replaced with `pass` (repeated injected sources allowed) → KILLED (2 failed, 21 passed)

  The repo was not edited.
