# Planning for H2 in configuration B (amendment 6)

Copied here on 2026-12-09, unchanged, from the paper repo's
`design/h2-stage1/`, under ALife `design/untraced-numbers-plan-2026-12-09.md`
(sha256 66340df5), which Scott approved on 9 Dec ("1. run it"). These are
planning scripts, written on 7 Dec before configuration B's runs. Nothing here
is a reported result. Section 5.4 quotes three of their numbers when it says
the plan expected the epoch test to have little power.

| Section 5.4 says | Where it comes from |
|---|---|
| danger and hunger make "about a third of all decisions" | `out/power_B6.json`, `first_set.decisions_std`: danger 8,772.7 and hunger 12,562.2, of 69,052 in all five checks (21,335, 0.31) |
| B was projected to raise V "by at most 0.014" | `out/power_B6.json`, `epoch_v.delta_sum` (0.01415), the upper bound that adds the values |
| "against a spread of 0.032 across runs" | `out/power_B6.json`, `first_set.sd_epoch_v` (0.03222) |

## Files

- `h2_by_check.py` and `run_by_check.sh`. The first set's two H2 measures,
  split by check, for its 12 H2 logs (h12-std-hap and h12-fixed-hap, seeds 1
  to 6). It imports the runs repo's `scripts/h12_analysis.py`. Output:
  `out/h2_by_check_first_set.json`.
- `power.py` and `run_power.sh`. The projection and its power, from stage 1's
  measurement of the draft (`out/measure_B6.json.gz`), the founders of seeds 1
  to 6 (`founders_h2_seeds1-6.json`), the original founder file
  (`founders/founders_reviewed.json` in this repo), the draft
  (`b_draft_v6.json`), and the first set by check. Output: `out/power_B6.json`.

The two shell lines are as they ran on the workstation, in WSL, with its paths
and venv. `scripts/untraced_job.sh` reruns `power.py` on dgx1 on these inputs,
and its output must equal `out/power_B6.json`.
