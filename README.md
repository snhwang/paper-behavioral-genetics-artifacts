# Genes written in natural language: artifacts

**Provisional Patent Pending (filed April 15, 2026)** | Copyright (c) 2026 The Pennsylvania State University. All rights reserved.
Inventor: Scott N. Hwang

Licensed under the Open Core Ventures Source Available License (OCVSAL) v1.0. See [LICENSE](LICENSE). Production use requires a commercial agreement. For commercial licensing, contact the Penn State Office of Technology Transfer at ottinfo@psu.edu.

This repository holds the analysis scripts, founder genomes, per-run tables, and
run records for "Genes written in natural language: A readable genetic
architecture for artificial life" by Scott N. Hwang.

- The simulation logs of all 162 runs are on Zenodo, version 3 of
  https://doi.org/10.5281/zenodo.21151213.
- The simulator is the evolutionary ecosystem example in BEAR 0.6.1,
  https://github.com/snhwang/bear.
- The material of the first submission (July 2026) is kept under the tag
  `first-submission-2026-07`.

## Layout

| Folder | What it holds |
|---|---|
| `scripts/` | The analysis scripts (`*.py`) and the Slurm job wrappers (`*.sh`) that ran them |
| `founders/` | The founder genomes, and the founder physiology computed from them |
| `results-final/` | Analyses of the first set (42 runs, seeds 1 to 6) |
| `results-rep/` | Analyses of the replication set (96 runs, seeds 7 to 30) |
| `results-all/` | Analyses of H3 over all 30 seeds |
| `results-h2b/` | Analyses of configuration B (24 runs, seeds 31 to 42) |
| `results-check/` | Checks that support the reported results, including the release check on BEAR 0.6.1, and job 1931's founder counts, founder misregulation, and facts of the runs |
| `planning/h2-configuration-B/` | The planning scripts for configuration B, with their inputs and outputs, written before its runs |
| `runs/manifest.jsonl` | One line per reported run, with its settings, host, commit, model server state, and the sha256 of its log |
| `release/zenodo-v3-logs.tsv` | The set, folder, file name, size, and sha256 of each of the 162 logs |
| `run_records/` | One record per Slurm job, with its purpose, command, resources, and outcome |
| `sim-capture/` | The scripts that took Figure 2, and screenshots of the live runs made to record the viewer |

Every file in these folders is a byte-for-byte copy of the file the analyses
wrote. The
`.gitattributes` file keeps line endings as they were, so the sha256 values
below hold on every platform.

## The runs

Each run is named `<campaign>-<cell>-s<seed>`.

| Set | Campaign | Cells | Seeds | Founders |
|---|---|---|---|---|
| First set | `h3` | `conserve-pred`, `conserve-nopred`, `interpret-pred`, `interpret-nopred` | 1 to 6 | `founders_reviewed.json` |
| First set | `h12` | `std-hap`, `std-dip`, `fixed-hap` | 1 to 6 | `founders_reviewed.json` |
| Replication | `h3` | the four cells of the first set | 7 to 30 | `founders_reviewed.json` |
| Configuration B | `h12` | `std-hap`, `fixed-hap` | 31 to 42 | `founders_B.json` |

The founder files, as the runs read them, have these sha256 values.

- `founders/founders_reviewed.json`: `5cf25718c8ac5dbc16a64c4842da34b474a884faecfee47e9d3ca83d70347edc`
- `founders/founders_B.json`: `e91ba2432df3be7abeb625f0ea31681394c5193ce5d94cef8ba4eaf8b854997f`

All 162 runs ran on one machine from one commit of the simulator, against one
inference server on a second machine, with one model, revision, and sampling.
The runs used the development tag `alife-final-runs` (commit `73bb685`), which
is private. Public BEAR 0.6.1 holds the same simulator. Three options make it
match the code of the runs.

- `--names-in-match on` keeps the names of a gene's past carriers in the
  matched text, as the runs did. The release leaves them out by default.
- `--retrieval 0.3` restores the retrieval of BEAR 0.3, which the code of the
  runs used.
- `--assay-health keep` keeps a creature's health in the assay recorded with
  it, as the runs did.

### The command for each cell

From the root of a BEAR 0.6.1 checkout, with the founder file copied in, a run
of `h12-std-hap` with seed 1 is the following.

```bash
BEAR_MARKER_MODE=conserve \
BEAR_FOUNDER_ALLELES=founders_reviewed.json \
python examples/evolutionary_ecosystem/run.py \
  --seed 1 --ticks 30000 --creatures 30 --ploidy haploid \
  --template-defaults off --founder-draw locus --spontaneous-fraction 0 \
  --physiology fixed --speech off --shadow on --mutation-rate 0.05 \
  --top-p 0.95 --top-k 20 \
  --model Qwen3.8-27B-Spark-unsloth --base-url http://<your-server>:8000/v1 \
  --sim-param metabolism=0.10 --sim-param food_energy=12 \
  --sim-param food_spawn_rate=0.05 --sim-param starvation_damage=2 \
  --sim-param weather_damage=1.2 --sim-param predator_damage=35 \
  --sim-param predator_speed=2.5 --sim-param predator_cooldown=3 \
  --sim-param predator_interval=75 --sim-param predator_driveoff_grace=20 \
  --sim-param predator_driveoff_count=5 \
  --names-in-match on --retrieval 0.3 --assay-health keep \
  --output h12-std-hap-s1.json
```

The other cells change only these settings.

| Cell | Change |
|---|---|
| `h12-std-dip` | `--ploidy diploid_dominant` |
| `h12-fixed-hap` | `BEAR_EXPRESSION=fixed` |
| `h3-conserve-pred` | `--lock-epoch predator_bloom`, and no `--ploidy` (haploid is the default) |
| `h3-conserve-nopred` | as `h3-conserve-pred`, with `--sim-param predator_interval=1e9` |
| `h3-interpret-pred` | as `h3-conserve-pred`, with `BEAR_MARKER_MODE=interpret` and `BEAR_MARKER_INTERPRETER=llm` |
| `h3-interpret-nopred` | as `h3-interpret-pred`, with `--sim-param predator_interval=1e9` |
| Configuration B | `BEAR_FOUNDER_ALLELES=founders_B.json`, seeds 31 to 42 |

Each run's exact arguments and environment are in its line of
`runs/manifest.jsonl`. The paper's Methods name the model and how it was
served. The address in the manifest is a private network address
of the server the runs used, so give your own.

Runs with the same founders diverge, because the timing of births depends on
how fast the language model answers. A rerun reproduces the design and its
distributions, not the logs tick for tick. The analyses read the logs, so every
reported number can be recomputed exactly from the archived logs.

## Rerunning the analyses

1. Download the three archives from Zenodo and unpack them. They give the
   folders `first-set/`, `replication/`, and `configuration-B/`.
2. Check them with `sha256sum -c SHA256SUMS-logs` from that folder.
3. Install Python 3.12 with numpy and scipy. Scripts that import the framework
   also need a BEAR 0.6.1 checkout on `PYTHONPATH` and the sentence encoder
   named in the paper.
4. Run each script with the log folder of its set, as below.

## What makes each result

This section maps the numbers in the paper's results to the script that computes
them, the job that ran the script, the input it reads, and the file that holds
the value. Section, table, and figure numbers are the manuscript's. Job numbers are Slurm jobs on the
host that ran every analysis. No analysis calls a language model.

### The logs and the jobs

The three Zenodo archives each unpack into one folder.

- `first-set/` holds the 42 runs of seeds 1 to 6 (`h3-*` and `h12-*`).
- `replication/` holds the 96 H3 runs of seeds 7 to 30.
- `configuration-B/` holds the 24 H2 runs of seeds 31 to 42.

The analyses of H3 over all 30 seeds read one folder that holds the `h3-*.json`
logs of `first-set/` and `replication/` together, 120 logs. The job built it as
a folder of links. Here it is called `h3-all/`.

```bash
mkdir h3-all
ln -s "$PWD"/first-set/h3-*.json "$PWD"/replication/h3-*.json h3-all/
```

Every reported number comes from one of these jobs. The wrappers in `scripts/`
hold the exact commands.

| Job | Wrapper in `scripts/` | Scripts it runs, in order | Reads | Writes |
|---|---|---|---|---|
| 58 | `final_analyses.sh` | `h3_analysis.py`, `h3_by_marker.py`, `h12_analysis.py`, `h12_explore.py`, `h5_analysis.py`, `known_answer.py`, `a2_danger_share.py`, `planned_tests.py`, then the framework's own `crosses.py` | `first-set/` | `results-final/h3/`, `h12/`, `h5/`, `known_answer/`, `planned/`, `h4/`, and the log `results-final/final_analyses.log` |
| 64 | none, a one-line job (below) | `run_table.py` | `first-set/` | `results-final/runs/run_table.json` |
| 440 | `h4_rerun_job.sh` | `h4_crosses_rerun.py` | the founder file, and names from `first-set/h12-std-hap-s1.json` | `results-final/h4-rerun/` |
| 642 | `name_effect_r1_job.sh` | `name_effect.py` | `first-set/` | `results-final/name_effect_r1/` |
| 755 | `amendment5_job.sh` | `cluster_intervals.py` (its self-test, then the tables), `mutation_direction.py` | `first-set/`, and the per-run tables of jobs 58 and 642 | `results-final/cluster_intervals/`, `results-final/mutation_direction/`, and the log `results-final/amendment5.txt` |
| 922 | `h3_replication_analysis_job.sh` | checks, then `h3_analysis.py`, `h3_by_marker.py`, `h5_analysis.py --h3-only`, and `replication_tests.py`, first on seeds 7 to 30 and then on seeds 1 to 30 | `first-set/`, `replication/`, `h3-all/` | `results-rep/`, `results-all/`, and the log `results-rep/analysis.txt` |
| 1862 | `h2b_analysis_job.sh` | `h2b_analysis.py --known-answer` on the first set, then `h2b_analysis.py` on B | `first-set/`, `configuration-B/` | `results-h2b/`, with the log `results-h2b/analysis.txt` |
| 1867 | `h2b_run_table_job.sh` | `run_table.py --set first` as a check, then `run_table.py --set b` | `first-set/`, `configuration-B/` | `results-h2b/runs/` |
| 2022 | `holm_h1_h4_job.sh` | `holm_h1_h4.py`, which checks the sha256 of its three inputs and adjusts their 18 raw $p$ values with the `holm()` of `h12_analysis.py` | `results-final/h12/h12_summary.json`, `results-final/h3/h3_summary.json`, `results-final/h4-rerun/crosses.json` | `results-final/holm_h1_h4/` |

Two results come from scripts run outside Slurm. `founders_b_check.py`, run by
`founders_b_check.sh`, wrote `founders/founders_B_check.json`.
`founder_sharing_check.py`, run over ssh on the same host, wrote
`results-check/founder-sharing/founder_sharing_check.txt`.

The equivalent commands, run from the repository root, are below. `L1`, `L2`,
`LB`, and `LALL` are the four log folders above. `OUT` is a new folder, so the
committed results stay as they are. `BEAR_TREE` is a BEAR source tree (see
"Scripts that import the framework"). Use absolute paths, since two scripts
change their working folder.

```bash
# Job 58
python scripts/h3_analysis.py     --log-dir $L1 --out $OUT/results-final/h3
python scripts/h3_by_marker.py    --log-dir $L1 --out $OUT/results-final/h3
python scripts/h12_analysis.py    --log-dir $L1 --out $OUT/results-final/h12
python scripts/h12_explore.py     --log-dir $L1 --out $OUT/results-final/h12
PYTHONPATH=$BEAR_TREE python scripts/h5_analysis.py --log-dir $L1 --out $OUT/results-final/h5
python scripts/known_answer.py    --log-dir $L1 --out $OUT/results-final/known_answer
python scripts/a2_danger_share.py --log-dir $L1 --out $OUT/results-final/h12
python scripts/planned_tests.py   --results $OUT/results-final --out $OUT/results-final/planned
# Job 64
python scripts/run_table.py --log-dir $L1 --out $OUT/results-final/runs
# Job 440 (--previous adds a comparison with job 58 and may be left out)
BEAR_TREE=$BEAR_TREE BEAR_FOUNDER_ALLELES=$PWD/founders/founders_reviewed.json \
  python scripts/h4_crosses_rerun.py --out $OUT/results-final/h4-rerun \
  --names-from $L1/h12-std-hap-s1.json --previous $PWD/results-final/h4/crosses.json
# Job 642
BEAR_TREE=$BEAR_TREE BEAR_FOUNDER_ALLELES=$PWD/founders/founders_reviewed.json \
  python scripts/name_effect.py --log-dir $L1 --out $OUT/results-final/name_effect_r1
# Job 755 (cluster_intervals.py reads the tables that jobs 58 and 642 wrote)
python scripts/cluster_intervals.py --results $OUT/results-final --out $OUT/results-final/cluster_intervals
python scripts/mutation_direction.py --log-dir $L1 --out $OUT/results-final/mutation_direction
# Job 922, the replication set
python scripts/replication_sameness.py --first $L1 --rep $L2 --seeds 7-30 --out $OUT/results-rep/sameness.json
python scripts/h3_analysis.py  --log-dir $L2 --seeds $(seq 7 30) --out $OUT/results-rep/h3
python scripts/h3_by_marker.py --log-dir $L2 --seeds $(seq 7 30) --out $OUT/results-rep/h3
PYTHONPATH=$BEAR_TREE python scripts/h5_analysis.py --log-dir $L2 --seeds $(seq 7 30) --h3-only --out $OUT/results-rep/h5
python scripts/replication_tests.py --results $OUT/results-rep --seeds 7-30 --out $OUT/results-rep/replication
# Job 922, all 30 seeds
python scripts/h3_analysis.py  --log-dir $LALL --seeds $(seq 1 30) --out $OUT/results-all/h3
python scripts/h3_by_marker.py --log-dir $LALL --seeds $(seq 1 30) --out $OUT/results-all/h3
PYTHONPATH=$BEAR_TREE python scripts/h5_analysis.py --log-dir $LALL --seeds $(seq 1 30) --h3-only --out $OUT/results-all/h5
python scripts/replication_tests.py --results $OUT/results-all --seeds 1-30 --set all --out $OUT/results-all/replication
# Job 1862
python scripts/h2b_analysis.py --known-answer --logs $L1 --out $OUT/results-h2b/known-answer
python scripts/h2b_analysis.py --first $L1 --logs $LB --seeds 31-42 --out $OUT/results-h2b
# Job 1867
python scripts/run_table.py --set b --log-dir $LB --out $OUT/results-h2b/runs
# Job 2022, from the committed summaries, with no log
python scripts/holm_h1_h4.py . $OUT/holm_h1_h4
# Outside Slurm
python scripts/founders_b_check.py $BEAR_TREE founders/founders_reviewed.json \
  founders/founders_B.json founders/physiology_first_set.json $OUT/founders_B_check.json
python scripts/founder_sharing_check.py $L1 $LALL
```

`h5_analysis.py` embeds text on the CPU and took 8 minutes on the first set and
23 minutes on the 120 logs of `h3-all/`. `name_effect.py` took 46 minutes with a GPU for the
sentence encoder. Job 922 peaked at 10 GB of memory.

The simulations that made the logs were job 34 (the first set, `h3_production.sh`
then `h12_production.sh`), jobs 752 and 753 (the replication set,
`h3_replication_job.sh a` and `b`), and job 1816 (configuration B,
`h2b_job.sh`). They need the language model server. No analysis does.

### Section 4.3, Loci and founders

| Result | Script and job | Input | Output |
|---|---|---|---|
| B's fixed physiology, aggression 0.66 against 0.70 and every other value within 0.02 | `founders_b_check.py`, outside Slurm | `founders/founders_reviewed.json`, `founders/founders_B.json`, `founders/physiology_first_set.json` | `founders/founders_B_check.json` (`physiology`, field `B_minus_A`) |
| Founder alleles that can act, 43 and 50 of the 77 that founders draw, and Table 7 | `founder_counts.py`, job 1931 | `founders/founders_reviewed.json`, `founders/founders_B.json`, and the BEAR tree | `results-check/founders/founder_counts.json` (`original` and `B`, fields `can_act` and `by_locus`). An allele can act if its text, as the runs built it, carries a marker other than `mood`, `effect`, `thought`, and `on`. The gait locus (`movement_style`) is left out. `can_act` counts all 86 alleles in the file (48 and 55). The paper counts the 77 that founders draw, leaving out the generic allele (`index` 8) of each non-mating locus, which no founder draws. |

### Section 5.1, Runs and analysis, and Table 8

| Result | Script and job | Input | Output |
|---|---|---|---|
| Table 8, first set rows, and the caption's fights (2 to 4%) and mean population (47 to 49) | `run_table.py`, job 64 | `first-set/` | `results-final/runs/run_table.json` (`generations`, `births`, `death_share`, `mean_population`) |
| Table 8, B rows, the caption's 46 to 49, and B's weather and old age against the first set | `run_table.py --set b`, job 1867 | `configuration-B/` | `results-h2b/runs/run_table.json` |
| Every run reached its last tick with no breeding lost to a model failure and no birth lost at the population ceiling, and all 162 ran on one machine, against one server, with one model and one sampling | `run_facts.py`, job 1931 | `runs/manifest.jsonl`, `release/zenodo-v3-logs.tsv`, and the logs of the three sets | `results-check/run-facts/run_facts.json` (`checks`, each true, and `values`) |
| Haploid runs of one seed share founder genotypes, and the diploid arm draws its own | `founder_sharing_check.py`, outside Slurm | `first-set/`, `h3-all/` | `results-check/founder-sharing/founder_sharing_check.txt` |
| One of the eight A3 and A5 tests supported in the first set | `planned_tests.py`, job 58 | the per-run tables in `results-final/` | `results-final/planned/planned_tests.csv` (`reading`) |
| $p$ values of the 18 main tests of H1 to H4, in the first set and the crosses, adjusted by Holm's method as one family | `holm_h1_h4.py`, job 2022 | the three summaries named in the job table | `results-final/holm_h1_h4/holm_h1_h4.json` (`tests`, field `p_holm`), printed in `results-final/holm_h1_h4/holm_h1_h4.txt` |
| No supported added test changes sign when any one seed is left out | `planned_tests.py`, job 58, and `replication_tests.py`, job 922 | as above, and `results-rep/` | `fragile` in `results-final/planned/planned_tests.csv` and `results-rep/replication/replication_tests.csv` |

### Section 5.2, Consistency with population genetics, and Table 9

| Result | Script and job | Input | Output |
|---|---|---|---|
| Hardy-Weinberg $F$ for founders and born, by text and by marker set (Table 9) | `known_answer.py`, job 58 | `first-set/`, the six `h12-std-dip` runs | `results-final/known_answer/known_answer_summary.json` (`hardy_weinberg (h12-std-dip)`, fields `*_F_founders` and `*_F_born`) |
| $N_e$ haploid 49 [41, 58], interval across the six seeds | `cluster_intervals.py`, job 755 | `results-final/known_answer/known_answer_runs.csv` | `results-final/cluster_intervals/cluster_intervals.csv`, first row (`mean`, `seed_low`, `seed_high`). Its `where` column quotes an older wording and the interval across runs, 49 [45, 54]. |
| $N_e$ diploid 45 [28, 62], census 48 | `known_answer.py`, job 58 | `first-set/` | `known_answer_summary.json` (`drift (conserve, shadow)`, `Ne_uncorrected`, `census`) |
| Breeder's equation, realized $h^2$, parent-offspring slopes, and shortfalls (Table 9) | `known_answer.py`, job 58 | `first-set/` | `known_answer_summary.json` (`breeders`, cells `h3-conserve-pred`, `h12-std-hap`, `h3-conserve-nopred`, fields `realized_h2`, `parent_offspring`, `realized_minus_parent_offspring`) |
| Price equation, selection and transmission terms (Table 9) | `known_answer.py`, job 58 | `first-set/`, the H3 cells | `known_answer_summary.json` (`price`, fields such as `real_rally_selection` and `shadow_on_danger_transmission`). Also printed in `results-final/final_analyses.log`. |

### Section 5.3, H1 and H1b, and Table 10

| Result | Script and job | Input | Output |
|---|---|---|---|
| Genotype, +0.57 [+0.55, +0.58], adjusted $p = 1 \times 10^{-7}$ | `h12_analysis.py`, job 58, and `holm_h1_h4.py`, job 2022 | `first-set/`, the `h12` runs | `results-final/h12/h12_summary.json` (`H1 genotype (std-hap)`) for the estimate, and `results-final/holm_h1_h4/holm_h1_h4.json` (`H1 genotype`, `p_holm`) for $p$ |
| Table 10, heritability, interval, and Holm $p$ | `h12_analysis.py`, job 58, and `holm_h1_h4.py`, job 2022 | as above | `h12_summary.json` (`H1 behavior (std-hap)`, `H1 common garden (std-hap)`) for heritability and interval, and `results-final/holm_h1_h4/holm_h1_h4.json` (`H1 behavior <marker>`, `H1 common garden <marker>`, `p_holm`) for $p$. The `p_holm_within_behaviors` in `h12_summary.json` adjusts within the three behaviors only, and the paper does not report it. |
| Table 10, Slope and Null columns | `h12_analysis.py`, job 58 | as above | per run in `results-final/h12/h12_runs.csv` (`*_slope`, `*_null`), as the mean of the six `std-hap` runs. Not in the summary. |
| H1b differences, haploid minus diploid | `h12_analysis.py`, job 58 | as above | `h12_summary.json` (`H1b (std-hap minus std-dip)`) |
| A1, raw slopes, haploid above diploid by 0.11 to 0.31, five raw $p$ below 0.05, and assay rally +0.27 with adjusted $p = 0.028$ | `h12_explore.py` and `planned_tests.py`, job 58 | `results-final/h12/h12_runs.csv` | `results-final/planned/planned_tests.csv` (rows `A1 ...`), also `results-final/h12/h12_explore.json` |
| Raw slope means, 0.66 to 0.78 diploid and 0.89 to 0.98 haploid | `h12_analysis.py`, job 58 | as above | per run in `h12_runs.csv` (`*_slope`, arms `std-dip` and `std-hap`). Not in a summary. |

### Section 5.4, H2, first set and configuration B

| Result | Script and job | Input | Output |
|---|---|---|---|
| First set, predator-defense share of danger decisions, 98.4% and 99.7% | `a2_danger_share.py` and `planned_tests.py`, job 58 | `first-set/` | `results-final/planned/planned_tests.json` (`A2`, `danger predator-defense share`). Per run in `results-final/h12/a2_danger_share.json`. |
| First set, share decided by more than one locus (none in hunger, weather, and breeding, 16% and 9% in general) | `h12_explore.py` and `planned_tests.py`, job 58 | `first-set/` | `planned_tests.json` (`A2`, `more than one locus`). Per run in `results-final/h12/h12_explore.json` (`loci per check`). |
| First set, epoch effect and within-creature share, with their tests (adjusted $p = 1$ and $0.74$) | `h12_analysis.py`, job 58, and `holm_h1_h4.py`, job 2022 | `first-set/` | `h12_summary.json` (`H2 epoch effect (std-hap minus fixed-hap)`, `H2 within a creature (std-hap minus fixed-hap)`, `H2 cells`) for the estimates, and `results-final/holm_h1_h4/holm_h1_h4.json` (`H2 epoch effect`, `H2 within a creature`, `p_holm`) for $p$ |
| B, share decided by more than one locus (17.2%, 19.9%, 0.1%, 0.7%) and predator-defense share (55.8%, 77.7%) | `h2b_analysis.py`, job 1862 | `configuration-B/`, and `first-set/` for the check on settings | `results-h2b/h2b_summary.json` (`A2`) |
| B, within-creature share and test, its leave-one-seed-out range, and the epoch effect | `h2b_analysis.py`, job 1862 | as above | `h2b_summary.json` (`tests`, with `cells`, `p_holm`, and `leave_one_seed_out_estimates`) |
| The estimate of power, with danger and hunger about a third of all decisions, a rise in $V$ of at most 0.014, and a spread of 0.032 across runs | `power.py`, before B's runs, and again in job 1931 | the inputs in `planning/h2-configuration-B/` and `founders/founders_reviewed.json` | `planning/h2-configuration-B/out/power_B6.json` (`first_set.decisions_std`, where danger and hunger make 21,335 of 69,052, then `epoch_v.delta_sum` and `first_set.sd_epoch_v`). Job 1931's rerun, `results-check/planning/power_B6.json`, has the same values. |

### Section 5.5, H3

| Result | Script and job | Input | Output |
|---|---|---|---|
| Main test, interaction −0.001 [−0.052, +0.050] over 30 seeds | `h3_analysis.py`, job 922 | `h3-all/` | `results-all/h3/h3_summary.json` (`model`, `coef`, `interpret x predation`) |
| $p = 0.97$, unadjusted, in the replication set | `h3_analysis.py`, job 922 | `replication/` | `results-rep/h3/h3_summary.json` (same field) |
| First set, −0.001 [−0.10, +0.10], adjusted $p = 1$ | `h3_analysis.py`, and `holm_h1_h4.py`, job 2022 | `first-set/` | `results-final/h3/h3_summary.json` (`model`, `coef`, `interpret x predation`), adjusted in `results-final/holm_h1_h4/holm_h1_h4.json` (`H3 interpret x predation`, `p_holm`) |
| Shadow's slope under interpret, −0.039 and −0.034 | `h3_analysis.py`, job 922 | `h3-all/` | `results-all/h3/h3_summary.json` (`cells, shadow slope`) |
| Shadow's share at the end of a run, 0.38 to 1.00 | `h3_analysis.py`, job 922 | `h3-all/` | per run in `results-all/h3/h3_runs.csv` (`shadow_last`, the 60 interpret runs). The range is not in a summary. |
| Victims minus other deaths, for rally, flee, freeze, and no defense marker | `h3_analysis.py`, job 922 | `h3-all/` | `results-all/h3/h3_summary.json` (`secondary, victims minus other deaths`) |
| A3 per marker over 30 seeds, freeze included | `h3_by_marker.py` then `replication_tests.py --set all`, job 922 | `h3-all/` | `results-all/replication/replication_tests.csv` (rows `A3 ...`) |
| A3 in the replication set, all four supported, adjusted $p \le 0.0064$ | `h3_by_marker.py` then `replication_tests.py`, job 922 | `replication/` | `results-rep/replication/replication_tests.csv` (`p_holm`, `reading`) |

### Section 5.6, H4

| Result | Script and job | Input | Output |
|---|---|---|---|
| H4a, F2 genotypes 48, 104, and 48 ($\chi^2 = 0.32$, $p = 0.85$), and 152 flee and 48 rally ($\chi^2 = 0.11$, adjusted $p = 1$) | `h4_crosses_rerun.py`, job 440, and `holm_h1_h4.py`, job 2022 | `founders/founders_reviewed.json`, the BEAR code, names from `first-set/h12-std-hap-s1.json` | `results-final/h4-rerun/crosses.json` (`crosses`, `dominant`, `summary`), printed in `crosses.txt` (its first line names job 438, the last record in the runs repository when job 440 started, not the job that wrote it), with the 3:1 test's raw $p$ of 0.74 adjusted in `results-final/holm_h1_h4/holm_h1_h4.json` (`H4a 3:1 predator_near` and `H4a 3:1 predator_far`, `p_holm`) |
| H4b, all 90 heterozygotes of the tied cross rally | `h4_crosses_rerun.py`, job 440 | as above | `crosses.json` (`crosses`, `tied`, `summary`) |
| Ten pairs in both orders, rally in six and flee in four, order changes nothing | `h4_crosses_rerun.py`, job 440 | as above | `results-final/h4-rerun/pairs_names.json` (`B same name, both orders`) |
| A run name changes the deciding allele in 2 of 10 pairs | `h4_crosses_rerun.py`, job 440 | as above | `pairs_names.json` (`C one order, many names`, `summary`) |
| 8 of 20 names in one pair, and 1 name in the other | `h4_crosses_rerun.py`, job 440 | as above | `pairs_names.json` (`C one order, many names`, `rows`), counted over the 20 run names for pairs 3 and 8. Not in the summary. |

### Section 5.7, H5, and Table 11

| Result | Script and job | Input | Output |
|---|---|---|---|
| Table 11, every cell | `h5_analysis.py`, job 58 | `first-set/` | `results-final/h5/h5_summary.json` (`conserve` and `interpret`, fields `*_action_changed`, `*_condition_changed`, `*_left_no_action`, `*_misregulated_action`, `*_misregulated_condition`) |
| About 260 mutations in each genome of a run | `h5_analysis.py`, job 58 | `first-set/` | `h5_summary.json` (`real_mutations`, `shadow_mutations`) |
| 61% [57, 64] of action markers misregulated, interval across seeds | `cluster_intervals.py`, job 755 | `results-final/h5/h5_runs.csv` | `results-final/cluster_intervals/cluster_intervals.csv`, second row |
| The founders' 28% and 2% (Table 11 caption, and Section 5.7) | `founder_misregulation.py`, job 1931 | `founders/founders_reviewed.json`, the BEAR tree, and the sentence encoder | `results-check/founders/founder_misregulation.json` (`summary`, `action` and `condition`, field `share_misregulated`, 17 of 60 and 1 of 43). Each founder's markers are placed by the conserve rule, with the founder as the source and its text without markers as the prose, and scored as `h5_analysis.py` scores the placements of mutations. |
| Each percentage within 1.3 points over all 30 seeds | `h5_analysis.py --h3-only`, job 922 | `h3-all/` | `results-all/h5/h5_summary.json`, compared field by field with `results-final/h5/h5_summary.json`. The largest difference is 1.29 points. No script writes the comparison. |
| Markers lost and gained most | `h5_analysis.py`, job 58 | `first-set/` | `h5_summary.json` (`interpret`, `real_lost_total`, `shadow_lost_total`, `real_gained_total`, `shadow_gained_total`) |
| `on(danger)` falls 11 points [8, 13] in the shadow | `cluster_intervals.py`, job 755 | `results-final/h5/h5_runs.csv` | `cluster_intervals.csv`, third row |
| `on(breeding)` falls 5 points, `on(hunger)` and `on(weather)` 4, and `freeze` rises 7 | `h5_analysis.py`, job 58 | `first-set/` | `h5_summary.json` (`interpret`, `shadow_marker_change`) |
| Share of mutations that remove each condition (88, 87, 76, and 55%), by the form of the condition (79 against 77%), and `freeze` gained in 17% against 6% for `flee` | `mutation_direction.py`, job 755 | `first-set/`, the 12 `h3-interpret-*` runs | `results-final/mutation_direction/mutation_direction_summary.json` (`shadow`, `d1_rate`, `d2_rate`, `d3_rate`) |
| A5 over 30 seeds, mutants lost, gained, and kept, and the change in distance | `h5_analysis.py --h3-only` then `replication_tests.py --set all`, job 922 | `h3-all/` | `results-all/replication/replication_tests.csv` (rows `A5 ...`) |
| A5 in the replication set, supported with adjusted $p < 0.001$, and kept within ±0.05 | `replication_tests.py`, job 922 | `replication/` | `results-rep/replication/replication_tests.csv` |
| A5's control, mutants that kept their markers, in the first set alone, −0.045 [−0.095, +0.006], and in the replication set alone, −0.009 [−0.028, +0.011] | `planned_tests.py`, job 58, and `replication_tests.py`, job 922 | the per-run tables in `results-final/` and `results-rep/` | `results-final/planned/planned_tests.csv` (row `A5 kept`) and `results-rep/replication/replication_tests.csv` (row `A5 kept`, family `R5`), fields `estimate`, `ci_low`, `ci_high` |
| Conserve, 1.16 times as many distinct texts, and a distance lower by 0.021 | `h5_analysis.py`, job 58 | `first-set/` | `h5_summary.json` (`conserve`, `real_distinct_ratio`, `real_distance_change`) |

The `where` column of `cluster_intervals.csv` quotes each interval as it stood
across runs, before the paper took the seed as the unit. The paper gives the
seed interval (`seed_low`, `seed_high`).

### Section 5.8, What reading the genome exposed

| Result | Script and job | Input | Output |
|---|---|---|---|
| Decisions in the predator situations that differ without names, 1.4% [0.6, 2.1], interval across seeds | `name_effect.py`, job 642, then `cluster_intervals.py`, job 755 | `first-set/` | mean in `results-final/name_effect_r1/name_effect.json` (`all_runs`, `n1_predator`), interval in `cluster_intervals.csv`, fourth row |
| From none among the founders to 2.4% after generation 20 | `name_effect.py`, job 642 | `first-set/` | `name_effect.json` (`by_generation`, `g0` and `g21plus`, `predator`) |
| H1's common-garden heritabilities change by 0.03 at most, every interval includes zero | `name_effect.py`, job 642 | `first-set/` | `name_effect.json` (`n2`, `change`) |
| 2 of 10 pairs | as H4b | | |

### Section 6, Discussion, and the Declarations

| Result | Script and job | Input | Output |
|---|---|---|---|
| About one creature in twenty | as H2 in B | | `results-h2b/h2b_summary.json` |
| About 40% of mutations kept their action markers | `h5_analysis.py`, job 58 | `first-set/` | one minus `interpret`, `real_action_changed` in `results-final/h5/h5_summary.json` |
| `freeze` added about three times as often as any other action | `mutation_direction.py`, job 755 | `first-set/` | `d3_rate` in `mutation_direction_summary.json`. The ratio to `flee` is 2.6 in the shadow and 3.1 in the real genome. |
| Public BEAR 0.6.1, with three options, gives the same ranking and crosses as the code of the runs | `release_check_job.sh`, job 1714 | `first-set/`, `h3-all/` | `results-check/release_check.txt`, with outputs in `results-check/tag/` and `results-check/release/` |

### Figures

Figure 1 is a diagram drawn by TikZ code in the manuscript source. It shows no
data, and no script makes it. The paper has no figure of data.

Figure 2 is a screenshot of the simulator's viewer during the live run whose
recording is in the Zenodo record (job 1959, described below). It is not one of
the 162 runs. The scripts are in `sim-capture/`.
`capture2.py` took still frames of the viewer at four times the pixel density
while the run served it, and `crop.py` cuts Figure 2 from one of them. They
need Playwright with Chrome and Pillow.

The recording in the Zenodo record (`ecosystem_viewer.mp4`) is a screen
recording of a live run of the reported setup, on the reported runs' host and
with the reported model build, seed 43. It is Slurm job 1959, and
`scripts/live_viewer_job.sh` is its job script. The script runs the stored command of `h3-conserve-pred-s1` from
`runs/manifest.jsonl` with no tick limit, after the replication job's checks of
the code, founders, packages, and model server. The Zenodo README says how the
recording was made. `sim-capture/live-run-screenshots/` holds screenshots that
Scott N. Hwang took of live runs made with that script (jobs 1958 and 1959),
with a README that says which show the reported setup.

### Outputs that no reported number comes from

- Most scripts write to `results/` by default, a folder this repository does
  not hold, so pass `--out`.
- `results-final/h4/` holds job 58's crosses, which ran with template defaults
  on. The runs had them off. The paper's H4 numbers are from job 440 in
  `results-final/h4-rerun/`.
- `results-final/name_effect/` holds job 582, the first version of the names
  measure. Its check on the founders failed, so nothing in it is reported. It
  also holds two outputs of the diagnostics below.
- `results-final/amendment5-job754-failed.txt` is the log of a job that stopped
  before it wrote any result. Job 755 then ran the same steps.
- `run_records/run-1928.json` is the record of a job that stopped at its first
  checks, before it ran anything. Job 1931 then ran the same job.
- `results-rep/verify/`, `results-rep/sameness.json`,
  `results-h2b/known-answer/`, `results-h2b/h2b_sameness.json`,
  `results-h2b/runs/known-answer/`, and most of `results-check/` are checks.

### Scripts that import the framework

These need a BEAR source tree, either the development tag `alife-final-runs`
that the runs used or public BEAR 0.6.1, and the sentence encoder
`BAAI/bge-base-en-v1.5`.

- `h5_analysis.py` imports only `bear.retriever.Embedder`, to embed text on the
  CPU. The wrappers put the BEAR tree on `PYTHONPATH`.
- `name_effect.py` imports BEAR and the simulator's `brain`, `gene_engine`, and
  `sim`. It rebuilds each creature and reruns the common-garden assay.
- `h4_crosses_rerun.py` imports the simulator's `brain` and `gene_engine` and
  loads its `analysis/crosses.py`.
- `founders_b_check.py` imports BEAR and the simulator's `gene_engine` and `sim`.
- `founder_counts.py` imports the simulator's `brain` and `gene_engine` and
  builds each founder's text as the runs did. `founder_misregulation.py` does
  the same and also places the founders' markers with the encoder, on the CPU.
- `name_effect_diagnose.py`, `name_effect_diagnose2.py`, and
  `name_effect_diagnose3.py` import `name_effect.py`.
- `diploid_founders_check.py` imports the encoder of `h5_analysis.py`.
- `release_settings.py` imports nothing. `name_effect.py`,
  `h4_crosses_rerun.py`, `founder_counts.py`, and `founder_misregulation.py`
  call it to set three options on public BEAR 0.6.1. At the tag it does nothing.
- `final_analyses.sh` also runs the framework's own `crosses.py` (job 58, not
  reported).
- The run drivers (`run_sim.sh`, `h3_production.sh`, `h12_production.sh`,
  `h3_replication_job.sh`, `h2b_job.sh`, and `smoke_dgx1.sh`) run the simulator
  and need the language model server.

Every other script uses only the Python standard library, NumPy, and SciPy.

- These read the logs. They are `h3_analysis.py`, `h3_by_marker.py`,
  `h12_analysis.py`, `h12_explore.py`, `known_answer.py`, `a2_danger_share.py`,
  `run_table.py`, `mutation_direction.py`, `h2b_analysis.py`,
  `replication_sameness.py`, `founder_sharing_check.py`, `breed_path_check.py`,
  `run_facts.py`, `spectrum.py`, and `sustain.py`.
- These read result files only. They are `planned_tests.py`,
  `replication_tests.py`, `cluster_intervals.py`, `merge_diploid_rerun.py`,
  `same_json.py`, `json_diff.py`, and `csv_same.py`.
- Three others read neither. `make_founders_b.py` writes
  `founders/founders_B.json`, `manifest.py` adds a run to the manifest, and
  `zenodo_v3_bundle.py` packs the logs for Zenodo.
- The planning scripts in `planning/h2-configuration-B/`. `h2_by_check.py`
  reads the first set's 12 H2 logs with `scripts/h12_analysis.py`, and
  `power.py` reads the files in that folder and `founders/founders_reviewed.json`.
  Their `README.md` says which of their numbers Section 5.4 quotes.

### Diagnostics and checks with no reported number

- `replication_sameness.py` checks that each replication log has the settings of
  the first set's log of its cell, apart from the seed (job 922).
- The first step of job 922 reruns `h3_by_marker.py` and `h5_analysis.py` with
  their defaults on the first set and requires the committed tables
  (`results-rep/verify/`).
- `h2b_analysis.py --known-answer` must give every per-run H2 value of the first
  set. Its check on settings compares each B log with the first set's log of its
  arm (job 1862). `h2b_known_answer.sh` ran the same mode earlier
  (`results-check/h2b-known-answer/`).
- `run_table.py --set first` in job 1867 must give the committed first-set table.
- `cluster_intervals.py --self-test` checks the seed intervals on made-up numbers
  with a known answer.
- `same_json.py` compares two JSON files by value, whatever the order of keys.
- `json_diff.py` and `csv_same.py` list every field that differs between two
  outputs, for the release check.
- `release_check_job.sh` (job 1714) reruns the three framework scripts at the tag
  and on public BEAR 0.6.1 and compares each output with the committed one.
  It ran on the release candidate, BEAR commit `1e88f7e`.
  `results-check/release_check.txt` records the sha256 of the list of its 240
  files. The tagged 0.6.1 differs from that commit only in `SPEC.md`, `CHANGELOG.md`, and
  comments and docstrings of four files in `server/` (`app.py`, `brain.py`,
  `gene_engine.py`, and `sim.py`), so its code is the same.
- `breed_path_check.py` confirms that every birth came from the breeding check of
  the genes (`results-check/breed-path/`).
- `founder_sharing_check.py` finds which cells of a seed share founder
  genotypes. It supports a statement in Section 5.1 but gives no number.
- `name_effect_diagnose.py`, `name_effect_diagnose2.py`, and
  `name_effect_diagnose3.py` found why job 582's check on the founders failed
  (jobs 588, 591, and 593). Two of them wrote
  `results-final/name_effect/diagnose_*.json`.
- `founders_b_check.py` also checks that B's founder file loads and differs from
  the original in only its 12 alleles.
- `diploid_founders_check.py` and `merge_diploid_rerun.py` analyzed earlier runs
  and write to `results/`.
- `spectrum.py` and `sustain.py` print a single log's mutations or its population
  by epoch. They were used on pilot runs.
- `smoke_dgx1.sh` made test runs to size the campaigns. They are not reported.

### Paths and host checks to change before a rerun

The Python scripts take the log folder as an argument.

- Most take `--log-dir` and `--out`. The defaults are `~/Work/behavioral-genetics-logs`
  and a folder under `results/`. Pass both.
- `mutation_direction.py` and `name_effect.py` require `--log-dir`.
  `mutation_direction.py` reads the files that match `--glob`
  (`h3-interpret-*.json` by default). `name_effect.py` reads every `h3-*.json`
  and `h12-*.json` in the folder, so give it `first-set/`.
- `h2b_analysis.py` takes `--logs` and `--first`. It also reads
  `founders/founders_B.json` and `founders/founders_B_check.json` from the
  repository.
- `replication_sameness.py` takes `--first` and `--rep`.
- `founder_sharing_check.py` and `breed_path_check.py` take two folders as
  arguments, the first set and `h3-all/`. `breed_path_check.py` also reads each
  run's `.stdout` file next to its log. The archives hold only the logs, so it
  cannot be rerun from them.
- `planned_tests.py` takes `--results`, whose default is `results/`.
  `replication_tests.py` and `cluster_intervals.py` require `--results`.
- `h3_analysis.py`, `h3_by_marker.py`, `h12_analysis.py`,
  `a2_danger_share.py`, and `h5_analysis.py` take `--seeds` (default 1 to 6).
  `known_answer.py` has seeds 1 to 6 in its code. `run_table.py` picks its seeds
  by `--set`. `h12_explore.py` reads `h12_runs.csv` from its `--out` folder, so
  give it the same `--out` as `h12_analysis.py`.
- `name_effect.py` and `h4_crosses_rerun.py` stop unless `BEAR_TREE` is set.
  Both wrappers also set `BEAR_FOUNDER_ALLELES` to `founders/founders_reviewed.json`.
  `founders_b_check.py` takes the tree as its first argument.
- `founder_counts.py` takes the BEAR tree, the two founder files, and the output
  file. `founder_misregulation.py` takes the tree, one founder file, and the
  output file.
- `run_facts.py` takes this repository, a folder, and the output file. It reads
  each log at `<folder>/<folder_on_dgx1>/<file>`, from the columns of
  `release/zenodo-v3-logs.tsv`. With the Zenodo archives, link `first-set/`,
  `replication/`, and `configuration-B/` in that folder as
  `behavioral-genetics-logs-final`, `behavioral-genetics-logs-rep`, and
  `behavioral-genetics-logs-h2b`.
- The wrappers set `HF_HUB_OFFLINE=1`, so the sentence encoder must already be
  in the Hugging Face cache.

The job wrappers were written for one host, and each needs edits.

- Fixed folders under `$HOME/Work`. These are the repository, the log folders
  (first set, replication, B, and the link folder for 30 seeds), the BEAR tree,
  and the Python environment. `final_analyses.sh` takes them from the
  environment instead (`RUNS`, `BEAR_TREE`, `PY`, `LOG_DIR`,
  `BEAR_FOUNDER_ALLELES`).
- A hostname check for `spark-94a7`. It is in `amendment5_job.sh`,
  `h4_rerun_job.sh`, `name_effect_r1_job.sh`, `name_effect_job.sh`,
  `h3_replication_analysis_job.sh`, `h2b_analysis_job.sh`,
  `h2b_run_table_job.sh`, `release_check_job.sh`, `untraced_job.sh`,
  `zenodo_v3_bundle_job.sh`, `h3_replication_job.sh`, `h2b_job.sh`, and
  `holm_h1_h4_job.sh`.
- A Slurm check. `h3_replication_analysis_job.sh`, `h2b_analysis_job.sh`,
  `h2b_run_table_job.sh`, `untraced_job.sh`, and `holm_h1_h4_job.sh` stop
  without `SLURM_JOB_ID` and require the plan's hash in the job's comment
  (`7042afe8`, `38978a5c` for `holm_h1_h4_job.sh`, or the hash in
  `scripts/h2b_plan.txt`, `scripts/h2b_rt_plan.txt`, or
  `scripts/untraced_plan.txt`).
- A check of the BEAR tree. `final_analyses.sh`, `h4_rerun_job.sh`,
  `name_effect_r1_job.sh`, `h3_replication_analysis_job.sh`, and
  `untraced_job.sh` require a git checkout at the tag `alife-final-runs`, and
  three of them require no local change. Public BEAR 0.6.1 has no such tag. With it, remove the check. Job 1714
  showed that the release gives the same outputs once `release_settings.py` sets
  its three options.
- Files from the drivers. `h3_replication_analysis_job.sh` requires
  `h3.block-a.txt` and `h3.block-b.txt` in the replication folder, and
  `h2b_analysis_job.sh` requires `h2b.job.txt` in B's folder, each reading
  "runs not sound: 0". These files are not in the archives.
- Checks on the repository. Several wrappers stop if `scripts/` or
  `results-final/` has uncommitted changes, or if their output folder already
  exists (`results-rep`, `results-all`, `results-h2b`, and `results-h2b/runs`,
  `results-check/founders`, `results-check/run-facts`, and
  `results-check/planning` for `untraced_job.sh`, and `results-final/holm_h1_h4`
  for `holm_h1_h4_job.sh`). These folders exist in this repository, so
  write to a new folder.
- Job 64 had no wrapper. Its one-line command is above.
- `release_check_job.sh` and `untraced_job.sh` also need the release candidate
  and its list of hashes at fixed paths, and `untraced_job.sh` checks the sha256
  of the two founder files. `h2b_known_answer.sh` and `founders_b_check.sh` call a
  Python at `$HOME/venvs/bear-sessions/bin/python`.
- The run drivers need a model server. `run_sim.sh` defaults its BEAR tree,
  Python, and log folder to `$HOME/Work`. `h3_production.sh` and
  `h12_production.sh` default `BASE_URL` to `http://localhost:8355/v1`.
  `h3_replication_job.sh` and `h2b_job.sh` fix `BASE_URL` to a server on the
  local network (`http://192.168.1.177:8000/v1`), read its container over ssh on
  `spark-3627`, and compare the Python packages with a saved list.
  `zenodo_v3_bundle.py` reads and writes under `~/Work`.

### Numbers read from a per-run file

Some numbers are in a per-run file but not in a summary, so a reader computes
them from the file. These are Table 10's Slope and Null columns, the raw slope
means in Section 5.3, the range of the
shadow's final share in Section 5.5, the counts of names in Section 5.6, the
1.3 points in Section 5.7, and the ratio for `freeze` in Section 6. The tables
above name the file and field for each.

## The release check

`scripts/release_check_job.sh` (Slurm job 1714) reran the three scripts behind
reported numbers that import the framework (`h4_crosses_rerun.py`,
`h5_analysis.py`, and `name_effect.py`), once at the development tag and once on
BEAR 0.6.1 with the three options above. The outputs are in
`results-check/tag/` and `results-check/release/`, and the comparison is in
`results-check/release_check.txt`. Every reported number is the same on both.
The only difference is four fields of `crosses.json` that record the release's
settings. `founders_b_check.py`, which gives B's founder physiology, ran at the
development tag only. Each of the 24 logs of configuration B records the same
physiology values.

`scripts/untraced_job.sh` (Slurm job 1931) ran `founder_counts.py` and
`founder_misregulation.py` in the same way, once at the development tag and
once on BEAR 0.6.1 with the three options. The outputs are in
`results-check/founders/` and `results-check/founders/release/`, and they have
the same values. The same job ran `run_facts.py` and reran `power.py`. Its log
is `results-check/untraced.txt`.
