# Genes written in natural language: artifacts

**Provisional Patent Pending (filed April 15, 2026)** | Copyright (c) 2026 The Pennsylvania State University. All rights reserved.
Inventor: Scott N. Hwang

Licensed under the Open Core Ventures Source Available License (OCVSAL) v1.0. See [LICENSE](LICENSE). Production use requires a commercial agreement. For commercial licensing, contact the Penn State Office of Technology Transfer at ottinfo@psu.edu.

This repository holds the analysis scripts, founder genomes, per-run tables, and
run records for "Genes written in natural language: A readable genetic
architecture for artificial life" by Scott N. Hwang.

- The simulation logs of all 180 runs are on Zenodo, version 3 of
  https://doi.org/10.5281/zenodo.21151213.
- The simulator is the evolutionary ecosystem example in BEAR 0.6.2,
  https://github.com/snhwang/bear.
- The material of the first submission (July 2026) is kept under the tag
  `first-submission-2026-07`. An earlier set of runs, which the paper does not
  report, and its analyses are in this repository's history up to commit
  `4e83870`.

## Layout

| Folder | What it holds |
|---|---|
| `scripts/` | The analysis scripts (`*.py`) and the Slurm job wrappers (`*.sh`) that ran them |
| `founders/` | The founder genomes, the founder physiology computed from them, and the worded alleles crossed in H4b |
| `results-rerun/` | Every analysis of the 180 runs, one folder per analysis, with the jobs' logs in `jobs/` |
| `results-check/` | Two outputs of job 1931 that read only the founder files: the founder allele counts and the power estimate for configuration B |
| `planning/h2-configuration-B/` | The planning scripts for configuration B, with their inputs and outputs, written before its runs |
| `runs/manifest.jsonl` | One line per run, with its settings, host, commit, model server state, and the sha256 of its log |
| `release/zenodo-v3-logs.tsv` | The set, file name, size, and sha256 of each of the 180 logs |
| `run_records/` | One record per Slurm job, with its purpose, command, resources, and outcome |
| `sim-capture/` | The scripts that took Figure 2 and made the time-lapse in the Zenodo record |

Every file in `results-rerun/`, `results-check/`, and `run_records/` is a
byte-for-byte copy of the file the job wrote. The `.gitattributes` file keeps
line endings as they were.

## The runs

Each run is named `<campaign>-<cell>-s<seed>`.

| Set | Campaign | Cells | Seeds | Runs | Founders |
|---|---|---|---|---|---|
| H3 set | `h3` | `conserve-pred`, `conserve-nopred`, `interpret-pred`, `interpret-nopred` | 1 to 30 | 120 | `founders_reviewed.json` |
| H1 set | `h12` | `std-hap`, `std-dip` | 1 to 18 | 36 | `founders_reviewed.json` |
| Configuration B | `h12` | `std-hap`, `fixed-hap` | 31 to 42 | 24 | `founders_B.json` |

The founder files, as the runs read them, have these sha256 values.

- `founders/founders_reviewed.json`: `5cf25718c8ac5dbc16a64c4842da34b474a884faecfee47e9d3ca83d70347edc`
- `founders/founders_B.json`: `e91ba2432df3be7abeb625f0ea31681394c5193ce5d94cef8ba4eaf8b854997f`

All 180 runs ran from 13 to 15 December 2026 on one NVIDIA DGX Spark, from
BEAR 0.6.2 (commit `d0b6fd5`, with a clean tree). They ran against one
inference server on a second DGX Spark, with one model, revision, and sampling.
The server did not restart during any run.

### The command for each cell

From the root of a BEAR 0.6.2 checkout, with the founder file copied in, a run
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
  --predator-situation current --names-in-match off \
  --assay-health reset --retrieval current \
  --output h12-std-hap-s1.json
```

The last four options are the defaults of BEAR 0.6.2. The runs passed them
explicitly. The other cells change only these settings.

| Cell | Change |
|---|---|
| `h12-std-dip` | `--ploidy diploid_dominant` |
| `h3-conserve-pred` | `--lock-epoch predator_bloom`, and no `--ploidy` (haploid is the default) |
| `h3-conserve-nopred` | as `h3-conserve-pred`, with `--sim-param predator_interval=1e9` |
| `h3-interpret-pred` | as `h3-conserve-pred`, with `BEAR_MARKER_MODE=interpret` and `BEAR_MARKER_INTERPRETER=llm` |
| `h3-interpret-nopred` | as `h3-interpret-pred`, with `--sim-param predator_interval=1e9` |
| Configuration B, `h12-std-hap` | `BEAR_FOUNDER_ALLELES=founders_B.json`, seeds 31 to 42 |
| Configuration B, `h12-fixed-hap` | as B's `h12-std-hap`, with `BEAR_EXPRESSION=fixed` |

Each run's exact arguments and environment are in its line of
`runs/manifest.jsonl`. The paper's Methods name the model and how it was
served. The address in the manifest is a private network address of the server
the runs used, so give your own.

The runs were made by `scripts/rerun_job.sh`, one Slurm job per campaign: job
2060 (`h12`), jobs 2061 and 2062 (`h3`, in two halves), and job 2063
(configuration B). Jobs 2040 and 2059 made and checked short smoke runs
first. Their logs are in `results-rerun/jobs/`.

Runs with the same founders diverge, because the timing of births depends on
how fast the language model answers. A rerun reproduces the design and its
distributions, not the logs tick for tick. The analyses read the logs, so every
reported number can be recomputed exactly from the archived logs.

## Rerunning the analyses

1. Download the three archives from Zenodo and unpack them. They give the
   folders `h3-set/`, `h1-set/`, and `configuration-B/`.
2. Check them with `sha256sum -c SHA256SUMS-logs` from that folder.
3. Install Python 3.12 with NumPy and SciPy. The scripts that import the
   framework (listed below) also need a BEAR 0.6.2 checkout and the sentence
   encoder `BAAI/bge-base-en-v1.5`.
4. Run the steps below from the root of this repository, with `L` set to the
   folder that holds the three unpacked folders and `OUT` to a new folder.

`scripts/rerun_analyses.sh` is the job that ran these steps (job 2079). It
reads the logs from their folders on the host that ran them (`h12/`, `h3/`,
and `h2b/`), which are `h1-set/`, `h3-set/`, and `configuration-B/` here.

```bash
H1=$(seq -s ' ' 1 18); H3=$(seq -s ' ' 1 30)
export BEAR_TREE=<a BEAR 0.6.2 checkout>
export BEAR_FOUNDER_ALLELES=founders/founders_reviewed.json
python scripts/h12_analysis.py --log-dir $L/h1-set --seeds $H1 --arms std-hap std-dip --h1b raw --out $OUT/h12
python scripts/h12_explore.py --log-dir $L/h1-set --out $OUT/h12
python scripts/a2_danger_share.py --log-dir $L/h1-set --seeds $H1 --arms std-hap --out $OUT/h12
python scripts/h3_analysis.py --log-dir $L/h3-set --seeds $H3 --out $OUT/h3
python scripts/h3_by_marker.py --log-dir $L/h3-set --seeds $H3 --out $OUT/h3
PYTHONPATH=$BEAR_TREE python scripts/h5_analysis.py --log-dir $L/h3-set --seeds $H3 --h3-only --out $OUT/h5
python scripts/mutation_direction.py --log-dir $L/h3-set --out $OUT/mutation_direction
# known_answer.py reads the H1 and H3 sets from one folder of links
mkdir -p $L/h1-h3 && ln -s $L/h1-set/*.json $L/h3-set/*.json $L/h1-h3/
python scripts/known_answer.py --log-dir $L/h1-h3 --h3-seeds $H3 --h12-seeds $H1 --h12-arms std-hap std-dip --out $OUT/known_answer
python scripts/h2b_analysis.py --rerun --first $L/h1-set --logs $L/configuration-B --seeds 31-42 --out $OUT/h2b
python scripts/h4_crosses_062.py --out $OUT/h4
python scripts/cluster_intervals.py --self-test
python scripts/cluster_intervals.py --results $OUT --without-name-effect --out $OUT/cluster_intervals
python scripts/rerun_tests.py --results $OUT --out $OUT/tests
python scripts/seed_paired_tests.py --results $OUT --out $OUT/tests
python scripts/run_table.py --set rerun-h12 --log-dir $L/h1-set --out $OUT/runs/h12
python scripts/run_table.py --set rerun-h3 --log-dir $L/h3-set --out $OUT/runs/h3
python scripts/run_table.py --set b --log-dir $L/configuration-B --out $OUT/runs/b
python scripts/founder_misregulation.py $BEAR_TREE founders/founders_reviewed.json $OUT/founders/founder_misregulation.json --rerun
python scripts/founder_drawn.py $BEAR_TREE founders/founders_reviewed.json founders/founders_B.json \
  $OUT/founders/founder_misregulation.json $OUT/founders/founder_drawn.json
python scripts/allele_examples.py --log-dir $L/h3-set --founders founders/founders_reviewed.json \
  --misregulation $OUT/founders/founder_misregulation.json --worded founders/h4_worded_alleles.json \
  --crosses $OUT/h4/crosses.json --out $OUT/examples/allele_examples.json
```

`h5_analysis.py` embeds text on the CPU. `h4_crosses_062.py` and
`founder_misregulation.py` load the sentence encoder and the simulator's code
from `BEAR_TREE`. No analysis calls a language model.

`run_facts.py` checks each log against its manifest line by sha256. It reads
each log at `<folder>/<folder_on_dgx1>/<file>`, from the columns of
`results-rerun/run-facts/rerun-logs.tsv`. To run it on the archives, link
`h1-set/`, `h3-set/`, and `configuration-B/` in `$L` as
`behavioral-genetics-logs-rerun/h12`, `behavioral-genetics-logs-rerun/h3`, and
`behavioral-genetics-logs-rerun/h2b`, then run the following.

```bash
python scripts/run_facts.py . $L $OUT/run-facts/run_facts.json \
  --list results-rerun/run-facts/rerun-logs.tsv --manifest runs/manifest.jsonl \
  --sets h1-h1b=36 h3=120 configuration-B=24
```

The job wrappers (`rerun_job.sh`, `rerun_analyses.sh`, and
`live_viewer_rerun_job.sh`) were written for one host. They check the host
name (`spark-94a7`), the Slurm job and the plan's hash in its comment, the BEAR
tree's tag and commit, the founder file's sha256, and the Python packages, and
they use fixed folders under `$HOME/Work`. Each needs edits elsewhere.

## What makes each result

This section maps the numbers in the paper's results to the script that
computes them, the job that ran it, and the file that holds the value. Section,
table, and figure numbers are the manuscript's. Job numbers are Slurm jobs on
the host that ran every run and analysis. Unless a row says otherwise, the
script is one step of job 2079 (`rerun_analyses.sh`), and its input is the set
the row names.

### Section 3.5, Mutation, and Table 3

| Result | Script and job | Output |
|---|---|---|
| Table 3, the alleles as logged: a conserve mutant whose `[!rally]` scores 0.74 in the founder and 0.5975 in the mutant, an interpret mutant that lost `[!on(danger)]`, and the worded pair that switched | `allele_examples.py`, job 2281 | `results-rerun/examples/allele_examples.json` (`A_conserve`, `B_interpret`, and `C_worded_pair`). Each case is the first in the logs to meet a rule fixed before the logs were read, given in the script's docstring. |

### Section 4.3, Loci and founders

| Result | Script and job | Output |
|---|---|---|
| Configuration B's fixed physiology is the same in both arms of B, though not the same as that of the original founder genome | `founders_b_check.py`, outside Slurm, and `h2b_analysis.py` | `founders/founders_B_check.json` (`physiology`, field `B_minus_A`), and `results-rerun/h2b/h2b_sameness.json` (`physiology`), which compares the logs of the two arms |
| Founder alleles that can act, 43 and 50 of the 77 that founders draw, and Table 8 | `founder_drawn.py`, job 2271 | `results-rerun/founders/founder_drawn.json` (`original` and `B`, fields `drawn`, `can_act`, and `by_locus`). The script takes the 77 from the code that draws founders, which at each of nine loci draws the allele of one of the eight gene-bank archetypes and at mating one of the five mating alleles. An allele can act if its text, as the runs build it, carries a marker other than `mood`, `effect`, `thought`, and `on`. The gait locus (`movement_style`) is left out. |

### Section 5.1, Runs and analysis, and Table 9

| Result | Script and job | Output |
|---|---|---|
| Table 9, generations, births, and causes of death, and the caption's fights (2 to 4%) and mean population (46 to 49) | `run_table.py` | `results-rerun/runs/h3/run_table.json`, `runs/h12/run_table.json`, and `runs/b/run_table.json` (`generations`, `births`, `death_share`, `mean_population`) |
| Every run reached its last tick with no breeding lost to a model failure and no birth lost at the population ceiling, and all 180 ran on one machine, against one server, with one model and one sampling | `run_facts.py` | `results-rerun/run-facts/run_facts.json` (`checks`, each true, and `values`) |
| Haploid runs of one seed share their founder genotypes, and the diploid arm draws its founders from the same pool | the simulator's founder draw, checked by `rerun_smoke_check.py` in job 2059 | The simulator draws a run's founders from a random stream seeded with `founders-<seed>`, so the draw depends only on the seed, the founder file, and the ploidy. Job 2059 rebuilt offline the 30 founders that each smoke run's seed draws and found every founder genome seen in the run among them (`results-rerun/jobs/smoke/smoke_check_rev1.txt`, lines `founders:`). |
| The 24 tests with a prediction, their $p$ values adjusted by Holm's method as one family, and their readings | `rerun_tests.py` | `results-rerun/tests/rerun_tests.json` (`tests`, fields `estimate`, `ci95`, `p`, `p_holm`, `reading`), also `rerun_tests.csv` |
| No supported test changes sign when any one seed is left out | `rerun_tests.py` | `rerun_tests.json` (`tests`, fields `leave_one_seed_out`, `sign_flips_without_seed`, `fragile`) |
| Pairing by seed the arms that share founders changes no reading, and the largest adjusted $p$ of the 21 supported tests with a predicted sign rises from 0.002 to 0.004 | `seed_paired_tests.py`, job 2258 | `results-rerun/tests/seed_paired_tests.json` (`readings_changed`, `largest_adjusted_p_of_supported_directional`, and per test `p_holm` and `p_holm_with_welch`), also `seed_paired_tests.csv` |

### Section 5.2, Consistency with population genetics, and Table 10

| Result | Script and job | Output |
|---|---|---|
| Hardy-Weinberg $F$ for founders and born, by text and by marker set, in the 18 diploid runs | `known_answer.py` | `results-rerun/known_answer/known_answer_summary.json` (`hardy_weinberg (h12-std-dip)`, fields `*_id_F_*` for text and `*_markers_F_*` for marker sets) |
| $N_e$ of the shadow in the haploid runs, 52 [49, 55], interval across seeds | `cluster_intervals.py`, job 2232 | `results-rerun/cluster_intervals/cluster_intervals.json` (first item, `by_seed`), also `cluster_intervals.csv`. One run (`h3-conserve-nopred-s19`) has an undefined effective size and is left out (`dropped_undefined`). The `where` field quotes the earlier text. |
| $N_e$ of the shadow in the diploid runs, 41 [36, 47], and the census | `known_answer.py` | `known_answer_summary.json` (`drift (conserve, shadow)`, `diploid`, fields `Ne_uncorrected` and `census`) |
| Breeder's equation, realized $h^2$, parent-offspring slopes, and shortfalls | `known_answer.py` | `known_answer_summary.json` (`breeders`, cells `h3-conserve-pred`, `h12-std-hap`, and `h3-conserve-nopred`) |
| Price equation, selection and transmission terms | `known_answer.py` | `known_answer_summary.json` (`price`, fields such as `real_rally_selection` and `shadow_on_danger_transmission`) |

### Section 5.3, H1 and H1b, and Table 11

| Result | Script and job | Output |
|---|---|---|
| Genotype, +0.57 [+0.56, +0.58] | `h12_analysis.py` and `rerun_tests.py` | `results-rerun/h12/h12_summary.json` (`H1 genotype (std-hap)`), and `p_holm` of `H1 genotype` in `rerun_tests.json` |
| Table 11, heritability, interval, and adjusted $p$ | `h12_analysis.py` and `rerun_tests.py` | `h12_summary.json` (`H1 behavior (std-hap)` and `H1 common garden (std-hap)`), and `p_holm` of `H1 behavior <marker>` and `H1 common garden <marker>` in `rerun_tests.json` |
| Table 11, Slope and Null columns | `h12_analysis.py` | per run in `results-rerun/h12/h12_runs.csv` (`*_slope`, `*_null`), as the mean of the 18 `std-hap` runs |
| H1b, haploid minus diploid, raw slopes, and their adjusted $p$ | `h12_analysis.py` and `rerun_tests.py` | `h12_summary.json` (`H1b (std-hap minus std-dip)`), and `p_holm` of `H1b <measure> <marker>` in `rerun_tests.json` |
| Raw slope means and nulls of each arm | `h12_analysis.py` | per run in `h12_runs.csv` (arms `std-hap` and `std-dip`) |

### Section 5.4, H2

| Result | Script and job | Output |
|---|---|---|
| H1 set, haploid arm, the predator-defense gene's share of danger decisions (99.5%), and the creatures decided by more than one locus (0.8% in danger, 21% in the general check, none in the others) | `a2_danger_share.py`, `h12_explore.py`, and `rerun_tests.py` | `rerun_tests.json` (`A2 (std-hap, descriptive)`). Per run in `results-rerun/h12/a2_danger_share.json` and `h12_explore.json` (`loci per check`). |
| Configuration B, creatures decided by more than one locus and the predator-defense share, in each arm | `h2b_analysis.py` | `results-rerun/h2b/h2b_summary.json` (`A2`, arms `std-hap` and `fixed-hap`, fields `multi` and `predator_defense_share`) |
| Configuration B, the within-creature share in each arm, the difference and its interval, and the leave-one-seed-out range | `h2b_analysis.py` | `h2b_summary.json` (`tests`, `H2 within a creature`, fields `cells`, `estimate`, `ci95`, `leave_one_seed_out_estimates`), and `p_holm` of `H2 within a creature` in `rerun_tests.json` |
| Configuration B, the epoch effect in each arm and its difference | `h2b_analysis.py` | `h2b_summary.json` (`descriptions`, `H2 epoch effect`) |
| Danger and hunger make about a third of all decisions, and B would raise $V$ by at most 0.014 | `power.py`, before B's runs, and again in job 1931 | `planning/h2-configuration-B/out/power_B6.json` (`first_set.decisions_std` and `epoch_v.delta_sum`). Job 1931's rerun, `results-check/planning/power_B6.json`, has the same values. These read the founder files and the planning inputs, not the 180 runs. |

### Section 5.5, H3

| Result | Script and job | Output |
|---|---|---|
| Change in each marker's slope with the predator, under each rule, and the adjusted $p$ | `h3_by_marker.py` and `rerun_tests.py` | `results-rerun/h3/h3_by_marker_summary.json` (`predation effect`), and `p_holm` of `H3 <marker> <rule>` in `rerun_tests.json`. `freeze` is in `outside_the_family`. |
| The same, paired by seed | `seed_paired_tests.py`, job 2258 | `seed_paired_tests.json` (`tests` and `outside_the_family`) |
| Victims minus other deaths, for `rally`, `flee`, `freeze`, and no defense marker | `h3_analysis.py` | `results-rerun/h3/h3_summary.json` (`secondary, victims minus other deaths`) |
| Pooled over the three defenses, no effect of the predator. The share stays at 1 under conserve, and the predator changes its slope by $-0.013$ [$-0.050$, $+0.023$] under interpret, real minus shadow | `h3_analysis.py` | `results-rerun/h3/h3_summary.json` (`cells, real minus shadow slope`, and `model`, field `predation within interpret`) |

In the 180 runs, the four tests of `h3_by_marker.py` (flee and rally under each
rule) are the tests of H3, written into the rerun plan before the runs. The
script's docstring and the `exploratory` field of its output describe the
earlier runs, for which the per-marker measure was added after their results.
`h3_analysis.py` calls its pooled model "the H3 test", as it was for those
earlier runs. Both scripts are kept as job 2079 ran them.

### Section 5.6, H4

| Result | Script and job | Output |
|---|---|---|
| H4a, F2 genotypes (1:2:1) and phenotypes (3:1) in each predator situation | `h4_crosses_062.py` and `rerun_tests.py` | `results-rerun/h4/crosses.json` (`crosses`, `dominant`), and `p_holm` of `H4a 3:1 predator_near` and `H4a 3:1 predator_far` in `rerun_tests.json` |
| The tied cross, with all 90 heterozygotes rallying in both situations | `h4_crosses_062.py` | `crosses.json` (`crosses`, `tied`) |
| The ten pairs of the founder file in both orders, five of them with its generic allele, which no founder draws, none switching with the situation (0 of 10) | `h4_crosses_062.py` | `crosses.json` (`founder_pairs`, fields `situational_both_orders`, `situational_ci95`, `order_dependent`, and `pairs`) |
| The ten worded pairs, 2 of 10 switching with the situation | `h4_crosses_062.py` | `crosses.json` (`worded_pairs`, fields `situational`, `situational_ci95`, `rows`, and `summary`). The worded alleles are in `founders/h4_worded_alleles.json`. |

### Section 5.7, H5, and Table 12

| Result | Script and job | Output |
|---|---|---|
| Table 12, every cell | `h5_analysis.py` | `results-rerun/h5/h5_summary.json` (`conserve` and `interpret`, fields `*_action_changed`, `*_condition_changed`, `*_left_no_action`, `*_misregulated_action`, and `*_misregulated_condition`) |
| Mutations per genome in a run, 211 to 314 in the real genome and 183 to 311 in the shadow | `h5_analysis.py` | per run in `results-rerun/h5/h5_runs.csv` |
| 62% [61, 63] of action-marker placements misregulated under conserve, interval across seeds | `cluster_intervals.py`, job 2232 | `cluster_intervals.json` (second item, `by_seed`) |
| The founders' 28% and 2%, and 30% and 3% for the 77 alleles the founders draw | `founder_misregulation.py`, job 2245, and `founder_drawn.py`, job 2271 | `results-rerun/founders/founder_misregulation.json` (`summary`, `action` and `condition`, field `share_misregulated`, 17 of 60 and 1 of 43) for all 86 alleles, and `results-rerun/founders/founder_drawn.json` (`misregulation`, `action` and `condition`, field `share_misregulated`, 16 of 54 and 1 of 39) for the 77 |
| `on(danger)` falls by 9.5 points [8.4, 10.5] in the shadow under interpret | `cluster_intervals.py`, job 2232 | `cluster_intervals.json` (third item, `by_seed`) |
| `on(breeding)`, `on(hunger)`, and `on(weather)` fall by 5.5, 4.2, and 2.7 points, and `freeze` rises by 6.4 | `h5_analysis.py` | `h5_summary.json` (`interpret`, `shadow_marker_change`) |
| Share of mutations that remove each condition (86, 88, 74, and 51%), by the form of the condition (77 against 75%), and `freeze` gained in 15% against 6% for `flee` | `mutation_direction.py` | `results-rerun/mutation_direction/mutation_direction_summary.json` (`shadow`, fields `d1_rate`, `d2_rate`, `d2_founder_minus_other`, `d3_rate`, and `d3_freeze_minus`) |
| Selection on mutants, real minus shadow, for mutants that lost, gained, and kept action markers, and the change in distance | `h5_analysis.py` and `rerun_tests.py` | `p_holm`, `estimate`, and `ci95` of `A5 lost`, `A5 gained`, `A5 kept`, and `A5 distance` in `rerun_tests.json`. Per run in `h5_runs.csv`. |
| Under conserve, 1.13 times as many distinct texts per locus as the founders (1.17 in the shadow), and a mean pairwise distance lower by 0.026 (0.014 in the shadow) | `h5_analysis.py` | `h5_summary.json` (`conserve`, fields `*_distinct_ratio` and `*_distance_change`) |

The `where` field of each item in `cluster_intervals.json` quotes the text that
the interval replaced. The paper gives the interval across seeds (`by_seed`).

### Section 6, Discussion

| Result | Script and job | Output |
|---|---|---|
| A creature changed its usual behavior in a check between epochs in about one case in twenty | as H2 in configuration B | `h2b_summary.json` (`tests`, `H2 within a creature`, `cells`) |
| About 40% of mutations under interpret left the action markers as they were | `h5_analysis.py` | one minus `interpret`, `real_action_changed` in `h5_summary.json` |
| Mutations added `freeze` about two and a half times as often as `flee` | `mutation_direction.py` | `d3_rate` in `mutation_direction_summary.json` |

### Figures

Figure 1 is a diagram drawn by TikZ code in the manuscript source. It shows no
data, and no script makes it. The paper has no figure of data.

Figure 2 is a still of the simulator's viewer during a live run of the reported
setup on a new seed (43). It is not one of the 180 runs. The run was job 2248,
on the host that ran the reported runs, with BEAR 0.6.2 and the reported model
build. `scripts/live_viewer_rerun_job.sh` is its job script. It runs the
stored command of `h3-conserve-pred-s1` from `runs/manifest.jsonl` with seed 43
and no tick limit, after the checks of the code, founders, packages, and model
server that the reported runs had. `results-rerun/live-viewer/` holds the run's
arguments, the model server's state, and a summary of the job (jobs 2246 and
2248, of which only 2248's stills were used).

`sim-capture/capture3.py` took a still about every five seconds at four times
the pixel density, keeping at most six bubbles that do not overlap.
`sim-capture/crop.py` cut Figure 2 from the still of 21:57:04 EST. Both need
Pillow, and `capture3.py` also needs Playwright with Chrome.
`sim-capture/make_timelapse.sh` made the time-lapse in the Zenodo record from
the same stills with ffmpeg.

### Scripts that import the framework

These need a BEAR 0.6.2 source tree and the sentence encoder
`BAAI/bge-base-en-v1.5`.

- `h5_analysis.py` imports only `bear.retriever.Embedder`, to embed text on the
  CPU. Put the BEAR tree on `PYTHONPATH`.
- `h4_crosses_062.py` imports the simulator's `brain` and `gene_engine` and
  loads its `analysis/crosses.py`. It reads `BEAR_TREE` and
  `BEAR_FOUNDER_ALLELES` from the environment.
- `founder_misregulation.py` imports the simulator's `brain` and `gene_engine`,
  builds each founder's text as the runs did, and places the founders' markers
  with the encoder, on the CPU.
- `founder_drawn.py` imports the simulator's `brain` and `gene_engine` and
  applies the rerun settings from `release_settings.py`. It reads the encoder's
  scores from the output of `founder_misregulation.py` and loads no model.
- `founder_counts.py` and `founders_b_check.py` import the simulator's code. Job
  1931 ran `founder_counts.py` on the development tag `alife-final-runs`
  (commit `73bb685`). It was not run again on 0.6.2, since the founder files did
  not change and the count reads only their action markers.
- The run drivers (`rerun_job.sh` and `run_sim.sh`) run the simulator and need
  the language model server.

The other analysis scripts in the job above use only the Python standard
library, NumPy, and SciPy. `scripts/` also holds the scripts of the earlier
runs, which no reported number comes from.
