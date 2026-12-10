# Screenshots of a live run

Scott N. Hwang took these screenshots of the simulator's viewer on 10 December
2026, during live runs made to record the viewer. Each run was a Slurm job on
the host of the reported runs (an NVIDIA DGX Spark). It used the stored command
of `h3-conserve-pred-s1`, with seed 43 and no tick limit, and the reported
model build for mutation. The job script is `scripts/live_viewer_job.sh`. These
runs are not among the 162 reported runs. The recording in the Zenodo record
comes from job 1959, before the Restart button was pressed.

The screenshots are cropped to the page, without the browser's tab bar and
toolbar. Nothing else is changed.

| File | Job | What it shows |
|---|---|---|
| `2026-12-10_004118_job1958_predator-bloom.png` | 1958 | The reported setup, in a storm, at tick 997 |
| `2026-12-10_004525_job1958_after-restart-button.png` | 1958 | After the viewer's Restart button |
| `2026-12-10_005148_job1959_after-restart-button.png` | 1959 | After the viewer's Restart button |
| `2026-12-10_005205_job1959_after-restart-button.png` | 1959 | After the viewer's Restart button |
| `2026-12-10_005221_job1959_after-restart-button.png` | 1959 | After the viewer's Restart button |
| `2026-12-10_005238_job1959_after-restart-button.png` | 1959 | After the viewer's Restart button |

The viewer's Restart button does not restart the run as it was started. It
clears the world and makes new founders, but it sets the epoch to the first
one (abundance) instead of the locked predator bloom, and it does not reset
the random seed or the logs. So the screenshots taken after it show the
abundance epoch, and they do not show the reported setup.
