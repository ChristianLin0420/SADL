# Frozen PushT decision audit

The experiment uses the [reset training artifacts](../cpa_reset/README.md) and the original [plan](../../docs/mh_peira/conditional/reset/next/PLAN.md). The [review](../../docs/mh_peira/conditional/reset/next/RESULTS.md) describes the decision and limitations.

## Reproduce on the research server

Run from the root of the staged SADL checkout on the original image. The wrapper sets one CUDA device before importing torch, one CPU thread per process and the original frozen environment. Data, official manifests, split files, LZ4 cache, seed 3072 configuration, three ordinary host trajectories and the other reset evaluation sidecars must exist. Check the sidecar exclusion set and compare the actual episode, frame and model assignments to roots.csv. The recorded setup uses /dev/shm/agent2_fb14/reset and its sibling choice. Use a fresh output location for any repeat. The driver can resume individual completed roots and latent files. A repeat on another GPU, kernel, or library build can differ after CEM elite selection.

~~~bash
export B=/dev/shm/agent2_fb14/choice
mkdir -p "$B"
g=experiments/cpa_choice/gpu.sh
for j in 0 1 2 3; do
  bash "$g" "$((j%2))" layers "$j" 4 >"$B/l$j.log" 2>&1 &
done
wait
bash "$g" 1 geometry >"$B/geo.log" 2>&1
for j in 0 1 2 3 4 5; do
  bash "$g" "$((j%2))" branch "$j" 6 4 >"$B/b$j.log" 2>&1 &
done
wait
for j in 0 1 2; do
  bash "$g" "$((j%2))" replay "$j" >"$B/check$j.log" 2>&1 &
  bash "$g" "$(((j+1)%2))" tap "$j" >"$B/tap$j.log" 2>&1 &
  bash "$g" "$(((j+1)%2))" parity "$j" >"$B/parity$j.log" 2>&1 &
  bash "$g" "$((j%2))" pusher "$j" >"$B/pusher$j.log" 2>&1 &
done
wait
for j in 0 1 2; do
  for k in 0 1 2; do
    bash "$g" "$(((j+k)%2))" fit "$j" "$k" >"$B/fit${j}_$k.log" 2>&1 &
  done
done
wait
for j in 0 1 2 3 4 5; do
  bash "$g" "$((j%2))" single "$j" >"$B/single$j.log" 2>&1 &
done
wait
mkdir -p "$B/reset"
cp "$B"/../reset/choice*.json "$B/reset/"
~~~

In the original execution, separate tmux workers streamed completed data between phases. The commands above add barriers to make failures easier to diagnose. Check the logs before advancing. Expected counts are 512 roots, 25 shared-queue interventions on conflicting pairs, 64 pusher controls, 27 checkpoint files, 48 tap batches, nine fitted output files, 33 state dictionaries, three parity and six single-worker CSVs. The shared-queue count depends on simulator outcomes.

## Local review

The raw directory includes input traces, fit predictions, model weights, decoder parameters, logs, GPU receipts and checksums. Set B to its absolute location. Set O to a new output directory. The analysis uses Python 3.12, NumPy 2.2.6, SciPy 1.16.0, pandas, Matplotlib and SCS 3.4.0. Commands run from this directory.

~~~bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$B" && shasum -a 256 -c SHA256SUMS)
for j in 0 1 2; do
  python evaluate.py "$j"
  python strata.py "$j"
done
python verify_bounds.py
python analyze.py
python checks.py
python attribution.py
python intervals.py
python plots.py
python physical_plot.py
~~~

The scope of the data is development. Group assignment uses floor(root / 6) mod 4 equal to 3 for held-out rows. Fits use only training outcomes, scales, transforms and endpoint targets. Diagnostic scripts have access to all outcomes. Noise is generated once per root per solve, shared across alternatives. The random numbers are part of this conditional experiment. No new independent training-population estimate follows from repeating deterministic replays.

The game output records both players, the error second moment and witness vectors. In verify_bounds.py, independent checks reconstruct trace feasibility, numerical PSD and both objective bounds. Each direct conic cross-check uses the first 32 constraints and a six-coordinate principal restriction in whitened space. The game loop uses 1,500 iterations at most. The reported upper bounds remain valid without convergence up to floating-point tolerance. A zero in min_rank is a sentinel for no strictly positive margin obtained by truncation.
