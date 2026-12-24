# PushT conditional response experiment

[Study report](../../docs/mh_peira/conditional/reset/response/RESULTS.md) · [Decision rule](PROTOCOL.md) · [Parent experiment](../cpa_choice/README.md)

## Inputs

Use the SADL research branch based on b3e3e37. This extension reuses the existing [reset](../cpa_reset/README.md) models, simulator, episode manifests, sidecars, data and [choice](../cpa_choice/README.md) probes. Preserve the original evaluation sidecars because they define the exclusion list in data.inventory. Check the selected episodes and frames against natural.csv before comparing results. The earlier training and data downloads are separate prerequisites. No encoder training occurs here.

The original server wrapper sets the working directory, environment, temporary and data paths. Change those paths together for a new host. Use a fresh response directory for a new run. Existing n, p, f and feature shards are reused by ID. Copy the results off shared memory before shutting down. Worker counts on natural trajectories must be multiples of three to retain the original host assignment. Use the listed counts for the pair generator.

## Reproduce the GPU stages

Run with Bash from the staged project root. These commands provide the same task arguments with explicit barriers for easier failure detection. Collection, feature extraction and continuation actually overlapped where inputs were available. Pair generation and cost accounting are CPU tasks. Each GPU worker has one visible GPU. Hardware, CUDA and batching can change CEM tie breaking.

~~~bash
set -euo pipefail
g=experiments/cpa_response/gpu.sh
out=/dev/shm/agent2_fb14/response
mkdir -p "$out"
run_group() {
  local task=$1 count=$2 offset=$3 j pid
  shift 3
  local pids=()
  for ((j=0;j<count;j++)); do
    bash "$g" "$(((j+offset)%2))" "$task" "$j" "$@" >"$out/$task$j.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}
run_group data 6 0 6
run_group pairs 6 0 6
run_group finish 6 0 6
run_group features 3 0
run_group dynamics 3 1
run_group train 3 1
j=0
pids=()
for m in host B C D E G; do
  bash "$g" "$((j%2))" select_value "$m" >"$out/value$m.log" 2>&1 &
  pids+=("$!")
  j=$((j+1))
done
for pid in "${pids[@]}"; do wait "$pid"; done
run_group audit 6 0
bash "$g" 1 cost
run_group repeat 6 0
mkdir -p "$out/reset"
cp "$out"/../reset/response*.json "$out/reset/"
~~~

The audit and repeat scripts reuse the original fixed first actions. Repeat draw zero uses the original continuation noise at batch size one. Draws one to three vary that noise. Repeated methods share simulated results when commands match.

## Rebuild the review

Use Python with NumPy, Matplotlib, SciPy and pandas. Point B at the raw response directory. Its sibling choice must contain decoder9501_100.npz through decoder9503_100.npz. The reset directory nested inside the local raw copy holds the GPU receipts. For the archived original files, run both checksum checks from B. On macOS use shasum -a 256 -c SHA256SUMS and shasum -a 256 -c AUDIT.SHA256.

~~~bash
export B="$PWD/../CPA-review/Feedback/response"
export O="$PWD/docs/mh_peira/conditional/reset/response"
cd experiments/cpa_response
python results.py
python verify.py
python figures.py
python attribution.py
python probe.py
~~~

Results and verification use frozen choices. Attribution and probe are post hoc read-only analyses. The latter fits ridge probes to physical differences on the 480 training starts. It never modifies a model, threshold or evaluation decision. In effects tables the horizon column counts five-step blocks. In attribution and probe tables steps are simulator steps. A hit of zero means no success by the stated horizon. Per-start labels and paired decision tables include repeated choices and must be clustered by start.
