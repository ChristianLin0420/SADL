# Cube lift proposal study reproduction

Start from the Cube environment and frozen checkpoints in the original [action-ranking study](../action_ranking/REPRODUCE.md). The planner compares continuation with SVReg, late H1 PEIRA with SVReg, and time-matched shuffled H1. It reads current and goal RGB. The shared supervision is the Cube and gripper position regression fitted to probe-fit episodes and the training-only demonstration library. All CUDA and MuJoCo EGL execution uses physical GPU 0.

```bash
source /root/envs/mh_peira_svreg/bin/activate
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/src:$PWD" INTACT_SKIP_UNUSED_PATCH_MEAN=1
python -m experiments.cube_lift.design inventory
python -m experiments.cube_lift.design verify_dataset
python -m experiments.cube_lift.router fit
python -m experiments.cube_lift.router library
python -m experiments.cube_lift.control val --keys 4300_L --pilot
python -m experiments.cube_lift.control val --keys {4300..4311}_L
python -m experiments.cube_lift.control val --keys 4300_L --replay-fallback
python -m experiments.cube_lift.verify_fallback val 4300_L
python -m experiments.cube_lift.coverage val --workers 8
python -m experiments.cube_lift.analyze val --decide
```

The confirmation command checks the development decision before opening any goals. Run the three frozen representations with the following commands. The original workload ran two workers split by parity of the checkpoint seed. [Queue](../../../experiments/cube_lift/queue.sh)

```bash
for method in L A C; do
    python -m experiments.cube_lift.control test --keys {4300..4311}_"$method" --modes base matched
done
python -m experiments.cube_lift.control test --keys 4300_L --replay-fallback
python -m experiments.cube_lift.verify_fallback test 4300_L
python -m experiments.cube_lift.repeat_baseline
python -m experiments.cube_lift.witnesses test
python -m experiments.cube_lift.coverage test --workers 8
python -m experiments.cube_lift.replay test --workers 2 --seeds 4300 4305 4311 --step 0 --direction lift --slots 0 20 40 60 80 100 120 140
python -m experiments.cube_lift.analyze test
python -m experiments.cube_lift.figures test
python -m experiments.cube_lift.report
```

The coverage checker answers whether any of the 1,280 scored trajectories hit at action 25. It may stop once it has a physical witness. A miss requires checking the whole bank. In development the complete trajectory replay used seed 4300, all three policies and lift slots 0, 5, 10, 15, 20, 25, 30, 35, 40 and 45. In confirmation the command above uses the fixed seed and slot subset. The full-trajectory audit includes the returned mean and replays each unique command through action 25. Terminal coverage used the entire planned 48-goal development and 40-goal confirmation audit populations, across all 12 checkpoints.

```bash
python -m experiments.cube_lift.cross_score --step 0
python -m experiments.cube_lift.cross_score --step 3
python -m experiments.cube_lift.analyze val
python -m experiments.cube_lift.figures val
pytest -q -m 'not gpu' tests/test_cube.py tests/test_final_gate.py tests/test_mh_peira_svreg.py
```

The four common-start mechanism slots are fixed at 0, 5, 10 and 15 for seed 4300. Cross-scoring uses a fixed stride of candidates in each round, the top-scored candidate in each round, and the mean. At the fourth solve the enhanced banks are generated from the same saved baseline state. Their scores describe that shared state and sample of actions. The normal closed-loop policies visit their own states. The bundle includes experiment code, summaries and figure data. Larger candidate and trace archives are under `runs/cube_lift` on the server.
