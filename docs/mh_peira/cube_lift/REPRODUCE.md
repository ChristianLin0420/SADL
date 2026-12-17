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

For closed-loop evaluation after a passing development decision, pass the frozen A, L and C checkpoints to `control test`. The confirmation command checks the decision before opening any goals. The original worker split, fallback replay and subsequent analysis are in [queue.sh](../../../experiments/cube_lift/queue.sh). Full simulation of the saved banks uses `python -m experiments.cube_lift.replay val --workers 8` and supports audit subsets by seed, mode, direction, step and goal slot. The coverage checker answers whether any of the 1,280 scored trajectories hit at action 25. It may stop once it has a physical witness. On a miss it must check the whole bank. The full physics audit includes the final elite mean and simulates each unique command for all 25 steps.

```bash
python -m experiments.cube_lift.cross_score --step 0
python -m experiments.cube_lift.cross_score --step 3
python -m experiments.cube_lift.analyze val
python -m experiments.cube_lift.figures val
pytest -q -m 'not gpu' tests/test_cube.py tests/test_final_gate.py tests/test_mh_peira_svreg.py
```

The four common-start mechanism slots are fixed at 0, 5, 10 and 15 for seed 4300. Cross-scoring uses a fixed stride of candidates in each round, the top-scored candidate in each round, and the mean. At the fourth solve the enhanced banks are generated from the same saved baseline state. Their scores describe that shared state and sample of actions. The normal closed-loop policies visit their own states. The bundle includes experiment code, summaries and figure data. Larger candidate and trace archives are under `runs/cube_lift` on the server.
