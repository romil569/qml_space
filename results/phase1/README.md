# Phase 1: checking the original demo

Scripts and raw output from the first review, before any fix. They ran against the original code, so check out commit
`13797b2` to repeat them. They show why the first scores meant nothing: the sample data holds no real close approach
(the nearest pair is about 50 km apart) and its labels follow random GPS noise.

- `sim.py`, `harness.py`: a fast simulator checked against PennyLane, then ten seeds of every model (`out0.json` to `out9.json`)
- `probe.py`, `probe.txt`: checks on gradients, the kernel and the labels
- `quick_run_*.txt`: logs of the original quick mode
