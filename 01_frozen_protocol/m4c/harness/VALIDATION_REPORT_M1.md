# V4.1-FRZ CORE IMPLEMENTATION VALIDATION

Status: PASSED

## Tests
pytest -q tests

Result:
14 passed in 0.33s

## Pilot
Command:
python -m experiments.core_scheduler_pilot --config configs/pilot_core.yaml --seed 42

Schedule:
assignment {0:0,1:2,2:2,3:2,4:0,5:2}
start {0:1,1:3,2:2,3:6,4:4,5:7}

Objectives:
F1=2.118
F2=7.6
F3=0.0
F4=8

Diagnostics:
carbon difference=0.0
energy difference=0.0

Reproducibility:
Second identical run matched schedule, objectives, archive, and epsilon box.
