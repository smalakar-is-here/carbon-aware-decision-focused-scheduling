# CarbonLGMH M4D Plus Handoff

Purpose: construct and validate the M4D moderator-experiment harness for H3/H4.

Frozen M4C baseline:
- 15 scenario blocks = 5 workflow families x 3 carbon regions
- 30 replications per block, seeds 42..71
- perfect-information RQ3 condition: c_hat = c
- CarbonLGMH search budget: population 30, iterations 33, decoder evaluations 1020
- M4C campaign has already been run; these files are read-only evidence/baseline artifacts.

M4D target:
- H3 deadline-tightness moderator
- H4 carbon-intensity-variance moderator
- Do not retune M4C search budget from outcomes.
- Do not overwrite M4C results.
- Build harness first; run small validation only before any full moderator campaign.

The frozen statistical design treats scenario block as the experimental unit; repeated seeds are repeated measurements within block.
