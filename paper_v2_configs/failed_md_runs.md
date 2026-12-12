# Audited failed MD runs

[failed_md_runs.csv](failed_md_runs.csv) registers six hydrogen runs (five
TorchSim, one ASE) that reached their requested final step but produced
physically invalid trajectories. These entries override completed timing records in the shared `md_success.py` check.
Each entry applies only to its exact source, system directory, and raw model name.

| Model | Source mode | System | Failure evidence |
| --- | --- | --- | --- |
| MACE-MH-OMAT | Eager | Hydrogen | Peak temperature 2.70 × 10⁸ K |
| MACE-MPA-0 | Eager | Hydrogen | Peak temperature 6.42 × 10⁸ K |
| GRACE-MP | Accelerated | Hydrogen | Peak temperature 2.08 × 10¹⁹ K |
| MACE-MH-OMAT-compile | Accelerated | Hydrogen | Peak temperature 1.50 × 10⁹ K |
| MACE-MPA-0-compile | Accelerated | Hydrogen | Peak temperature 2.44 × 10⁶ K |
| MACE-MPA-0 (ASE) | ASE eager | Hydrogen | Peak temperature 1.40 × 10⁷ K |

The audit examined every saved position and velocity frame, logged temperatures,
kinetic and potential energies, and cells for 424 completed noncrystal TorchSim
runs: 204 eager and 220 accelerated. Molecular crystals were excluded by default.
All registered runs reached their requested final step.

A matching ASE audit (2026-12-10) examined every saved position, velocity, and
cell frame of the 240 completed noncrystal ASE runs: 108 ASE eager
(`mlip-trajs-ase`) and 132 ASE accelerated. ASE trajectories store velocities in
Å/ps and have no logged temperatures; the same temperature formula reproduces
their target temperatures. Only ASE eager MACE-MPA-0 on hydrogen failed. It
exceeded ten times the target from step 85, stayed above that for 95% of the run,
and ended at 3.7 × 10⁵ K. No other ASE run had non-finite state values or a peak
above 2.4 times its target temperature.

Hydrogen's target temperature is 1050 K. Peak temperatures and the first step
exceeding ten times the target were computed from the saved velocities using
`T = sum(m_i * v_i²) / (3 * (N - 1) * k_B)`, which agrees with the simulator's
logged temperatures. This also checks steps between temperature log entries.
All six hydrogen runs remained severely overheated through the final saved
step.

**Removed entry (2026-12-11).** The registry previously listed the eager
eSEN-30M-OAM Pt/water run: non-finite velocities from step 268 and positions
from step 269, peak 3440 K. That run used torch-sim 0.5.2 with an unconverted
thermostat time constant (about 0.41 fs instead of 40 fs, shorter than the 1 fs
timestep). The EquiformerV2 and eSEN-30M-OAM eager trajectories were regenerated
with the thermostat units fixed. The replacement eSEN Pt/water run was re-audited:
all 3844 frames are finite, the peak is 1.57 times the target, and the
temperature fluctuations are canonical. So the entry was removed. The pre-fix
trajectories are preserved in `data/pre-tau-fix-backup-2026-12-10/`.

Registered runs receive 100% RDF, VDOS, and pressure histogram error and remain
included in percentage metric averages. They are excluded from energy/force
RMSE and pressure MAE. Pt/water remains excluded from pressure analysis for all
models. Registered failed runs are also excluded from the timing averages used
by the timing analysis and Pareto plots.

The registry records audited failures; it does not introduce an automatic
temperature threshold for other runs. Modest temporary TiSe2 temperature
overshoots were not classified as failures. Normal temperatures and finite state
values alone do not establish correct structure or chemistry.

Keep entries when reproducing metrics for these trajectories. After replacing
a trajectory with a new, validated run, re-audit it before updating or removing
its registry entry. The raw trajectories and timing records are preserved.
