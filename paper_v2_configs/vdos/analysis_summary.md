# Refined VDOS analysis

The current results use mass-weighted Hann-windowed Welch spectra, 50% overlap, a 2 ps target window, at least four overlapping segments and fourfold FFT padding. Reference and MLIP velocities share the same unwrapping and central-difference preprocessing. The displayed spectra are the spectra used for scoring.

## Coverage and model errors for all computed configurations

This diagnostic comparison retains all raw configurations, including ordinary compiled UMA. Paper figures and the tier/correlation/frontier summaries below select only UMA turbo for accelerated sources; eager UMA remains available in eager comparisons.

| Cohort | Models/configurations | Systems | Pairs | Failure penalties | Legacy median | First corrected periodogram median | Refined median |
|---|---:|---:|---:|---:|---:|---:|---:|
| eager | 15 | 14 | 210 | 9 | 23.573% | 24.509% | 12.854% |
| accelerated | 19 | 14 | 266 | 11 | 23.409% | 24.817% | 13.997% |

Model/system coverage, physical source mappings and failure classification are unchanged. Failed pairs retain 100% error. Molecular crystals remain excluded; hydrogen and Pt/H2O remain in VDOS.

## Refined tier medians for the selected paper cohort

| Cohort | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---:|---:|---:|---:|
| eager | 21.720% | 15.718% | 14.871% | 9.650% |
| accelerated | 21.789% | 15.558% | 12.644% | 11.064% |

## Stable-MD VDOS correlations

| Cohort | Force RMSE | F1 | kappa SRME |
|---|---:|---:|---:|
| eager | 0.735423 | -0.742847 | 0.202062 |
| accelerated | 0.722318 | -0.783308 | 0.398467 |

Figure 6 and SI7--9 use each model's stable-system subset. SI11/SI12 and combined Pareto figures use failure-penalized benchmark means.

## Combined Pareto frontier

- eager (6 configurations): orb-v3-direct-20-omat (eager), orb-v2 (eager), orb-v3-conservative-inf-omat (eager), MACE-MH-1-OMAT (eager), UMA-S-P1 (eager), PET-OMAT-XL (eager).
- accelerated (5 configurations): NequIP-OAM-L, orb-v2, GRACE-2L-OAM, UMA-S-P1, PET-OMAT-XL.

## ASE accelerated VDOS and Figure SI18

Native ASE accelerated VDOS has been recomputed with the same refined mass-weighted Welch settings: 16 configurations, 14 systems and 224 expected model/system pairs. There are 132 successful pairs and 92 missing, incomplete or failed pairs carrying 100% error. These results do not introduce eager substitutions into the native ASE cohort.

Figure SI18 uses refined VDOS for both runners, with the existing runner-specific RDF, pressure and timing inputs. Each runner has an independent Pareto frontier.

| Runner/cohort | Plotted configurations | Pareto configurations |
|---|---:|---:|
| mlip-trajs-ase-accelerated | 1 | 1 |
| mlip-trajs-torchsim-accelerated | 1 | 1 |

ASE configurations excluded from Figure SI18 by the requested runner-comparison selection: UMA-M-P1, UMA-S-P1. These use the turbo preset; their trajectories and raw metrics are retained.

ASE configurations without a full set of RDF, pressure and timing inputs are excluded from the combined plot: GRACE-2L-MPtrj, GRACE-2L-OAM, MACE-MH-1-OMAT, MACE-MP-0, MACE-MPA-0, MatterSim-v1.0.0-5M, NequIP-OAM-L, orb-v3-direct-20-omat, orb-v3-conservative-inf-omat, PET-OAM-XL, PET-OMAT-XL.

The TorchSim cohort retains its documented eager EQ/eSEN and ASE-eager CHGNet substitutions. Missing native ASE metric inputs are not replaced with TorchSim values. The separate plotting command is `uv run --script paper_v2_configs/vdos/figure_SI_18.py`.


## Actual accelerated spectral resolution

Native spacing is 1/window duration; the Hann noise-equivalent bandwidth is wider. Neither quantity improves with zero padding.

| System | Window (fs) | Segments | Native spacing (cm^-1) | Hann bandwidth (cm^-1) |
|---|---:|---:|---:|---:|
| CsSnI3_500K_Ivor_VASP | 2000.0 | 13 | 16.678 | 25.017 |
| H_1050K_Rupp_QE | 142.4 | 4 | 234.244 | 351.367 |
| MAPbBr3_300K_Ivor_VASP | 2000.0 | 28 | 16.678 | 25.017 |
| Pt111w24H2O_380K_Heenen_VASP | 1536.0 | 4 | 21.716 | 32.575 |
| TiSe2_400K_Ivor_VASP | 2000.0 | 13 | 16.678 | 25.017 |
| bulkAg_600K_Kapil | 2000.0 | 23 | 16.678 | 25.017 |
| bulkAu_1500K_Kapil | 2000.0 | 19 | 16.678 | 25.017 |
| bulkCuAu_500K-Artrith_VASP | 440.0 | 4 | 75.810 | 113.715 |
| bulkCuZrAl_1500K_A.Wadowski-J.Schmidt_VASP | 566.0 | 4 | 58.934 | 88.400 |
| bulkCu_1000K_Kapil | 2000.0 | 35 | 16.678 | 25.017 |
| bulkLiMgAlZnSn_600K_J_Schmidt_VASP | 1204.0 | 4 | 27.705 | 41.557 |
| bulkLiMgAlZnSn_900K_J_Schmidt_VASP | 871.0 | 4 | 38.297 | 57.445 |
| bulkMoS2_300K_NO-VdW_J.Kioseoglou_VASP | 2000.0 | 18 | 16.678 | 25.017 |
| bulkPt3Co_300K_J.Kioseoglou_VASP | 2000.0 | 19 | 16.678 | 25.017 |

## Interpretation and sensitivity

The default has a 2 ps target, not a universal 2 ps effective window. Hydrogen and CuAu require shorter windows and therefore have coarser resolution. Overlapping segments are not independent trajectories. Finite-length uncertainty remains, and close model differences should be interpreted with the sensitivity results.

Comparisons to the legacy and first corrected periodogram runs are in results/comparison/ and results/comparison_periodogram/. The mass weighting changes the observable for mixed-element systems; differences are not solely due to averaging.

Requested 1/2/4 ps windows, stronger short-record averaging, unweighted spectra and a denser FFT grid are assessed in results/sensitivity/.

These are historical diagnostics over all computed configurations, including ordinary compiled UMA runs retained in the raw results. Their model counts, rankings, frontiers and correlations do not describe the current paper cohort, which selects UMA turbo only for accelerated results.

The full mlip-trajs-torchsim-accelerated cohort was scored under all six settings: 19 model configurations, 14 systems and 266 pairs per setting, including 11 unchanged failure penalties. The diagnostic baseline reproduces the active per-system scores to 1e-9 percentage points.

Changes below refer to each model's failure-penalized benchmark mean; all scores are compared with the default.

| Setting | Median absolute change (pp) | Maximum absolute change (pp) | Spearman rank correlation | Largest rank change |
|---|---:|---:|---:|---:|
| Default: mass, 2 ps, minimum 4 segments | 0.000 | 0.000 | 1.0000 | 0 |
| Mass, 1 ps, minimum 4 segments | 0.791 | 1.616 | 0.9912 | 2 |
| Mass, 4 ps, minimum 4 segments | 0.984 | 1.804 | 0.9947 | 2 |
| Mass, 2 ps, minimum 8 segments | 0.436 | 0.810 | 0.9982 | 1 |
| Unweighted, 2 ps, minimum 4 segments | 1.143 | 2.500 | 0.9895 | 2 |
| Default with eightfold FFT padding | 0.002 | 0.007 | 1.0000 | 0 |

Across the tested mass-weighted window settings, model-mean rank correlations are at least 0.9912; the largest model-mean change is 1.804 pp. This supports stability of the overall accelerated VDOS ranking across these settings, rather than convergence of every system-specific error. The 2 ps, four-segment default is retained as a compromise between averaging and frequency resolution; settings were not selected to minimize benchmark errors.

| System | Median score range across mass-weighted window settings (pp) | Maximum range (pp) |
|---|---:|---:|
| CsSnI3_500K_Ivor_VASP | 1.319 | 5.903 |
| H_1050K_Rupp_QE | 6.213 | 8.422 |
| MAPbBr3_300K_Ivor_VASP | 1.829 | 7.342 |
| Pt111w24H2O_380K_Heenen_VASP | 0.385 | 1.371 |
| TiSe2_400K_Ivor_VASP | 4.773 | 12.868 |
| bulkAg_600K_Kapil | 2.650 | 4.578 |
| bulkAu_1500K_Kapil | 0.850 | 2.263 |
| bulkCuAu_500K-Artrith_VASP | 2.652 | 6.038 |
| bulkCuZrAl_1500K_A.Wadowski-J.Schmidt_VASP | 0.499 | 3.373 |
| bulkCu_1000K_Kapil | 1.575 | 5.238 |
| bulkLiMgAlZnSn_600K_J_Schmidt_VASP | 0.585 | 1.602 |
| bulkLiMgAlZnSn_900K_J_Schmidt_VASP | 0.308 | 0.698 |
| bulkMoS2_300K_NO-VdW_J.Kioseoglou_VASP | 9.721 | 19.700 |
| bulkPt3Co_300K_J.Kioseoglou_VASP | 1.783 | 2.922 |

The system ranges use successful pairs only and vary the 1/2/4 ps target and the minimum of four/eight segments. Short records may share identical effective windows for several requested targets. The unweighted probe changes the observable; the padding probe changes the integration grid, not physical resolution. These diagnostics measure method sensitivity, not confidence intervals or convergence with MD trajectory length.

All 6 settings retain the same 6 accelerated combined RPV Pareto configurations, with RDF, pressure and timings held fixed.

Stable-MD VDOS correlation sensitivity:

| Setting | Force RMSE r (n) | F1 r (n) | kappa SRME r (n) |
|---|---:|---:|---:|
| Mass, 1 ps, minimum 4 segments | 0.7209 (19) | -0.7718 (11) | 0.3767 (11) |
| Default: mass, 2 ps, minimum 4 segments | 0.7322 (19) | -0.7833 (11) | 0.3985 (11) |
| Default with eightfold FFT padding | 0.7322 (19) | -0.7832 (11) | 0.3987 (11) |
| Mass, 2 ps, minimum 8 segments | 0.6941 (19) | -0.7864 (11) | 0.3839 (11) |
| Mass, 4 ps, minimum 4 segments | 0.7456 (19) | -0.8115 (11) | 0.3774 (11) |
| Unweighted, 2 ps, minimum 4 segments | 0.7309 (19) | -0.7761 (11) | 0.3512 (11) |

The correlation directions and relative strengths remain qualitatively consistent under these choices. These are correlations across models with model-specific stable-system subsets, not significance tests or a guarantee of predictive accuracy for a particular system.

Lower refined errors do not demonstrate improved model accuracy: the spectral estimator, bandwidth and mass convention changed. Close rankings and membership of the combined Pareto frontier should be assessed under those choices before revising claims in the paper.

The analysis reuses the original MD runs. CuZrAl uses the first 1,418 reference frames (0–1417) and the same number of frames from each successful model trajectory. Single-point energy and force errors are recomputed on these reference configurations. The vdos_legacy directory contains the original comparison. See README.md and methods_vdos.tex for methods.
