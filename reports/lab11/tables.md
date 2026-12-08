## Q1 stepper (one step, unseen rules)

| split | det cell acc | det exact grid | stoch NLL gap | stoch mean abs prob err | stoch TV |
| --- | --- | --- | --- | --- | --- |
| val | 0.99997 | 0.9860 | 0.0034 | 0.0046 | 0.0090 |
| test | 0.99981 | 0.9780 | 0.0015 | 0.0019 | 0.0042 |
| test_ood | 1.00000 | 1.0000 | 0.0007 | 0.0039 | 0.0054 |

| Langton split | cell acc | ant acc | exact (grid + ant) |
| --- | --- | --- | --- |
| val | 1.00000 | 1.0000 | 1.0000 |
| test | 1.00000 | 1.0000 | 1.0000 |
| test_ood | 1.00000 | 1.0000 | 1.0000 |

## Q1 for any N, test split, clause: `det_cell_acc`

| method | all | N=1 | N=2-8 | N=9-64 | N=65-1024 | N=far | s/query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pipeline | 0.9960 | 1.0000 | 0.9999 | 0.9982 | 1.0000 | 0.9808 | 1.0286 |
| pipeline_no_check | 0.9783 | 1.0000 | 0.9999 | 0.9909 | 0.9571 | 0.9710 | 0.8399 |
| jump | 0.7714 | 0.9999 | 0.8782 | 0.7105 | 0.6876 | 0.8022 | 0.0008 |
| copy_last | 0.7002 | 0.7367 | 0.7076 | 0.6688 | 0.6645 | 0.7822 | 0.0000 |

## Q1 for any N, test split, clause: `det_grid_acc`

| method | all | N=1 | N=2-8 | N=9-64 | N=65-1024 | N=far | s/query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pipeline | 0.9589 | 1.0000 | 0.9844 | 0.9765 | 0.9835 | 0.8507 | 1.0286 |
| pipeline_no_check | 0.8438 | 1.0000 | 0.9844 | 0.9176 | 0.7686 | 0.6866 | 0.8399 |
| jump | 0.3014 | 0.9643 | 0.5312 | 0.1412 | 0.1570 | 0.2687 | 0.0008 |
| copy_last | 0.2630 | 0.1071 | 0.3281 | 0.2118 | 0.2562 | 0.3433 | 0.0000 |

## Q1 for any N, test split, clause: `stoch_nll`

| method | all | N=1 | N=2-8 | N=9-64 | N=65-1024 | N=far | s/query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pipeline | 0.4163 | 0.0007 | 0.0806 | 0.3825 | 0.6305 | - | 1.0286 |
| pipeline_no_check | 0.4163 | 0.0007 | 0.0806 | 0.3825 | 0.6305 | - | 0.8399 |
| jump | 0.5593 | 0.0017 | 0.1870 | 0.6523 | 0.7289 | - | 0.0008 |
| copy_last | 2.2496 | 1.2605 | 0.8939 | 1.9114 | 3.1477 | - | 0.0000 |

## Q1 for any N, test split, langton: `full_acc`

| method | all | N=1 | N=2-8 | N=9-64 | N=65-1024 | N=far | s/query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pipeline | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - | 0.2631 |
| pipeline_no_check | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | - | 0.2620 |
| jump | 0.0742 | 0.7083 | 0.0357 | 0.0000 | 0.0000 | - | 0.0008 |
| copy_last | 0.0547 | 0.0000 | 0.2500 | 0.0000 | 0.0000 | - | 0.0000 |

## Q2 + Q5 dynamics (clause), k=4

| split | method | regime macro-F1 | regime acc | period top-1 | T MAE (log) | T MAE | stable F1 | t_stable MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | model | 0.8945 | 0.9007 | 0.4957 | 0.5553 | 46.7 | 0.8859 | 19.49 |
| val | majority | 0.3957 | 0.5671 | 0.0000 | 0.9162 | 21.4 | 0.4944 | 18.41 |
| val | hash_warmup | 0.3957 | 0.5671 | 0.0000 | 0.7452 | 20.6 | 0.4944 | 17.04 |
| test | model | 0.9208 | 0.9223 | 0.5119 | 0.5763 | 94.4 | 0.9373 | 15.24 |
| test | majority | 0.3772 | 0.5107 | 0.0000 | 1.1722 | 36.9 | 0.4251 | 6.50 |
| test | hash_warmup | 0.4302 | 0.5393 | 0.1092 | 0.7584 | 35.0 | 0.4356 | 3.45 |
| test_ood | model | 0.6133 | 0.8295 | 0.0984 | 1.1276 | 392.9 | 0.6980 | 64.44 |
| test_ood | majority | 0.3779 | 0.6420 | 0.0000 | 2.9127 | 192.7 | 0.4000 | 212.42 |
| test_ood | hash_warmup | 0.3779 | 0.6420 | 0.0000 | 2.9127 | 192.7 | 0.4000 | 212.42 |

Stratified by cycle inside the warmup (test, k=4, clause):

| group | n | regime macro-F1 | T MAE (log) |
| --- | --- | --- | --- |
| cycle_in_warmup=yes | 192 | 1.0000 | 0.3052 |
| cycle_in_warmup=no | 928 | 0.8971 | 0.7116 |
| k=1 (single initial state), all | 1120 | 0.8477 | 0.6455 |

## Q2 + Q5 dynamics (langton), k=4

| split | method | regime macro-F1 | regime acc | period top-1 | T MAE (log) | T MAE | stable F1 | t_stable MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | model | 0.3333 | 0.5000 | 0.0000 | 11.9620 | 1738148.1 | - | - |
| val | majority | 0.3333 | 0.5000 | 0.0000 | 0.0000 | 0.0 | - | - |
| val | hash_warmup | 0.3333 | 0.5000 | 0.0000 | 0.0000 | 0.0 | - | - |
| test | model | 0.9895 | 0.9792 | - | - | - | - | - |
| test | majority | 1.0000 | 1.0000 | - | - | - | - | - |
| test | hash_warmup | 1.0000 | 1.0000 | - | - | - | - | - |
| test_ood | model | 1.0000 | 1.0000 | - | - | - | - | - |
| test_ood | majority | 1.0000 | 1.0000 | - | - | - | - | - |
| test_ood | hash_warmup | 1.0000 | 1.0000 | - | - | - | - | - |

Stratified by cycle inside the warmup (test, k=4, langton):

| group | n | regime macro-F1 | T MAE (log) |
| --- | --- | --- | --- |
| cycle_in_warmup=no | 48 | 0.9895 | - |
| k=1 (single initial state), all | 48 | 0.8000 | - |

## Q4 counts (clause), MAE in cells per state / relative error (Q1 pipeline = the AIAnswerer answer)

| split | gated | CountsNet | Q1 pipeline | last frame |
| --- | --- | --- | --- | --- |
| val | 15.93 / 2.918 | 68.18 / 8.579 | 12.57 / 2.022 | 73.16 / 10.281 |
| test | 17.72 / 3.853 | 89.49 / 8.573 | 15.48 / 3.710 | 83.20 / 10.650 |
| test_ood | 22.74 / 0.821 | 104.93 / 8.909 | 15.59 / 0.246 | 168.39 / 17.484 |

## Q4 counts (langton), MAE in cells per state / relative error (Q1 pipeline = the AIAnswerer answer)

| split | gated | CountsNet | Q1 pipeline | last frame |
| --- | --- | --- | --- | --- |
| val | 0.25 / 0.042 | 25.43 / 2.204 | 0.22 / 0.039 | 15.23 / 0.215 |
| test | 0.04 / 0.001 | 37.43 / 0.845 | 0.00 / 0.000 | 32.79 / 0.255 |
| test_ood | 0.04 / 0.002 | 36.08 / 1.547 | 0.00 / 0.000 | 33.47 / 0.315 |

## Q3 occurrence, test split (clause)

| group | method | n | found rate | acc | balanced acc | AUROC | t_hit MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | rollout_matcher | 512 | 0.719 | 0.957 | 0.970 | 0.976 | 1.38 |
| all | warmup_only | 512 | 0.719 | 0.736 | 0.817 | 0.817 | 0.00 |
| deterministic | rollout_matcher | 365 | 0.737 | 1.000 | 1.000 | 1.000 | 0.00 |
| deterministic | warmup_only | 365 | 0.737 | 0.751 | 0.831 | 0.831 | 0.00 |
| stochastic | rollout_matcher | 147 | 0.673 | 0.850 | 0.889 | 0.909 | 6.18 |
| stochastic | warmup_only | 147 | 0.673 | 0.701 | 0.778 | 0.778 | 0.00 |
| kind=crop | rollout_matcher | 228 | 1.000 | 0.961 | 0.961 | - | 1.21 |
| kind=crop | warmup_only | 228 | 1.000 | 0.833 | 0.833 | - | 0.00 |
| kind=perturbed | rollout_matcher | 104 | 0.317 | 1.000 | 1.000 | 1.000 | 0.30 |
| kind=perturbed | warmup_only | 104 | 0.317 | 0.894 | 0.833 | 0.833 | 0.00 |
| kind=noise | rollout_matcher | 100 | 0.270 | 1.000 | 1.000 | 1.000 | 0.00 |
| kind=noise | warmup_only | 100 | 0.270 | 0.940 | 0.889 | 0.889 | 0.00 |
| kind=late_crop | rollout_matcher | 80 | 1.000 | 0.838 | 0.838 | - | 3.00 |
| kind=late_crop | warmup_only | 80 | 1.000 | 0.000 | 0.000 | - | - |

## Q3 occurrence, test split (langton)

| group | method | n | found rate | acc | balanced acc | AUROC | t_hit MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | rollout_matcher | 256 | 0.891 | 1.000 | 1.000 | 1.000 | 0.00 |
| all | warmup_only | 256 | 0.891 | 0.879 | 0.932 | 0.932 | 0.00 |
| deterministic | rollout_matcher | 256 | 0.891 | 1.000 | 1.000 | 1.000 | 0.00 |
| deterministic | warmup_only | 256 | 0.891 | 0.879 | 0.932 | 0.932 | 0.00 |
| kind=crop | rollout_matcher | 123 | 1.000 | 1.000 | 1.000 | - | 0.00 |
| kind=crop | warmup_only | 123 | 1.000 | 0.967 | 0.967 | - | 0.00 |
| kind=perturbed | rollout_matcher | 53 | 0.623 | 1.000 | 1.000 | 1.000 | 0.00 |
| kind=perturbed | warmup_only | 53 | 0.623 | 0.962 | 0.970 | 0.970 | 0.00 |
| kind=noise | rollout_matcher | 57 | 0.860 | 1.000 | 1.000 | 1.000 | 0.00 |
| kind=noise | warmup_only | 57 | 0.860 | 0.965 | 0.980 | 0.980 | 0.00 |
| kind=late_crop | rollout_matcher | 23 | 1.000 | 1.000 | 1.000 | - | 0.00 |
| kind=late_crop | warmup_only | 23 | 1.000 | 0.000 | 0.000 | - | - |

## Q1 time vs N (median seconds per answer)

clause:

| N | 1 | 10 | 100 | 1000 | 10000 | 100000 | 1000000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AI | 0.0090 | 0.0110 | 0.0118 | 0.0112 | 0.0113 | 0.0117 | 0.0113 |
| oracle | 0.0004 | 0.0004 | 0.0004 | 0.0004 | 0.0004 | 0.0004 | 0.0004 |

langton:

| N | 1 | 10 | 100 | 1000 | 10000 | 100000 | 1000000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AI | 0.0087 | 0.0274 | 0.2667 | 2.6273 | 9.4245 | 9.4753 | 9.7133 |
| oracle | 0.0000 | 0.0001 | 0.0005 | 0.0045 | 0.0437 | 0.4380 | 2.6299 |

