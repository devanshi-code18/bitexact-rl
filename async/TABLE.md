| arm | k | IS | lr | seed | D3 median | D3 peak/median | w min | w max | tokens w>10 | w<0.1 | kernel D3 median | kernel bitwise equal | max grad norm | train reward, last 20 | test acc @300 | test acc, mean 200-300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 0 | clipped | 2e-06 | 0 | 8.31e-04 | 2.2x | 1.8e-03 | 19 | 2.7e-07 | 4.4e-06 | 8.31e-04 | 0.6753 | 7.58 | 0.884 | 0.8173 | 0.8288 |
| default | 4 | clipped | 2e-06 | 0 | 1.23e-03 | 8.0x | 2.2e-05 | 60.9 | 1.2e-06 | 2.1e-05 | 6.99e-04 | 0.6025 | 1.98 | 0.907 | 0.8385 | 0.8362 |
| exact | 4 | clipped | 2e-06 | 0 | 1.21e-03 | 4.9x | 1.8e-08 | 25.2 | 1.2e-06 | 3.2e-05 | 0.00e+00 | 1.0000 | 2.31 | 0.909 | 0.8370 | 0.8311 |
| default | 0 | unclipped | 2e-06 | 0 | 7.35e-04 | 1.7x | 2.2e-03 | 11.2 | 1.2e-07 | 2.1e-06 | 7.35e-04 | 0.5950 | 1.33 | 0.893 | 0.8180 | 0.8414 |
| exact | 0 | unclipped | 2e-06 | 0 | 0.00e+00 | n/a (0) | 1.0e+00 | 1 | 0.0e+00 | 0.0e+00 | 0.00e+00 | 1.0000 | 1.85 | 0.897 | 0.8499 | 0.8378 |
| default | 0 | unclipped | 2e-06 | 1 | 8.07e-04 | 1.6x | 2.7e-05 | 12.9 | 2.1e-07 | 1.4e-06 | 8.07e-04 | 0.5157 | 1.37 | 0.898 | 0.8567 | 0.8469 |
| exact | 0 | unclipped | 2e-06 | 1 | 0.00e+00 | n/a (0) | 1.0e+00 | 1 | 0.0e+00 | 0.0e+00 | 0.00e+00 | 1.0000 | 1.14 | 0.876 | 0.8415 | 0.8376 |
| default | 1 | unclipped | 2e-06 | 0 | 8.49e-04 | 6.1x | 1.1e-07 | 29.4 | 7.8e-07 | 1.0e-05 | 7.41e-04 | 0.5660 | 3.78 | 0.902 | 0.8476 | 0.8456 |
| exact | 1 | unclipped | 2e-06 | 0 | 7.95e-04 | 5.2x | 2.0e-08 | 60.8 | 4.2e-07 | 8.0e-06 | 0.00e+00 | 1.0000 | 1.82 | 0.887 | 0.8173 | 0.8290 |
| default | 1 | unclipped | 2e-06 | 1 | 1.11e-03 | 6.2x | 7.3e-05 | 58.5 | 4.9e-07 | 1.2e-05 | 9.37e-04 | 0.6112 | 5.69 | 0.846 | 0.8264 | 0.8323 |
| exact | 1 | unclipped | 2e-06 | 1 | 7.33e-04 | 5.0x | 1.7e-05 | 11.9 | 1.2e-07 | 9.4e-06 | 0.00e+00 | 1.0000 | 3.76 | 0.874 | 0.8522 | 0.8341 |
| default | 4 | unclipped | 2e-06 | 0 | 3.25e-03 | 14.9x | 5.3e-24 | 209 | 9.2e-06 | 3.7e-04 | 8.30e-04 | 0.4455 | 3.50 | 0.886 | 0.8256 | 0.8193 |
| exact | 4 | unclipped | 2e-06 | 0 | 5.86e-03 | 125.0x | 1.9e-25 | 1.51e+03 | 3.6e-05 | 1.3e-03 | 0.00e+00 | 1.0000 | 54.06 | 0.901 | 0.8218 | 0.8240 |
| default | 4 | unclipped | 2e-06 | 1 | 1.95e-03 | 48.8x | 2.2e-23 | 477 | 1.1e-05 | 3.8e-04 | 7.40e-04 | 0.5949 | 10.05 | 0.874 | 0.8362 | 0.8365 |
| exact | 4 | unclipped | 2e-06 | 1 | 1.82e-03 | 16.5x | 2.4e-09 | 130 | 9.4e-06 | 3.3e-04 | 0.00e+00 | 1.0000 | 9.17 | 0.882 | 0.8347 | 0.8367 |
| default | 4 | unclipped | 5e-07 | 0 | 8.19e-04 | 5.3x | 9.6e-05 | 19.6 | 7.8e-07 | 1.1e-05 | 7.17e-04 | 0.5781 | 2.49 | 0.896 | 0.8196 | 0.8150 |
| exact | 4 | unclipped | 5e-07 | 0 | 6.34e-04 | 6.6x | 6.2e-04 | 23.8 | 5.1e-07 | 1.0e-05 | 0.00e+00 | 1.0000 | 1.48 | 0.895 | 0.8271 | 0.8273 |
| default | 4 | unclipped | 5e-07 | 1 | 7.94e-04 | 6.6x | 3.2e-08 | 26.5 | 1.1e-06 | 1.7e-05 | 7.26e-04 | 0.5800 | 2.45 | 0.872 | 0.8264 | 0.8197 |
| exact | 4 | unclipped | 5e-07 | 1 | 6.72e-04 | 8.4x | 2.9e-06 | 115 | 9.9e-07 | 1.4e-05 | 0.00e+00 | 1.0000 | 16.54 | 0.882 | 0.8279 | 0.8256 |
| default | 0 | unclipped | 5e-06 | 0 | 7.43e-04 | 2.4x | 1.3e-05 | 15.1 | 1.1e-07 | 3.6e-06 | 7.43e-04 | 0.4852 | 1.74 | 0.833 | 0.7377 | 0.7879 |
| exact | 0 | unclipped | 5e-06 | 0 | 0.00e+00 | n/a (0) | 1.0e+00 | 1 | 0.0e+00 | 0.0e+00 | 0.00e+00 | 1.0000 | 3.11 | 0.914 | 0.8552 | 0.8440 |
| default | 0 | unclipped | 5e-06 | 1 | 6.16e-04 | 3.9x | 4.2e-08 | 17 | 2.6e-07 | 2.5e-06 | 6.16e-04 | 0.6535 | 49.97 | 0.808 | 0.7604 | 0.7842 |
| exact | 0 | unclipped | 5e-06 | 1 | 0.00e+00 | n/a (0) | 1.0e+00 | 1 | 0.0e+00 | 0.0e+00 | 0.00e+00 | 1.0000 | 1.02 | 0.837 | 0.7771 | 0.7948 |
| default | 0 | unclipped | 5e-06 | 2 | 8.20e-04 | 1.6x | 1.0e-05 | 10.4 | 1.0e-07 | 1.2e-06 | 8.20e-04 | 0.5240 | 1.38 | 0.824 | 0.7968 | 0.8067 |
| exact | 0 | unclipped | 5e-06 | 2 | 0.00e+00 | n/a (0) | 1.0e+00 | 1 | 0.0e+00 | 0.0e+00 | 0.00e+00 | 1.0000 | 2.66 | 0.775 | 0.7293 | 0.7932 |
| default | 0 | unclipped | 5e-06 | 3 | 8.60e-04 | 8.3x | 1.0e-05 | 130 | 1.9e-07 | 3.0e-06 | 8.60e-04 | 0.4750 | 5.57 | 0.866 | 0.8408 | 0.8373 |
| exact | 0 | unclipped | 5e-06 | 3 | 0.00e+00 | n/a (0) | 1.0e+00 | 1 | 0.0e+00 | 0.0e+00 | 0.00e+00 | 1.0000 | 2.55 | 0.850 | 0.7604 | 0.7953 |
| default | 0 | unclipped | 1e-05 | 0 | 5.89e-04 | 2.8x | 7.1e-11 | 25.5 | 3.5e-07 | 6.2e-06 | 5.89e-04 | 0.5385 | 1.04 | 0.581 | 0.4761 | 0.6306 |
| exact | 0 | unclipped | 1e-05 | 0 | 0.00e+00 | n/a (0) | 1.0e+00 | 1 | 0.0e+00 | 0.0e+00 | 0.00e+00 | 1.0000 | 2.24 | 0.595 | 0.5891 | 0.5627 |

paired (default - exact), same k / IS / lr / seed (pooled line: lr 5e-7 and 2e-6):
  lag0_unclipped_s0: test acc mean 200-300 +0.36 pp, @300 -3.18 pp, D3 median ratio inf
  lag0_unclipped_s0_lr1e-5: test acc mean 200-300 +6.79 pp, @300 -11.30 pp, D3 median ratio inf
  lag0_unclipped_s0_lr5e-6: test acc mean 200-300 -5.61 pp, @300 -11.75 pp, D3 median ratio inf
  lag0_unclipped_s1: test acc mean 200-300 +0.92 pp, @300 +1.52 pp, D3 median ratio inf
  lag0_unclipped_s1_lr5e-6: test acc mean 200-300 -1.06 pp, @300 -1.67 pp, D3 median ratio inf
  lag0_unclipped_s2_lr5e-6: test acc mean 200-300 +1.35 pp, @300 +6.75 pp, D3 median ratio inf
  lag0_unclipped_s3_lr5e-6: test acc mean 200-300 +4.20 pp, @300 +8.04 pp, D3 median ratio inf
  lag1_unclipped_s0: test acc mean 200-300 +1.67 pp, @300 +3.03 pp, D3 median ratio 1.07
  lag1_unclipped_s1: test acc mean 200-300 -0.18 pp, @300 -2.58 pp, D3 median ratio 1.51
  lag4_clipped_s0: test acc mean 200-300 +0.52 pp, @300 +0.15 pp, D3 median ratio 1.02
  lag4_unclipped_s0: test acc mean 200-300 -0.47 pp, @300 +0.38 pp, D3 median ratio 0.55
  lag4_unclipped_s0_lr5e-7: test acc mean 200-300 -1.23 pp, @300 -0.76 pp, D3 median ratio 1.29
  lag4_unclipped_s1: test acc mean 200-300 -0.02 pp, @300 +0.15 pp, D3 median ratio 1.07
  lag4_unclipped_s1_lr5e-7: test acc mean 200-300 -0.59 pp, @300 -0.15 pp, D3 median ratio 1.18
  lr 5e-7 and 2e-6 pooled, n=9 pairs: test acc 200-300 mean +0.11 (sd 0.87, se 0.29, 95% ci -0.56 to +0.78) pp; @300 mean -0.16 (sd 1.90, se 0.63, 95% ci -1.62 to +1.30) pp

facts:
  exact runs: 14, tokens 119,145,783; kernel term bitwise 0 on every token in all: True
  exact k=0 runs: 7, tokens 65,538,540; w == 1 everywhere: True
  default_lag0_unclipped_s0: kernel D3 median 7.35e-04, peak/median 1.71x, w 2.2e-03..11.2, bitwise equal 0.595, max |dlogprob| 6.11 nats, kernel D3 updates 0-49 7.94e-04 -> 250-299 8.56e-04 (1.08x)
  default_lag0_unclipped_s0_lr1e-5: kernel D3 median 5.89e-04, peak/median 2.79x, w 7.1e-11..25.5, bitwise equal 0.539, max |dlogprob| 23.37 nats, kernel D3 updates 0-49 8.93e-04 -> 250-299 1.12e-03 (1.25x)
  default_lag0_unclipped_s0_lr5e-6: kernel D3 median 7.43e-04, peak/median 2.40x, w 1.3e-05..15.1, bitwise equal 0.485, max |dlogprob| 11.28 nats, kernel D3 updates 0-49 8.27e-04 -> 250-299 1.07e-03 (1.30x)
  default_lag0_unclipped_s1: kernel D3 median 8.07e-04, peak/median 1.60x, w 2.7e-05..12.9, bitwise equal 0.516, max |dlogprob| 10.52 nats, kernel D3 updates 0-49 8.49e-04 -> 250-299 9.39e-04 (1.11x)
  default_lag0_unclipped_s1_lr5e-6: kernel D3 median 6.16e-04, peak/median 3.92x, w 4.2e-08..17, bitwise equal 0.653, max |dlogprob| 17.00 nats, kernel D3 updates 0-49 8.57e-04 -> 250-299 1.38e-03 (1.61x)
  default_lag0_unclipped_s2_lr5e-6: kernel D3 median 8.20e-04, peak/median 1.64x, w 1.0e-05..10.4, bitwise equal 0.524, max |dlogprob| 11.49 nats, kernel D3 updates 0-49 9.27e-04 -> 250-299 8.70e-04 (0.94x)
  default_lag0_unclipped_s3_lr5e-6: kernel D3 median 8.60e-04, peak/median 8.26x, w 1.0e-05..130, bitwise equal 0.475, max |dlogprob| 11.50 nats, kernel D3 updates 0-49 7.57e-04 -> 250-299 9.79e-04 (1.29x)
  default_lag0_unclipped_s0: Bernoulli KL (identical weights) update 0 4.98e-04, updates 0-49 6.58e-04 -> 250-299 6.93e-04 (1.05x)
  default_lag0_unclipped_s0_lr1e-5: Bernoulli KL (identical weights) update 0 4.98e-04, updates 0-49 7.12e-04 -> 250-299 9.43e-04 (1.32x)
  default_lag0_unclipped_s0_lr5e-6: Bernoulli KL (identical weights) update 0 4.98e-04, updates 0-49 6.61e-04 -> 250-299 8.25e-04 (1.25x)
  default_lag0_unclipped_s1: Bernoulli KL (identical weights) update 0 5.04e-04, updates 0-49 6.92e-04 -> 250-299 7.76e-04 (1.12x)
  default_lag0_unclipped_s1_lr5e-6: Bernoulli KL (identical weights) update 0 5.04e-04, updates 0-49 7.60e-04 -> 250-299 1.19e-03 (1.57x)
  default_lag0_unclipped_s2_lr5e-6: Bernoulli KL (identical weights) update 0 6.84e-04, updates 0-49 7.78e-04 -> 250-299 6.85e-04 (0.88x)
  default_lag0_unclipped_s3_lr5e-6: Bernoulli KL (identical weights) update 0 4.95e-04, updates 0-49 6.17e-04 -> 250-299 7.87e-04 (1.28x)
  default_lag0_unclipped_s0_lr5e-6: eval peak 0.8302, @300 0.7377, drop 9.2 pp
  default_lag0_unclipped_s1_lr5e-6: eval peak 0.8127, @300 0.7604, drop 5.2 pp
  default_lag0_unclipped_s2_lr5e-6: eval peak 0.8203, @300 0.7968, drop 2.4 pp
  default_lag0_unclipped_s3_lr5e-6: eval peak 0.8461, @300 0.8408, drop 0.5 pp
  exact_lag0_unclipped_s0_lr5e-6: eval peak 0.8582, @300 0.8552, drop 0.3 pp
  exact_lag0_unclipped_s1_lr5e-6: eval peak 0.8241, @300 0.7771, drop 4.7 pp
  exact_lag0_unclipped_s2_lr5e-6: eval peak 0.8226, @300 0.7293, drop 9.3 pp
  exact_lag0_unclipped_s3_lr5e-6: eval peak 0.8332, @300 0.7604, drop 7.3 pp
  exact_lag1_unclipped_s0: weight-lag-only D3 median 7.95e-04, peak/median 5.2x, w 2.0e-08..60.8, max grad norm 1.82
  exact_lag1_unclipped_s1: weight-lag-only D3 median 7.33e-04, peak/median 5.0x, w 1.7e-05..11.9, max grad norm 3.76
  exact_lag4_clipped_s0: weight-lag-only D3 median 1.21e-03, peak/median 4.9x, w 1.8e-08..25.2, max grad norm 2.31
  exact_lag4_unclipped_s0: weight-lag-only D3 median 5.86e-03, peak/median 125.0x, w 1.9e-25..1.51e+03, max grad norm 54.06
  exact_lag4_unclipped_s0_lr5e-7: weight-lag-only D3 median 6.34e-04, peak/median 6.6x, w 6.2e-04..23.8, max grad norm 1.48
  exact_lag4_unclipped_s1: weight-lag-only D3 median 1.82e-03, peak/median 16.5x, w 2.4e-09..130, max grad norm 9.17
  exact_lag4_unclipped_s1_lr5e-7: weight-lag-only D3 median 6.72e-04, peak/median 8.4x, w 2.9e-06..115, max grad norm 16.54
  default runs: 15, worst kernel |dlogprob| over all 25.87 nats (default_lag4_unclipped_s1_lr5e-7); highest kernel D3 peak/median 8.26x (default_lag0_unclipped_s3_lr5e-6)
  exact_lag4_unclipped_s0: 10-update train reward mean over updates 100-180 0.885, min after update 50 0.620 at update 196; max D3 0.733 at update 196; min w 1.9e-25
  lr 5e-07: 2 pairs, test acc 200-300 default - exact: -1.23, -0.59 pp; mean -0.91 (sd 0.45, se 0.32, 95% ci -4.96 to +3.14); exact 0.8273, 0.8256; default 0.8150, 0.8197
  lr 2e-06: 7 pairs, test acc 200-300 default - exact: +0.36, +0.92, +1.67, -0.18, +0.52, -0.47, -0.02 pp; mean +0.40 (sd 0.73, se 0.27, 95% ci -0.27 to +1.07); exact 0.8378, 0.8376, 0.8290, 0.8341, 0.8311, 0.8240, 0.8367; default 0.8414, 0.8469, 0.8456, 0.8323, 0.8362, 0.8193, 0.8365
  lr 5e-06: 4 pairs, test acc 200-300 default - exact: -5.61, -1.06, +1.35, +4.20 pp; mean -0.28 (sd 4.15, se 2.08, 95% ci -6.89 to +6.33); exact 0.8440, 0.7948, 0.7932, 0.7953; default 0.7879, 0.7842, 0.8067, 0.8373
  lr 1e-05: 1 pairs, test acc 200-300 default - exact: +6.79 pp; exact 0.5627; default 0.6306
