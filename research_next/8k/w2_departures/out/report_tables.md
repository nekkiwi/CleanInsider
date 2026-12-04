## Counts

Filings classified: 1861; CEO/CFO departures: 784

| year | AH | PRE | RTH | All |
|---|---|---|---|---|
| 2018 | 39 | 21 | 4 | 64 |
| 2019 | 42 | 24 | 9 | 75 |
| 2020 | 30 | 23 | 5 | 58 |
| 2021 | 50 | 21 | 6 | 77 |
| 2022 | 58 | 33 | 7 | 98 |
| 2023 | 71 | 33 | 10 | 114 |
| 2024 | 59 | 30 | 13 | 102 |
| 2025 | 63 | 28 | 7 | 98 |
| 2026 | 64 | 33 | 1 | 98 |
| All | 476 | 246 | 62 | 784 | 

| type | CEO | CFO | All |
|---|---|---|---|
| abrupt_resignation | 211 | 212 | 423 |
| death_health | 6 | 2 | 8 |
| planned | 190 | 122 | 312 |
| termination | 28 | 13 | 41 |
| All | 435 | 349 | 784 | 

| flag | share |
|---|---|
| eff_immediately | 0.492 |
| no_disagreement | 0.259 |
| successor_named | 0.727 |
| interim_named | 0.306 |
| confound_202 | 0.065 |
| confound_402 | 0.003 |
| confound_ma | 0.060 |
| investigation | 0.153 | 

| year | False | True |
|---|---|---|
| 2018 | 101 | 64 |
| 2019 | 85 | 75 |
| 2020 | 110 | 58 |
| 2021 | 121 | 77 |
| 2022 | 116 | 98 |
| 2023 | 128 | 114 |
| 2024 | 136 | 102 |
| 2025 | 145 | 98 |
| 2026 | 135 | 98 | 

## Classifier v3

| label_set | n | true_dep | pred_dep | precision | recall | dep_acc | type_acc(4cls) | role_acc |
|---|---|---|---|---|---|---|---|---|
| labels_dev.csv | 20 | 11 | 12 | 0.917 | 1.000 | 0.950 | 0.950 | 0.950 |
| labels_fresh.csv | 40 | 19 | 24 | 0.792 | 1.000 | 0.875 | 0.800 | 0.850 |
| labels_test.csv | 113 | 53 | 57 | 0.912 | 0.981 | 0.947 | 0.841 | 0.947 | 

| true | abrupt_resignation | death_health | no_departure | planned | termination |
|---|---|---|---|---|---|
| abrupt_resignation | 26 | 0 | 0 | 4 | 2 |
| death_health | 0 | 3 | 0 | 0 | 0 |
| no_departure | 1 | 0 | 55 | 3 | 1 |
| planned | 5 | 0 | 1 | 6 | 0 |
| termination | 1 | 0 | 0 | 0 | 5 | 

| true | abrupt_resignation | no_departure | planned | termination |
|---|---|---|---|---|
| abrupt_resignation | 7 | 0 | 1 | 0 |
| no_departure | 2 | 16 | 3 | 0 |
| planned | 2 | 0 | 8 | 0 |
| termination | 0 | 0 | 0 | 1 | 

Flags on correctly detected departures (test+fresh, n=71): eff_immediately acc 0.859, successor_named acc 0.803

## Event study: universe=liquid, split=all (costs x1)

| period | session | window | n | mean_bps | median_bps | t_cl | hit_neg | short_net_bps | long_net_bps |
|---|---|---|---|---|---|---|---|---|---|
| HO | PRE | gap_ref | 24 | -257.1 | -107.9 | -2.12 | 0.71 | 230.6 | -283.6 |
| HO | PRE | entry_to_close | 24 | -26.6 | 32.3 | -0.29 | 0.38 | 0.1 | -53.1 |
| HO | PRE | entry_to_d5 | 24 | -236.3 | -234.6 | -1.78 | 0.71 | 209.8 | -262.9 |
| HO | PRE | pre_drift_ref | 24 | 64.2 | -48.7 | 0.59 | 0.58 | -90.7 | 37.7 |
| HO | RTH | open_close_ub | 1 | 108.7 | 108.7 |  | 0.00 | -138.7 | 78.7 |
| HO | RTH | entry_to_close | 1 | 182.2 | 182.2 |  | 0.00 | -212.2 | 152.2 |
| HO | RTH | close_to_nextopen | 1 | 55.9 | 55.9 |  | 0.00 | -85.9 | 25.9 |
| HO | RTH | moc_to_d5 | 1 | 647.9 | 647.9 |  | 0.00 | -677.9 | 617.9 |
| HO | RTH | entry_to_d5 | 1 | 707.7 | 707.7 |  | 0.00 | -737.7 | 677.7 |
| HO | RTH | pre_drift_ref | 1 | 98.8 | 98.8 |  | 0.00 | -128.8 | 68.8 |
| HO | AH | gap_ref | 42 | -171.1 | -103.9 | -2.42 | 0.74 | 144.1 | -198.1 |
| HO | AH | entry_to_close | 42 | -70.6 | -9.1 | -1.01 | 0.50 | 43.6 | -97.6 |
| HO | AH | entry_to_d5 | 42 | -236.7 | -144.9 | -1.68 | 0.59 | 209.7 | -263.7 |
| HO | AH | pre_drift_ref | 42 | -206.6 | -121.7 | -1.50 | 0.57 | 179.6 | -233.6 |
| HO | ALL | entry_to_close | 67 | -51.0 | 20.4 | -0.94 | 0.45 | 24.2 | -77.9 |
| HO | ALL | entry_to_d5 | 67 | -222.4 | -212.0 | -2.29 | 0.63 | 195.6 | -249.3 |
| IS | PRE | gap_ref | 54 | -118.9 | -33.0 | -2.42 | 0.70 | 91.3 | -146.5 |
| IS | PRE | entry_to_close | 54 | -110.1 | -79.6 | -1.88 | 0.70 | 82.5 | -137.6 |
| IS | PRE | entry_to_d5 | 54 | -199.2 | -154.6 | -2.63 | 0.78 | 171.6 | -226.7 |
| IS | PRE | pre_drift_ref | 54 | 25.9 | 4.3 | 0.52 | 0.50 | -53.4 | -1.7 |
| IS | RTH | open_close_ub | 5 | -91.4 | -26.3 | -1.39 | 0.80 | 65.0 | -117.8 |
| IS | RTH | entry_to_close | 5 | -233.0 | -309.7 | -2.42 | 0.80 | 206.6 | -259.4 |
| IS | RTH | close_to_nextopen | 5 | -28.3 | -28.4 | -2.33 | 0.80 | 1.9 | -54.7 |
| IS | RTH | moc_to_d5 | 5 | -296.3 | -323.8 | -1.94 | 0.80 | 269.9 | -322.7 |
| IS | RTH | entry_to_d5 | 5 | -106.6 | -241.4 | -0.45 | 0.60 | 80.2 | -133.0 |
| IS | RTH | pre_drift_ref | 5 | 113.5 | 20.4 | 0.73 | 0.40 | -139.9 | 87.1 |
| IS | AH | gap_ref | 94 | -72.0 | -13.5 | -2.41 | 0.62 | 44.8 | -99.1 |
| IS | AH | entry_to_close | 94 | -72.5 | -72.0 | -2.32 | 0.63 | 45.4 | -99.7 |
| IS | AH | entry_to_d5 | 94 | -31.3 | -17.5 | -0.47 | 0.51 | 4.1 | -58.5 |
| IS | AH | pre_drift_ref | 94 | -17.5 | -33.5 | -0.26 | 0.55 | -9.7 | -44.7 |
| IS | ALL | entry_to_close | 153 | -91.0 | -76.7 | -3.22 | 0.66 | 63.7 | -118.3 |
| IS | ALL | entry_to_d5 | 153 | -93.0 | -83.9 | -1.83 | 0.61 | 65.7 | -120.3 | 

## Event study: universe=liquid, split=abrupt (costs x1)

| period | session | window | n | mean_bps | median_bps | t_cl | hit_neg | short_net_bps | long_net_bps |
|---|---|---|---|---|---|---|---|---|---|
| HO | PRE | gap_ref | 12 | -439.7 | -219.1 | -2.23 | 0.75 | 414.2 | -465.2 |
| HO | PRE | entry_to_close | 12 | 17.6 | 58.4 | 0.13 | 0.33 | -43.1 | -7.9 |
| HO | PRE | entry_to_d5 | 12 | -213.7 | -214.8 | -0.98 | 0.67 | 188.2 | -239.2 |
| HO | PRE | pre_drift_ref | 12 | 189.8 | 12.6 | 1.00 | 0.50 | -215.3 | 164.3 |
| HO | AH | gap_ref | 16 | -196.9 | -200.9 | -2.73 | 0.81 | 170.2 | -223.5 |
| HO | AH | entry_to_close | 16 | -115.0 | -97.0 | -1.25 | 0.62 | 88.4 | -141.6 |
| HO | AH | entry_to_d5 | 16 | -152.8 | -60.1 | -0.53 | 0.50 | 126.2 | -179.4 |
| HO | AH | pre_drift_ref | 16 | -515.7 | -99.9 | -1.79 | 0.56 | 489.1 | -542.3 |
| HO | ALL | entry_to_close | 28 | -58.2 | -5.2 | -0.74 | 0.50 | 32.0 | -84.3 |
| HO | ALL | entry_to_d5 | 28 | -178.9 | -173.7 | -0.96 | 0.57 | 152.8 | -205.0 |
| IS | PRE | gap_ref | 22 | -138.7 | -50.2 | -1.41 | 0.68 | 111.7 | -165.7 |
| IS | PRE | entry_to_close | 22 | -74.6 | -40.9 | -0.56 | 0.59 | 47.6 | -101.6 |
| IS | PRE | entry_to_d5 | 22 | -320.6 | -188.1 | -2.57 | 0.82 | 293.6 | -347.6 |
| IS | PRE | pre_drift_ref | 22 | -41.2 | -8.2 | -0.56 | 0.55 | 14.2 | -68.2 |
| IS | RTH | open_close_ub | 2 | -49.1 | -49.1 |  | 1.00 | 22.1 | -76.1 |
| IS | RTH | entry_to_close | 2 | -104.4 | -104.4 |  | 0.50 | 77.4 | -131.4 |
| IS | RTH | close_to_nextopen | 2 | -7.9 | -7.9 |  | 0.50 | -19.1 | -34.9 |
| IS | RTH | moc_to_d5 | 2 | -127.5 | -127.5 |  | 0.50 | 100.5 | -154.5 |
| IS | RTH | entry_to_d5 | 2 | -30.3 | -30.3 |  | 0.50 | 3.3 | -57.3 |
| IS | RTH | pre_drift_ref | 2 | -60.9 | -60.9 |  | 0.50 | 33.9 | -87.9 |
| IS | AH | gap_ref | 32 | -141.9 | -27.1 | -2.18 | 0.66 | 114.6 | -169.3 |
| IS | AH | entry_to_close | 32 | -122.1 | -93.5 | -2.33 | 0.72 | 94.7 | -149.4 |
| IS | AH | entry_to_d5 | 32 | -124.5 | -15.1 | -0.95 | 0.50 | 97.1 | -151.9 |
| IS | AH | pre_drift_ref | 32 | -75.3 | -53.6 | -0.67 | 0.59 | 48.0 | -102.7 |
| IS | ALL | entry_to_close | 56 | -102.8 | -74.3 | -1.72 | 0.66 | 75.6 | -130.0 |
| IS | ALL | entry_to_d5 | 56 | -198.2 | -163.5 | -2.12 | 0.62 | 171.0 | -225.4 | 

## Event study: universe=liquid, split=planned (costs x1)

| period | session | window | n | mean_bps | median_bps | t_cl | hit_neg | short_net_bps | long_net_bps |
|---|---|---|---|---|---|---|---|---|---|
| HO | PRE | gap_ref | 12 | -74.6 | -62.4 | -0.61 | 0.67 | 47.1 | -102.1 |
| HO | PRE | entry_to_close | 12 | -70.8 | 24.6 | -0.56 | 0.42 | 43.3 | -98.3 |
| HO | PRE | entry_to_d5 | 12 | -259.0 | -335.0 | -1.94 | 0.75 | 231.5 | -286.5 |
| HO | PRE | pre_drift_ref | 12 | -61.5 | -156.3 | -0.88 | 0.67 | 34.0 | -89.0 |
| HO | RTH | open_close_ub | 1 | 108.7 | 108.7 |  | 0.00 | -138.7 | 78.7 |
| HO | RTH | entry_to_close | 1 | 182.2 | 182.2 |  | 0.00 | -212.2 | 152.2 |
| HO | RTH | close_to_nextopen | 1 | 55.9 | 55.9 |  | 0.00 | -85.9 | 25.9 |
| HO | RTH | moc_to_d5 | 1 | 647.9 | 647.9 |  | 0.00 | -677.9 | 617.9 |
| HO | RTH | entry_to_d5 | 1 | 707.7 | 707.7 |  | 0.00 | -737.7 | 677.7 |
| HO | RTH | pre_drift_ref | 1 | 98.8 | 98.8 |  | 0.00 | -128.8 | 68.8 |
| HO | AH | gap_ref | 26 | -155.2 | -85.5 | -1.47 | 0.69 | 128.0 | -182.5 |
| HO | AH | entry_to_close | 26 | -43.2 | 39.4 | -0.43 | 0.42 | 16.0 | -70.5 |
| HO | AH | entry_to_d5 | 26 | -288.2 | -214.7 | -2.07 | 0.65 | 261.0 | -315.5 |
| HO | AH | pre_drift_ref | 26 | -16.4 | -154.9 | -0.13 | 0.58 | -10.8 | -43.7 |
| HO | ALL | entry_to_close | 39 | -45.9 | 39.0 | -0.60 | 0.41 | 18.5 | -73.3 |
| HO | ALL | entry_to_d5 | 39 | -253.7 | -251.5 | -2.54 | 0.67 | 226.3 | -281.1 |
| IS | PRE | gap_ref | 32 | -105.3 | -21.1 | -2.13 | 0.72 | 77.3 | -133.2 |
| IS | PRE | entry_to_close | 32 | -134.5 | -103.2 | -3.30 | 0.78 | 106.5 | -162.4 |
| IS | PRE | entry_to_d5 | 32 | -115.7 | -147.3 | -1.23 | 0.75 | 87.7 | -143.6 |
| IS | PRE | pre_drift_ref | 32 | 72.0 | 19.6 | 1.09 | 0.47 | -99.9 | 44.0 |
| IS | RTH | open_close_ub | 3 | -119.6 | -13.8 | -1.04 | 0.67 | 93.6 | -145.6 |
| IS | RTH | entry_to_close | 3 | -318.7 | -309.7 | -4.63 | 1.00 | 292.7 | -344.7 |
| IS | RTH | close_to_nextopen | 3 | -41.9 | -34.2 | -3.84 | 1.00 | 15.9 | -67.9 |
| IS | RTH | moc_to_d5 | 3 | -408.9 | -347.4 | -1.84 | 1.00 | 382.9 | -434.9 |
| IS | RTH | entry_to_d5 | 3 | -157.6 | -293.2 | -0.38 | 0.67 | 131.6 | -183.6 |
| IS | RTH | pre_drift_ref | 3 | 229.8 | 362.8 | 0.92 | 0.33 | -255.8 | 203.8 |
| IS | AH | gap_ref | 60 | -23.8 | -5.7 | -0.83 | 0.58 | -3.4 | -51.0 |
| IS | AH | entry_to_close | 60 | -70.4 | -49.8 | -1.99 | 0.60 | 43.2 | -97.6 |
| IS | AH | entry_to_d5 | 60 | 2.4 | -21.4 | 0.03 | 0.52 | -29.6 | -24.8 |
| IS | AH | pre_drift_ref | 60 | 12.9 | -15.0 | 0.15 | 0.53 | -40.1 | -14.3 |
| IS | ALL | entry_to_close | 95 | -99.8 | -89.5 | -3.73 | 0.67 | 72.4 | -127.2 |
| IS | ALL | entry_to_d5 | 95 | -42.4 | -83.4 | -0.75 | 0.60 | 15.0 | -69.8 | 

## Event study: universe=all_px, split=all (costs x1)

| period | session | window | n | mean_bps | median_bps | t_cl | hit_neg | short_net_bps | long_net_bps |
|---|---|---|---|---|---|---|---|---|---|
| HO | PRE | gap_ref | 52 | -241.7 | -100.3 | -2.52 | 0.71 | 189.1 | -294.3 |
| HO | PRE | entry_to_close | 52 | -188.4 | -46.6 | -1.53 | 0.56 | 135.8 | -241.0 |
| HO | PRE | entry_to_d5 | 52 | -276.2 | -225.9 | -2.66 | 0.71 | 223.6 | -328.9 |
| HO | PRE | pre_drift_ref | 52 | 100.0 | 22.7 | 0.72 | 0.48 | -152.6 | 47.4 |
| HO | RTH | open_close_ub | 7 | 187.0 | 103.3 | 1.65 | 0.14 | -269.8 | 104.1 |
| HO | RTH | entry_to_close | 7 | -383.3 | -310.0 | -1.77 | 0.57 | 300.5 | -466.2 |
| HO | RTH | close_to_nextopen | 7 | 48.6 | -57.3 | 0.15 | 0.57 | -131.4 | -34.3 |
| HO | RTH | moc_to_d5 | 7 | -204.6 | -428.5 | -0.32 | 0.71 | 121.8 | -287.5 |
| HO | RTH | entry_to_d5 | 7 | -282.0 | -417.4 | -1.09 | 0.71 | 199.2 | -364.9 |
| HO | RTH | pre_drift_ref | 7 | -88.5 | -94.9 | -0.63 | 0.71 | 5.6 | -171.3 |
| HO | AH | gap_ref | 106 | -143.1 | -88.7 | -2.17 | 0.71 | 83.6 | -202.6 |
| HO | AH | entry_to_close | 106 | -9.0 | -31.6 | -0.14 | 0.54 | -50.6 | -68.5 |
| HO | AH | entry_to_d5 | 106 | -142.9 | -18.6 | -1.25 | 0.51 | 83.3 | -202.4 |
| HO | AH | pre_drift_ref | 106 | -95.4 | -121.7 | -0.82 | 0.57 | 35.9 | -154.9 |
| HO | ALL | entry_to_close | 165 | -81.4 | -43.0 | -1.42 | 0.55 | 23.1 | -139.7 |
| HO | ALL | entry_to_d5 | 165 | -190.8 | -154.1 | -2.28 | 0.58 | 132.5 | -249.1 |
| IS | PRE | gap_ref | 140 | -122.4 | -30.1 | -1.80 | 0.65 | 62.5 | -182.3 |
| IS | PRE | entry_to_close | 140 | -193.5 | -87.5 | -2.96 | 0.64 | 133.6 | -253.4 |
| IS | PRE | entry_to_d5 | 140 | -354.3 | -203.4 | -3.83 | 0.73 | 294.4 | -414.2 |
| IS | PRE | pre_drift_ref | 140 | -90.6 | -41.5 | -1.01 | 0.57 | 30.7 | -150.5 |
| IS | RTH | open_close_ub | 34 | -176.6 | -28.1 | -0.98 | 0.59 | 88.8 | -264.3 |
| IS | RTH | entry_to_close | 34 | -86.7 | -40.6 | -0.70 | 0.62 | -1.0 | -174.4 |
| IS | RTH | close_to_nextopen | 34 | 192.4 | 7.7 | 1.12 | 0.41 | -280.1 | 104.7 |
| IS | RTH | moc_to_d5 | 34 | 325.9 | 100.4 | 1.08 | 0.41 | -413.6 | 238.2 |
| IS | RTH | entry_to_d5 | 34 | 512.9 | -12.4 | 1.74 | 0.53 | -600.6 | 425.2 |
| IS | RTH | pre_drift_ref | 34 | -150.5 | -26.1 | -0.80 | 0.53 | 62.8 | -238.2 |
| IS | AH | gap_ref | 274 | -31.8 | -12.0 | -0.78 | 0.57 | -33.0 | -96.6 |
| IS | AH | entry_to_close | 274 | -101.7 | -35.0 | -2.74 | 0.58 | 36.9 | -166.5 |
| IS | AH | entry_to_d5 | 274 | -51.8 | -69.5 | -0.68 | 0.57 | -13.0 | -116.6 |
| IS | AH | pre_drift_ref | 274 | -192.3 | -61.3 | -2.58 | 0.56 | 127.5 | -257.1 |
| IS | ALL | entry_to_close | 448 | -129.2 | -54.1 | -4.06 | 0.60 | 64.2 | -194.2 |
| IS | ALL | entry_to_d5 | 448 | -103.5 | -120.8 | -1.73 | 0.61 | 38.4 | -168.5 | 

## Event study: universe=all_px, split=abrupt (costs x1)

| period | session | window | n | mean_bps | median_bps | t_cl | hit_neg | short_net_bps | long_net_bps |
|---|---|---|---|---|---|---|---|---|---|
| HO | PRE | gap_ref | 29 | -345.0 | -114.5 | -2.29 | 0.69 | 288.3 | -401.8 |
| HO | PRE | entry_to_close | 29 | -340.9 | -176.3 | -1.69 | 0.59 | 284.2 | -397.7 |
| HO | PRE | entry_to_d5 | 29 | -340.4 | -217.7 | -2.13 | 0.69 | 283.7 | -397.2 |
| HO | PRE | pre_drift_ref | 29 | -45.8 | 26.9 | -0.26 | 0.45 | -11.0 | -102.5 |
| HO | RTH | open_close_ub | 5 | 225.6 | 103.3 | 1.44 | 0.20 | -325.6 | 125.6 |
| HO | RTH | entry_to_close | 5 | -511.1 | -666.8 | -1.83 | 0.60 | 411.1 | -611.1 |
| HO | RTH | close_to_nextopen | 5 | 56.4 | -151.9 | 0.12 | 0.80 | -156.4 | -43.6 |
| HO | RTH | moc_to_d5 | 5 | -330.3 | -550.9 | -0.37 | 0.80 | 230.3 | -430.3 |
| HO | RTH | entry_to_d5 | 5 | -452.9 | -521.0 | -1.63 | 0.80 | 352.9 | -552.9 |
| HO | RTH | pre_drift_ref | 5 | -139.9 | -95.4 | -0.68 | 0.80 | 39.9 | -239.9 |
| HO | AH | gap_ref | 52 | -114.1 | -60.6 | -1.44 | 0.69 | 42.4 | -185.9 |
| HO | AH | entry_to_close | 52 | -76.1 | -100.5 | -0.75 | 0.69 | 4.4 | -147.8 |
| HO | AH | entry_to_d5 | 52 | -316.6 | -120.2 | -1.59 | 0.54 | 244.9 | -388.3 |
| HO | AH | pre_drift_ref | 52 | -127.1 | -186.3 | -0.58 | 0.60 | 55.4 | -198.8 |
| HO | ALL | entry_to_close | 86 | -190.7 | -102.7 | -2.02 | 0.65 | 122.4 | -259.0 |
| HO | ALL | entry_to_d5 | 86 | -332.6 | -195.8 | -2.48 | 0.60 | 264.2 | -400.9 |
| IS | PRE | gap_ref | 78 | -116.4 | -39.3 | -1.05 | 0.67 | 48.4 | -184.3 |
| IS | PRE | entry_to_close | 78 | -279.7 | -84.2 | -2.52 | 0.63 | 211.7 | -347.6 |
| IS | PRE | entry_to_d5 | 78 | -483.5 | -406.8 | -3.26 | 0.73 | 415.5 | -551.5 |
| IS | PRE | pre_drift_ref | 78 | -231.5 | -110.6 | -2.25 | 0.63 | 163.6 | -299.5 |
| IS | RTH | open_close_ub | 26 | -193.6 | -28.1 | -0.82 | 0.58 | 101.1 | -286.1 |
| IS | RTH | entry_to_close | 26 | -78.8 | -22.3 | -0.49 | 0.58 | -13.7 | -171.2 |
| IS | RTH | close_to_nextopen | 26 | 242.2 | 7.7 | 1.07 | 0.39 | -334.7 | 149.7 |
| IS | RTH | moc_to_d5 | 26 | 456.6 | 127.2 | 1.17 | 0.39 | -549.0 | 364.1 |
| IS | RTH | entry_to_d5 | 26 | 700.4 | 21.4 | 1.70 | 0.46 | -792.8 | 607.9 |
| IS | RTH | pre_drift_ref | 26 | -205.8 | -85.1 | -0.85 | 0.58 | 113.3 | -298.2 |
| IS | AH | gap_ref | 156 | -24.3 | -18.9 | -0.37 | 0.55 | -50.2 | -98.9 |
| IS | AH | entry_to_close | 156 | -154.0 | -42.2 | -2.74 | 0.59 | 79.5 | -228.6 |
| IS | AH | entry_to_d5 | 156 | -93.6 | -128.0 | -0.82 | 0.57 | 19.1 | -168.2 |
| IS | AH | pre_drift_ref | 156 | -277.0 | -79.9 | -2.33 | 0.58 | 202.4 | -351.5 |
| IS | ALL | entry_to_close | 260 | -184.2 | -63.2 | -3.68 | 0.60 | 109.8 | -258.6 |
| IS | ALL | entry_to_d5 | 260 | -131.2 | -181.0 | -1.40 | 0.61 | 56.8 | -205.5 | 

## Event study: universe=all_px, split=planned (costs x1)

| period | session | window | n | mean_bps | median_bps | t_cl | hit_neg | short_net_bps | long_net_bps |
|---|---|---|---|---|---|---|---|---|---|
| HO | PRE | gap_ref | 22 | -77.3 | -71.3 | -1.06 | 0.73 | 30.0 | -124.6 |
| HO | PRE | entry_to_close | 22 | 18.1 | 2.3 | 0.15 | 0.50 | -65.3 | -29.2 |
| HO | PRE | entry_to_d5 | 22 | -172.3 | -218.4 | -1.46 | 0.73 | 125.0 | -219.5 |
| HO | PRE | pre_drift_ref | 22 | 255.7 | -29.4 | 1.14 | 0.55 | -303.0 | 208.5 |
| HO | RTH | open_close_ub | 2 | 90.4 | 90.4 |  | 0.00 | -130.4 | 50.4 |
| HO | RTH | entry_to_close | 2 | -63.9 | -63.9 |  | 0.50 | 23.9 | -103.9 |
| HO | RTH | close_to_nextopen | 2 | 29.0 | 29.0 |  | 0.00 | -69.0 | -11.0 |
| HO | RTH | moc_to_d5 | 2 | 109.7 | 109.7 |  | 0.50 | -149.7 | 69.7 |
| HO | RTH | entry_to_d5 | 2 | 145.2 | 145.2 |  | 0.50 | -185.2 | 105.2 |
| HO | RTH | pre_drift_ref | 2 | 40.2 | 40.2 |  | 0.50 | -80.2 | 0.2 |
| HO | AH | gap_ref | 54 | -170.9 | -106.7 | -1.59 | 0.72 | 123.2 | -218.7 |
| HO | AH | entry_to_close | 54 | 55.7 | 48.0 | 0.75 | 0.39 | -103.4 | 8.0 |
| HO | AH | entry_to_d5 | 54 | 24.5 | 62.4 | 0.21 | 0.48 | -72.2 | -23.3 |
| HO | AH | pre_drift_ref | 54 | -64.8 | -88.2 | -0.69 | 0.56 | 17.1 | -112.6 |
| HO | ALL | entry_to_close | 78 | 42.0 | 30.8 | 0.68 | 0.42 | -89.4 | -5.4 |
| HO | ALL | entry_to_d5 | 78 | -27.9 | -79.7 | -0.31 | 0.55 | -19.5 | -75.3 |
| IS | PRE | gap_ref | 60 | -136.3 | -18.9 | -2.06 | 0.63 | 88.2 | -184.4 |
| IS | PRE | entry_to_close | 60 | -80.8 | -73.4 | -1.74 | 0.63 | 32.7 | -128.8 |
| IS | PRE | entry_to_d5 | 60 | -176.4 | -147.3 | -1.43 | 0.72 | 128.4 | -224.5 |
| IS | PRE | pre_drift_ref | 60 | 115.2 | 18.5 | 0.73 | 0.48 | -163.3 | 67.2 |
| IS | RTH | open_close_ub | 8 | -121.1 | -51.0 | -1.81 | 0.62 | 48.9 | -193.4 |
| IS | RTH | entry_to_close | 8 | -112.5 | -99.6 | -1.56 | 0.75 | 40.3 | -184.8 |
| IS | RTH | close_to_nextopen | 8 | 30.7 | 9.3 | 1.02 | 0.50 | -103.0 | -41.5 |
| IS | RTH | moc_to_d5 | 8 | -98.9 | 14.1 | -0.75 | 0.50 | 26.7 | -171.2 |
| IS | RTH | entry_to_d5 | 8 | -96.3 | -96.4 | -0.70 | 0.75 | 24.1 | -168.6 |
| IS | RTH | pre_drift_ref | 8 | 29.1 | 95.4 | 0.17 | 0.38 | -101.3 | -43.2 |
| IS | AH | gap_ref | 114 | -50.6 | -8.2 | -1.27 | 0.58 | -1.4 | -102.7 |
| IS | AH | entry_to_close | 114 | -44.2 | -26.8 | -1.01 | 0.56 | -7.9 | -96.2 |
| IS | AH | entry_to_d5 | 114 | 1.3 | -54.7 | 0.01 | 0.55 | -53.4 | -50.7 |
| IS | AH | pre_drift_ref | 114 | -94.9 | -22.4 | -1.33 | 0.54 | 42.9 | -147.0 |
| IS | ALL | entry_to_close | 182 | -59.2 | -45.6 | -1.88 | 0.59 | 7.6 | -110.9 |
| IS | ALL | entry_to_d5 | 182 | -61.6 | -83.7 | -0.89 | 0.61 | 9.9 | -113.2 | 

## Splits, pooled first tradable entry (session=ALL)

### universe=liquid

| split | window | period | n | mean_bps | median_bps | t_cl | hit_neg | short_net_bps | short_net_t |
|---|---|---|---|---|---|---|---|---|---|
| CEO | entry_to_close | HO | 43 | -51.0 | 0.2 | -0.70 | 0.49 | 24.0 | 0.33 |
| CEO | entry_to_close | IS | 90 | -99.3 | -105.8 | -2.41 | 0.71 | 71.9 | 1.75 |
| CFO | entry_to_close | HO | 24 | -51.2 | 32.3 | -0.65 | 0.38 | 24.4 | 0.31 |
| CFO | entry_to_close | IS | 63 | -79.2 | -29.1 | -2.16 | 0.59 | 52.1 | 1.42 |
| abrupt | entry_to_close | HO | 28 | -58.2 | -5.2 | -0.74 | 0.50 | 32.0 | 0.41 |
| abrupt | entry_to_close | IS | 56 | -102.8 | -74.3 | -1.72 | 0.66 | 75.6 | 1.27 |
| abrupt_clean | entry_to_close | HO | 22 | -28.4 | 20.2 | -0.33 | 0.46 | 2.2 | 0.03 |
| abrupt_clean | entry_to_close | IS | 45 | -136.9 | -76.7 | -2.49 | 0.64 | 109.5 | 1.99 |
| abrupt_resignation | entry_to_close | HO | 24 | -30.6 | 53.1 | -0.36 | 0.46 | 4.4 | 0.05 |
| abrupt_resignation | entry_to_close | IS | 48 | -127.6 | -77.0 | -1.95 | 0.65 | 100.4 | 1.53 |
| all | entry_to_close | HO | 67 | -51.0 | 20.4 | -0.94 | 0.45 | 24.2 | 0.45 |
| all | entry_to_close | IS | 153 | -91.0 | -76.7 | -3.22 | 0.66 | 63.7 | 2.25 |
| clean | entry_to_close | HO | 58 | -20.9 | 32.3 | -0.47 | 0.41 | -5.9 | -0.13 |
| clean | entry_to_close | IS | 136 | -99.8 | -73.2 | -3.96 | 0.65 | 72.4 | 2.87 |
| confounded | entry_to_close | HO | 9 | -245.4 | -223.8 | -0.83 | 0.67 | 218.0 | 0.74 |
| confounded | entry_to_close | IS | 17 | -21.3 | -166.2 | -0.13 | 0.77 | -5.5 | -0.04 |
| death_health | entry_to_close | IS | 2 | 655.3 | 655.3 |  | 0.00 | -679.3 |  |
| eff_imm | entry_to_close | HO | 24 | -96.3 | -138.9 | -1.04 | 0.54 | 69.8 | 0.76 |
| eff_imm | entry_to_close | IS | 45 | -32.6 | -66.8 | -0.46 | 0.60 | 5.8 | 0.08 |
| investigation | entry_to_close | HO | 16 | 89.6 | 58.4 | 0.70 | 0.38 | -115.5 | -0.90 |
| investigation | entry_to_close | IS | 23 | 28.7 | -55.7 | 0.28 | 0.56 | -56.3 | -0.55 |
| not_eff_imm | entry_to_close | HO | 43 | -25.8 | 39.0 | -0.38 | 0.40 | -1.3 | -0.02 |
| not_eff_imm | entry_to_close | IS | 108 | -115.4 | -94.8 | -4.18 | 0.69 | 87.9 | 3.19 |
| planned | entry_to_close | HO | 39 | -45.9 | 39.0 | -0.60 | 0.41 | 18.5 | 0.24 |
| planned | entry_to_close | IS | 95 | -99.8 | -89.5 | -3.73 | 0.67 | 72.4 | 2.71 |
| termination | entry_to_close | HO | 4 | -223.2 | -140.6 | -1.48 | 0.75 | 197.7 | 1.32 |
| termination | entry_to_close | IS | 8 | 45.9 | -71.5 | 0.33 | 0.75 | -73.6 | -0.53 |
| CEO | entry_to_d5 | HO | 43 | -276.1 | -333.5 | -2.55 | 0.65 | 249.2 | 2.31 |
| CEO | entry_to_d5 | IS | 90 | -91.3 | -136.2 | -1.58 | 0.64 | 63.9 | 1.11 |
| CFO | entry_to_d5 | HO | 24 | -126.3 | -83.6 | -0.67 | 0.58 | 99.5 | 0.53 |
| CFO | entry_to_d5 | IS | 63 | -95.5 | -63.4 | -1.09 | 0.56 | 68.4 | 0.78 |
| abrupt | entry_to_d5 | HO | 28 | -178.9 | -173.7 | -0.96 | 0.57 | 152.8 | 0.82 |
| abrupt | entry_to_d5 | IS | 56 | -198.2 | -163.5 | -2.12 | 0.62 | 171.0 | 1.83 |
| abrupt_clean | entry_to_d5 | HO | 22 | -279.0 | -214.8 | -1.30 | 0.64 | 252.8 | 1.18 |
| abrupt_clean | entry_to_d5 | IS | 45 | -158.7 | -125.2 | -1.54 | 0.60 | 131.3 | 1.28 |
| abrupt_resignation | entry_to_d5 | HO | 24 | -4.7 | -9.4 | -0.03 | 0.50 | -21.6 | -0.14 |
| abrupt_resignation | entry_to_d5 | IS | 48 | -244.6 | -188.1 | -2.54 | 0.62 | 217.5 | 2.26 |
| all | entry_to_d5 | HO | 67 | -222.4 | -212.0 | -2.29 | 0.63 | 195.6 | 2.02 |
| all | entry_to_d5 | IS | 153 | -93.0 | -83.9 | -1.83 | 0.61 | 65.7 | 1.29 |
| clean | entry_to_d5 | HO | 58 | -248.9 | -234.6 | -2.44 | 0.66 | 222.1 | 2.18 |
| clean | entry_to_d5 | IS | 136 | -64.0 | -74.0 | -1.24 | 0.59 | 36.7 | 0.71 |
| confounded | entry_to_d5 | HO | 9 | -52.2 | 217.4 | -0.16 | 0.44 | 24.8 | 0.08 |
| confounded | entry_to_d5 | IS | 17 | -324.9 | -205.5 | -2.15 | 0.77 | 298.1 | 1.98 |
| death_health | entry_to_d5 | IS | 2 | 449.0 | 449.0 |  | 0.50 | -473.0 |  |
| eff_imm | entry_to_d5 | HO | 24 | -256.0 | -214.8 | -1.23 | 0.62 | 229.5 | 1.10 |
| eff_imm | entry_to_d5 | IS | 45 | -143.9 | -57.1 | -1.45 | 0.60 | 117.1 | 1.18 |
| investigation | entry_to_d5 | HO | 16 | -232.1 | -350.2 | -1.31 | 0.62 | 206.2 | 1.17 |
| investigation | entry_to_d5 | IS | 23 | -121.0 | -177.4 | -1.19 | 0.65 | 93.4 | 0.92 |
| not_eff_imm | entry_to_d5 | HO | 43 | -203.7 | -202.6 | -2.11 | 0.63 | 176.7 | 1.83 |
| not_eff_imm | entry_to_d5 | IS | 108 | -71.8 | -85.0 | -1.27 | 0.61 | 44.3 | 0.79 |
| planned | entry_to_d5 | HO | 39 | -253.7 | -251.5 | -2.54 | 0.67 | 226.3 | 2.27 |
| planned | entry_to_d5 | IS | 95 | -42.4 | -83.4 | -0.75 | 0.60 | 15.0 | 0.26 |
| termination | entry_to_d5 | HO | 4 | -1224.1 | -583.7 | -1.59 | 1.00 | 1198.6 | 1.56 |
| termination | entry_to_d5 | IS | 8 | 80.6 | -25.2 | 0.38 | 0.62 | -108.4 | -0.51 | 

### universe=all_px

| split | window | period | n | mean_bps | median_bps | t_cl | hit_neg | short_net_bps | short_net_t |
|---|---|---|---|---|---|---|---|---|---|
| CEO | entry_to_close | HO | 92 | -47.3 | -44.1 | -0.52 | 0.54 | -9.2 | -0.10 |
| CEO | entry_to_close | IS | 249 | -119.0 | -69.6 | -2.78 | 0.61 | 56.1 | 1.31 |
| CFO | entry_to_close | HO | 73 | -124.3 | -30.2 | -1.98 | 0.55 | 63.7 | 1.02 |
| CFO | entry_to_close | IS | 199 | -142.0 | -35.5 | -2.98 | 0.58 | 74.4 | 1.56 |
| abrupt | entry_to_close | HO | 86 | -190.7 | -102.7 | -2.02 | 0.65 | 122.4 | 1.30 |
| abrupt | entry_to_close | IS | 260 | -184.2 | -63.2 | -3.68 | 0.60 | 109.8 | 2.19 |
| abrupt_clean | entry_to_close | HO | 75 | -148.4 | -101.5 | -1.55 | 0.63 | 78.8 | 0.82 |
| abrupt_clean | entry_to_close | IS | 226 | -161.0 | -63.2 | -3.16 | 0.58 | 85.3 | 1.67 |
| abrupt_resignation | entry_to_close | HO | 79 | -179.1 | -99.5 | -1.75 | 0.63 | 109.2 | 1.07 |
| abrupt_resignation | entry_to_close | IS | 237 | -183.6 | -48.4 | -3.39 | 0.58 | 108.4 | 2.00 |
| all | entry_to_close | HO | 165 | -81.4 | -43.0 | -1.42 | 0.55 | 23.1 | 0.40 |
| all | entry_to_close | IS | 448 | -129.2 | -54.1 | -4.06 | 0.60 | 64.2 | 2.02 |
| clean | entry_to_close | HO | 146 | -70.3 | -29.1 | -1.27 | 0.53 | 11.2 | 0.20 |
| clean | entry_to_close | IS | 399 | -110.1 | -53.7 | -3.49 | 0.59 | 44.8 | 1.42 |
| confounded | entry_to_close | HO | 19 | -166.4 | -64.9 | -0.61 | 0.63 | 114.5 | 0.42 |
| confounded | entry_to_close | IS | 49 | -285.3 | -76.5 | -2.04 | 0.67 | 222.6 | 1.60 |
| death_health | entry_to_close | HO | 1 | -307.1 | -307.1 |  | 1.00 | 257.1 |  |
| death_health | entry_to_close | IS | 6 | 129.8 | -52.6 | 0.64 | 0.67 | -196.2 | -1.01 |
| eff_imm | entry_to_close | HO | 72 | -164.7 | -107.3 | -1.67 | 0.65 | 95.9 | 0.97 |
| eff_imm | entry_to_close | IS | 216 | -164.1 | -49.1 | -2.92 | 0.59 | 88.9 | 1.58 |
| investigation | entry_to_close | HO | 28 | 187.4 | 99.2 | 1.54 | 0.39 | -234.7 | -1.91 |
| investigation | entry_to_close | IS | 62 | -85.4 | -57.0 | -1.07 | 0.56 | 22.9 | 0.29 |
| not_eff_imm | entry_to_close | HO | 93 | -16.9 | 15.1 | -0.27 | 0.46 | -33.3 | -0.53 |
| not_eff_imm | entry_to_close | IS | 232 | -96.8 | -56.1 | -2.98 | 0.61 | 41.2 | 1.26 |
| planned | entry_to_close | HO | 78 | 42.0 | 30.8 | 0.68 | 0.42 | -89.4 | -1.44 |
| planned | entry_to_close | IS | 182 | -59.2 | -45.6 | -1.88 | 0.59 | 7.6 | 0.24 |
| termination | entry_to_close | HO | 7 | -321.7 | -255.8 | -3.04 | 0.86 | 271.4 | 2.78 |
| termination | entry_to_close | IS | 23 | -190.3 | -143.5 | -1.87 | 0.83 | 125.0 | 1.24 |
| CEO | entry_to_d5 | HO | 92 | -208.8 | -198.4 | -2.22 | 0.61 | 152.3 | 1.63 |
| CEO | entry_to_d5 | IS | 249 | -35.3 | -111.0 | -0.41 | 0.62 | -27.6 | -0.32 |
| CFO | entry_to_d5 | HO | 73 | -168.0 | -72.8 | -1.26 | 0.55 | 107.4 | 0.81 |
| CFO | entry_to_d5 | IS | 199 | -188.7 | -129.8 | -2.43 | 0.60 | 121.1 | 1.56 |
| abrupt | entry_to_d5 | HO | 86 | -332.6 | -195.8 | -2.48 | 0.60 | 264.2 | 1.97 |
| abrupt | entry_to_d5 | IS | 260 | -131.2 | -181.0 | -1.40 | 0.61 | 56.8 | 0.61 |
| abrupt_clean | entry_to_d5 | HO | 75 | -337.5 | -179.5 | -2.32 | 0.61 | 267.9 | 1.84 |
| abrupt_clean | entry_to_d5 | IS | 226 | -112.5 | -165.7 | -1.18 | 0.61 | 36.8 | 0.39 |
| abrupt_resignation | entry_to_d5 | HO | 79 | -271.8 | -104.9 | -1.97 | 0.57 | 201.8 | 1.47 |
| abrupt_resignation | entry_to_d5 | IS | 237 | -112.4 | -154.0 | -1.11 | 0.60 | 37.2 | 0.37 |
| all | entry_to_d5 | HO | 165 | -190.8 | -154.1 | -2.28 | 0.58 | 132.5 | 1.58 |
| all | entry_to_d5 | IS | 448 | -103.5 | -120.8 | -1.73 | 0.61 | 38.4 | 0.64 |
| clean | entry_to_d5 | HO | 146 | -208.7 | -154.2 | -2.41 | 0.60 | 149.6 | 1.72 |
| clean | entry_to_d5 | IS | 399 | -74.5 | -118.1 | -1.25 | 0.61 | 9.2 | 0.15 |
| confounded | entry_to_d5 | HO | 19 | -53.0 | 47.5 | -0.20 | 0.47 | 1.2 | 0.00 |
| confounded | entry_to_d5 | IS | 49 | -339.7 | -184.6 | -1.31 | 0.61 | 276.9 | 1.06 |
| death_health | entry_to_d5 | HO | 1 | -702.5 | -702.5 |  | 1.00 | 652.5 |  |
| death_health | entry_to_d5 | IS | 6 | -173.8 | -218.7 | -0.66 | 0.83 | 107.4 | 0.42 |
| eff_imm | entry_to_d5 | HO | 72 | -281.6 | -96.3 | -1.85 | 0.57 | 212.9 | 1.40 |
| eff_imm | entry_to_d5 | IS | 216 | -93.9 | -135.1 | -0.87 | 0.61 | 18.7 | 0.17 |
| investigation | entry_to_d5 | HO | 28 | -264.8 | -242.8 | -1.09 | 0.57 | 217.6 | 0.90 |
| investigation | entry_to_d5 | IS | 62 | -240.3 | -116.0 | -1.83 | 0.58 | 177.8 | 1.35 |
| not_eff_imm | entry_to_d5 | HO | 93 | -120.5 | -170.1 | -1.49 | 0.59 | 70.2 | 0.87 |
| not_eff_imm | entry_to_d5 | IS | 232 | -112.4 | -105.9 | -1.70 | 0.62 | 56.8 | 0.86 |
| planned | entry_to_d5 | HO | 78 | -27.9 | -79.7 | -0.31 | 0.55 | -19.5 | -0.22 |
| planned | entry_to_d5 | IS | 182 | -61.6 | -83.7 | -0.89 | 0.61 | 9.9 | 0.14 |
| termination | entry_to_d5 | HO | 7 | -1018.7 | -639.2 | -2.34 | 1.00 | 968.4 | 2.22 |
| termination | entry_to_d5 | IS | 23 | -324.5 | -331.9 | -1.87 | 0.70 | 259.2 | 1.51 | 

## Cost stress (short side net), pooled entry->day5

| universe | split | period | cost_mult | n | mean_bps | cost_rt_bps | short_net_bps | short_net_t | long_net_bps |
|---|---|---|---|---|---|---|---|---|---|
| all_px | abrupt | HO | 1.0 | 86 | -332.6 | 68.3 | 264.2 | 1.97 | -400.9 |
| all_px | abrupt | HO | 2.0 | 86 | -332.6 | 136.7 | 195.9 | 1.47 | -469.2 |
| all_px | abrupt | HO | 3.0 | 86 | -332.6 | 205.0 | 127.6 | 0.96 | -537.5 |
| all_px | abrupt | IS | 1.0 | 260 | -131.2 | 74.4 | 56.8 | 0.61 | -205.5 |
| all_px | abrupt | IS | 2.0 | 260 | -131.2 | 148.7 | -17.6 | -0.19 | -279.9 |
| all_px | abrupt | IS | 3.0 | 260 | -131.2 | 223.1 | -91.9 | -0.98 | -354.3 |
| all_px | abrupt_clean | HO | 1.0 | 75 | -337.5 | 69.6 | 267.9 | 1.84 | -407.1 |
| all_px | abrupt_clean | HO | 2.0 | 75 | -337.5 | 139.2 | 198.3 | 1.37 | -476.7 |
| all_px | abrupt_clean | HO | 3.0 | 75 | -337.5 | 208.8 | 128.7 | 0.89 | -546.3 |
| all_px | abrupt_clean | IS | 1.0 | 226 | -112.5 | 75.7 | 36.8 | 0.39 | -188.2 |
| all_px | abrupt_clean | IS | 2.0 | 226 | -112.5 | 151.3 | -38.9 | -0.41 | -263.8 |
| all_px | abrupt_clean | IS | 3.0 | 226 | -112.5 | 227.0 | -114.5 | -1.20 | -339.5 |
| all_px | all | HO | 1.0 | 165 | -190.8 | 58.3 | 132.5 | 1.58 | -249.1 |
| all_px | all | HO | 2.0 | 165 | -190.8 | 116.7 | 74.1 | 0.88 | -307.4 |
| all_px | all | HO | 3.0 | 165 | -190.8 | 175.0 | 15.8 | 0.19 | -365.8 |
| all_px | all | IS | 1.0 | 448 | -103.5 | 65.0 | 38.4 | 0.64 | -168.5 |
| all_px | all | IS | 2.0 | 448 | -103.5 | 130.0 | -26.6 | -0.44 | -233.5 |
| all_px | all | IS | 3.0 | 448 | -103.5 | 195.1 | -91.6 | -1.53 | -298.5 |
| liquid | abrupt | HO | 1.0 | 28 | -178.9 | 26.1 | 152.8 | 0.82 | -205.0 |
| liquid | abrupt | HO | 2.0 | 28 | -178.9 | 52.3 | 126.6 | 0.68 | -231.2 |
| liquid | abrupt | HO | 3.0 | 28 | -178.9 | 78.4 | 100.5 | 0.54 | -257.3 |
| liquid | abrupt | IS | 1.0 | 56 | -198.2 | 27.2 | 171.0 | 1.83 | -225.4 |
| liquid | abrupt | IS | 2.0 | 56 | -198.2 | 54.4 | 143.7 | 1.54 | -252.6 |
| liquid | abrupt | IS | 3.0 | 56 | -198.2 | 81.6 | 116.5 | 1.25 | -279.8 |
| liquid | abrupt_clean | HO | 1.0 | 22 | -279.0 | 26.2 | 252.8 | 1.18 | -305.2 |
| liquid | abrupt_clean | HO | 2.0 | 22 | -279.0 | 52.4 | 226.7 | 1.06 | -331.4 |
| liquid | abrupt_clean | HO | 3.0 | 22 | -279.0 | 78.5 | 200.5 | 0.94 | -357.6 |
| liquid | abrupt_clean | IS | 1.0 | 45 | -158.7 | 27.3 | 131.3 | 1.28 | -186.0 |
| liquid | abrupt_clean | IS | 2.0 | 45 | -158.7 | 54.7 | 104.0 | 1.01 | -213.3 |
| liquid | abrupt_clean | IS | 3.0 | 45 | -158.7 | 82.0 | 76.7 | 0.75 | -240.7 |
| liquid | all | HO | 1.0 | 67 | -222.4 | 26.9 | 195.6 | 2.02 | -249.3 |
| liquid | all | HO | 2.0 | 67 | -222.4 | 53.7 | 168.7 | 1.74 | -276.2 |
| liquid | all | HO | 3.0 | 67 | -222.4 | 80.6 | 141.9 | 1.47 | -303.0 |
| liquid | all | IS | 1.0 | 153 | -93.0 | 27.3 | 65.7 | 1.29 | -120.3 |
| liquid | all | IS | 2.0 | 153 | -93.0 | 54.6 | 38.4 | 0.76 | -147.6 |
| liquid | all | IS | 3.0 | 153 | -93.0 | 81.9 | 11.1 | 0.22 | -174.9 | 

