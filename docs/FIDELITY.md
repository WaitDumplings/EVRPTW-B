# Fidelity of C++ VNS/TS on the Schneider E-VRPTW instances

After fixes to station-only routes and event labels, each of the 92 instances completed 1 full round. All 5,247 native candidates passed the shared replay tool with 0 rejections. The mean distance gap was **+0.098%** on the 31 instances that matched the paper's vehicle count. The other 61 instances have a separate table of vehicle counts and distances.

## Comparison protocol

The comparison uses the authors' 92 public instances and the standard VNS/TS column in Tables 5 (page 511) and 6 (page 513) of Schneider, Stenger and Goeke (2014). The paper prioritizes vehicle count, then distance, and reports the best of ten runs. This implementation optimizes distance and runs one round per instance with the same seed. [Authors' data](https://data.mendeley.com/datasets/h3mrm5dhxw/1) · [Published paper](https://doi.org/10.1287/trsc.2013.0490)

Inputs and default search parameters match the runs before the fix. Each instance used one physical core and seed 20261103. The batch ran up to 24 instances concurrently, down from 28 in the earlier batch. System load can affect per-instance wall time. A full round consists of the feasibility phase followed by 200 distance-phase VNS iterations. External hardware breakpoints at the native round entry and exit verified normal completion and actual iteration counts for each instance. Monotonic wall time includes observation overhead at those boundaries and excludes input parsing, debugger startup and offline replay. No run reached the 3,600-second safety limit. The updated binary's SHA-256 digest is `b91ff3706b14d12dac4a61379f07d0fc8c0dd94d0b3c4f608ed7c478122c01ad`.

Compute double-precision Euclidean arc distances from the original coordinates. Travel time equals distance divided by speed. Energy consumption equals distance times the consumption rate. Full recharge time equals energy added times the original charging time coefficient. An independent checker first verified start and end depots, customer coverage, capacity, time windows, energy, charging and total distance for each candidate. The shared replay tool then checked every candidate again. The table rounds replay distances to the paper's two decimal places. The percentage gap is the difference from the paper's distance divided by that reference distance, expressed as a percentage. The mean gives each instance with the same vehicle count equal weight. [Shared replay](../replay.py)

## Targeted reproduction of the fix

Before the fix, event 28 on c205_21 (TS iteration 38) included an empty route from the depot to the colocated station S0 and back. The corrected event retains the 5 vehicles serving customers, covers 697.402815 distance units and passes shared replay. A check of every raw event on all instances confirmed that the first feasible event carries `feasibility` and all later strict improvements carry `distance`. [Native implementation](../adapters/vns_ts_cpp/vns_ts.cpp)

## Comparison with the paper

| Customers | Instances with equal vehicle counts | Mean distance difference | Mean percentage gap | Shorter / equal / longer |
|---|---:|---:|---:|---:|
| 5, 10, 15 | 21 | +0.000 | +0.000% | 0 / 21 / 0 |
| 100 | 10 | +3.366 | +0.304% | 0 / 6 / 4 |
| All | 31 | +1.086 | +0.098% | 0 / 27 / 4 |

### Equal vehicle counts

| Instance | Customers | Vehicles | Replay distance | Published distance | Difference | Gap (%) | Full rounds | Round time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c208C5 | 5 | 1 | 158.48 | 158.48 | +0.00 | +0.000 | 1 | 0.5262 |
| r104C5 | 5 | 2 | 136.69 | 136.69 | +0.00 | +0.000 | 1 | 0.5574 |
| r105C5 | 5 | 2 | 156.08 | 156.08 | +0.00 | +0.000 | 1 | 0.4605 |
| r202C5 | 5 | 1 | 128.78 | 128.78 | +0.00 | +0.000 | 1 | 0.5515 |
| r203C5 | 5 | 1 | 179.06 | 179.06 | +0.00 | +0.000 | 1 | 0.6378 |
| rc204C5 | 5 | 1 | 176.39 | 176.39 | +0.00 | +0.000 | 1 | 0.6123 |
| rc208C5 | 5 | 1 | 167.98 | 167.98 | +0.00 | +0.000 | 1 | 0.6156 |
| c104C10 | 10 | 2 | 273.93 | 273.93 | +0.00 | +0.000 | 1 | 1.8626 |
| c205C10 | 10 | 2 | 228.28 | 228.28 | +0.00 | +0.000 | 1 | 1.3983 |
| r102C10 | 10 | 3 | 249.19 | 249.19 | +0.00 | +0.000 | 1 | 1.6808 |
| r203C10 | 10 | 1 | 218.21 | 218.21 | +0.00 | +0.000 | 1 | 2.3731 |
| rc102C10 | 10 | 4 | 423.51 | 423.51 | +0.00 | +0.000 | 1 | 3.1381 |
| rc108C10 | 10 | 3 | 345.93 | 345.93 | +0.00 | +0.000 | 1 | 1.6889 |
| rc205C10 | 10 | 2 | 325.98 | 325.98 | +0.00 | +0.000 | 1 | 1.8376 |
| c106C15 | 15 | 3 | 275.13 | 275.13 | +0.00 | +0.000 | 1 | 2.4443 |
| c208C15 | 15 | 2 | 300.55 | 300.55 | +0.00 | +0.000 | 1 | 3.1268 |
| r105C15 | 15 | 4 | 336.15 | 336.15 | +0.00 | +0.000 | 1 | 14.1829 |
| r202C15 | 15 | 2 | 358.00 | 358.00 | +0.00 | +0.000 | 1 | 6.0209 |
| rc103C15 | 15 | 4 | 397.67 | 397.67 | +0.00 | +0.000 | 1 | 3.5665 |
| rc108C15 | 15 | 3 | 370.25 | 370.25 | +0.00 | +0.000 | 1 | 3.6461 |
| rc202C15 | 15 | 2 | 394.39 | 394.39 | +0.00 | +0.000 | 1 | 5.5564 |
| c101_21 | 100 | 12 | 1059.31 | 1053.83 | +5.48 | +0.520 | 1 | 553.5251 |
| c201_21 | 100 | 4 | 647.10 | 645.16 | +1.94 | +0.301 | 1 | 134.0332 |
| c202_21 | 100 | 4 | 645.16 | 645.16 | +0.00 | +0.000 | 1 | 168.7691 |
| c203_21 | 100 | 4 | 644.98 | 644.98 | +0.00 | +0.000 | 1 | 170.4217 |
| c204_21 | 100 | 4 | 638.53 | 636.43 | +2.10 | +0.330 | 1 | 212.1689 |
| c205_21 | 100 | 4 | 641.13 | 641.13 | +0.00 | +0.000 | 1 | 122.2868 |
| c206_21 | 100 | 4 | 638.17 | 638.17 | +0.00 | +0.000 | 1 | 146.8047 |
| c207_21 | 100 | 4 | 638.17 | 638.17 | +0.00 | +0.000 | 1 | 156.9110 |
| c208_21 | 100 | 4 | 638.17 | 638.17 | +0.00 | +0.000 | 1 | 158.1392 |
| rc107_21 | 100 | 12 | 1300.03 | 1275.89 | +24.14 | +1.892 | 1 | 171.4234 |

### Different vehicle counts

This implementation used more vehicles than the paper on 61 instances and fewer vehicles on 0 instances.

| Instance | Customers | Vehicles here | Published vehicles | Replay distance | Published distance | Full rounds | Round time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| c101C5 | 5 | 3 | 2 | 247.15 | 257.75 | 1 | 0.4110 |
| c103C5 | 5 | 3 | 1 | 165.67 | 176.05 | 1 | 0.4658 |
| c206C5 | 5 | 2 | 1 | 236.58 | 242.55 | 1 | 0.5931 |
| rc105C5 | 5 | 3 | 2 | 238.05 | 241.30 | 1 | 0.5958 |
| rc108C5 | 5 | 2 | 1 | 253.93 | 253.93 | 1 | 0.7051 |
| c101C10 | 10 | 4 | 3 | 393.76 | 393.76 | 1 | 2.1927 |
| c202C10 | 10 | 2 | 1 | 243.20 | 304.06 | 1 | 1.8475 |
| r103C10 | 10 | 3 | 2 | 202.85 | 207.05 | 1 | 1.4767 |
| r201C10 | 10 | 3 | 1 | 217.68 | 241.51 | 1 | 1.7016 |
| rc201C10 | 10 | 3 | 1 | 310.06 | 412.86 | 1 | 1.8562 |
| c103C15 | 15 | 4 | 3 | 371.70 | 384.29 | 1 | 4.5169 |
| c202C15 | 15 | 3 | 2 | 376.79 | 383.61 | 1 | 3.7206 |
| r102C15 | 15 | 6 | 5 | 419.64 | 413.93 | 1 | 8.0709 |
| r209C15 | 15 | 2 | 1 | 293.20 | 313.24 | 1 | 5.3587 |
| rc204C15 | 15 | 2 | 1 | 310.58 | 384.86 | 1 | 6.6485 |
| c102_21 | 100 | 12 | 11 | 1024.74 | 1057.16 | 1 | 144.4233 |
| c103_21 | 100 | 11 | 10 | 1005.76 | 1041.55 | 1 | 127.4382 |
| c104_21 | 100 | 11 | 10 | 989.40 | 980.82 | 1 | 123.6252 |
| c105_21 | 100 | 12 | 11 | 1033.98 | 1075.37 | 1 | 137.8648 |
| c106_21 | 100 | 12 | 11 | 1027.47 | 1057.87 | 1 | 133.3032 |
| c107_21 | 100 | 12 | 11 | 1026.77 | 1031.56 | 1 | 109.8824 |
| c108_21 | 100 | 12 | 10 | 1025.50 | 1100.32 | 1 | 104.2382 |
| c109_21 | 100 | 11 | 10 | 999.12 | 1051.84 | 1 | 116.2017 |
| r101_21 | 100 | 21 | 18 | 1655.04 | 1672.55 | 1 | 401.3951 |
| r102_21 | 100 | 18 | 16 | 1499.72 | 1535.81 | 1 | 397.6967 |
| r103_21 | 100 | 15 | 13 | 1304.09 | 1299.64 | 1 | 285.2487 |
| r104_21 | 100 | 12 | 11 | 1092.24 | 1088.43 | 1 | 172.9042 |
| r105_21 | 100 | 17 | 14 | 1389.14 | 1473.59 | 1 | 368.9754 |
| r106_21 | 100 | 15 | 13 | 1297.88 | 1344.66 | 1 | 276.7309 |
| r107_21 | 100 | 13 | 12 | 1181.01 | 1154.52 | 1 | 192.0090 |
| r108_21 | 100 | 12 | 11 | 1072.16 | 1065.89 | 1 | 185.9552 |
| r109_21 | 100 | 14 | 12 | 1247.45 | 1294.05 | 1 | 175.3198 |
| r110_21 | 100 | 12 | 11 | 1125.94 | 1143.52 | 1 | 157.4547 |
| r111_21 | 100 | 13 | 12 | 1133.53 | 1124.06 | 1 | 212.6073 |
| r112_21 | 100 | 12 | 11 | 1048.74 | 1026.52 | 1 | 176.1571 |
| r201_21 | 100 | 7 | 3 | 1103.01 | 1264.82 | 1 | 93.9205 |
| r202_21 | 100 | 7 | 3 | 998.73 | 1052.32 | 1 | 104.0821 |
| r203_21 | 100 | 6 | 3 | 872.29 | 912.86 | 1 | 127.2552 |
| r204_21 | 100 | 4 | 2 | 738.60 | 790.57 | 1 | 146.9901 |
| r205_21 | 100 | 5 | 3 | 979.19 | 988.67 | 1 | 141.5032 |
| r206_21 | 100 | 6 | 3 | 899.31 | 925.20 | 1 | 121.3330 |
| r207_21 | 100 | 5 | 2 | 793.99 | 852.73 | 1 | 138.0297 |
| r208_21 | 100 | 3 | 2 | 721.73 | 736.60 | 1 | 185.6014 |
| r209_21 | 100 | 5 | 3 | 864.35 | 872.36 | 1 | 131.1365 |
| r210_21 | 100 | 5 | 3 | 840.54 | 847.06 | 1 | 139.8381 |
| r211_21 | 100 | 4 | 2 | 767.12 | 866.21 | 1 | 147.8606 |
| rc101_21 | 100 | 18 | 16 | 1770.61 | 1731.07 | 1 | 227.5409 |
| rc102_21 | 100 | 16 | 15 | 1579.50 | 1554.61 | 1 | 217.5560 |
| rc103_21 | 100 | 14 | 13 | 1382.97 | 1353.55 | 1 | 232.8957 |
| rc104_21 | 100 | 12 | 11 | 1264.60 | 1249.23 | 1 | 227.1458 |
| rc105_21 | 100 | 16 | 14 | 1539.61 | 1483.38 | 1 | 211.4850 |
| rc106_21 | 100 | 14 | 13 | 1429.51 | 1440.19 | 1 | 165.6619 |
| rc108_21 | 100 | 12 | 11 | 1230.58 | 1238.81 | 1 | 172.3741 |
| rc201_21 | 100 | 10 | 4 | 1262.33 | 1447.20 | 1 | 79.8410 |
| rc202_21 | 100 | 8 | 3 | 1147.99 | 1412.91 | 1 | 106.2442 |
| rc203_21 | 100 | 6 | 3 | 956.95 | 1078.28 | 1 | 126.1524 |
| rc204_21 | 100 | 5 | 3 | 846.36 | 889.22 | 1 | 144.7246 |
| rc205_21 | 100 | 8 | 3 | 1105.93 | 1321.75 | 1 | 98.5859 |
| rc206_21 | 100 | 7 | 3 | 1078.93 | 1191.13 | 1 | 109.2108 |
| rc207_21 | 100 | 6 | 3 | 930.16 | 995.52 | 1 | 117.4786 |
| rc208_21 | 100 | 6 | 3 | 829.40 | 838.03 | 1 | 137.5126 |

## One-round results before and after the fix

For each instance, compare the shortest candidate accepted by shared replay in each run. The final routes changed on 77 of 92 instances. Vehicle counts changed on 38 and distances changed on 70. Of those, 49 were shorter and 21 were longer after the fix. Route comparisons preserve direction and the complete stop sequence for each vehicle and ignore the order of vehicles. The distance tolerance is 1e−8 in the original instance units. The table lists all changed final solutions.

| Instance | Vehicles before | Vehicles after | Distance before | Distance after | After minus before |
|---|---:|---:|---:|---:|---:|
| c101C5 | 4 | 3 | 250.037968 | 247.149706 | -2.888261 |
| c206C5 | 3 | 2 | 236.578999 | 236.578999 | +0.000000 |
| r202C5 | 4 | 1 | 185.745228 | 128.777139 | -56.968089 |
| rc204C5 | 2 | 1 | 185.158245 | 176.394043 | -8.764202 |
| rc208C5 | 1 | 1 | 177.473647 | 167.983469 | -9.490177 |
| c101C10 | 4 | 4 | 401.568892 | 393.763280 | -7.805612 |
| c104C10 | 3 | 2 | 317.424766 | 273.931237 | -43.493529 |
| c202C10 | 3 | 2 | 266.655079 | 243.203452 | -23.451628 |
| r102C10 | 4 | 3 | 262.924769 | 249.189320 | -13.735450 |
| r103C10 | 4 | 3 | 207.871555 | 202.852686 | -5.018869 |
| r201C10 | 3 | 3 | 217.675410 | 217.675410 | +0.000000 |
| rc102C10 | 4 | 4 | 423.510182 | 423.510182 | +0.000000 |
| rc201C10 | 3 | 3 | 349.365586 | 310.057347 | -39.308239 |
| rc205C10 | 4 | 2 | 372.671702 | 325.977446 | -46.694256 |
| c103C15 | 5 | 4 | 402.128207 | 371.700200 | -30.428008 |
| c106C15 | 4 | 3 | 302.293065 | 275.133169 | -27.159896 |
| c202C15 | 4 | 3 | 409.814812 | 376.789292 | -33.025520 |
| c208C15 | 4 | 2 | 372.683023 | 300.548529 | -72.134494 |
| r102C15 | 5 | 6 | 413.934145 | 419.641991 | +5.707847 |
| r105C15 | 4 | 4 | 338.538429 | 336.153602 | -2.384827 |
| r202C15 | 2 | 2 | 358.004778 | 358.004778 | +0.000000 |
| r209C15 | 5 | 2 | 367.711941 | 293.200446 | -74.511496 |
| rc108C15 | 4 | 3 | 396.988544 | 370.246432 | -26.742111 |
| rc202C15 | 3 | 2 | 415.672692 | 394.387139 | -21.285553 |
| rc204C15 | 2 | 2 | 310.575348 | 310.575348 | +0.000000 |
| c101_21 | 13 | 12 | 1142.791022 | 1059.307764 | -83.483258 |
| c102_21 | 12 | 12 | 1024.638323 | 1024.742649 | +0.104326 |
| c103_21 | 11 | 11 | 1009.241548 | 1005.757510 | -3.484038 |
| c104_21 | 11 | 11 | 981.366093 | 989.398999 | +8.032906 |
| c105_21 | 12 | 12 | 1034.198990 | 1033.982621 | -0.216369 |
| c106_21 | 12 | 12 | 1027.523639 | 1027.466543 | -0.057096 |
| c107_21 | 12 | 12 | 1027.509532 | 1026.773804 | -0.735728 |
| c108_21 | 11 | 12 | 1023.410920 | 1025.496679 | +2.085759 |
| c109_21 | 12 | 11 | 1009.685587 | 999.117923 | -10.567664 |
| c201_21 | 5 | 4 | 737.041091 | 647.101127 | -89.939964 |
| c202_21 | 5 | 4 | 735.997772 | 645.157861 | -90.839911 |
| c203_21 | 7 | 4 | 770.717137 | 644.983581 | -125.733556 |
| c204_21 | 4 | 4 | 637.258783 | 638.533972 | +1.275189 |
| c205_21 | 4 | 4 | 641.128319 | 641.128319 | +0.000000 |
| c208_21 | 4 | 4 | 638.171157 | 638.171157 | +0.000000 |
| r101_21 | 19 | 21 | 1644.953626 | 1655.039875 | +10.086249 |
| r102_21 | 19 | 18 | 1484.204858 | 1499.715345 | +15.510487 |
| r103_21 | 15 | 15 | 1319.484964 | 1304.087960 | -15.397004 |
| r104_21 | 12 | 12 | 1093.119301 | 1092.235038 | -0.884263 |
| r105_21 | 17 | 17 | 1394.314793 | 1389.136800 | -5.177993 |
| r106_21 | 15 | 15 | 1305.365871 | 1297.882366 | -7.483506 |
| r107_21 | 13 | 13 | 1171.864743 | 1181.013564 | +9.148821 |
| r108_21 | 12 | 12 | 1065.460305 | 1072.162498 | +6.702193 |
| r109_21 | 14 | 14 | 1265.201567 | 1247.452006 | -17.749561 |
| r110_21 | 13 | 12 | 1135.926856 | 1125.941243 | -9.985612 |
| r111_21 | 13 | 13 | 1139.617192 | 1133.534883 | -6.082309 |
| r112_21 | 11 | 12 | 1045.566261 | 1048.739318 | +3.173057 |
| r201_21 | 8 | 7 | 1107.835091 | 1103.012592 | -4.822499 |
| r202_21 | 8 | 7 | 1004.716152 | 998.725447 | -5.990706 |
| r203_21 | 6 | 6 | 874.649202 | 872.291432 | -2.357770 |
| r204_21 | 5 | 4 | 743.959744 | 738.603026 | -5.356718 |
| r205_21 | 6 | 5 | 969.069409 | 979.191274 | +10.121865 |
| r206_21 | 7 | 6 | 899.943135 | 899.314906 | -0.628229 |
| r208_21 | 3 | 3 | 720.031355 | 721.725484 | +1.694129 |
| r209_21 | 6 | 5 | 866.781568 | 864.348233 | -2.433335 |
| r210_21 | 5 | 5 | 839.673866 | 840.541552 | +0.867686 |
| r211_21 | 4 | 4 | 763.316670 | 767.119005 | +3.802335 |
| rc101_21 | 18 | 18 | 1769.138156 | 1770.613206 | +1.475050 |
| rc102_21 | 16 | 16 | 1580.669869 | 1579.502162 | -1.167707 |
| rc103_21 | 14 | 14 | 1400.247300 | 1382.974195 | -17.273105 |
| rc104_21 | 12 | 12 | 1257.882177 | 1264.598078 | +6.715901 |
| rc105_21 | 15 | 16 | 1515.881206 | 1539.605564 | +23.724358 |
| rc106_21 | 14 | 14 | 1472.240136 | 1429.511555 | -42.728581 |
| rc107_21 | 13 | 12 | 1332.583482 | 1300.025939 | -32.557543 |
| rc108_21 | 11 | 12 | 1207.988989 | 1230.577951 | +22.588962 |
| rc201_21 | 9 | 10 | 1275.398536 | 1262.333046 | -13.065491 |
| rc202_21 | 8 | 8 | 1138.840731 | 1147.989773 | +9.149042 |
| rc203_21 | 7 | 6 | 972.669262 | 956.951775 | -15.717486 |
| rc204_21 | 5 | 5 | 831.629444 | 846.361820 | +14.732376 |
| rc205_21 | 8 | 8 | 1087.819835 | 1105.930446 | +18.110611 |
| rc206_21 | 7 | 7 | 1079.141220 | 1078.932881 | -0.208339 |
| rc208_21 | 6 | 6 | 830.142709 | 829.398726 | -0.743984 |

Five additional instances had identical final solutions but differed in at least one intermediate route or in the number of events. These were `r203C10`, `c206_21`, `c207_21`, `r207_21` and `rc207_21`.

Shared replay rejected 843 of 5,203 candidates before the fix and accepted all 5,247 after it. The comparison uses the best accepted candidate from each run. Event labels and wall times were audited separately and excluded from the criteria for changes in final solutions.
