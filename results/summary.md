# Gap versus swarm size

36 trained policies, 2160 scored layouts, each flown in the simple simulator and in 3 PyBullet conditions.

Gap = PyBullet minus simple, same layout. Numbers are means over seeds; 'per seed' lists each seed's mean; the 95% interval resamples seeds and then layouts.


## no_downwash, plain training: trained and tested at the same size


**success (share of drones at goal, not crashed)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 4 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 6 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 8 | 1.000 | 0.998 | -0.002 | 0.000, -0.006, 0.000 | -0.008 to 0.000 |
| 12 | 1.000 | 0.971 | -0.029 | -0.008, 0.000, -0.079 | -0.072 to 0.000 |
| 16 | 1.000 | 0.988 | -0.013 | -0.006, -0.013, -0.019 | -0.025 to -0.004 |

Gap change per extra drone, straight-line fit per seed: -0.001, -0.001, -0.003

**collisions per drone per minute**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.00 | 0.00 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 6 | 0.04 | 0.17 | 0.12 | 0.25, 0.12, 0.00 | 0.00 to 0.33 |
| 8 | 0.12 | 0.22 | 0.09 | 0.09, 0.09, 0.09 | -0.03 to 0.22 |
| 12 | 0.29 | 0.90 | 0.60 | 0.44, 0.06, 1.31 | 0.06 to 1.27 |
| 16 | 0.17 | 0.56 | 0.39 | 0.00, 0.47, 0.70 | 0.00 to 0.73 |

Gap change per extra drone, straight-line fit per seed: 0.01, 0.03, 0.08

**share of drones crashed**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 4 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 6 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 8 | 0.000 | 0.002 | 0.002 | 0.000, 0.006, 0.000 | 0.000 to 0.008 |
| 12 | 0.000 | 0.029 | 0.029 | 0.008, 0.000, 0.079 | 0.000 to 0.072 |
| 16 | 0.000 | 0.013 | 0.013 | 0.006, 0.013, 0.019 | 0.004 to 0.025 |

Gap change per extra drone, straight-line fit per seed: 0.001, 0.001, 0.003

**final distance to goal (m)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.004 | 0.005 | 0.002 | 0.001, 0.002, 0.002 | 0.001 to 0.002 |
| 4 | 0.002 | 0.005 | 0.003 | 0.002, 0.003, 0.003 | 0.002 to 0.003 |
| 6 | 0.002 | 0.005 | 0.002 | 0.003, 0.002, 0.003 | 0.002 to 0.003 |
| 8 | 0.003 | 0.008 | 0.005 | 0.003, 0.010, 0.002 | 0.002 to 0.012 |
| 12 | 0.004 | 0.040 | 0.035 | 0.011, 0.002, 0.093 | 0.002 to 0.084 |
| 16 | 0.044 | 0.058 | 0.014 | 0.007, 0.014, 0.022 | 0.004 to 0.029 |

Gap change per extra drone, straight-line fit per seed: 0.001, 0.001, 0.004

## no_downwash, plain training: every policy at every test size (mean over training sizes and seeds)

| test drones | success gap | collision gap | crashed (PyBullet) |
|---|---|---|---|
| 2 | 0.000 | 0.03 | 0.000 |
| 4 | -0.014 | 0.25 | 0.014 |
| 6 | -0.028 | 0.58 | 0.028 |
| 8 | -0.063 | 0.95 | 0.063 |
| 12 | -0.029 | 0.60 | 0.029 |
| 16 | -0.013 | 0.39 | 0.013 |

## no_downwash, domain randomisation: trained and tested at the same size


**success (share of drones at goal, not crashed)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 4 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 6 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 8 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 12 | 1.000 | 0.958 | -0.042 | -0.067, -0.042, -0.017 | -0.072 to -0.017 |
| 16 | 1.000 | 0.975 | -0.025 | -0.059, -0.003, -0.013 | -0.061 to -0.002 |

Gap change per extra drone, straight-line fit per seed: -0.005, -0.001, -0.001

**collisions per drone per minute**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.25 | 0.25 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 4 | 0.00 | 0.06 | 0.06 | 0.00, 0.19, 0.00 | 0.00 to 0.25 |
| 6 | 0.33 | 0.54 | 0.21 | 0.00, 0.62, 0.00 | 0.00 to 0.67 |
| 8 | 0.16 | 0.25 | 0.09 | 0.09, 0.00, 0.19 | -0.06 to 0.28 |
| 12 | 0.71 | 1.12 | 0.42 | 0.12, 0.81, 0.31 | 0.00 to 0.85 |
| 16 | 0.42 | 0.66 | 0.23 | 0.52, 0.09, 0.09 | 0.00 to 0.56 |

Gap change per extra drone, straight-line fit per seed: 0.03, 0.01, 0.01

**share of drones crashed**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 4 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 6 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 8 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 12 | 0.000 | 0.042 | 0.042 | 0.067, 0.042, 0.017 | 0.017 to 0.072 |
| 16 | 0.000 | 0.024 | 0.024 | 0.056, 0.003, 0.013 | 0.002 to 0.058 |

Gap change per extra drone, straight-line fit per seed: 0.005, 0.001, 0.001

**final distance to goal (m)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.004 | 0.006 | 0.003 | 0.002, 0.003, 0.003 | 0.002 to 0.003 |
| 4 | 0.003 | 0.006 | 0.002 | 0.002, 0.002, 0.003 | 0.002 to 0.003 |
| 6 | 0.004 | 0.006 | 0.002 | 0.003, 0.002, 0.001 | 0.001 to 0.003 |
| 8 | 0.006 | 0.008 | 0.002 | 0.002, 0.002, 0.002 | 0.002 to 0.002 |
| 12 | 0.010 | 0.064 | 0.055 | 0.092, 0.050, 0.021 | 0.020 to 0.099 |
| 16 | 0.043 | 0.069 | 0.026 | 0.062, 0.005, 0.013 | 0.003 to 0.064 |

Gap change per extra drone, straight-line fit per seed: 0.006, 0.002, 0.001

## no_downwash, domain randomisation: every policy at every test size (mean over training sizes and seeds)

| test drones | success gap | collision gap | crashed (PyBullet) |
|---|---|---|---|
| 2 | 0.000 | 0.09 | 0.000 |
| 4 | -0.007 | 0.31 | 0.007 |
| 6 | -0.028 | 0.54 | 0.028 |
| 8 | -0.040 | 0.70 | 0.040 |
| 12 | -0.042 | 0.42 | 0.042 |
| 16 | -0.025 | 0.23 | 0.024 |

## capped_downwash, plain training: trained and tested at the same size


**success (share of drones at goal, not crashed)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 4 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 6 | 1.000 | 0.997 | -0.003 | 0.000, 0.000, -0.008 | -0.011 to 0.000 |
| 8 | 1.000 | 0.990 | -0.010 | -0.006, -0.025, 0.000 | -0.027 to 0.000 |
| 12 | 1.000 | 0.957 | -0.043 | -0.008, -0.008, -0.113 | -0.100 to -0.003 |
| 16 | 1.000 | 0.893 | -0.107 | -0.128, -0.106, -0.087 | -0.138 to -0.081 |

Gap change per extra drone, straight-line fit per seed: -0.008, -0.006, -0.008

**collisions per drone per minute**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.00 | 0.00 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 6 | 0.04 | 0.08 | 0.04 | 0.12, 0.00, 0.00 | 0.00 to 0.17 |
| 8 | 0.12 | 0.22 | 0.09 | -0.09, 0.09, 0.28 | -0.16 to 0.38 |
| 12 | 0.29 | 0.77 | 0.48 | 0.06, 0.62, 0.75 | 0.06 to 0.96 |
| 16 | 0.17 | 0.19 | 0.02 | -0.09, 0.00, 0.14 | -0.16 to 0.17 |

Gap change per extra drone, straight-line fit per seed: -0.01, 0.02, 0.03

**share of drones crashed**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 4 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 6 | 0.000 | 0.003 | 0.003 | 0.000, 0.000, 0.008 | 0.000 to 0.011 |
| 8 | 0.000 | 0.010 | 0.010 | 0.006, 0.025, 0.000 | 0.000 to 0.027 |
| 12 | 0.000 | 0.042 | 0.042 | 0.008, 0.008, 0.108 | 0.003 to 0.096 |
| 16 | 0.000 | 0.007 | 0.007 | 0.000, 0.009, 0.013 | 0.000 to 0.017 |

Gap change per extra drone, straight-line fit per seed: 0.000, 0.001, 0.004

**final distance to goal (m)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.004 | 0.005 | 0.002 | 0.001, 0.002, 0.002 | 0.001 to 0.002 |
| 4 | 0.002 | 0.005 | 0.003 | 0.002, 0.003, 0.003 | 0.002 to 0.003 |
| 6 | 0.002 | 0.008 | 0.006 | 0.002, 0.003, 0.011 | 0.002 to 0.015 |
| 8 | 0.003 | 0.021 | 0.017 | 0.012, 0.036, 0.004 | 0.004 to 0.039 |
| 12 | 0.004 | 0.076 | 0.072 | 0.028, 0.035, 0.153 | 0.024 to 0.142 |
| 16 | 0.044 | 0.099 | 0.055 | 0.052, 0.059, 0.055 | 0.047 to 0.066 |

Gap change per extra drone, straight-line fit per seed: 0.004, 0.004, 0.007

## capped_downwash, plain training: every policy at every test size (mean over training sizes and seeds)

| test drones | success gap | collision gap | crashed (PyBullet) |
|---|---|---|---|
| 2 | 0.000 | 0.00 | 0.000 |
| 4 | -0.027 | -0.45 | 0.027 |
| 6 | -0.051 | -1.03 | 0.051 |
| 8 | -0.123 | -2.48 | 0.123 |
| 12 | -0.043 | 0.48 | 0.042 |
| 16 | -0.107 | 0.02 | 0.007 |

## capped_downwash, domain randomisation: trained and tested at the same size


**success (share of drones at goal, not crashed)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 4 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 6 | 1.000 | 1.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 8 | 1.000 | 0.996 | -0.004 | -0.006, 0.000, -0.006 | -0.010 to 0.000 |
| 12 | 1.000 | 0.978 | -0.022 | -0.017, -0.021, -0.029 | -0.035 to -0.011 |
| 16 | 1.000 | 0.894 | -0.106 | -0.106, -0.087, -0.125 | -0.130 to -0.082 |

Gap change per extra drone, straight-line fit per seed: -0.007, -0.006, -0.008

**collisions per drone per minute**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.25 | 0.25 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 6 | 0.33 | 0.25 | -0.08 | 0.00, 0.00, -0.25 | -0.33 to 0.12 |
| 8 | 0.16 | 0.25 | 0.09 | -0.09, 0.00, 0.38 | -0.12 to 0.41 |
| 12 | 0.71 | 0.67 | -0.04 | -0.75, 0.62, 0.00 | -0.73 to 0.69 |
| 16 | 0.42 | 0.34 | -0.08 | -0.42, 0.09, 0.09 | -0.42 to 0.19 |

Gap change per extra drone, straight-line fit per seed: -0.05, 0.02, 0.01

**share of drones crashed**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 4 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 6 | 0.000 | 0.000 | 0.000 | 0.000, 0.000, 0.000 | 0.000 to 0.000 |
| 8 | 0.000 | 0.004 | 0.004 | 0.006, 0.000, 0.006 | 0.000 to 0.010 |
| 12 | 0.000 | 0.022 | 0.022 | 0.017, 0.021, 0.029 | 0.011 to 0.035 |
| 16 | 0.000 | 0.005 | 0.005 | 0.013, 0.000, 0.003 | 0.000 to 0.014 |

Gap change per extra drone, straight-line fit per seed: 0.001, 0.001, 0.001

**final distance to goal (m)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.004 | 0.006 | 0.002 | 0.003, 0.002, 0.003 | 0.002 to 0.003 |
| 4 | 0.003 | 0.006 | 0.002 | 0.002, 0.002, 0.003 | 0.002 to 0.003 |
| 6 | 0.004 | 0.006 | 0.002 | 0.003, 0.002, 0.001 | 0.001 to 0.003 |
| 8 | 0.006 | 0.018 | 0.012 | 0.015, 0.004, 0.017 | 0.004 to 0.025 |
| 12 | 0.010 | 0.055 | 0.045 | 0.038, 0.042, 0.054 | 0.031 to 0.060 |
| 16 | 0.043 | 0.098 | 0.055 | 0.060, 0.044, 0.061 | 0.044 to 0.066 |

Gap change per extra drone, straight-line fit per seed: 0.004, 0.004, 0.005

## capped_downwash, domain randomisation: every policy at every test size (mean over training sizes and seeds)

| test drones | success gap | collision gap | crashed (PyBullet) |
|---|---|---|---|
| 2 | 0.000 | 0.06 | 0.000 |
| 4 | -0.007 | -0.41 | 0.007 |
| 6 | -0.028 | -1.11 | 0.028 |
| 8 | -0.079 | -2.27 | 0.079 |
| 12 | -0.022 | -0.04 | 0.022 |
| 16 | -0.106 | -0.08 | 0.005 |

## library_downwash, plain training: trained and tested at the same size


**success (share of drones at goal, not crashed)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 1.000 | 0.992 | -0.008 | 0.000, -0.025, 0.000 | -0.033 to 0.000 |
| 4 | 1.000 | 0.971 | -0.029 | -0.062, -0.025, 0.000 | -0.067 to 0.000 |
| 6 | 1.000 | 0.864 | -0.136 | -0.100, -0.083, -0.225 | -0.222 to -0.072 |
| 8 | 1.000 | 0.658 | -0.342 | -0.350, -0.369, -0.306 | -0.400 to -0.290 |
| 12 | 1.000 | 0.608 | -0.392 | -0.237, -0.450, -0.487 | -0.490 to -0.236 |
| 16 | 1.000 | 0.585 | -0.415 | -0.406, -0.466, -0.372 | -0.482 to -0.364 |

Gap change per extra drone, straight-line fit per seed: -0.028, -0.038, -0.033

**collisions per drone per minute**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.00 | 0.00 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 6 | 0.04 | 0.04 | 0.00 | 0.00, 0.00, 0.00 | -0.12 to 0.12 |
| 8 | 0.12 | 0.44 | 0.31 | 0.00, 0.47, 0.47 | -0.06 to 0.84 |
| 12 | 0.29 | 0.19 | -0.10 | -0.12, 0.12, -0.31 | -0.40 to 0.15 |
| 16 | 0.17 | 0.36 | 0.19 | 0.14, 0.28, 0.14 | -0.03 to 0.47 |

Gap change per extra drone, straight-line fit per seed: 0.00, 0.02, -0.00

**share of drones crashed**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.000 | 0.008 | 0.008 | 0.000, 0.025, 0.000 | 0.000 to 0.033 |
| 4 | 0.000 | 0.029 | 0.029 | 0.062, 0.025, 0.000 | 0.000 to 0.067 |
| 6 | 0.000 | 0.133 | 0.133 | 0.100, 0.083, 0.217 | 0.072 to 0.214 |
| 8 | 0.000 | 0.340 | 0.340 | 0.350, 0.369, 0.300 | 0.285 to 0.400 |
| 12 | 0.000 | 0.388 | 0.388 | 0.229, 0.446, 0.487 | 0.228 to 0.489 |
| 16 | 0.000 | 0.328 | 0.328 | 0.331, 0.372, 0.281 | 0.279 to 0.385 |

Gap change per extra drone, straight-line fit per seed: 0.023, 0.032, 0.028

**final distance to goal (m)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.004 | 0.016 | 0.012 | 0.001, 0.033, 0.002 | 0.001 to 0.044 |
| 4 | 0.002 | 0.244 | 0.241 | 0.216, 0.505, 0.003 | 0.003 to 0.720 |
| 6 | 0.002 | 0.533 | 0.531 | 0.340, 0.164, 1.089 | 0.149 to 1.157 |
| 8 | 0.003 | 3.612 | 3.608 | 3.171, 3.721, 3.934 | 2.536 to 4.662 |
| 12 | 0.004 | 4.578 | 4.574 | 2.095, 5.177, 6.450 | 2.141 to 6.534 |
| 16 | 0.044 | 5.180 | 5.137 | 5.326, 6.985, 3.098 | 3.276 to 7.183 |

Gap change per extra drone, straight-line fit per seed: 0.364, 0.544, 0.356

## library_downwash, plain training: every policy at every test size (mean over training sizes and seeds)

| test drones | success gap | collision gap | crashed (PyBullet) |
|---|---|---|---|
| 2 | -0.006 | 0.00 | 0.006 |
| 4 | -0.148 | -0.94 | 0.148 |
| 6 | -0.269 | -1.86 | 0.269 |
| 8 | -0.441 | -3.90 | 0.441 |
| 12 | -0.392 | -0.10 | 0.388 |
| 16 | -0.415 | 0.19 | 0.328 |

## library_downwash, domain randomisation: trained and tested at the same size


**success (share of drones at goal, not crashed)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 1.000 | 0.992 | -0.008 | 0.000, 0.000, -0.025 | -0.033 to 0.000 |
| 4 | 1.000 | 0.971 | -0.029 | -0.037, -0.025, -0.025 | -0.054 to -0.008 |
| 6 | 1.000 | 0.853 | -0.147 | -0.050, -0.233, -0.158 | -0.247 to -0.053 |
| 8 | 1.000 | 0.762 | -0.238 | -0.169, -0.306, -0.237 | -0.315 to -0.163 |
| 12 | 1.000 | 0.579 | -0.421 | -0.338, -0.583, -0.342 | -0.579 to -0.324 |
| 16 | 1.000 | 0.608 | -0.392 | -0.434, -0.312, -0.428 | -0.453 to -0.310 |

Gap change per extra drone, straight-line fit per seed: -0.034, -0.031, -0.031

**collisions per drone per minute**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.25 | 0.00 | -0.25 | 0.00, -0.38, -0.38 | -0.75 to 0.00 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00, 0.00, 0.00 | 0.00 to 0.00 |
| 6 | 0.33 | 0.21 | -0.12 | 0.25, -0.50, -0.12 | -0.58 to 0.33 |
| 8 | 0.16 | 0.28 | 0.12 | -0.09, -0.09, 0.56 | -0.22 to 0.78 |
| 12 | 0.71 | 0.44 | -0.27 | -0.75, 0.00, -0.06 | -0.81 to 0.17 |
| 16 | 0.42 | 0.36 | -0.06 | -0.33, 0.14, 0.00 | -0.41 to 0.22 |

Gap change per extra drone, straight-line fit per seed: -0.05, 0.03, 0.02

**share of drones crashed**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.000 | 0.008 | 0.008 | 0.000, 0.000, 0.025 | 0.000 to 0.033 |
| 4 | 0.000 | 0.029 | 0.029 | 0.037, 0.025, 0.025 | 0.008 to 0.054 |
| 6 | 0.000 | 0.147 | 0.147 | 0.050, 0.233, 0.158 | 0.053 to 0.247 |
| 8 | 0.000 | 0.235 | 0.235 | 0.169, 0.300, 0.237 | 0.163 to 0.310 |
| 12 | 0.000 | 0.418 | 0.418 | 0.333, 0.583, 0.338 | 0.319 to 0.579 |
| 16 | 0.000 | 0.316 | 0.316 | 0.366, 0.256, 0.325 | 0.251 to 0.369 |

Gap change per extra drone, straight-line fit per seed: 0.029, 0.028, 0.025

**final distance to goal (m)**

| drones | simple | PyBullet | gap | gap per seed | 95% interval |
|---|---|---|---|---|---|
| 2 | 0.004 | 0.016 | 0.013 | 0.003, 0.002, 0.033 | 0.002 to 0.044 |
| 4 | 0.003 | 0.258 | 0.255 | 0.678, 0.060, 0.026 | 0.015 to 0.912 |
| 6 | 0.004 | 1.110 | 1.105 | 0.620, 1.623, 1.073 | 0.422 to 1.991 |
| 8 | 0.006 | 2.268 | 2.263 | 1.892, 3.031, 1.865 | 1.390 to 3.366 |
| 12 | 0.010 | 5.629 | 5.619 | 2.991, 9.276, 4.591 | 2.883 to 9.176 |
| 16 | 0.043 | 4.408 | 4.366 | 5.346, 3.852, 3.898 | 3.254 to 5.579 |

Gap change per extra drone, straight-line fit per seed: 0.373, 0.474, 0.346

## library_downwash, domain randomisation: every policy at every test size (mean over training sizes and seeds)

| test drones | success gap | collision gap | crashed (PyBullet) |
|---|---|---|---|
| 2 | -0.008 | -0.06 | 0.008 |
| 4 | -0.066 | -0.92 | 0.066 |
| 6 | -0.226 | -2.09 | 0.226 |
| 8 | -0.375 | -3.50 | 0.374 |
| 12 | -0.421 | -0.27 | 0.418 |
| 16 | -0.392 | -0.06 | 0.316 |
