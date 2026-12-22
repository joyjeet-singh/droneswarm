# Part 2: smaller policies and new tasks

Success in %. Gap = PyBullet minus training simulator, same layout. Means over 3 seeds; 'per seed' lists each seed; 95% interval resamples seeds, then layouts.

## Smaller policies on the circle swap (each trained policy scored at its own size)

### plain training

| actor weights | drones | training sim | PyBullet, no downwash | gap | PyBullet, library downwash | gap | gap per seed (library) |
|---|---|---|---|---|---|---|---|
| full | 2 | 100.0 | 100.0 | 0.0 | 99.2 | -0.8 | 0.0, -2.5, 0.0 |
| full | 4 | 100.0 | 100.0 | 0.0 | 97.1 | -2.9 | -6.2, -2.5, 0.0 |
| full | 6 | 100.0 | 100.0 | 0.0 | 86.4 | -13.6 | -10.0, -8.3, -22.5 |
| full | 8 | 100.0 | 99.8 | -0.2 | 65.8 | -34.2 | -35.0, -36.9, -30.6 |
| full | 12 | 100.0 | 97.1 | -2.9 | 60.8 | -39.2 | -23.8, -45.0, -48.8 |
| full | 16 | 100.0 | 98.8 | -1.3 | 58.5 | -41.5 | -40.6, -46.6, -37.2 |
| int8 | 2 | 100.0 | 100.0 | 0.0 | 100.0 | 0.0 | 0.0, 0.0, 0.0 |
| int8 | 4 | 100.0 | 100.0 | 0.0 | 97.1 | -2.9 | -5.0, -1.2, -2.5 |
| int8 | 6 | 100.0 | 100.0 | 0.0 | 86.7 | -13.3 | -8.3, -15.8, -15.8 |
| int8 | 8 | 100.0 | 99.4 | -0.6 | 64.6 | -35.4 | -35.6, -40.6, -30.0 |
| int8 | 12 | 100.0 | 96.2 | -3.8 | 57.5 | -42.5 | -25.4, -50.0, -52.1 |
| int8 | 16 | 100.0 | 98.5 | -1.5 | 60.6 | -39.4 | -46.2, -37.5, -34.4 |
| int4 | 2 | 100.0 | 100.0 | 0.0 | 98.3 | -1.7 | -2.5, 0.0, -2.5 |
| int4 | 4 | 100.0 | 100.0 | 0.0 | 96.7 | -3.3 | -5.0, -2.5, -2.5 |
| int4 | 6 | 100.0 | 99.4 | -0.6 | 88.3 | -11.7 | -8.3, -13.3, -13.3 |
| int4 | 8 | 100.0 | 99.8 | -0.2 | 69.2 | -30.8 | -27.5, -35.0, -30.0 |
| int4 | 12 | 100.0 | 95.4 | -4.6 | 55.7 | -44.3 | -27.9, -50.0, -55.0 |
| int4 | 16 | 100.0 | 99.0 | -1.0 | 57.3 | -42.7 | -48.1, -45.6, -34.4 |
| ternary | 2 | 100.0 | 94.2 | -5.8 | 99.2 | -0.8 | -2.5, 0.0, 0.0 |
| ternary | 4 | 100.0 | 97.5 | -2.5 | 90.4 | -9.6 | -6.2, -12.5, -10.0 |
| ternary | 6 | 100.0 | 99.7 | -0.3 | 83.3 | -16.7 | -28.3, -10.8, -10.8 |
| ternary | 8 | 100.0 | 99.0 | -1.0 | 59.4 | -40.6 | -49.4, -38.1, -34.4 |
| ternary | 12 | 100.0 | 99.3 | -0.7 | 61.9 | -38.1 | -17.5, -44.6, -52.1 |
| ternary | 16 | 80.7 | 79.7 | -1.0 | 37.6 | -43.1 | -85.6, -72.8, 29.1 |
| ternary-aware | 2 | 100.0 | 100.0 | 0.0 | 99.2 | -0.8 | 0.0, 0.0, -2.5 |
| ternary-aware | 8 | 100.0 | 99.4 | -0.6 | 72.9 | -27.1 | -21.2, -22.5, -37.5 |
| ternary-aware | 16 | 100.0 | 96.5 | -3.5 | 64.6 | -35.4 | -30.9, -37.5, -37.8 |

## New tasks

### formation: success (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 4 | 100.0 | 100.0 | 100.0 | 96.7 | 0.0 | -3.3 | -5.0, 0.0, -5.0 | -7.5 to 0.0 |
| 8 | 100.0 | 99.6 | 100.0 | 97.3 | -0.4 | -2.7 | -2.5, -4.4, -1.2 | -5.2 to -0.6 |
| 16 | 100.0 | 98.9 | 99.5 | 95.5 | -1.1 | -4.5 | -3.8, -4.1, -5.6 | -6.7 to -2.6 |

### formation: hold_err (m)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.022 | 0.023 | 0.023 | 0.066 | 0.001 | 0.045 | 0.088, 0.002, 0.045 | 0.002 to 0.134 |
| 8 | 0.018 | 0.036 | 0.021 | 0.175 | 0.018 | 0.157 | 0.042, 0.406, 0.023 | 0.014 to 0.591 |
| 16 | 0.021 | 0.039 | 0.031 | 0.419 | 0.019 | 0.399 | 0.433, 0.474, 0.289 | 0.126 to 0.750 |

### formation: crashed (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.0 | 0.0 | 0.0 | 2.9 | 0.0 | 2.9 | 3.8, 0.0, 5.0 | 0.0 to 7.1 |
| 8 | 0.0 | 0.4 | 0.0 | 2.7 | 0.4 | 2.7 | 2.5, 4.4, 1.2 | 0.6 to 5.4 |
| 16 | 0.0 | 1.1 | 0.5 | 4.5 | 1.1 | 4.5 | 3.8, 4.1, 5.6 | 2.5 to 6.7 |

### obstacles: success (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 4 | 100.0 | 99.2 | 100.0 | 100.0 | -0.8 | 0.0 | 0.0, 0.0, 0.0 | 0.0 to 0.0 |
| 8 | 100.0 | 100.0 | 100.0 | 88.7 | 0.0 | -11.2 | -13.8, -8.8, -11.2 | -15.6 to -7.3 |

### obstacles: hit (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.0 | 0.4 | 0.0 | 0.0 | 0.4 | 0.0 | 0.0, 0.0, 0.0 | 0.0 to 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 0.4 | 0.0 | 0.4 | 0.0, 0.6, 0.6 | 0.0 to 1.3 |

### obstacles: crashed (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.0 | 0.8 | 0.0 | 0.0 | 0.8 | 0.0 | 0.0, 0.0, 0.0 | 0.0 to 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 11.0 | 0.0 | 11.0 | 13.8, 8.1, 11.2 | 7.1 to 15.6 |

### chase: success (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 2 | 100.0 | 68.3 | 68.3 | 13.3 | -31.7 | -86.7 | -75.0, -95.0, -90.0 | -100.0 to -68.3 |

### chase: caught (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 2 | 100.0 | 100.0 | 100.0 | 98.3 | 0.0 | -1.7 | 0.0, 0.0, -5.0 | -10.0 to 0.0 |

### chase: evader_crashed (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.0 | 1.7 | 0.0 | 53.3 | 1.7 | 53.3 | 50.0, 60.0, 50.0 | 36.7 to 70.0 |

### chase: pursuer_crashed (%)

| drones | training sim | no downwash | capped | library | gap, no downwash | gap, library | gap per seed (library) | 95% interval (library gap) |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.0 | 31.7 | 31.7 | 78.3 | 31.7 | 78.3 | 60.0, 90.0, 85.0 | 56.6 to 95.0 |

Median time to catch (s), catches only: simple 1.21 (60 catches), no_downwash 1.25 (60 catches), library_downwash 1.29 (59 catches)

