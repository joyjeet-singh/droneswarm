# Second review runs

## Contact-free success gap, plain
| cond | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| no_downwash | +0.0 | +0.0 | -2.0 | -1.2 | -7.4 | -5.7 |
| capped_downwash | +0.0 | +0.0 | -1.0 | -1.9 | -6.8 | -8.6 |
| measured_downwash | +0.0 | +0.0 | +0.0 | -0.1 | -3.6 | -2.3 |
| fitted_downwash | +0.0 | +0.0 | -1.7 | -0.4 | -5.8 | -3.4 |
| library_downwash | -0.5 | -3.5 | -17.2 | -34.0 | -36.1 | -39.1 |
| lowthrust_no | +0.0 | +0.0 | -3.3 | -4.0 | -17.0 | -15.4 |
| lowthrust_measured | -0.5 | +0.0 | -4.0 | -6.4 | -19.8 | -17.9 |

training-simulator share of drones touching another: 2: 0.0%, 4: 0.0%, 6: 0.3%, 8: 1.2%, 12: 3.8%, 16: 3.0%

## Blocks, contact-free
| cond | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| no_downwash | -1.0 | -2.5 | -1.9 | -2.2 |
| measured_downwash | -0.5 | -1.7 | -1.6 | -1.7 |
| library_downwash | -17.2 | -22.5 | -20.2 | -24.4 |
| lowthrust_no | -3.8 | -7.0 | -3.9 | -4.6 |

## Encounter fits
{
 "no_downwash": {
  "per_encounter": -0.02359193799023227,
  "r2_encounters": 0.26486444117274666,
  "per_drone": -0.0004921602787456447,
  "r2_drones": 0.0016487564019824763,
  "points": 13
 },
 "measured_downwash": {
  "per_encounter": -0.012278267546513233,
  "r2_encounters": 0.22213389823868057,
  "per_drone": -0.000270034843205575,
  "r2_drones": 0.013042368788939829,
  "points": 13
 },
 "library_downwash": {
  "per_encounter": -0.72576738827034,
  "r2_encounters": 0.7180876816647335,
  "per_drone": -0.017987804878048776,
  "r2_drones": -0.40351919131448155,
  "points": 13
 },
 "lowthrust_no": {
  "per_encounter": -0.09558148813843295,
  "r2_encounters": 0.2769065121374247,
  "per_drone": -0.001986062717770034,
  "r2_drones": -0.04615604240855564,
  "points": 13
 }
}

## Low-thrust refit (success gap)
| cond | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| lowthrust_no | +0.0 | +0.0 | +0.0 | -0.5 | -13.1 | -6.3 |
| lowthrust_measured | -0.5 | +0.0 | -0.7 | -3.4 | -17.7 | -12.4 |
| lowthrust_library | -8.5 | -17.8 | -39.2 | -60.5 | -67.0 | -85.0 |
| plain lowthrust_no | +0.0 | +0.0 | +0.0 | -2.3 | -13.9 | -12.0 |
| plain lowthrust_measured | -0.5 | +0.0 | -2.5 | -6.5 | -20.5 | -17.4 |

## 16-drone policy at smaller sizes (gap) vs own-size policy
| cond | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|
| x16 no_downwash | +0.0 | -0.5 | -1.7 | -1.0 | -1.7 |
| own no_downwash | +0.0 | +0.0 | +0.0 | -0.1 | -4.0 |
| x16 measured_downwash | +0.0 | -1.0 | -1.7 | -1.1 | -1.3 |
| own measured_downwash | +0.0 | +0.0 | +0.0 | -0.1 | -2.3 |
| x16 library_downwash | +0.0 | -2.0 | -9.3 | -20.3 | -24.0 |
| own library_downwash | -0.5 | -3.5 | -17.5 | -35.2 | -39.8 |
| x16 lowthrust_no | -5.0 | -10.2 | -11.0 | -7.4 | -7.2 |
| own lowthrust_no | +0.0 | +0.0 | +0.0 | -2.3 | -13.9 |

## Replays
{
 "plain|8|lowthrust_no": {
  "crashed": 18,
  "crashed_alone": 10,
  "survived_checked": 300,
  "survived_alone_crashed": 0,
  "runs": 5
 },
 "plain|8|no_downwash": {
  "crashed": 1,
  "crashed_alone": 1,
  "survived_checked": 300,
  "survived_alone_crashed": 0,
  "runs": 5
 },
 "plain|8|measured_downwash": {
  "crashed": 1,
  "crashed_alone": 1,
  "survived_checked": 300,
  "survived_alone_crashed": 0,
  "runs": 5
 },
 "plain|8|lowthrust_measured": {
  "crashed": 52,
  "crashed_alone": 8,
  "survived_checked": 300,
  "survived_alone_crashed": 0,
  "runs": 5
 },
 "plain|16|lowthrust_no": {
  "crashed": 190,
  "crashed_alone": 132,
  "survived_checked": 300,
  "survived_alone_crashed": 0,
  "runs": 5
 },
 "plain|16|no_downwash": {
  "crashed": 43,
  "crashed_alone": 17,
  "survived_checked": 300,
  "survived_alone_crashed": 0,
  "runs": 5
 },
 "plain|16|measured_downwash": {
  "crashed": 20,
  "crashed_alone": 16,
  "survived_checked": 300,
  "survived_alone_crashed": 0,
  "runs": 5
 },
 "plain|16|lowthrust_measured": {
  "crashed": 270,
  "crashed_alone": 100,
  "survived_checked": 300,
  "survived_alone_crashed": 2,
  "runs": 5
 },
 "fast|16|no_downwash": {
  "crashed": 1257,
  "crashed_alone": 1152,
  "survived_checked": 217,
  "survived_alone_crashed": 1,
  "runs": 5
 },
 "fast|2|no_downwash": {
  "crashed": 164,
  "crashed_alone": 163,
  "survived_checked": 36,
  "survived_alone_crashed": 0,
  "runs": 5
 }
}
