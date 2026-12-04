# Server replay ledger

All arrival-cohort samples, including drain. Each row is a separate run. Shared GPU conditions differ; these are not board acceptance.

| Run | Model / mode | W | Service P95 ms | Wait P95 ms | E2E P95 ms | Cutoff / final | Drain s |
|---|---|---|---:|---:|---:|---|---:|
| final-server-streams-001 | baseline / diverse-natural-at-least18 | 19,20 | 273.01 | 6876.74 | 7092.49 | 566 / 600 | 7.797 |
| final-server-streams-001 | baseline / mixed-internal32 | 1,2,3,4,5,6,7,8,10,11,12,13,16 | 218.39 | 98.26 | 298.24 | 600 / 600 | 0.000 |
| final-server-streams-001 | baseline / single-heavy-source-steady-diagnostic | 18 | 291.44 | 8172.74 | 8372.71 | 562 / 600 | 5.358 |
| final-server-streams-001 | lite / diverse-natural-at-least18 | 19,20 | 290.27 | 3586.07 | 3786.05 | 589 / 600 | 2.888 |
| final-server-streams-001 | lite / mixed-internal32 | 1,2,3,4,5,6,7,8,10,11,12,13,15,16 | 275.00 | 991.08 | 1192.01 | 598 / 600 | 1.421 |
| final-server-streams-001 | lite / single-heavy-source-steady-diagnostic | 19 | 274.03 | 2959.85 | 3166.81 | 584 / 600 | 3.435 |
| final-server-streams-002 | baseline / diverse-natural-at-least18 | 19,20 | 234.03 | 500.69 | 700.66 | 600 / 600 | 0.000 |
| final-server-streams-002 | baseline / mixed-internal32 | 1,2,3,4,5,6,7,8,10,11,12,13,16 | 217.88 | 97.46 | 297.39 | 600 / 600 | 0.000 |
| final-server-streams-002 | baseline / single-heavy-source-steady-diagnostic | 18 | 206.51 | 139.50 | 339.47 | 599 / 600 | 0.010 |
| final-server-trt-streams-001 | baseline / diverse-natural-at-least18 | 19,20 | 207.82 | 123.53 | 323.51 | 600 / 600 | 0.000 |
| final-server-trt-streams-001 | baseline / mixed-internal32 | 1,2,3,4,5,6,7,8,10,11,12,13,16 | 200.27 | 20.59 | 220.56 | 600 / 600 | 0.000 |
| final-server-trt-streams-001 | baseline / single-heavy-source-steady-diagnostic | 18 | 220.13 | 118.82 | 318.78 | 600 / 600 | 0.000 |
| server-streams-001 | baseline / diverse-natural-at-least18 | 19,20 | 121.39 | 0.47 | 121.94 | 600 / 600 | 0.000 |
| server-streams-001 | baseline / mixed-internal32 | 1,2,3,4,5,6,7,8,10,11,12,13,16 | 118.67 | 0.39 | 125.40 | 600 / 600 | 0.000 |
| server-streams-001 | baseline / single-heavy-source-steady-diagnostic | 18 | 138.14 | 0.37 | 139.65 | 599 / 600 | 0.077 |
| server-streams-001 | control / diverse-natural-at-least18 | 19,20 | 118.08 | 0.38 | 118.82 | 600 / 600 | 0.000 |
| server-streams-001 | control / mixed-internal32 | 1,2,3,4,5,6,7,8,10,11,12,13,16 | 124.88 | 0.39 | 130.95 | 599 / 600 | 0.379 |
| server-streams-001 | control / single-heavy-source-steady-diagnostic | 20 | 115.34 | 0.37 | 120.54 | 600 / 600 | 0.000 |
| server-streams-001 | lite / diverse-natural-at-least18 | 19,20 | 101.50 | 0.44 | 121.95 | 600 / 600 | 0.000 |
| server-streams-001 | lite / mixed-internal32 | 1,2,3,4,5,6,7,8,10,11,12,13,15,16 | 115.04 | 0.41 | 115.45 | 599 / 600 | 1.568 |
| server-streams-001 | lite / single-heavy-source-steady-diagnostic | 19 | 114.18 | 0.39 | 120.97 | 600 / 600 | 0.000 |
