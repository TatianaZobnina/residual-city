# FSD50K

- Clips ≥ 6 s from the evaluation split: 5825.
- Residual (one 16 kHz ear): 40% — nothing found 5%, doubt 34%.
- Recognised clips whose AST label is the human label or one of its ancestors/descendants on the human path: 85%.

## What the machine cannot hear, by what people heard

Branches of the AudioSet ontology with ≥ 20 clips. *recognised_but_other*: recognised, but as something off the human label's path. *kept_under_noise*: share of recognised clips still recognised with white noise at 20 dB.

| human_branch                 |   clips |   residual |   recognised_but_other |   kept_under_noise |
|:-----------------------------|--------:|-----------:|-----------------------:|-------------------:|
| Wind                         |      36 |       0.75 |                   0.22 |               0.56 |
| Glass                        |      55 |       0.71 |                   0.56 |               0.69 |
| Deformable shell             |     109 |       0.66 |                   0.27 |               0.49 |
| Generic impact sounds        |     121 |       0.58 |                   0.27 |               0.76 |
| Onomatopoeia                 |     607 |       0.55 |                   0.19 |               0.82 |
| Tools                        |     110 |       0.53 |                   0.31 |               0.73 |
| Human locomotion             |     146 |       0.49 |                   0.3  |               0.74 |
| Mechanisms                   |     245 |       0.49 |                   0.2  |               0.82 |
| Liquid                       |     193 |       0.44 |                   0.31 |               0.86 |
| Digestive                    |      66 |       0.44 |                   0.38 |               0.73 |
| Hands                        |      32 |       0.44 |                   0.17 |               0.78 |
| Wild animals                 |     137 |       0.43 |                   0.01 |               0.87 |
| Water                        |     267 |       0.39 |                   0.11 |               0.88 |
| Domestic sounds, home sounds |     744 |       0.39 |                   0.24 |               0.79 |
| Engine                       |     146 |       0.36 |                   0.16 |               0.69 |
| Musical instrument           |     772 |       0.36 |                   0.09 |               0.64 |
| Human voice                  |     719 |       0.34 |                   0.08 |               0.76 |
| Alarm                        |     156 |       0.33 |                   0.13 |               0.81 |
| Human group actions          |     320 |       0.32 |                   0.17 |               0.82 |
| Bell                         |     141 |       0.3  |                   0.07 |               0.86 |
| Vehicle                      |     241 |       0.27 |                   0.07 |               0.72 |
| Explosion                    |      73 |       0.26 |                   0.06 |               0.87 |
| Domestic animals, pets       |     171 |       0.21 |                   0.04 |               0.86 |
| Thunderstorm                 |      96 |       0.18 |                   0.03 |               0.95 |
| Respiratory sounds           |      87 |       0.11 |                   0.12 |               0.84 |

## Decay

- Memory lines: 900 (≤ 80 per human branch), seeds [0, 1, 2].
- Kept after generation 1: 39% (min 38%, max 41%).
- Memory empty at generation: seed 0 → 4, seed 1 → 5, seed 2 → 4.

Survival by human branch (generations, mean over lines and seeds):

| human_branch                             |   lines |   mean |
|:-----------------------------------------|--------:|-------:|
| Human group actions                      |      45 |   0.92 |
| Liquid                                   |      39 |   0.86 |
| Human voice                              |      41 |   0.85 |
| Domestic animals, pets                   |      44 |   0.82 |
| Musical instrument                       |      48 |   0.75 |
| Thunderstorm                             |      41 |   0.59 |
| Human locomotion                         |      35 |   0.57 |
| Engine                                   |      46 |   0.54 |
| Respiratory sounds                       |      41 |   0.52 |
| Digestive                                |      22 |   0.52 |
| Onomatopoeia                             |      43 |   0.5  |
| Livestock, farm animals, working animals |       9 |   0.48 |
| Vehicle                                  |      44 |   0.46 |
| Wild animals                             |      45 |   0.46 |
| Domestic sounds, home sounds             |      42 |   0.44 |
| Bell                                     |      33 |   0.42 |
| Water                                    |      43 |   0.4  |
| Alarm                                    |      49 |   0.38 |
| Generic impact sounds                    |      33 |   0.36 |
| Tools                                    |      29 |   0.36 |
| Explosion                                |      35 |   0.32 |
| Glass                                    |       8 |   0.29 |
| Mechanisms                               |      44 |   0.18 |
| Deformable shell                         |      20 |   0.15 |
| Wind                                     |       8 |   0.12 |
| Hands                                    |       8 |   0.08 |
| Music                                    |       1 |   0    |
| Fire                                     |       1 |   0    |
| Wood                                     |       3 |   0    |

Diversity (effective number of AST classes among recognised sounds), against random subsets of the original memory of the same size (baseline), and share of birds:

|   gen |   lines |   effective |   baseline |   birds |
|------:|--------:|------------:|-----------:|--------:|
|     0 |  900    |       99.69 |      99.69 |    0.03 |
|     1 |  355    |       57.93 |      82.2  |    0.05 |
|     2 |   94.67 |       26.88 |      48.54 |    0.08 |
|     3 |   16.67 |        9.38 |      13.92 |    0.03 |
|     4 |    3    |        1.89 |       2.98 |    0    |

Most frequent label among recognised sounds, by generation (seed 0): 0: Vehicle, 1: Vehicle, 2: Speech, 3: Speech

Oracle (generation 1 from the true AudioLDM-CLAP vector): recognised 35%, through the bridge 39%.

