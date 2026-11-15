# Robustness

## 1. Thresholds

Residual share of the archive over 24 threshold pairs (two of three judges): 34%–59% (installation: 43%). With all three judges required: 69%–75%.
Industrial recordings are more residual than bird recordings in 48 of 48 settings.

Survival by category (generations, mean over lines and 5 seeds) under stricter rules:

| rule                             |   lines |   birds |   insects |   voice |   water |   transport |   mechanisms, signals |   explosion, eruption |
|:---------------------------------|--------:|--------:|----------:|--------:|--------:|------------:|----------------------:|----------------------:|
| installation (0.10 / 0.25 / two) |     594 |    3.58 |      2.89 |    0.59 |    0.49 |        0.29 |                  0.25 |                  0.1  |
| T_SURE 0.30                      |     556 |    3.55 |      2.7  |    0.54 |    0.36 |        0.27 |                  0.17 |                  0.09 |
| T_SURE 0.40                      |     493 |    3.19 |      2.13 |    0.49 |    0.26 |        0.23 |                  0.1  |                  0.1  |
| T_FOUND 0.15                     |     578 |    3.53 |      2.84 |    0.59 |    0.46 |        0.3  |                  0.23 |                  0.1  |
| T_FOUND 0.20                     |     526 |    3.39 |      2.82 |    0.58 |    0.49 |        0.3  |                  0.23 |                  0.1  |
| all three agree                  |     324 |    0.58 |      0.42 |  nan    |    0.14 |        0.18 |                nan    |                nan    |

Birds outlive transport under every rule: True. Full category order unchanged: False.

## 2. Uncertainty (bootstrap over the 22 recordings, 2000 resamples)

Residual share: 43% (95% interval 28%–59%).

Survival by category, generations:

| category            |    mean |   ci_low |   ci_high |   recordings |
|:--------------------|--------:|---------:|----------:|-------------:|
| birds               | 3.58    |     2.34 |      4.5  |            8 |
| insects             | 2.89    |     2.37 |      5.1  |            2 |
| voice               | 0.59    |     0.28 |      1.3  |           10 |
| water               | 0.49    |     0    |      0.79 |            4 |
| transport           | 0.29    |     0.1  |      0.54 |           11 |
| mechanisms, signals | 0.25    |     0    |      0.39 |            5 |
| explosion, eruption | 0.1     |     0.05 |      1    |            2 |
| birds − transport   | 3.29014 |     2.04 |      4.26 |          nan |

Intervals are wide where a category comes from few recordings: the unit of evidence is the recording, not the fragment.

## 3. Does memory narrow?

Effective number of classes (exp of entropy of the AST top label) among recognised sounds, mean over seeds, against random subsets of the original memory of the same size:

|   gen |   lines |   effective |   baseline |   birds |
|------:|--------:|------------:|-----------:|--------:|
|     0 |   594   |       13.35 |      13.35 |    0.34 |
|     1 |   293.8 |        7.61 |      12.92 |    0.61 |
|     2 |   174.4 |        3.1  |      12.5  |    0.9  |
|     3 |   128.4 |        2.29 |      12.1  |    0.98 |
|     4 |   100.8 |        2.2  |      11.73 |    0.99 |
|     5 |    74.6 |        2.19 |      11.25 |    0.98 |
|     6 |    55.6 |        2.23 |      10.84 |    0.98 |
|     7 |    42   |        2.08 |      10.12 |    0.99 |
|     8 |    31   |        2.34 |       9.23 |    0.97 |
|     9 |    23.8 |        2.22 |       8.57 |    0.98 |
|    10 |    17.2 |        1.79 |       7.57 |    0.99 |
|    11 |    12.2 |        1.83 |       6.53 |    1    |
|    12 |     8.8 |        2.03 |       5.45 |    0.93 |

## 4. Generation 1: what happens to each kind of memory (share of lines, 5 seeds)

| from                |   doubt |   kept (same category) |   kept, but as something else |   nothing found |   lines |
|:--------------------|--------:|-----------------------:|------------------------------:|----------------:|--------:|
| birds               |    0.13 |                   0.82 |                          0.01 |            0.04 |     204 |
| insects             |    0.33 |                   0.32 |                          0.28 |            0.07 |      42 |
| voice               |    0.57 |                   0.14 |                          0.24 |            0.05 |      39 |
| water               |    0.65 |                   0.32 |                          0    |            0.02 |      64 |
| transport           |    0.61 |                   0.24 |                          0.03 |            0.12 |     191 |
| mechanisms, signals |    0.55 |                   0.04 |                          0.2  |            0.21 |      21 |
| explosion, eruption |    0.92 |                   0.05 |                          0.03 |            0    |      23 |

