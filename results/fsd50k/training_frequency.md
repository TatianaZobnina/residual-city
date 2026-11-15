# Did the models rarely hear these sounds in training?

AudioSet training set: 2,041,789 clips. For every FSD50K clip, *training count* = number of AudioSet training clips labelled with its most specific human label. 5790 clips in branches with ≥ 20 clips.

## 1. Across kinds of sound

| human_branch                 |   clips |   residual |   median_label_count |   branch_count | materials   |
|:-----------------------------|--------:|-----------:|---------------------:|---------------:|:------------|
| Wind                         |      36 |      0.75  |                 6454 |          14234 | True        |
| Glass                        |      55 |      0.709 |                  664 |           1636 | True        |
| Deformable shell             |     109 |      0.661 |                 1516 |           1826 | True        |
| Generic impact sounds        |     121 |      0.579 |                 3319 |          10420 | True        |
| Onomatopoeia                 |     607 |      0.552 |                 1379 |          29948 | False       |
| Tools                        |     110 |      0.527 |                  684 |          14847 | True        |
| Human locomotion             |     146 |      0.493 |                 1563 |           6302 | True        |
| Mechanisms                   |     245 |      0.486 |                 1558 |          14602 | True        |
| Liquid                       |     193 |      0.44  |                  661 |          11216 | False       |
| Digestive                    |      66 |      0.439 |                  709 |           4205 | False       |
| Hands                        |      32 |      0.438 |                   44 |           1031 | False       |
| Wild animals                 |     137 |      0.431 |                 1125 |          70391 | False       |
| Water                        |     267 |      0.39  |                 2727 |          31613 | False       |
| Domestic sounds, home sounds |     744 |      0.387 |                  723 |          31163 | False       |
| Engine                       |     146 |      0.363 |                 6089 |          49672 | False       |
| Musical instrument           |     772 |      0.361 |                 5559 |         539835 | False       |
| Human voice                  |     719 |      0.344 |                11451 |        1158939 | False       |
| Alarm                        |     156 |      0.327 |                 1002 |          32362 | False       |
| Human group actions          |     320 |      0.319 |                 1832 |          21600 | False       |
| Bell                         |     141 |      0.298 |                  783 |           5998 | False       |
| Vehicle                      |     241 |      0.274 |                 3684 |         315696 | False       |
| Explosion                    |      73 |      0.26  |                 2931 |          19170 | False       |
| Domestic animals, pets       |     171 |      0.211 |                 2512 |          52637 | False       |
| Thunderstorm                 |      96 |      0.177 |                 1163 |           2297 | False       |
| Respiratory sounds           |      87 |      0.115 |                  712 |           5917 | False       |

Rank correlation of residual share with training labels in the whole branch: -0.33 (p = 0.11); with the median count of the clips' own labels: -0.13 (p = 0.54).

Median training count of the clip's own label: materials 1,558, other sounds 1,840.

## 2. Clip by clip

By fifths of the training count of the clip's own label:

| count_fifth   |   residual |   median_count |   AST right |   CLAP right |   ImageBind right |
|:--------------|-----------:|---------------:|------------:|-------------:|------------------:|
| rarest        |      0.46  |            254 |       0.612 |        0.657 |             0.474 |
| 2             |      0.405 |            952 |       0.622 |        0.684 |             0.568 |
| 3             |      0.364 |           1832 |       0.637 |        0.715 |             0.669 |
| 4             |      0.373 |           3707 |       0.741 |        0.715 |             0.74  |
| most common   |      0.377 |          11834 |       0.826 |        0.729 |             0.688 |

Within the same kind of sound (one intercept per branch), effect of one standard deviation of log training count:

|                 |   odds ratio per 1 SD of log count |   ci_low |   ci_high |
|:----------------|-----------------------------------:|---------:|----------:|
| residual        |                               0.87 |     0.82 |      0.92 |
| AST right       |                               1.27 |     1.2  |      1.35 |
| CLAP right      |                               1.12 |     1.05 |      1.2  |
| ImageBind right |                               1.36 |     1.29 |      1.46 |

## 3. Does it explain the materials gap?

- Odds ratio of the residual for materials vs. other sounds: 2.14; taking training count into account: 2.08.
- Cross-validated AUC: training count alone 0.540, kind of sound alone 0.606, both 0.609.

