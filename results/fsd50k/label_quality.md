# What did the models hear when they learned these labels?

Weak labels: 527 classes from about 2 M AudioSet training clips. Strong labels: 120,459 clips with time stamps. A class needs ≥ 30 examples. Each of 5790 FSD50K clips gets the values of its most specific human label (coverage: alone 98%, with_speech_music 98%, seconds 98%, short 98%, masked_time 98%).

## 1. Materials vs. other sounds (median over clips)

|           |   labelled alone |   labelled with speech/music |   seconds the sound lasts (median) |   share of examples shorter than 1 s |   share of its time under speech/music |
|:----------|-----------------:|-----------------------------:|-----------------------------------:|-------------------------------------:|---------------------------------------:|
| materials |            0.301 |                        0.378 |                              2.303 |                                0.243 |                                  0.214 |
| other     |            0.329 |                        0.2   |                              4.757 |                                0.118 |                                  0.19  |

## 2. Kinds of sound

| human_branch                 |   clips |   residual |   alone |   with_speech_music |   seconds |   short |   masked_time |
|:-----------------------------|--------:|-----------:|--------:|--------------------:|----------:|--------:|--------------:|
| Wind                         |      36 |      0.75  |   0.092 |               0.076 |    10     |   0.006 |         0.247 |
| Glass                        |      55 |      0.709 |   0.215 |               0.713 |     1.156 |   0.459 |         0.339 |
| Deformable shell             |     109 |      0.661 |   0.125 |               0.753 |     4.102 |   0.133 |         0.261 |
| Generic impact sounds        |     121 |      0.579 |   0.185 |               0.789 |     0.205 |   0.901 |         0.253 |
| Onomatopoeia                 |     607 |      0.552 |   0.317 |               0.395 |     1.591 |   0.366 |         0.224 |
| Tools                        |     110 |      0.527 |   0.495 |               0.005 |     5.135 |   0.057 |         0.198 |
| Human locomotion             |     146 |      0.493 |   0.301 |               0.12  |     0.951 |   0.519 |         0.126 |
| Mechanisms                   |     245 |      0.486 |   0.492 |               0.392 |     9.992 |   0.039 |         0.194 |
| Liquid                       |     193 |      0.44  |   0.271 |               0.531 |     7.715 |   0.034 |         0.249 |
| Digestive                    |      66 |      0.439 |   0.465 |               0.021 |     3.597 |   0.21  |         0.03  |
| Hands                        |      32 |      0.438 |   0.341 |               0.182 |     0.387 |   0.735 |         0.334 |
| Wild animals                 |     137 |      0.431 |   0.773 |               0.103 |     5.84  |   0.151 |         0.244 |
| Water                        |     267 |      0.39  |   0.297 |               0.195 |    10     |   0.009 |         0.266 |
| Domestic sounds, home sounds |     744 |      0.387 |   0.344 |               0.384 |     2.622 |   0.202 |         0.251 |
| Engine                       |     146 |      0.363 |   0.119 |               0.202 |     9.996 |   0.017 |         0.073 |
| Musical instrument           |     772 |      0.361 |   0.349 |               0.075 |    10     |   0.021 |         0.142 |
| Human voice                  |     719 |      0.344 |   0.262 |               0.131 |     2.879 |   0.2   |         0.165 |
| Alarm                        |     156 |      0.327 |   0.274 |               0.482 |     3.323 |   0.136 |         0.165 |
| Human group actions          |     320 |      0.319 |   0.01  |               0.223 |     5.182 |   0.034 |         0.227 |
| Bell                         |     141 |      0.298 |   0.79  |               0.15  |     9.101 |   0.067 |         0.154 |
| Vehicle                      |     241 |      0.274 |   0.338 |               0.32  |    10     |   0.01  |         0.145 |
| Explosion                    |      73 |      0.26  |   0.47  |               0.446 |     1.873 |   0.196 |         0.275 |
| Domestic animals, pets       |     171 |      0.211 |   0.314 |               0.463 |     1.195 |   0.429 |         0.243 |
| Thunderstorm                 |      96 |      0.177 |   0.267 |               0.027 |     4.536 |   0.069 |         0.168 |
| Respiratory sounds           |      87 |      0.115 |   0.215 |               0.08  |     0.645 |   0.715 |         0.129 |

Rank correlation with the residual share across kinds of sound: labelled alone -0.14 (p = 0.49), labelled with speech/music +0.18 (p = 0.38), seconds the sound lasts (median) -0.05 (p = 0.81), share of examples shorter than 1 s +0.07 (p = 0.75), share of its time under speech/music +0.35 (p = 0.084).

## 3. Within a kind of sound, and the materials gap

within_kind_OR: odds ratio of the residual per 1 SD of the property, one intercept per branch. materials_OR: odds ratio of the residual for materials vs. other sounds, alone and with the property taken into account (on the clips that have it).

| property                             |   clips |   within_kind_OR |   ci_low |   ci_high |   materials_OR |   materials_OR_given_property |
|:-------------------------------------|--------:|-----------------:|---------:|----------:|---------------:|------------------------------:|
| labelled alone                       |    5661 |             1.07 |     1.01 |      1.14 |           2.18 |                          2.18 |
| labelled with speech/music           |    5661 |             1.14 |     1.06 |      1.22 |           2.18 |                          2.1  |
| seconds the sound lasts (median)     |    5673 |             0.99 |     0.9  |      1.09 |           2.18 |                          2.14 |
| share of examples shorter than 1 s   |    5673 |             1.03 |     0.96 |      1.11 |           2.18 |                          2.1  |
| share of its time under speech/music |    5673 |             1.23 |     1.17 |      1.31 |           2.18 |                          2.22 |

Cross-validated AUC on 5656 clips with all properties: label quality alone 0.571, kind of sound alone 0.614, both 0.631.

