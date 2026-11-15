# Is quietness a cause?

Every 6 s window scaled to -23 dBFS RMS (peak ≤ 0.99) and heard again by the same 16 kHz ear.

## FSD50K

- Residual: 39.6% as recorded → 39.9% at equal level.
- Windows that reached the target level: 74% (the rest are limited by their peaks).
- Changed verdict: 11% of clips (residual → recognised 5.4%, recognised → residual 5.7%).

By original level:

| level_fifth   |   level_db |   as_recorded |   equal_level |
|:--------------|-----------:|--------------:|--------------:|
| quietest      |    -48.808 |         0.491 |         0.475 |
| 2             |    -36.954 |         0.44  |         0.433 |
| 3             |    -29.427 |         0.359 |         0.36  |
| 4             |    -23.084 |         0.345 |         0.348 |
| loudest       |    -16.37  |         0.345 |         0.379 |

Odds ratio of the residual per 1 SD of original level, within kinds of sound: as recorded 0.82, equal level 0.89.

By kind of sound:

| human_branch                 |   clips |   level_db |   as_recorded |   equal_level |   change |
|:-----------------------------|--------:|-----------:|--------------:|--------------:|---------:|
| Wind                         |      36 |    -27.09  |         0.75  |         0.667 |   -0.083 |
| Glass                        |      55 |    -32.139 |         0.709 |         0.709 |    0     |
| Deformable shell             |     109 |    -38.395 |         0.661 |         0.734 |    0.073 |
| Generic impact sounds        |     121 |    -35.533 |         0.579 |         0.562 |   -0.017 |
| Onomatopoeia                 |     607 |    -33.975 |         0.552 |         0.516 |   -0.036 |
| Tools                        |     110 |    -26.767 |         0.527 |         0.5   |   -0.027 |
| Human locomotion             |     146 |    -35.173 |         0.493 |         0.507 |    0.014 |
| Mechanisms                   |     245 |    -34.133 |         0.486 |         0.461 |   -0.024 |
| Liquid                       |     193 |    -36.867 |         0.44  |         0.456 |    0.016 |
| Digestive                    |      66 |    -40.239 |         0.439 |         0.333 |   -0.106 |
| Hands                        |      32 |    -41.316 |         0.438 |         0.469 |    0.031 |
| Wild animals                 |     137 |    -30.446 |         0.431 |         0.438 |    0.007 |
| Water                        |     267 |    -30.723 |         0.39  |         0.39  |    0     |
| Domestic sounds, home sounds |     744 |    -35.496 |         0.387 |         0.414 |    0.027 |
| Engine                       |     146 |    -24.643 |         0.363 |         0.356 |   -0.007 |
| Musical instrument           |     772 |    -22.849 |         0.361 |         0.372 |    0.01  |
| Human voice                  |     719 |    -23.969 |         0.344 |         0.359 |    0.015 |
| Alarm                        |     156 |    -25.099 |         0.327 |         0.34  |    0.013 |
| Human group actions          |     320 |    -24.399 |         0.319 |         0.353 |    0.034 |
| Bell                         |     141 |    -30.104 |         0.298 |         0.312 |    0.014 |
| Vehicle                      |     241 |    -22.836 |         0.274 |         0.257 |   -0.017 |
| Explosion                    |      73 |    -25.518 |         0.26  |         0.233 |   -0.027 |
| Domestic animals, pets       |     171 |    -29.448 |         0.211 |         0.216 |    0.006 |
| Thunderstorm                 |      96 |    -27.976 |         0.177 |         0.094 |   -0.083 |
| Respiratory sounds           |      87 |    -30.895 |         0.115 |         0.172 |    0.057 |

## City archive (16 kHz ear for both)

- Residual: 42.8% as recorded → 46.8% at equal level.

| sound_type   |   fragments |   level_db |   as_recorded |   equal_level |
|:-------------|------------:|-----------:|--------------:|--------------:|
| rain         |          18 |    -41.295 |         0.833 |         0.833 |
| ambience     |          48 |    -36.112 |         0.792 |         0.667 |
| industrial   |         412 |    -26.256 |         0.641 |         0.692 |
| river        |          50 |    -38.719 |         0.42  |         0.64  |
| sea          |          60 |    -29.452 |         0.383 |         0.317 |
| voice        |          31 |    -29.681 |         0.355 |         0.387 |
| birds        |         330 |    -37.942 |         0.197 |         0.239 |
| transport    |          93 |    -17.262 |         0.097 |         0.151 |

