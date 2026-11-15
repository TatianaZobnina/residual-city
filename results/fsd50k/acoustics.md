# Why are sounds of materials residual?

5790 FSD50K clips in ontology branches with ≥ 20 clips. Features are measured on the same 6 s window the machine heard; hf_share on the original 44.1 kHz audio.

## 1. Each property alone

Residual share in the lowest and highest fifth of clips by each property:

| feature   |   spearman |       p | lowest_fifth   | highest_fifth   |
|:----------|-----------:|--------:|:---------------|:----------------|
| hf_share  |      0.077 | 3.7e-09 | 36%            | 48%             |
| flatness  |      0.09  | 6.2e-12 | 34%            | 48%             |
| harmonic  |     -0.057 | 1.4e-05 | 46%            | 37%             |
| peakiness |      0.039 | 0.0032  | 40%            | 46%             |
| level_db  |     -0.116 | 8.9e-19 | 49%            | 34%             |

## 2. What predicts the residual better? (5-fold cross-validated ROC AUC; 0.5 = chance)

|                              |   AUC |
|:-----------------------------|------:|
| kind of sound only (branch)  | 0.606 |
| properties of the sound only | 0.571 |
| both                         | 0.621 |

## 3. Within the same kind of sound

Logistic regression with one intercept per ontology branch, so differences *between* kinds of sound are taken out. Odds ratio > 1: more of this property → more often residual, for sounds of the same kind.

|           |   odds ratio per 1 SD |   ci_low |   ci_high |
|:----------|----------------------:|---------:|----------:|
| hf_share  |                  1.02 |     0.96 |      1.08 |
| flatness  |                  1.2  |     1.14 |      1.28 |
| harmonic  |                  1.04 |     0.97 |      1.13 |
| peakiness |                  1.01 |     0.93 |      1.08 |
| level_db  |                  0.85 |     0.8  |      0.91 |

## 4. Kinds of sound: median properties

| human_branch                 |   clips |   residual |   hf_share |   flatness |   harmonic |   peakiness |   level_db |
|:-----------------------------|--------:|-----------:|-----------:|-----------:|-----------:|------------:|-----------:|
| Wind                         |      36 |      0.75  |      0.001 |      0.002 |      0.766 |       0.257 |    -27.09  |
| Glass                        |      55 |      0.709 |      0.03  |      0.034 |      0.543 |       0.599 |    -32.139 |
| Deformable shell             |     109 |      0.661 |      0.151 |      0.071 |      0.218 |       0.557 |    -38.395 |
| Generic impact sounds        |     121 |      0.579 |      0.006 |      0.015 |      0.202 |       0.742 |    -35.533 |
| Onomatopoeia                 |     607 |      0.552 |      0.013 |      0.011 |      0.532 |       0.473 |    -33.975 |
| Tools                        |     110 |      0.527 |      0.05  |      0.02  |      0.485 |       0.36  |    -26.767 |
| Human locomotion             |     146 |      0.493 |      0.003 |      0.006 |      0.425 |       0.505 |    -35.173 |
| Mechanisms                   |     245 |      0.486 |      0.014 |      0.009 |      0.569 |       0.404 |    -34.133 |
| Liquid                       |     193 |      0.44  |      0.049 |      0.04  |      0.525 |       0.355 |    -36.867 |
| Digestive                    |      66 |      0.439 |      0.047 |      0.038 |      0.171 |       0.757 |    -40.239 |
| Hands                        |      32 |      0.438 |      0.062 |      0.048 |      0.01  |       0.958 |    -41.316 |
| Wild animals                 |     137 |      0.431 |      0.002 |      0.005 |      0.634 |       0.307 |    -30.446 |
| Water                        |     267 |      0.39  |      0.015 |      0.013 |      0.536 |       0.252 |    -30.723 |
| Domestic sounds, home sounds |     744 |      0.387 |      0.071 |      0.034 |      0.399 |       0.541 |    -35.496 |
| Engine                       |     146 |      0.363 |      0.003 |      0.002 |      0.77  |       0.229 |    -24.643 |
| Musical instrument           |     772 |      0.361 |      0     |      0     |      0.933 |       0.345 |    -22.849 |
| Human voice                  |     719 |      0.344 |      0.001 |      0.003 |      0.647 |       0.431 |    -23.969 |
| Alarm                        |     156 |      0.327 |      0.002 |      0.004 |      0.94  |       0.393 |    -25.099 |
| Human group actions          |     320 |      0.319 |      0.002 |      0.002 |      0.639 |       0.275 |    -24.399 |
| Bell                         |     141 |      0.298 |      0.002 |      0.001 |      0.903 |       0.406 |    -30.104 |
| Vehicle                      |     241 |      0.274 |      0.001 |      0.001 |      0.746 |       0.267 |    -22.836 |
| Explosion                    |      73 |      0.26  |      0.002 |      0.005 |      0.451 |       0.582 |    -25.518 |
| Domestic animals, pets       |     171 |      0.211 |      0     |      0.004 |      0.567 |       0.529 |    -29.448 |
| Thunderstorm                 |      96 |      0.177 |      0     |      0.001 |      0.643 |       0.429 |    -27.976 |
| Respiratory sounds           |      87 |      0.115 |      0.01  |      0.013 |      0.28  |       0.806 |    -30.895 |

Across branches, rank correlation of residual share with: hf_share +0.54, flatness +0.55, harmonic -0.32, peakiness +0.06, level_db -0.51.

