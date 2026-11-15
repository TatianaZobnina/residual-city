# Merging names that compete for the same event

Groups of branches are learned on one half of FSD50K and tested on the other (two folds, averaged). *right_if_recognised*: of the clips the rule recognises, the share where the agreed group contains a human label; *chance_if_recognised*: the same for a random clip, i.e. how little the group says. *right_overall*: share of all clips recognised **and** right — the number an archive cares about.

| rule                 | materials: residual   | materials: right_if_recognised   | materials: chance_if_recognised   | materials: right_overall   | other: residual   | other: right_if_recognised   | other: chance_if_recognised   | other: right_overall   | all: residual   | all: right_if_recognised   | all: chance_if_recognised   | all: right_overall   |
|:---------------------|:----------------------|:---------------------------------|:----------------------------------|:---------------------------|:------------------|:-----------------------------|:------------------------------|:-----------------------|:----------------|:---------------------------|:----------------------------|:---------------------|
| installation rule    | 56%                   | 80%                              | 8%                                | 36%                        | 37%               | 91%                          | 12%                           | 57%                    | 40%             | 90%                        | 11%                         | 54%                  |
| merged ≥ 0.10        | 49%                   | 83%                              | 16%                               | 43%                        | 31%               | 93%                          | 20%                           | 64%                    | 34%             | 92%                        | 20%                         | 61%                  |
| merged ≥ 0.15        | 50%                   | 83%                              | 16%                               | 41%                        | 32%               | 93%                          | 20%                           | 64%                    | 34%             | 92%                        | 20%                         | 60%                  |
| merged ≥ 0.20        | 51%                   | 83%                              | 15%                               | 41%                        | 33%               | 93%                          | 19%                           | 62%                    | 35%             | 91%                        | 19%                         | 59%                  |
| merged ≥ 0.30        | 53%                   | 81%                              | 12%                               | 38%                        | 34%               | 92%                          | 16%                           | 61%                    | 37%             | 91%                        | 16%                         | 57%                  |
| top-level categories | 34%                   | 87%                              | 42%                               | 58%                        | 21%               | 94%                          | 33%                           | 74%                    | 23%             | 93%                        | 34%                         | 72%                  |

## Material branches, merge threshold 0.15

before / after: residual share; right_*: share of clips recognised and right.

| branch                |   clips |   before |   after |   right_before |   right_after |
|:----------------------|--------:|---------:|--------:|---------------:|--------------:|
| Wind                  |      36 |    0.756 |   0.706 |          0.162 |         0.188 |
| Glass                 |      55 |    0.708 |   0.601 |          0.165 |         0.254 |
| Deformable shell      |     109 |    0.66  |   0.506 |          0.271 |         0.474 |
| Generic impact sounds |     121 |    0.58  |   0.573 |          0.32  |         0.328 |
| Tools                 |     110 |    0.529 |   0.492 |          0.381 |         0.381 |
| Human locomotion      |     146 |    0.495 |   0.461 |          0.426 |         0.445 |
| Mechanisms            |     245 |    0.486 |   0.444 |          0.421 |         0.487 |

## Groups learned on half A (threshold 0.15)

- Deformable shell + Domestic sounds, home sounds + Hands
- Human group actions + Human voice + Respiratory sounds
- Explosion + Other sourceless + Thunderstorm
- Digestive + Onomatopoeia + Wild animals
- Alarm + Bell + Musical instrument
- Generic impact sounds + Glass
- Engine + Vehicle + Wind
- Liquid + Water

## Groups learned on half B (threshold 0.15)

- Deformable shell + Domestic sounds, home sounds + Water
- Human group actions + Human voice + Respiratory sounds
- Digestive + Domestic animals, pets + Onomatopoeia
- Explosion + Other sourceless + Thunderstorm
- Alarm + Bell + Musical instrument
- Engine + Mechanisms + Vehicle

