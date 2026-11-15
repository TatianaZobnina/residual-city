# Anatomy of the residual

5790 FSD50K clips in branches with ≥ 20 clips. *Materials* = Wind, Glass, Deformable shell, Generic impact sounds, Tools, Human locomotion, Mechanisms. A judge is *right* if its class lies on the ontology path of a human label.

## 1. What the residual is made of (share of all clips)

|           | residual   | nothing found   | judges disagree   | agree, but unsure   |
|:----------|:-----------|:----------------|:------------------|:--------------------|
| all       | 40%        | 5%              | 25%               | 9%                  |
| materials | 56%        | 8%              | 35%               | 12%                 |
| other     | 37%        | 5%              | 24%               | 9%                  |

## 2. Each judge alone: share of clips where it is right

top1 = its first guess; top5 = a correct class among its first five.

|                | all   | materials   | other   |
|:---------------|:------|:------------|:--------|
| AST top1       | 69%   | 46%         | 72%     |
| AST top5       | 88%   | 75%         | 90%     |
| CLAP top1      | 70%   | 48%         | 74%     |
| CLAP top5      | 90%   | 79%         | 92%     |
| ImageBind top1 | 63%   | 35%         | 67%     |
| ImageBind top5 | 80%   | 54%         | 85%     |

By kind of sound:

| branch                       |   clips |   residual |   AST top1 |   CLAP top1 |   ImageBind top1 |   AST top5 |   CLAP top5 |   ImageBind top5 |
|:-----------------------------|--------:|-----------:|-----------:|------------:|-----------------:|-----------:|------------:|-----------------:|
| Wind                         |      36 |      0.75  |      0.278 |       0.167 |            0.361 |      0.556 |       0.361 |            0.5   |
| Glass                        |      55 |      0.709 |      0.291 |       0.473 |            0.127 |      0.745 |       0.727 |            0.255 |
| Deformable shell             |     109 |      0.661 |      0.376 |       0.532 |            0.046 |      0.761 |       0.881 |            0.138 |
| Generic impact sounds        |     121 |      0.579 |      0.521 |       0.413 |            0.322 |      0.785 |       0.752 |            0.554 |
| Onomatopoeia                 |     607 |      0.552 |      0.54  |       0.68  |            0.488 |      0.787 |       0.878 |            0.651 |
| Tools                        |     110 |      0.527 |      0.436 |       0.6   |            0.518 |      0.755 |       0.864 |            0.773 |
| Human locomotion             |     146 |      0.493 |      0.459 |       0.582 |            0.452 |      0.747 |       0.849 |            0.637 |
| Mechanisms                   |     245 |      0.486 |      0.559 |       0.408 |            0.412 |      0.755 |       0.788 |            0.612 |
| Liquid                       |     193 |      0.44  |      0.534 |       0.777 |            0.601 |      0.85  |       0.927 |            0.782 |
| Digestive                    |      66 |      0.439 |      0.409 |       0.788 |            0.333 |      0.894 |       0.939 |            0.652 |
| Hands                        |      32 |      0.438 |      0.531 |       0.781 |            0.188 |      0.656 |       0.875 |            0.5   |
| Wild animals                 |     137 |      0.431 |      0.818 |       0.788 |            0.715 |      0.942 |       0.92  |            0.847 |
| Water                        |     267 |      0.39  |      0.742 |       0.536 |            0.697 |      0.929 |       0.831 |            0.884 |
| Domestic sounds, home sounds |     744 |      0.387 |      0.625 |       0.598 |            0.671 |      0.872 |       0.87  |            0.886 |
| Engine                       |     146 |      0.363 |      0.664 |       0.726 |            0.74  |      0.856 |       0.911 |            0.897 |
| Musical instrument           |     772 |      0.361 |      0.851 |       0.907 |            0.837 |      0.952 |       0.988 |            0.959 |
| Human voice                  |     719 |      0.344 |      0.837 |       0.702 |            0.606 |      0.962 |       0.936 |            0.834 |
| Alarm                        |     156 |      0.327 |      0.692 |       0.769 |            0.628 |      0.929 |       0.968 |            0.782 |
| Human group actions          |     320 |      0.319 |      0.688 |       0.753 |            0.675 |      0.897 |       0.916 |            0.875 |
| Bell                         |     141 |      0.298 |      0.794 |       0.61  |            0.624 |      0.929 |       0.901 |            0.837 |
| Vehicle                      |     241 |      0.274 |      0.793 |       0.809 |            0.892 |      0.929 |       0.942 |            0.963 |
| Explosion                    |      73 |      0.26  |      0.753 |       0.877 |            0.781 |      0.918 |       0.945 |            0.863 |
| Domestic animals, pets       |     171 |      0.211 |      0.889 |       0.906 |            0.889 |      0.971 |       0.988 |            0.942 |
| Thunderstorm                 |      96 |      0.177 |      0.875 |       0.854 |            0.781 |      0.969 |       0.948 |            0.875 |
| Respiratory sounds           |      87 |      0.115 |      0.816 |       0.828 |            0.391 |      0.954 |       0.977 |            0.724 |

## 3. Inside the residual

Share of residual clips:

|           | ≥ 2 judges right   | 1 judge right   | no judge right   | no correct class in any top 5   |
|:----------|:-------------------|:----------------|:-----------------|:--------------------------------|
| all       | 40%                | 38%             | 22%              | 6%                              |
| materials | 16%                | 42%             | 42%              | 15%                             |
| other     | 46%                | 37%             | 17%              | 4%                              |

## 4. A coarser rule

Two of three judges agreeing on one of the seven top-level categories (Human sounds, Animal, Music, Natural sounds, Sounds of things, Source-ambiguous sounds, Channel/environment/background) instead of the second-level branch.

|           | residual, branch rule   | residual, top-level rule   | AST right, recognised by branch rule   | AST right, recovered by top-level rule   |
|:----------|:------------------------|:---------------------------|:---------------------------------------|:-----------------------------------------|
| all       | 40%                     | 23%                        | 85%                                    | 58%                                      |
| materials | 56%                     | 34%                        | 73%                                    | 31%                                      |
| other     | 37%                     | 21%                        | 87%                                    | 63%                                      |

