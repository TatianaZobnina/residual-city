# Where is memory lost?

Share of memory lines whose sound is recognised *as the same category* as the original fragment (first column: how well the bridge reproduces AudioLDM's own vector on held-out recordings). The loop's ear hears at 16 kHz, the generator's rate; the archive was first judged with CLAP at 48 kHz, so even the unchanged originals are not all re-recognised.

|                     |   lines |   bridge cosine (held-out) |   original, re-heard by the loop's ear |   original + noise 20 dB |   original + noise 10 dB |   original + low-pass 4 kHz |   generated from true CLAP (oracle) |   generated through the bridge (loop) |
|:--------------------|--------:|---------------------------:|---------------------------------------:|-------------------------:|-------------------------:|----------------------------:|------------------------------------:|--------------------------------------:|
| birds               |     204 |                       0.81 |                                   0.99 |                     0.86 |                     0.74 |                        0.87 |                                0.76 |                                  0.79 |
| insects             |      42 |                       0.51 |                                   0.95 |                     0.69 |                     0.43 |                        0.55 |                                0.19 |                                  0.31 |
| voice               |      39 |                       0.69 |                                   0.79 |                     0.59 |                     0.28 |                        0.74 |                                0.15 |                                  0.14 |
| water               |      64 |                       0.65 |                                   0.81 |                     0.8  |                     0.94 |                        0.64 |                                0.27 |                                  0.37 |
| transport           |     191 |                       0.76 |                                   0.89 |                     0.36 |                     0.13 |                        0.74 |                                0.18 |                                  0.24 |
| mechanisms, signals |      21 |                       0.68 |                                   0.67 |                     0.19 |                     0.14 |                        0.48 |                                0.05 |                                  0.02 |
| explosion, eruption |      23 |                       0.81 |                                   0.43 |                     0.26 |                     0    |                        0.48 |                                0.13 |                                  0.04 |

Oracle and loop columns: generation 1, seed(s) 0, 1, identical noise.
