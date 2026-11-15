# What do the models hear instead?

All three judges pooled. *wrong_rate*: share of first guesses not on the path of a human label. Of the wrong guesses: *near* = same top-level category; *effective_substitutes* = exp(entropy) of the wrong classes (1 = always the same substitute); *top_substitute_share* = share taken by the single most common one.

| branch                       |   residual |   wrong_rate |   wrong |   near |   effective_substitutes |   top_substitute_share | most_common_substitutes                                                      |
|:-----------------------------|-----------:|-------------:|--------:|-------:|------------------------:|-----------------------:|:-----------------------------------------------------------------------------|
| Wind                         |      0.75  |        0.731 |      79 |  0.127 |                  35.932 |                  0.089 | Whir 9%; Wind noise (microphone) 8%; Vehicle 6%                              |
| Glass                        |      0.709 |        0.703 |     116 |  0.414 |                  32.253 |                  0.138 | Breaking 14%; Tuning fork 9%; Singing bowl 9%                                |
| Deformable shell             |      0.661 |        0.682 |     223 |  0.386 |                  29.317 |                  0.139 | Shuffling cards 14%; Crunch 8%; Tearing 8%                                   |
| Generic impact sounds        |      0.579 |        0.581 |     211 |  0.246 |                  71.853 |                  0.057 | Finger snapping 6%; Basketball bounce 5%; Knock 4%                           |
| Onomatopoeia                 |      0.552 |        0.431 |     784 |  0.267 |                 148.833 |                  0.043 | Sound effect 4%; Creak 4%; Music 3%                                          |
| Tools                        |      0.527 |        0.482 |     159 |  0.566 |                  61.486 |                  0.069 | Rub 7%; Wood 4%; Basketball bounce 4%                                        |
| Human locomotion             |      0.493 |        0.502 |     220 |  0.25  |                  57.772 |                  0.082 | Walk, footsteps 8%; Shuffle 6%; Knock 5%                                     |
| Mechanisms                   |      0.486 |        0.54  |     397 |  0.683 |                  78.483 |                  0.083 | Vehicle 8%; Tick 4%; Power windows, electric windows 4%                      |
| Liquid                       |      0.44  |        0.363 |     210 |  0.419 |                  39.526 |                  0.157 | Water 16%; Water tap, faucet 10%; Rain on surface 5%                         |
| Digestive                    |      0.439 |        0.49  |      97 |  0.144 |                  17.979 |                  0.33  | Crunch 33%; Frying (food) 8%; Beatboxing 6%                                  |
| Hands                        |      0.438 |        0.5   |      48 |  0.104 |                  24.609 |                  0.125 | Sound effect 12%; Writing 8%; Scissors 8%                                    |
| Wild animals                 |      0.431 |        0.226 |      93 |  0     |                  57.17  |                  0.065 | Hiss 6%; Vehicle 4%; Wind noise (microphone) 3%                              |
| Water                        |      0.39  |        0.342 |     274 |  0.033 |                  61.965 |                  0.073 | Rowboat, canoe, kayak 7%; Water tap, faucet 5%; Sink (filling or washing) 5% |
| Domestic sounds, home sounds |      0.387 |        0.369 |     823 |  0.4   |                  90.726 |                  0.06  | Water 6%; Filing (rasp) 5%; Tearing 5%                                       |
| Engine                       |      0.363 |        0.29  |     127 |  0.756 |                  48.539 |                  0.071 | Vehicle 7%; Mechanisms 5%; Microwave oven 4%                                 |
| Musical instrument           |      0.361 |        0.135 |     313 |  0     |                  46.808 |                  0.112 | Speech synthesizer 11%; Ding 11%; Sine wave 6%                               |
| Human voice                  |      0.344 |        0.285 |     614 |  0.104 |                 105.562 |                  0.062 | Vocal music 6%; Music 5%; Grunge 4%                                          |
| Alarm                        |      0.327 |        0.303 |     142 |  0.289 |                  44.246 |                  0.134 | Speech synthesizer 13%; Beep, bleep 7%; Sound effect 6%                      |
| Human group actions          |      0.319 |        0.295 |     283 |  0.336 |                  42.31  |                  0.258 | Speech 26%; Hubbub, speech noise, speech babble 6%; Inside, public space 5%  |
| Bell                         |      0.298 |        0.324 |     137 |  0.226 |                  36.432 |                  0.08  | Singing bowl 8%; Ding 7%; Music 6%                                           |
| Vehicle                      |      0.274 |        0.169 |     122 |  0.484 |                  51.108 |                  0.107 | Whir 11%; Speech 6%; Gears 4%                                                |
| Explosion                    |      0.26  |        0.196 |      43 |  0.419 |                  23.777 |                  0.186 | Sound effect 19%; Smoke detector, smoke alarm 7%; Whip 5%                    |
| Domestic animals, pets       |      0.211 |        0.105 |      54 |  0     |                  42.86  |                  0.037 | Rowboat, canoe, kayak 4%; Wind noise (microphone) 4%; Clip-clop 4%           |
| Thunderstorm                 |      0.177 |        0.163 |      47 |  0.064 |                  18.555 |                  0.17  | Artillery fire 17%; Explosion 13%; Wind noise (microphone) 9%                |
| Respiratory sounds           |      0.115 |        0.322 |      84 |  0.655 |                  23.49  |                  0.155 | Sigh 15%; Female speech, woman speaking 12%; Snicker 7%                      |

- near: materials median 0.39, other 0.25; rank correlation with residual share across kinds of sound +0.08 (p = 0.71).
- effective_substitutes: materials median 57.77, other 43.55; rank correlation with residual share across kinds of sound +0.24 (p = 0.24).
- top_substitute_share: materials median 0.08, other 0.11; rank correlation with residual share across kinds of sound -0.18 (p = 0.39).

## Materials, judge by judge

| branch                | judge     | wrong   | near   | substitutes                                                                       |
|:----------------------|:----------|:--------|:-------|:----------------------------------------------------------------------------------|
| Wind                  | AST       | 72%     | 19%    | Vehicle 19%; Gong 12%; Sound effect 12%                                           |
| Wind                  | CLAP      | 83%     | 13%    | Whir 23%; Wind noise (microphone) 17%; Fire 10%                                   |
| Wind                  | ImageBind | 64%     | 4%     | Civil defense siren 9%; Narration, monologue 9%; Fixed-wing aircraft, airplane 9% |
| Glass                 | AST       | 71%     | 21%    | Breaking 36%; Ding 18%; Sine wave 8%                                              |
| Glass                 | CLAP      | 53%     | 38%    | Singing bowl 28%; Smash, crash 14%; Breaking 7%                                   |
| Glass                 | ImageBind | 87%     | 60%    | Tuning fork 15%; Blender 8%; Speech synthesizer 6%                                |
| Deformable shell      | AST       | 62%     | 69%    | Crunch 24%; Tearing 18%; Crushing 9%                                              |
| Deformable shell      | CLAP      | 47%     | 61%    | Splinter 14%; Crackle 14%; Crack 14%                                              |
| Deformable shell      | ImageBind | 95%     | 8%     | Shuffling cards 30%; Chopping (food) 12%; Sound effect 7%                         |
| Generic impact sounds | AST       | 48%     | 45%    | Knock 16%; Sound effect 9%; Tick 7%                                               |
| Generic impact sounds | CLAP      | 59%     | 28%    | Basketball bounce 14%; Clickety-clack 8%; Chop 6%                                 |
| Generic impact sounds | ImageBind | 68%     | 7%     | Sanding 5%; Wood block 5%; Sound effect 5%                                        |
| Tools                 | AST       | 56%     | 44%    | Rub 18%; Knock 8%; Music 6%                                                       |
| Tools                 | CLAP      | 40%     | 70%    | Basketball bounce 14%; Blender 7%; Slam 7%                                        |
| Tools                 | ImageBind | 48%     | 60%    | Mallet percussion 9%; Cymbal 6%; Wood block 6%                                    |
| Human locomotion      | AST       | 54%     | 27%    | Knock 14%; Speech 13%; Clip-clop 6%                                               |
| Human locomotion      | CLAP      | 42%     | 33%    | Shuffle 16%; Roll 10%; Walk, footsteps 10%                                        |
| Human locomotion      | ImageBind | 55%     | 18%    | Walk, footsteps 11%; Basketball bounce 6%; Shuffling cards 6%                     |
| Mechanisms            | AST       | 44%     | 57%    | Vehicle 30%; Tick 12%; Scissors 7%                                                |
| Mechanisms            | CLAP      | 59%     | 62%    | Power windows, electric windows 9%; Whir 7%; Effects unit 7%                      |
| Mechanisms            | ImageBind | 59%     | 83%    | Typewriter 6%; Fixed-wing aircraft, airplane 6%; Power tool 6%                    |

## Materials: branches the wrong guesses fall into

|                                                           |   share |
|:----------------------------------------------------------|--------:|
| ('Deformable shell', 'Domestic sounds, home sounds')      |    0.34 |
| ('Deformable shell', 'Onomatopoeia')                      |    0.18 |
| ('Deformable shell', 'Deformable shell')                  |    0.13 |
| ('Deformable shell', 'Other sourceless')                  |    0.06 |
| ('Generic impact sounds', 'Musical instrument')           |    0.16 |
| ('Generic impact sounds', 'Onomatopoeia')                 |    0.1  |
| ('Generic impact sounds', 'Domestic sounds, home sounds') |    0.09 |
| ('Generic impact sounds', 'Generic impact sounds')        |    0.07 |
| ('Glass', 'Generic impact sounds')                        |    0.17 |
| ('Glass', 'Musical instrument')                           |    0.15 |
| ('Glass', 'Onomatopoeia')                                 |    0.14 |
| ('Glass', 'Bell')                                         |    0.1  |
| ('Human locomotion', 'Domestic sounds, home sounds')      |    0.16 |
| ('Human locomotion', 'Human locomotion')                  |    0.15 |
| ('Human locomotion', 'Onomatopoeia')                      |    0.1  |
| ('Human locomotion', 'Generic impact sounds')             |    0.08 |
| ('Mechanisms', 'Domestic sounds, home sounds')            |    0.22 |
| ('Mechanisms', 'Vehicle')                                 |    0.21 |
| ('Mechanisms', 'Onomatopoeia')                            |    0.15 |
| ('Mechanisms', 'Tools')                                   |    0.06 |
| ('Tools', 'Domestic sounds, home sounds')                 |    0.2  |
| ('Tools', 'Musical instrument')                           |    0.13 |
| ('Tools', 'Surface contact')                              |    0.09 |
| ('Tools', 'Vehicle')                                      |    0.09 |
| ('Wind', 'Onomatopoeia')                                  |    0.16 |
| ('Wind', 'Vehicle')                                       |    0.15 |
| ('Wind', 'Miscellaneous sources')                         |    0.11 |
| ('Wind', 'Water')                                         |    0.09 |

