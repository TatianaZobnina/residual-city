# Why are sounds of materials residual?

The main [README](../README.md) shows that, on 5825 human-labelled FSD50K clips, the three judges leave
material and texture sounds unlabelled far more often than other sounds: 56% of wind, glass, crushing and
crumpling, impacts, tools, footsteps and mechanisms are residual, against 37% of everything else. This page
collects the checks of *why*, in the order they were run. Each step is one script and one results file. All
steps use the same 6 s windows, the same 16 kHz ear and the same rule as the main analysis.

| # | question | script | answer |
|---|---|---|---|
| 1 | Simple acoustic properties? | `10_acoustics.py` | Material sounds are quieter and noisier; noisiness and level matter a little within a kind of sound |
| 2 | The 16 kHz cut-off? | `10_acoustics.py` | No |
| 3 | Loudness itself? | `11_loudness.py` | No: equal loudness leaves the residual unchanged |
| 4 | The rule or the ontology? | `12_anatomy.py` | No: for materials every model is genuinely wrong more often |
| 5 | Rare in training? | `13_training_frequency.py` | A small part; materials are not rarer in AudioSet |
| 6 | Poor training examples? | `14_label_quality.py` | A part: glass, crushing, impacts are short and learned under speech or music; wind and tools are not |
| 7 | What is heard instead? | `15_confusions.py` | Action instead of material (glass → breaking); wind → machine hum, microphone wind |
| 8 | Can merging names fix it? | `16_merge.py` | Only a little, and not specifically for materials |

**Conclusion.** The gap is real, stable and has no single simple cause. Part of it comes from the training data:
short sounds labelled in clips dominated by speech or music. Part comes from the vocabulary, where one event can
be named by its material or by its action. For wind, the models cannot tell it from machine hum or from wind on
the microphone. No relabelling trick closes it: the residual of material sounds is mostly an honest sign that the
models do not know these sounds well.

---

**Why are sounds of materials residual?** [scripts/10_acoustics.py](../scripts/10_acoustics.py) measures, with no
model, five properties of the same 6 s window: energy above 8 kHz (which a 16 kHz ear never hears), noisiness
(spectral flatness), harmonic share, peakiness and level. Details: [results/fsd50k/acoustics.md](../results/fsd50k/acoustics.md).

- *Material sounds are quieter and noisier.* Glass, crushing and crumpling, impacts and hands sit at −32 to −41 dBFS,
  while vehicles, voice and music sit around −23. Across kinds of sound, residual share correlates with noisiness
  (+0.55), high-frequency energy (+0.54) and quietness (level −0.51).
- *Within the same kind of sound, only noisiness and level matter.* With one intercept per ontology branch, one
  standard deviation more noisiness raises the odds of being residual by 20% (95% CI 14–28%), and one standard
  deviation more level lowers them by 15% (9–20%).
- *The 16 kHz cut-off is not the explanation.* Within a kind of sound, high-frequency energy has no effect (odds
  ratio 1.02, CI 0.96–1.08). Wind, the most residual of all, has almost no energy above 8 kHz.
- *Most of it remains unexplained.* Simple properties predict the residual only a little (cross-validated AUC 0.57).
  The kind of sound predicts it a little better (0.61), and both together give 0.62. The rest probably lies in
  what the models were trained on and in the ontology and our rule, which these properties do not capture.

![Acoustic properties](../results/figures/fsd50k_acoustics.png)

**Is quietness a cause? No.** [scripts/11_loudness.py](../scripts/11_loudness.py) scales every window to the same level
(−23 dBFS RMS, peak ≤ 0.99) and lets the same ear hear it again. This changes only the absolute level, not the
sound or its signal-to-noise ratio. Details: [results/loudness.md](../results/loudness.md).

- *The residual does not shrink.* FSD50K: 39.6% as recorded, 39.9% at equal level. The quietest fifth of clips
  goes from 49% to 48%, which is far from the 35% of the loud ones. About 11% of verdicts flip, but equally in
  both directions (5.4% and 5.7%).
- *Material sounds stay residual.* Glass stays at 71%, crushing and crumpling rises from 66% to 73%, and impacts
  go from 58% to 56%.
- *Originally quiet clips are still lost more often*, even at equal level and within a kind of sound (odds ratio per
  standard deviation of original level: 0.82 as recorded, 0.89 at equal level). So what matters is what comes with
  a quiet recording, such as distance, room and a noise floor close to the sound, not the gain itself.
- *The city archive* behaves the same: 42.8% → 46.8%.

Practically: normalising loudness before automatic tagging does not help. The models are already insensitive to
gain, so the gap must be closed with labels, not preprocessing.

![Loudness normalisation](../results/figures/loudness.png)

**Do the models not know these sounds, or know them but disagree?** [scripts/12_anatomy.py](../scripts/12_anatomy.py)
keeps the full class probabilities of every judge and scores each judge separately against the human labels: a class
is right if it lies on the ontology path of a human label. Details: [results/fsd50k/anatomy.md](../results/fsd50k/anatomy.md).

- *The residual is mostly disagreement, not silence.* Only 5% of clips are "nothing found". 25% are clips where
  the judges point to different branches, and 9% are agreement without confidence. For materials these shares
  are 8%, 35% and 12%.
- *For materials, every model really is worse.* Their first guess is right for 46% (AST), 48% (CLAP) and 35%
  (ImageBind) of material clips, against 72%, 74% and 67% for other sounds. A correct class is still among the
  first five for 75–79% of material clips with AST and CLAP. The models hear something close, but rank it badly.
- *ImageBind, the model the memory lives in, is the weakest on materials.* Its first guess is right for 13% of
  glass and 5% of crushing and crumpling clips, and its top five contains a correct class for 54% of material
  clips. One plausible reason, not tested here, is that ImageBind learned sound through images, and many
  material sounds have no stable picture.
- *For materials, the residual is an honest error, not a naming problem.* Among residual material clips, two or
  more judges were right in only 16% of cases (46% for other sounds), and in 42% no judge was right. A coarser
  rule, with agreement on one of seven top-level categories, would cut the material residual from 56% to 34%.
  But AST would then be right for only 31% of what this rule recovers, so the rule mostly recovers mistakes.

So the gap is in the models themselves, most likely in what they were trained on, and not in our rule or in the
ontology. Practically, the residual is a reliable marker of material sounds to check by hand. For those clips the
AST and CLAP top five are useful *suggestions* for a human labeller: they contain a correct class three times
out of four.

![Anatomy of the residual](../results/figures/fsd50k_anatomy.png)

**Did the models rarely hear these sounds in training? Not rarer than other sounds.**
[scripts/13_training_frequency.py](../scripts/13_training_frequency.py) counts how often every class is labelled in the
AudioSet training set (2.04 million clips; all three judges learned from AudioSet). Details:
[results/fsd50k/training_frequency.md](../results/fsd50k/training_frequency.md).

- *Rarity matters clip by clip.* Within the same kind of sound, clips whose label is rarer in training are more
  often residual (odds ratio 0.87 per standard deviation of log count, CI 0.82–0.92). They are also more often
  misjudged by every model, most of all by ImageBind (1.36) and AST (1.27) and least by CLAP (1.12), whose
  training data reaches beyond AudioSet. The rarest fifth of clips is 46% residual, the rest 36–40%.
- *But it does not explain the materials gap.* Material labels are about as common in training as the others:
  a median of 1,558 training clips against 1,840. Across kinds of sound the link is weak (ρ = −0.33,
  p = 0.11). Thunderstorm and respiratory sounds are rare but almost always recognised, and wind is common
  but the most residual of all. Taking training count into account barely changes the odds ratio for
  materials, from 2.14 to 2.08.

So it is not *how much* the models heard of these sounds but *what* they heard. One untested candidate is the
quality of the training labels: in a 10 s AudioSet clip a material sound is often a short background event,
labelled weakly or inconsistently.

![Training frequency](../results/figures/fsd50k_training_frequency.png)

**What did the models hear when they learned these labels? Partly the problem, not the whole of it.**
[scripts/14_label_quality.py](../scripts/14_label_quality.py) uses Google's own AudioSet label files to describe each
class's training examples. The weak labels (2 M clips) show which other sounds are labelled alongside it. The
strong labels (120 k clips with time stamps) show how long the sound really lasts and how much of that time it is
under speech or music. Details: [results/fsd50k/label_quality.md](../results/fsd50k/label_quality.md).

- *Material sounds were learned from worse examples.* Compared with other sounds, they are labelled together with
  speech or music almost twice as often (38% of their training clips vs 20%). They last half as long (median
  2.3 s of 10 vs 4.8 s), and their examples are shorter than one second twice as often (24% vs 12%). For glass,
  crushing and crumpling, and impacts, 71–79% of training clips also contain speech or music. A typical impact
  lasts 0.2 s.
- *Within a kind of sound, this matters a little.* Clips whose label spends more of its training time under speech
  or music are more often residual (odds ratio 1.23 per standard deviation, CI 1.17–1.31).
- *But it does not explain the gap either.* Across kinds of sound, no property is significantly related to the
  residual share; the strongest is time under speech or music (ρ = +0.35, p = 0.08). Taking any of them into account
  leaves the odds ratio for materials at 2.1–2.2. The counterexamples are clear. Wind lasts the full 10 s and is
  rarely labelled with speech, yet it is the most residual. Tools are almost never labelled with speech or music
  and are residual in 53% of clips. Respiratory sounds are short (0.6 s) and are residual in only 11%.

So "materials" is not one problem. Glass, crushing and impacts fit the story of short sounds learned under speech
and music. Wind, tools and footsteps do not, and something else is at work there: possibly how hard these
classes are to tell from their neighbours, which none of our measures captures. Every explanation tested so far
(16 kHz, loudness, rule, training count, label context) accounts for only a small part. The gap is real and
stable, but it has no single simple cause.

![Label quality](../results/figures/fsd50k_label_quality.png)

**What do the models hear instead?** [scripts/15_confusions.py](../scripts/15_confusions.py) looks at every wrong first
guess. Details: [results/fsd50k/confusions.md](../results/fsd50k/confusions.md).

- *For most material sounds, the models name the action instead of the material, or the other way round.*
  - Glass is heard as Breaking, Smash, Ding, Singing bowl or Tuning fork.
  - Crushing and crumpling are heard as Crunch, Tearing, Crackle or Shuffling cards.
  - Impacts are heard as Knock or Basketball bounce.
  - Tools are heard as Rub, Knock or Wood.
  - Mechanisms are heard as Vehicle or Tick.

  AudioSet names a contact between objects in two ways, by material (Glass, Wood) and by action (Breaking,
  Knock, Crunch, Rub). These names sit in different branches, so one event has several plausible names and the
  judges pick different ones. Wrong guesses for materials stay in the same top-level category more often than
  for other sounds (39% vs 25%), and they spread over more substitute classes.
- *Wind is different: far misses.* Only 13% of its wrong guesses stay near. Wind is heard as Whir, Vehicle,
  Fire, sirens and aircraft, and as "Wind noise (microphone)". The models do not tell steady broadband wind from
  machine hum, or wind in the scene from wind on the microphone, and AudioSet files the latter under
  "Channel, environment and background".
- *ImageBind fails differently from the other two.* For crushing and crumpling it is wrong 95% of the time,
  mostly "Shuffling cards" (30%). For glass it is wrong 87% of the time, mostly "Tuning fork".
- *This describes the gap; it does not predict it.* Across kinds of sound, neither the share of near misses
  (ρ = +0.08) nor the spread of substitutes (+0.24) is significantly related to the residual share. The spread also
  grows with the number of errors, so it should be read with care.

![Confusions](../results/figures/fsd50k_confusions.png)

**Would merging competing names help? A little, and not specifically for materials.**
[scripts/16_merge.py](../scripts/16_merge.py) applies the "two of three judges" rule to groups of branches instead of
single branches. The groups are learned from where the judges' wrong guesses go on one half of FSD50K and
tested on the other half, with at most three branches per group. Without that cap the groups chain into a
single one, which is always "right" and says nothing. Details: [results/fsd50k/merge.md](../results/fsd50k/merge.md).

| rule (held-out half) | materials: residual | materials: recognised and right | other: residual | other: recognised and right | chance that the agreed group is right |
|---|---|---|---|---|---|
| installation | 56% | 36% | 37% | 57% | 11% |
| merged groups (≥ 15% of wrong guesses) | 50% | 41% | 32% | 64% | 20% |
| top-level categories | 34% | 58% | 21% | 74% | 34% |

- Merging cuts the residual by about 5 points and keeps the verdicts right (precision 83% for materials,
  93% for others). But it helps the other sounds as much as materials, so the gap remains.
- The largest gain is for crushing and crumpling: residual falls from 66% to 51%, and "recognised and right"
  rises from 27% to 47%. Wind, impacts and tools barely change.
- The learned groups are only partly stable between the two halves. Glass merges with impacts in one half only,
  and mechanisms with engines and vehicles in the other.
- Top-level categories halve the residual, but only because the answer becomes vague. A random clip would match
  the agreed category a third of the time.

So no relabelling trick closes the gap. The residual of material sounds is mostly honest: the models do not
know these sounds well enough.

![Merging competing names](../results/figures/fsd50k_merge.png)
