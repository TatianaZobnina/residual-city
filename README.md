# Residual City

**What does a machine keep from an archive of sounds, and what does it lose when it remembers its own memories?**

A small research project behind the installation *Residual City* (*Остаточный город*, see
[docs/installation.md](docs/installation.md)). Three audio-recognition models listen to 22 field recordings. A
generative model then "imagines" new sound from what they recognised, and they listen again, over and over. Nobody
writes a text prompt, no model is fine-tuned or edited, and nothing is degraded on purpose. Decay is treated as a
**hypothesis to test**: does machine memory fall apart by itself when it feeds on its own output?

*Краткое описание на русском — [ниже](#кратко-по-русски).*

## Key finding: automatic tagging leaves sounds of materials unlabelled

When the three models tag an archive, **about 40% of the sound gets no reliable label**: 43% of our 22 field
recordings, 40% of 5825 human-labelled FSD50K clips. The gaps are not random. They fall on **sounds of materials and
textures**:

| | in the residual (FSD50K, by human label) |
|---|---|
| wind | 75% |
| glass | 71% |
| crushing, crumpling, tearing | 66% |
| impacts | 58% |
| tools | 53% |
| footsteps | 49% |
| mechanisms | 49% (city archive: industrial sites up to 98%) |
| *for comparison:* vehicles, explosions, pets, storms, breathing | 11–27% |

**What this means in practice.** In an archive tagged automatically, the sound of surfaces, materials and work is
the part most likely to become unsearchable, and it is often exactly what a recording of a place is about.

- *Where to spend manual tagging:* on these classes, rather than evenly.
- *How to find doubtful fragments without training anything:* look for disagreement between independent models.
  [residual_city/judges.py](residual_city/judges.py) does this in a few lines and works on any archive.

- *What does not help:* normalising loudness, or relaxing the agreement rule. The models genuinely know these
  sounds worse ([why](docs/why.md)).

Details: [FSD50K section](#does-it-generalise-the-same-machine-on-fsd50k),
[results/fsd50k/residual_by_human_branch.csv](results/fsd50k/residual_by_human_branch.csv).

![How the machine works](docs/img/machine_en.png)

## Method

1. **Archive.** 22 field recordings (birds, river, sea, industrial sites, rain, transport, voices, ambience), cut
   into 1042 fragments of 6 s. The recordings are not part of the repository (see [Data](#data)).
2. **Perception.** Each fragment becomes a 1024-d vector of [ImageBind](https://github.com/facebookresearch/ImageBind)
   (huge). This vector is the machine's *memory* of the fragment.
3. **Three judges.** Each fragment is labelled with the 527 AudioSet classes by three independent models:
   [AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593),
   [CLAP](https://huggingface.co/laion/clap-htsat-unfused) and ImageBind (zero-shot). Generic classes (*Silence*,
   *Noise*, *Inside, small room*, …) are ignored. Each top label is mapped to its branch of the AudioSet ontology.
   - **nothing found**: no informative class above 0.10 (AST);
   - **doubt**: the judges disagree (fewer than two in the same branch), or AST confidence is below 0.25 and the
     judges are not unanimous;
   - **recognised**: everything else.

   **Residual = nothing found ∪ doubt**: what the machine could not find, or is unsure about.
4. **Bridge.** [AudioLDM](https://huggingface.co/cvssp/audioldm) is conditioned on its own CLAP audio embedding, not
   on text. A ridge map takes ImageBind memory to that space; on recordings held out from fitting, its mean cosine
   similarity to the true embedding is **0.72** (5-fold split by recording).
5. **Decay loop.** Every recognised fragment starts a *memory line*. In each generation:
   memory → bridge → AudioLDM (6 s, 50 steps, guidance 2.5, no text) → the three judges listen. If the new sound is
   recognised, its ImageBind vector becomes the next memory; if not, the line ends. Run for 25 generations with
   5 random seeds. A seed only changes the generator's starting noise.

## Results

**43% of the archive is residual.** 448 of 1042 fragments: 48 with nothing found, 400 in doubt. The residual is not
spread evenly. Industrial sites and room ambience are mostly residual (up to 98–100% of a recording), but two
industrial recordings were understood completely. Birds and transport are mostly recognised.

![Residual by recording](results/figures/residual_by_recording.png)

**Memory empties by itself.** 594 memory lines enter the loop. About half are lost after the first generation
(294 on average, range 283–309), and the last line dies at generation 17–21. One exception: in one of the five seeds
a single line was still alive at generation 25. The five seeds are almost indistinguishable: the min–max band is
hard to see behind the mean.

![Decay curve](results/figures/decay_curve.png)

| seed | lines after gen 1 | after gen 5 | memory empty at |
|---|---|---|---|
| 0 | 285 | 72 | 19 |
| 1 | 283 | 75 | 21 |
| 2 | 296 | 73 | 17 |
| 3 | 309 | 75 | — (1 line left at 25) |
| 4 | 296 | 78 | 19 |

**What is forgotten first is not random.** Birds and insects survive about 3–3.5 generations on average; transport,
mechanisms, signals and explosions are usually lost at the first one (0.1–0.3; for explosions see the
[caveat](#how-robust-is-this) below). The order is the same in every seed:

| category | lines | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|---|
| birds | 204 | 3.32 | 3.39 | 3.52 | 3.83 | 3.85 |
| insects | 42 | 2.50 | 3.45 | 2.98 | 2.83 | 2.69 |
| voice | 39 | 0.41 | 0.62 | 0.69 | 0.49 | 0.77 |
| water | 64 | 0.58 | 0.67 | 0.38 | 0.42 | 0.42 |
| transport | 191 | 0.29 | 0.27 | 0.30 | 0.34 | 0.26 |
| mechanisms, signals | 21 | 0.14 | 0.14 | 0.29 | 0.29 | 0.38 |
| explosion, eruption | 23 | 0.09 | 0.04 | 0.04 | 0.09 | 0.22 |

*Mean number of generations a memory line stays recognised; category of the line's original AST label.*

![Survival by category](results/figures/survival_by_category.png)

The archive and its own re-imagining fail in different places. The machine *recognises* transport as well as birds
in the original recordings. Once it has to rebuild transport from memory, though, it no longer recognises the
result. Birds, which it can both hear and make, are what remains of the future city.

All numbers: [results/summary.md](results/summary.md) and the CSV files in [results/](results/).

## How robust is this?

Two further steps test the results without changing them: [scripts/07_robustness.py](scripts/07_robustness.py)
(from saved judgements, no model is run) and [scripts/08_controls.py](scripts/08_controls.py) (control runs of the
models). Details: [results/robustness/robustness.md](results/robustness/robustness.md),
[results/controls/controls.md](results/controls/controls.md).

**Thresholds.** Over 24 reasonable threshold pairs the residual is 34–59% of the archive (43% as set). Industrial
recordings are more residual than bird recordings in all 48 settings tried. Under every stricter recognition rule
birds still outlive transport. The order of the middle categories (water, voice) does change, so only the extremes
are claimed.

![Residual share by threshold](results/figures/thresholds.png)

**Uncertainty.** The unit of evidence is the recording, not the fragment, so the 95% intervals come from resampling
the 22 recordings. Residual share: 43% (28–59%). Birds outlive transport by 3.3 generations (2.0–4.3). Insects and
explosions each come from only two recordings, and nothing is claimed about them.

**Memory narrows, it does not only shrink.** At generation 0 the memory holds about 13 effective classes of sound,
and 34% of it is birds. By generation 2 three classes are left and 90% is birds; from generation 3 on it is 98%
birds. Random forgetting would keep the diversity much higher (grey line). Within two steps the machine reduces the
city to birds.

![Diversity](results/figures/diversity.png)

**Where memory is lost.** The loop has three links: the bridge, the generator and the judges. The controls separate
them (generation 1, seeds 0 and 1, same noise):

- *The bridge is not the bottleneck.* Generating from the true AudioLDM-CLAP vector of the original fragment instead
  of the bridged one gives almost the same result (birds 76% vs 79% kept, transport 18% vs 24%, everything 45% vs
  48% recognised).
- *What survives is what the judges recognise robustly.* No generation is involved here: the original fragments are
  only degraded. With white noise at 20 dB SNR, 86% of bird fragments are still recognised as birds, but only 36% of
  transport and 19% of mechanisms. A generated sound behaves like a degraded recording, and the categories that
  survive degradation are the ones that survive the loop. Water is the exception: noise makes water *easier* to
  recognise, yet generated water is not.
- *Caveat on explosions.* The loop's ear hears at 16 kHz, the generator's rate, while the archive was first judged
  with CLAP at 48 kHz. Even unchanged originals are not all recognised again by the loop's ear: 89% overall, 99% of
  birds, 89% of transport, but only 43% of explosions. Their fast loss is therefore largely an artefact of hearing,
  not of memory.

![Controls](results/figures/controls.png)

## Does it generalise? The same machine on FSD50K

[FSD50K](https://zenodo.org/records/4060432) (Fonseca et al., *IEEE/ACM TASLP* 2022) is an open set of Freesound
clips labelled by people with classes of the same AudioSet ontology. We used its evaluation split: the 5825 clips
of 6 s or more, one central 6 s window each. One 16 kHz ear judged both the clips and the loop, so the "two ears"
caveat does not apply here. The loop ran on 900 memory lines balanced over the human-labelled branches, with
3 seeds ([scripts/09_fsd50k.py](scripts/09_fsd50k.py), [results/fsd50k/summary.md](results/fsd50k/summary.md)).

**What holds**

- **About 40% is residual** (city archive: 43%). Where the machine is sure, it mostly agrees with people: for 85% of
  recognised clips the AST label lies on the path of a human label.
- **The residual falls on material and texture sounds.** Wind 75%, glass 71%, deformable shells 66%, impacts 58%,
  tools 53%, footsteps 49%, mechanisms 49% (they were also residual in the city archive). Breathing 11%, storms 18%,
  pets 21%, explosions 26% and vehicles 27% are rarely residual. For an archive tagged automatically, the sounds of
  surfaces and materials are the ones most likely to stay without a label.

  ![Residual by what people heard](results/figures/fsd50k_residual.png)
- **Memory empties by itself, and faster.** 39% of lines are left after generation 1 and none after generation 4–5
  (seeds 0–2).
- **It narrows faster than random forgetting.** At generation 2 the memory holds 27 effective classes, while a
  random subset of the same size would hold 49.
- **The bridge is not the bottleneck.** In generation 1, 35% of lines are recognised from the true AudioLDM-CLAP
  vector and 39% through the bridge.

![FSD50K decay](results/figures/fsd50k_decay.png)

**What does not hold**

- **The collapse to birds belongs to the city archive.** In FSD50K birds are 3–8% of the memory in every
  generation, and voice survives best (0.9 generations). In the city archive the share of lines kept *rises* from
  one generation to the next (49% → 59% → 75–79%): bird lines regenerate themselves and become an attractor. In
  FSD50K it falls (39% → 27% → 18%). A likely reason is that the archive's birds are long continuous birdsong of a
  place, while FSD50K's are short isolated calls. This is a hypothesis, not tested here.
- **Robustness to noise does not predict survival here.** Across 22 human-labelled branches the rank correlation is
  0.07. The explanation from the controls (what survives is what the judges hear robustly) fits the city archive
  but is not a general law.

**Why are sounds of materials residual?** Eight checks, each a script, are in
[docs/why.md](docs/why.md). In short:

- *Not the 16 kHz cut-off, not loudness, not our rule.* Scaling every clip to the same loudness leaves the residual
  unchanged (39.6% → 39.9%). Judged one by one against human labels, every model is genuinely worse on materials.
  Their first guess is right for 35–48% of material clips, against 67–74% for other sounds. ImageBind, the model
  the memory lives in, recognises glass in 13% of clips and crushing in 5%.
- *Not rarity in training.* Material labels are about as common in AudioSet as the others (median 1,558 vs 1,840
  training clips).
- *Partly the training examples.* Glass, crushing and impacts are short (an impact lasts about 0.2 s) and are
  labelled in clips that also contain speech or music 71–79% of the time. This does not fit wind or tools.
- *Partly the vocabulary.* The models name the action instead of the material: glass becomes Breaking or Ding,
  crushing becomes Crunch or Tearing, and impacts become Knock. Wind is heard as machine hum, vehicles or wind on
  the microphone.
- *No relabelling trick closes the gap.* Merging the branches the judges confuse, learned on one half and tested on
  the other, cuts the residual by about 5 points for materials and for other sounds alike.

**Practically.** Normalising loudness before tagging does not help. The residual is a reliable marker of what to
check by hand. For those clips, the AST and CLAP top-five classes are useful suggestions for a human labeller:
they contain a correct class three times out of four.

**Caveats specific to FSD50K.** CLAP and AudioLDM were trained on data that includes Freesound and may have heard
some of these clips; AST (trained on AudioSet/YouTube) has not. FSD50K labels describe the whole clip, and the 6 s
window may miss the labelled event. Most clips are isolated sound events, not field recordings of places.

## Limitations

- **Two ears.** The archive was judged with CLAP at 48 kHz and the loop at 16 kHz. This removes 11% of memory lines
  even without generation, and most of the explosions (see controls).
- **Small archive.** 22 recordings; the categories are unbalanced (204 bird lines vs 3 music).
- **One generator, one set of judges.** "Birds last" describes AudioLDM together with these three judges, not
  machine memory in general. The controls point to how robustly the judges recognise each category. Another
  generator and other judges are the next test.
- **Thresholds.** 0.10 / 0.25 and the "two of three in one ontology branch" rule are design choices. They were set
  once and not tuned on the results, but other choices would move the residual share.
- **Bridge.** Memory reaches the generator through a linear map (cosine 0.72). The oracle control shows that the map
  does not drive the result, but the loop still measures the whole chain.
- **Seeds.** Five seeds vary only the generator noise. The models and the archive are fixed.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put your own recordings in `data/sounds/` and list them in `data/recordings.csv` (format:
[data/recordings.example.csv](data/recordings.example.csv)). Then:

```bash
python scripts/01_prepare_audio.py      # 16/48 kHz mono, 6 s fragments, AudioSet ontology
python scripts/02_perceive.py           # ImageBind memory vectors
python scripts/03_judge.py              # three judges → residual
python scripts/04_bridge.py             # ImageBind → AudioLDM-CLAP bridge
python scripts/05_decay_loop.py --seed=0   # repeat for --seed=1..4; ~40 min per seed on an M2 Max
python scripts/06_analyze.py            # tables, figures, summary
python scripts/07_robustness.py         # thresholds, bootstrap, diversity (no models, minutes)
python scripts/08_controls.py --seeds=0,1   # perturbations + oracle generation (~40 min)
# FSD50K: download the evaluation split into data/fsd50k/ (see the script's docstring), then
python scripts/09_fsd50k.py prepare && python scripts/09_fsd50k.py hear     # ~1 h
python scripts/09_fsd50k.py loop --seed=0   # repeat for 1, 2; ~45 min each
python scripts/09_fsd50k.py oracle --seed=0 && python scripts/09_fsd50k.py analyze
python scripts/10_acoustics.py           # acoustic properties of the residual (no models, ~15 min)
python scripts/11_loudness.py            # the same clips at equal loudness (~40 min)
python scripts/12_anatomy.py             # each judge against human labels (~20 min)
python scripts/13_training_frequency.py  # AudioSet training counts; needs data/audioset/ (see docstring)
python scripts/14_label_quality.py       # label context and duration in AudioSet (weak + strong labels)
python scripts/15_confusions.py          # what the judges hear instead (seconds)
python scripts/16_merge.py               # merging competing branches, learned and tested on halves
```

Model weights download automatically on first use (ImageBind ≈ 4.5 GB into `checkpoints/`, the rest through
Hugging Face). Tested with Python 3.12 on Apple Silicon (MPS, fp32); CUDA and CPU work too. On the same machine,
seed 0 of this code gives exactly the numbers of the original installation run.

```
residual_city/   perception, judges, generator + bridge, the Machine, categories
scripts/         the steps above
results/         CSVs and figures from the 5-seed run (recordings anonymised as rec01…rec22)
docs/            the installation (installation.md) and why material sounds are residual (why.md)
```

## Data

The original recordings and the generated audio are not published. `results/` holds only labels, scores and
similarities per fragment and per generation, with recording names replaced by `rec01…rec22` and a coarse sound
type.

## License

Code: [MIT](LICENSE). Installation images in `docs/img/`: © Tatiana Zobnina. The models are subject to their own
licences, and some (for example the ImageBind weights) are non-commercial only. Check each model card before use.

---

## Кратко по-русски

**Что машина сохраняет из архива звуков и что теряет, когда вспоминает собственные воспоминания?**

**Главный практический вывод.** При автоматической разметке около 40% звука остаётся без надёжной метки: 43% в
нашем архиве и 40% в 5825 клипах FSD50K, размеченных людьми. Пропуски не случайны. Это прежде всего звуки
материалов и фактур:

| звук | в остатке |
|---|---|
| ветер | 75% |
| стекло | 71% |
| хруст, сминание, разрыв | 66% |
| удары | 58% |
| инструменты | 53% |
| шаги, механизмы | 49% |

Для сравнения, у транспорта, взрывов, животных и грозы — 11–27%.

В автоматически размеченном архиве именно звук поверхностей, материалов и работы рискует стать ненаходимым. А
часто именно он и составляет звук места. Ручную разметку стоит тратить прежде всего на эти классы. Сомнительные
фрагменты можно найти без обучения моделей: по расхождению нескольких независимых моделей.

Исследовательская часть инсталляции «Остаточный город». Три модели распознавания (AST, CLAP, ImageBind)
слушают 22 полевые записи. Генератор (AudioLDM) по вектору памяти, без текстовых промптов, «представляет» новый
звук, и модели слушают снова. Модели не дообучаются и не меняются, ничего не портится намеренно: распад — гипотеза,
которую мы проверяем.

- **Остаток — 43% архива** (448 из 1042 фрагментов): то, где машина ничего не нашла или сомневается. Больше всего
  его в записях производств и фоновой атмосферы.
- **Память пустеет сама.** Из 594 линий памяти после первого поколения остаётся около половины. Последняя линия
  исчезает на 17–21 поколении; в одном прогоне из пяти одна линия дожила до 25-го. Пять прогонов с разными
  зёрнами почти совпадают.
- **Забывается не случайное.** Птицы и насекомые держатся в среднем 3–3,5 поколения; транспорт, механизмы и
  взрывы теряются уже на первом. Порядок одинаков во всех пяти прогонах.
- **Память сужается.** Вначале в ней около 13 «эффективных» классов звука, птиц 34%. Ко второму поколению
  остаётся 3 класса, а с третьего поколения птиц 98%. Случайное забывание сохраняло бы разнообразие гораздо дольше.
- **Проверки устойчивости.**
  - При любых разумных порогах остаток составляет 34–59% архива.
  - Пересчёт по записям даёт 95% интервал 28–59%.
  - Разница «птицы минус транспорт» составляет 3,3 поколения (2,0–4,3), и она сохраняется при всех более строгих
    правилах.
- **Где теряется память.**
  - Мост между моделями ни при чём: генерация из «настоящего» вектора даёт почти то же самое.
  - Выживает то, что модели узнают устойчиво. Даже без генерации, при простом зашумлении исходников, птицы
    узнаются в 86% случаев, а транспорт в 36%.
  - Быстрое исчезновение взрывов во многом артефакт: петля слушает в 16 кГц, и даже неизменённые исходники со
    взрывами она узнаёт лишь в 43% случаев.
- **Проверка на FSD50K** (5825 клипов с метками людей).
  - Подтвердилось:
    - остаток около 40%;
    - машина хуже всего слышит звуки материалов и фактур: ветер, стекло, удары, инструменты, шаги, механизмы
      (49–75% в остатке);
    - память пустеет сама, даже быстрее (к 4–5 поколению);
    - она сужается быстрее, чем при случайном забывании;
    - мост между моделями ни при чём.
  - Не подтвердилось:
    - схлопывание в птиц — это особенность нашего архива: там длинное непрерывное пение птиц, которое
      генератор воспроизводит снова и снова;
    - объяснение через устойчивость к шуму на FSD50K не работает.
  - Почему звуки материалов попадают в остаток. Восемь проверок описаны в [docs/why.md](docs/why.md) (по-английски).
    - Дело не в срезе частот выше 8 кГц, не в громкости и не в нашем правиле. Если выровнять клипы по
      громкости, остаток не меняется. Модели действительно хуже знают эти звуки: на материалах первая догадка
      верна в 35–48% случаев, на остальных звуках — в 67–74%. ImageBind, в котором живёт память инсталляции,
      узнаёт стекло в 13% случаев, хруст — в 5%.
    - Дело и не в редкости: в обучающих данных AudioSet звуки материалов встречаются почти так же часто.
    - Частично виноваты обучающие примеры. Стекло, хруст и удары короткие, и модели учили их слышать под речью
      или музыкой. Для ветра и инструментов это объяснение не подходит.
    - Частично виноват словарь. Модели называют действие вместо материала: стекло — «разбивание», хруст —
      «треск», удар — «стук». Ветер путают с гулом машин и с шумом ветра в микрофоне.
    - Склейка путаемых названий почти не помогает, и разрыв сохраняется. Остаток материалов в основном честный.
    - Практически: нормализация громкости перед разметкой не нужна. Остаток показывает, что проверять вручную.
      Первые пять вариантов AST и CLAP годятся как подсказки: правильный класс в них есть в трёх случаях из
      четырёх.
- **Ограничения:** маленький архив, один генератор и один набор моделей-«судей», выбранные вручную пороги, разная
  частота дискретизации при разметке архива и в петле.

Исходные записи и сгенерированный звук не публикуются; в `results/` только метки и числа по анонимизированным
записям.
