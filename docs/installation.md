# Residual City — the installation

The research in this repository started as an artwork: *Residual City* (*Остаточный город*), a sound and light
installation by Tatiana Zobnina, proposed for the 2026 Russian Media Artists Competition, theme "Archive of the Future".

## The idea

A neural network listens to archival recordings of places — ordinary days, recorded once and since then existing
only in the archive. What it recognises — birds, a train, an engine — becomes its memory. From that memory it
imagines a *future city*: new sound, generated from memory vectors with no text prompt at any step. Then it listens
to its own imaginings and decides again what it recognises. Every time it stops recognising its own memory, the room
is flooded by a flash.

What the machine never understood — the hum of a particular place, its silence, the sound of one surface — it never
stored, so it cannot forget it. When the future city has fallen silent, these untouched pieces of the original
recordings converge in the dark: the residual city, assembled from the machine's blind spot.

The work continues the line of Alvin Lucier's *I Am Sitting in a Room* (1969): there a recording was eroded by the
resonances of a room, here by machine perception — a semantic erosion of the archive. It asks whether algorithms,
in trying to structure and preserve human memory, destroy its very fabric.

## The station

One station in a darkened room of about 4 × 4 m. A single suspended unit holds a directional sound shower, a
projector pointing down, and a time-of-flight presence sensor. Stepping into the circle of light starts the cycle
of one place (30 s – 2 min). The sensor only starts the cycle; it never changes its course.

![The station in four states: memory, flash of forgetting, cooling, residual](img/station_states.png)

- **Light of memory** — a barely glowing warm spot on the floor while the machine still recognises something.
- **Flash of forgetting** — 1–3 frames of full white, a second pulse, then cooling through yellow and orange to red.
  Flashes are single events at least 8 s apart, driven by how many memory lines were lost in a generation.
- **Machine readings** — record number, generation and confidence per category, projected on the floor in
  seven-segment digits: cyan for what is recognised, red-orange for what was forgotten, pale warm for the residual.
- **Sound** — the future city in the foreground; the residual scattered and quiet, dropping out on every flash;
  when the future has emptied, the residual converges into one dense sound in the dark.

![Machine readings at the visitor's feet](img/station_pov.png)

## Prototype frames

| Second pulse of a flash | Residual in the dark |
|---|---|
| ![](img/prototype_flash.jpg) | ![](img/prototype_residual.jpg) |

All sound and light are computed in advance by the pipeline in this repository and played back on site.
