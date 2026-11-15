"""Coarse groups of AudioSet classes, used only to summarise results."""
from collections import Counter

GROUPS = {
    "birds": ["Bird vocalization, bird call, bird song", "Chirp, tweet", "Bird", "Owl", "Caw"],
    "insects": ["Insect", "Cricket", "Bee, wasp, etc.", "Fly, housefly"],
    "animals": ["Mouse", "Snake", "Frog", "Animal"],
    "transport": ["Vehicle", "Train", "Aircraft", "Fixed-wing aircraft, airplane", "Boat, Water vehicle",
                  "Reversing beeps"],
    "water": ["Stream", "Ocean", "Waves, surf", "Raindrop", "Rain on surface", "Pour", "Water", "Liquid", "Slosh",
              "Waterfall", "Gurgling"],
    "voice": ["Speech", "Whistling"],
    "explosion, eruption": ["Eruption", "Explosion", "Burst, pop", "Rumble"],
    "mechanisms, signals": ["Sliding door", "Door", "Beep, bleep", "Buzzer", "Sonar", "Air conditioning",
                            "Microwave oven", "Mechanisms", "Vibration", "Tick", "Ping", "Ding", "Radio",
                            "Single-lens reflex camera", "Whistle"],
    "music, chimes": ["Music", "Wind chime", "Jingle bell", "Chime", "Sine wave", "Sound effect"],
    "wind, rustle": ["Rustling leaves", "Rustle", "Wind noise (microphone)", "Whoosh, swoosh, swish"],
}
CAT = {label: g for g, labels in GROUPS.items() for label in labels}


def category(label):
    return CAT.get(label, "other")


def summary(labels, top=4):
    c = Counter(category(l) for l in labels)
    return " · ".join(f"{k} {v}" for k, v in c.most_common(top))
