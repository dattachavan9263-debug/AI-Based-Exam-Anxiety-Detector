"""
Step 1: Generate and save a synthetic exam anxiety dataset as CSV.
Run this ONCE before training.
"""
import pandas as pd
import random

random.seed(42)

LOW_TEMPLATES = [
    "I feel okay about the exam tomorrow.",
    "I studied well and I think I am ready.",
    "Exams are just a way to test knowledge; I am not worried.",
    "I slept fine last night and feel calm before the test.",
    "I prepared enough and I feel confident about this exam.",
    "I am mildly nervous but overall fine about the upcoming test.",
    "The exam is manageable; I reviewed all the chapters.",
    "I have done my best studying and now I just need to do the exam.",
    "I feel relaxed and ready to face the exam.",
    "Not too stressed, I think I have covered all topics.",
]

MODERATE_TEMPLATES = [
    "I am a bit anxious about the exam and keep reviewing notes.",
    "I feel butterflies in my stomach thinking about tomorrow's test.",
    "I studied but I am worried I might forget things during the exam.",
    "My hands feel slightly shaky when I think about the exam.",
    "I keep going over formulas again and again because I am nervous.",
    "I had trouble sleeping last night due to exam stress.",
    "I am somewhat stressed about performing well in the exam.",
    "The pressure of this exam is making me feel uneasy.",
    "I feel tense and have been studying extra hours for the test.",
    "I am moderately anxious and hope I remember everything during the exam.",
]

HIGH_TEMPLATES = [
    "I cannot stop panicking about the exam; my mind is blank with fear.",
    "I have been unable to sleep for days due to exam anxiety.",
    "I feel completely overwhelmed and cannot concentrate on studying at all.",
    "My heart races and I feel like I am going to fail no matter what.",
    "I feel nauseated and dizzy every time I think about the upcoming exam.",
    "I am terrified of the exam and feel like I cannot breathe properly.",
    "I broke down crying because the exam pressure is unbearable.",
    "I have a severe headache and cannot focus because of exam fear.",
    "I feel paralyzed with anxiety and cannot even open my textbooks.",
    "The thought of failing the exam makes me extremely distressed and hopeless.",
]

def make_varied(templates, n, label):
    rows = []
    extras = [
        "My stomach hurts from stress.", "I keep checking the clock.", 
        "I feel hopeless about this.", "I cannot eat properly.",
        "My palms are sweaty.", "I feel my mind going blank.",
        "", "", "",  # empty extras for variation
    ]
    for i in range(n):
        base = templates[i % len(templates)]
        extra = random.choice(extras)
        text = (base + " " + extra).strip()
        rows.append({"text": text, "label": label})
    return rows

data = []
data += make_varied(LOW_TEMPLATES, 400, 0)       # 0 = Low
data += make_varied(MODERATE_TEMPLATES, 400, 1)  # 1 = Moderate
data += make_varied(HIGH_TEMPLATES, 400, 2)      # 2 = High

random.shuffle(data)
df = pd.DataFrame(data)
df.to_csv("data/anxiety_dataset.csv", index=False)
print(f"✅ Dataset saved: {len(df)} rows → data/anxiety_dataset.csv")
print(df["label"].value_counts())
