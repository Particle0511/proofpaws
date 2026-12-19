"""ProofPaws demo: pet-need estimate, photo-reuse check, simulated sponsor meter."""
import json
import os
import time
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

HERE = Path(os.environ.get("PROOFPAWS_DIR", Path(__file__).parent))

# Free Hugging Face accounts can only host Gradio Spaces on ZeroGPU, which requires at least
# one @spaces.GPU function at startup. Our app runs on CPU and never calls this function.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return 0
except ImportError:      # running locally or on Kaggle: no `spaces` package, nothing needed
    pass

# ---------- load artifacts (made in the Kaggle notebook) ----------
BUNDLE = joblib.load(HERE / "proofpaws_model.joblib")
MODEL, COLUMNS, CATS = BUNDLE["model"], BUNDLE["columns"], BUNDLE["categories"]
BREED_FREQ = joblib.load(HERE / "breed_freq.joblib")
PHOTO = joblib.load(HERE / "photo_index.joblib")
LOOK = json.loads((HERE / "lookups.json").read_text())

THRESH = int(PHOTO.get("thresh", 20))
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
REGISTRY = [PHOTO["hashes"]]          # demo registry: dataset photos + new accepted ones
MAX_REGISTRY_ROWS = 20000             # cap memory use
_calls = []                           # timestamps for a simple rate limit
MAX_CALLS_PER_MIN = 30

# ---------- label helpers ----------
def _names(mapping, allowed=None):
    out = {}
    for k, v in mapping.items():
        k = int(k)
        if allowed is None or k in allowed:
            out[v if isinstance(v, str) else v[1]] = k
    return dict(sorted(out.items()))

TYPE = {"Dog": 1, "Cat": 2}
GENDER = {"Male": 1, "Female": 2, "Mixed group": 3}
SIZE = {"Small": 1, "Medium": 2, "Large": 3, "Extra large": 4}
FUR = {"Short": 1, "Medium": 2, "Long": 3}
YNN = {"Yes": 1, "No": 2, "Not sure": 3}
SPAY = {"Yes": 1, "No": 2, "Not sure": 3}
HEALTH = {"Healthy": 1, "Minor injury": 2, "Serious injury": 3}

def breed_choices(animal):
    t = TYPE[animal]
    allowed = set(CATS.get("Breed1", []))
    return sorted(v[1] for k, v in LOOK["breeds"].items()
                  if int(v[0]) == t and int(k) in allowed)

BREED_ID = {(int(v[0]), v[1]): int(k) for k, v in LOOK["breeds"].items()}
COLORS = _names(LOOK["colors"])
STATES = _names(LOOK["states"], set(CATS.get("State", [])))

# ---------- 1) pet-need estimate ----------
def _cat(col, value):
    return pd.Categorical([value], categories=CATS[col])

def estimate_need(animal, age_months, gender, breed, color, size, fur, vacc, dewormed,
                  spayed, health, state, quantity, fee, photos, videos, name, description):
    t = TYPE[animal]
    breed_id = BREED_ID.get((t, breed), 307)
    desc, name = (description or ""), (name or "")
    row = {
        "Type": _cat("Type", t), "Age": int(age_months), "Breed1": _cat("Breed1", breed_id),
        "Breed2": _cat("Breed2", 0), "Gender": _cat("Gender", GENDER[gender]),
        "Color1": _cat("Color1", COLORS[color]), "Color2": _cat("Color2", 0),
        "Color3": _cat("Color3", 0), "MaturitySize": SIZE[size], "FurLength": FUR[fur],
        "Vaccinated": YNN[vacc], "Dewormed": YNN[dewormed], "Sterilized": SPAY[spayed],
        "Health": HEALTH[health], "Quantity": max(int(quantity), 1), "Fee": float(fee),
        "State": _cat("State", STATES[state]), "VideoAmt": int(videos), "PhotoAmt": int(photos),
        "HasName": int(len(name.strip()) > 0), "DescLength": len(desc),
        "Breed1Freq": BREED_FREQ.get(breed_id, 0),
        "PhotosPerPet": photos / max(int(quantity), 1), "DescWords": len(desc.split()),
        "HasFee": int(fee > 0), "NameLength": len(name), "AgeYears": age_months / 12,
        "HasSecondBreed": 0,
        "CareScore": int(YNN[vacc] == 1) + int(YNN[dewormed] == 1) + int(SPAY[spayed] == 1),
    }
    X = pd.DataFrame({c: row[c] for c in COLUMNS})
    return float(MODEL.predict_proba(X[COLUMNS])[0, 1]), row

def band(p):
    if p < 0.15:
        return "Lower need", "#2e7d32"
    if p < 0.40:
        return "Moderate need", "#ef6c00"
    return "Higher need", "#c62828"

def need_report(*args):
    p, row = estimate_need(*args)
    shown = ", ".join(f"{k}={v.categories[v.codes[0]] if hasattr(v, 'categories') else v}"
                      for k, v in row.items())
    label, colour = band(p)
    tenths = round(p * 10)
    return (f"<div style='padding:14px;border-radius:10px;border:2px solid {colour}'>"
            f"<h3 style='margin:0;color:{colour}'>{label}</h3>"
            f"<p>About <b>{tenths} in 10</b> past listings like this one were still waiting "
            f"after 100 days (model score {p:.2f}).</p>"
            f"<p style='font-size:0.85em;opacity:0.8'>This describes similar listings, not "
            f"this animal. Accuracy: AUC 0.75 on held-out rescuers.</p>"
            f"<details><summary>Inputs the model used</summary>"
            f"<p style='font-size:0.8em'>{shown}</p></details></div>")

# ---------- 2) photo-reuse check ----------
def dhash(im, size=16):
    g = np.asarray(im.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=float)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())

def _crop(im, f):
    w, h = im.size
    dw, dh = int(w * (1 - f) / 2), int(h * (1 - f) / 2)
    return im.crop((dw, dh, w - dw, h - dh))

def variants(im):
    im = im.convert("RGB")
    return [dhash(im), dhash(ImageOps.mirror(im)), dhash(_crop(im, 0.9)), dhash(_crop(im, 0.7))]

def rate_limited():
    now = time.time()
    _calls[:] = [t for t in _calls if now - t < 60]
    if len(_calls) >= MAX_CALLS_PER_MIN:
        return True
    _calls.append(now)
    return False

def check_photo(img):
    if img is None:
        return "Upload a photo first."
    if rate_limited():
        return "Too many checks right now. Please wait a minute and try again."
    img = img.copy()
    img.thumbnail((320, 320))
    hs = variants(img)
    index = np.concatenate(REGISTRY)
    dist = int(POP[np.bitwise_xor(index, hs[0])].sum(axis=1).min())
    if dist <= THRESH:
        return (f"<div style='padding:14px;border-radius:10px;border:2px solid #c62828'>"
                f"<b>Possible reuse.</b> This photo closely matches one already on file "
                f"(distance {dist}). It is sent for human review, not rejected.</div>")
    if sum(len(a) for a in REGISTRY) < MAX_REGISTRY_ROWS:
        REGISTRY.append(np.stack(hs))
    return (f"<div style='padding:14px;border-radius:10px;border:2px solid #2e7d32'>"
            f"<b>Looks new</b> (closest match distance {dist}). Added to the demo registry "
            f"as a fingerprint only; the image itself is not stored.</div>"
            f"<p style='font-size:0.85em;opacity:0.8'>Known limit: catches resize, "
            f"compression, brightness, banners and flips; it can miss arbitrary crops.</p>")

# ---------- 3) simulated sponsor meter ----------
# Monthly cost assumptions in RM (demo estimates from public Malaysian price guides, not quotes):
#  - FOOD: dry food only. Dog ~RM75, cat ~RM40 per month.
#  - VET: modelling allowance by need band. Lower = routine deworming plus spread-out vaccination.
#    Moderate = routine care plus sterilisation spread over about 6 months.
#    Higher = routine care plus a small treatment fund (an assumption, not a measured cost).
FOOD = {"Dog": 75, "Cat": 40}
VET = {"Lower need": 25, "Moderate need": 60, "Higher need": 150}

def make_goal(animal, *args):
    label, _ = band(estimate_need(animal, *args)[0])
    return FOOD[animal] + VET[label]

def meter_html(pledged, goal):
    pct = min(100, round(100 * pledged / goal)) if goal else 0
    return (f"<div style='border-radius:10px;border:1px solid #888;overflow:hidden'>"
            f"<div style='background:#ef6c00;color:#fff;width:{pct}%;padding:6px 10px;"
            f"min-width:60px'>RM {pledged} ({pct}%)</div></div>"
            f"<p>Monthly goal: <b>RM {goal}</b>. Demo only: no real payment happens. "
            f"Cost figures are assumptions.</p>")

def sponsor(amount, pledged, goal):
    if not goal:
        return meter_html(0, 0), 0
    pledged = min(goal, pledged + int(amount))
    return meter_html(pledged, goal), pledged

def set_goal(*args):
    goal = make_goal(*args)
    return meter_html(0, goal), 0, goal

# ---------- UI ----------
with gr.Blocks(title="ProofPaws") as demo:
    gr.Markdown("# 🐾 ProofPaws\nSponsor a rescue pet and see where your money goes. "
                "**Demo: payments are simulated.**")
    with gr.Tab("1. Pet need estimate"):
        with gr.Row():
            animal = gr.Dropdown(list(TYPE), value="Dog", label="Animal")
            age = gr.Number(value=6, minimum=0, maximum=240, precision=0, label="Age (months)")
            gender = gr.Dropdown(list(GENDER), value="Male", label="Gender")
        with gr.Row():
            breed = gr.Dropdown(breed_choices("Dog"), value=None, label="Breed")
            color = gr.Dropdown(list(COLORS), value=list(COLORS)[0], label="Main colour")
            state = gr.Dropdown(list(STATES), value=list(STATES)[0], label="State")
        with gr.Row():
            size = gr.Dropdown(list(SIZE), value="Medium", label="Size when grown")
            fur = gr.Dropdown(list(FUR), value="Short", label="Fur length")
            health = gr.Dropdown(list(HEALTH), value="Healthy", label="Health")
        with gr.Row():
            vacc = gr.Dropdown(list(YNN), value="No", label="Vaccinated")
            dewormed = gr.Dropdown(list(YNN), value="No", label="Dewormed")
            spayed = gr.Dropdown(list(SPAY), value="No", label="Sterilised")
        with gr.Row():
            quantity = gr.Number(value=1, minimum=1, maximum=20, precision=0, label="Animals in listing")
            fee = gr.Number(value=0, minimum=0, maximum=5000, label="Adoption fee (RM)")
            photos = gr.Slider(0, 10, value=3, step=1, label="Photos")
            videos = gr.Slider(0, 5, value=0, step=1, label="Videos")
        name = gr.Textbox(label="Name (optional)", max_length=40)
        desc = gr.Textbox(label="Description", lines=3, max_length=2000)
        btn = gr.Button("Estimate need", variant="primary")
        out = gr.HTML()
        animal.change(lambda a: gr.update(choices=breed_choices(a), value=None), animal, breed)
        inputs = [animal, age, gender, breed, color, size, fur, vacc, dewormed, spayed,
                  health, state, quantity, fee, photos, videos, name, desc]
        btn.click(need_report, inputs, out)
    with gr.Tab("2. Photo check"):
        gr.Markdown("Upload a pet photo to check whether it is already on file.")
        img = gr.Image(type="pil", label="Pet photo", sources=["upload"])
        gr.Button("Check photo", variant="primary").click(check_photo, img, gr.HTML())
    with gr.Tab("3. Sponsor (simulated)"):
        gr.Markdown("Uses the pet from tab 1. Set the goal, then pledge.")
        pledged, goal = gr.State(0), gr.State(0)
        meter = gr.HTML()
        gr.Button("Set goal from tab 1 details").click(set_goal, inputs, [meter, pledged, goal])
        amount = gr.Slider(5, 100, value=20, step=5, label="Pledge (RM, demo)")
        gr.Button("Sponsor (demo)").click(sponsor, [amount, pledged, goal], [meter, pledged])

demo.queue(max_size=20)
if __name__ == "__main__":
    demo.launch()
