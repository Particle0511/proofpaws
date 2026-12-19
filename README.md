# ProofPaws

Sponsor a rescue pet and see where your money goes. ProofPaws is a demo built for the
Kaggle PetFinder.my "AI Fur Good" hackathon.

**Payments in this demo are simulated. No real money moves.**

- Live demo (Hugging Face Space): `https://huggingface.co/spaces/particl3/proofpaws`
- Kaggle notebook (data analysis and model): `[ADD NOTEBOOK LINK](https://www.kaggle.com/code/sandeshjadhavsandesh/proofpaws-model)`

## What it does

1. **Pet need estimate.** A LightGBM model scores how likely a listing like this one was
   still waiting after 100 days, and shows a plain band (lower, moderate or higher need).
2. **Photo-reuse check.** Each uploaded photo gets a small fingerprint (a difference hash).
   Close matches with photos already on file are flagged for human review. Images are not stored.
3. **Sponsor meter (simulated).** A monthly funding goal and progress bar for one pet.

## Results (from the notebook)

- Task: predict "not adopted within 100 days" on the PetFinder.my adoption data.
- Validation: 5-fold, grouped by rescuer so a rescuer never appears in both train and test.
- Baseline "oldest first" AUC 0.643. Final model AUC 0.752. A different shuffle gave about 0.77
  with a feature we later removed (see the notebook).
- Scores are well calibrated: a score of 0.7 matched about 67% in the top decile.
- Photo-reuse check: handles resize, JPEG compression, brightness, black banners and mirror flips.
  It does not catch arbitrary crops or rotations.

## Files

| File | Purpose |
|---|---|
| `app.py` | Gradio app |
| `requirements.txt` | Pinned libraries (same versions as the notebook) |
| `proofpaws_model.joblib` | Trained model, column list and category lists |
| `breed_freq.joblib` | Breed counts used as a feature |
| `photo_index.joblib` | Fingerprints of the dataset photos |
| `lookups.json` | Breed, colour and state names |

## Run it locally

```
pip install -r requirements.txt
python app.py
```

## Limitations

- The model describes similar listings. It does not predict any single animal.
- Accuracy is weaker for animals aged about 4 months to 3 years.
- Monthly food and vet costs in the demo are estimates from public Malaysian price guides.
- The photo check cannot prove money was spent honestly. Flagged cases need a person.
- The demo registry is in memory and resets when the app restarts.
