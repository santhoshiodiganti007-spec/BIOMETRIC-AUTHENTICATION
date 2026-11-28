# AI-Driven Continuous Authentication Using Explainable Transformers and Behavioral Biometrics

Research implementation using **both typing and mouse behavior from the same users**.
No 97% accuracy claim is made. Report only measured held-out results.

## Dataset

[Keystroke and Mouse Dynamics for UEBA, version 1](https://data.mendeley.com/datasets/f78jsh6zp9/1)
by Alejandro G. Martin, Marta Beltran, Alberto Fernandez-Isabel and Isaac Martin de Diego (2020).
DOI: 10.17632/f78jsh6zp9.1. CC BY 4.0. Cite the authors and dataset.
The actual downloaded TSV has 142,691 events and 11 authenticated users, plus a pre-authentication pool.
The adapter excludes that pool. It uses timings and relative mouse motion, never text, user IDs,
DOM paths, session IDs, absolute dates or page attributes as model features.
Dataset files are downloaded separately and are not published in this repository.

Why not Aalto? Aalto is useful for keystrokes but does not supply paired desktop mouse data.
Do not join unrelated people from Aalto and Balabit as if they were multimodal users.

## Run in Colab

Open `Continuous_Authentication_Colab.ipynb` in Google Colab. Select a T4 GPU and run cells in order.
The notebook clones this repository and saves data/checkpoints under a new Google Drive experiment folder.

1. Install requirements.
2. Run `python data.py --base YOUR_EXPERIMENT_FOLDER` (about 37 MB download).
3. Inspect `data/processed/audit.csv` and `manifest.json` before training.
4. Smoke test: `python train.py --base YOUR_EXPERIMENT_FOLDER --epochs 1 --steps 2`.
5. Full train: `python train.py --base YOUR_EXPERIMENT_FOLDER --epochs 20 --steps 50`.
6. Compare `--mode keyboard`, `--mode mouse`, `--mode average`, `--mode gated` with the same budget.
7. Run seeds 42,43,44,45,46; the user split remains fixed. These seeds measure optimization variability, not population uncertainty.
8. Once settings are frozen, add `--test` to evaluate each selected run. Existing test files are not overwritten.
9. Run `python explain.py --base YOUR_EXPERIMENT_FOLDER --seed 42` for validation-example explanations.

Use a separate BASE for smoke and final experiments. Repeating a training command resumes `last.pt`.
Keep the same steps per epoch when resuming. Checkpoints contain optimizer, scaler and random states.
Only load your own trusted PyTorch checkpoint files.

## Architecture and protocol

Keyboard stream: hold, press interval, flight and release interval.
Mouse stream: event interval, relative x/y, speed, acceleration, direction sine/cosine and button indicator.
Two small Transformer encoders produce embeddings. The gated model learns a fusion weight and masks
absent modalities. Modality dropout trains resilience to missing input. Training uses supervised
contrastive loss, and verification compares cosine similarity to an enrollment template.

30-second nonoverlapping windows, at most 128 sampled events per stream. Feature normalization uses
training identities only. Split seed 42 assigns 7 users to training, 2 to validation, 2 to test.
Evaluation uses paired windows; enrollment is the first eligible session and probes are other sessions.
Each genuine trial has one matched impostor claim, so accuracy is balanced by design. It does not
represent an arbitrary deployment attack prevalence. Impostors are zero-effort, not skilled attacks.
Validation EER selects the checkpoint and threshold. Test FAR/FRR/accuracy use that fixed threshold.
Reported test EER is descriptive and must not be used to change the deployment threshold.

## Explainability and proposed research contribution

Feature occlusion replaces one standardized channel with its training-mean baseline and reports the
change in similarity. These are baseline-dependent model explanations, not causal explanations.
Attention weights alone are not offered as explanations. SHAP/LIME are not implemented or claimed.

Candidate contribution: evaluate missing-modality-aware Transformer fusion plus feature explanations
under a held-out-user, cross-session protocol. Compare unimodal models, equal fusion, learned fusion,
and missing-stream conditions. To establish novelty, review prior work and evaluate explanation
faithfulness/stability and sequential false-alarm/detection-delay tradeoffs. These are still research tasks.

Existing work already covers multimodal authentication and explainable Transformers:
- Bailey et al. (2014), https://doi.org/10.1016/j.cose.2014.03.005
- MBBFAuth (2024), https://doi.org/10.1109/TIFS.2024.3480363
- BehaveFormer, https://arxiv.org/abs/2307.11000
- TriadAuth, https://doi.org/10.1049/cit2.70173

## Demo versus trained model

`docs/index.html` is a browser-local consent-based capture and visualization demo. It stores no data
on a server, does not capture outside its interaction panel, and does not pretend to run the Python
model. Export produces anonymized event timings, coordinates and per-session random key IDs, not text.
No real account access is granted or revoked. `ContinuousPolicy` illustrates a step-up decision;
its sequential behavior still requires calibration and attack-stream testing.

GitHub Pages can host this static demo. It cannot execute PyTorch. A model-serving backend and
real-world validation are required before deployment as an authentication service.

## Limitations and accuracy target

Only two held-out identities per validation/test split is weak evidence. Device/task differences may
confound identity. Pixel-based mouse measures are screen-dependent. Events are sparse and variable.
Window-sampling may omit events. Repeated windows are correlated. One small dataset cannot establish
97% generalizable accuracy, spoof resistance, long-term drift robustness or production readiness.
For stronger evidence obtain BB-MAS or the ISOT combined dataset (access conditions apply), verify
their pairing/session schema, and repeat the evaluation; do not silently change test splits to improve scores.

## Local checks

`python -m unittest discover -s tests -v`

Synthetic fixtures test correctness only and are never reported as research accuracy.
