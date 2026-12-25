# ClassiFable
**Teach your pixels. Build your own AI.** 🧠

A no-code, local-first image classification learning studio created by **Gauri Gandhi**.

🌐 **Live app** — https://gaurigandhi200517.github.io/classifable/

## What it does

- 🖼️ Create 2–8 object classes, upload authorized JPEG/PNG/WebP images or capture a local camera snapshot (where supported).
- 🔬 Train real multiclass softmax weights on 176 fixed spatial, histogram and edge features. Cross-entropy gradient descent fits only the training split.
- 📊 Inspect measured training/holdout accuracy, cross-entropy loss by epoch, sample counts and confusion matrix. Stratified split is seeded, and duplicate or indistinguishable features are rejected.
- 🎯 Predict on a separate image. Softmax scores are **not calibrated confidence**.
- 📦 Export or import a strictly validated JSON model with preprocessing parameters, weights, biases and labels, not raw images.
- 🧪 Learn with 30 original synthetic examples and fresh demo tests.
- 🎨 Six accessible light and dark palettes.

## Privacy and limits

Everything is processed locally in the browser. Images, feature vectors, models and predictions are held in session memory; refreshing or clearing the project discards them. Only theme preference is persisted. No network requests, external model, paid API or account. The optional camera starts only after a user action and tracks stop when capture or dialog closes, or when leaving the page. Exported weights and label names could still carry information about your training data; do not share sensitive models.

This is an educational classifier rather than a production image understanding system. The hand-crafted extractor is best for simple visual distinctions; it is not deep transfer learning, face recognition, or identity inference. Small or near-duplicate datasets can overestimate accuracy. Images from the same scene can leak across train/holdout, so collect independent examples. Do not use for high-stakes decisions or biometric identification. Camera usability depends on device permissions and secure contexts. Local file upload remains available.

Limits: 2–8 trainable classes, at least 4 unique images per class, 250 total photos, 8 MB per file, 16 megapixels per decoded image. All supported input is resized browser-locally.

## Implementation

- `index.html`, `styles.css`, `logo.svg` — responsive studio and original artwork
- `app.mjs` — image ingestion, UI, demo, metrics, camera and safe model I/O
- `engine.mjs` — feature extractor, stratified splits, real optimization and validated inference
- `engine.test.mjs` — actual training and validation tests

Run tests: `npm test`. Serve the directory via any static web server to use browser modules. No dependencies to install.

## Developer

Made with care by **Gauri Gandhi**.
