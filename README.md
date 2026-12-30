# Streamlit Interactive ML Web App — Iris Flower Predictor

An end-to-end beginner portfolio project: train a machine-learning classifier, save it with `joblib`, and use a Streamlit interface with sliders for real-time predictions.

## Project files

- `train_model.py` — trains and evaluates the model, then saves `iris_model.joblib`.
- `app.py` — interactive Streamlit application.
- `iris_model.joblib` — trained model artifact (created by the training script and included in this project ZIP).
- `requirements.txt` — Python dependencies.
- `PROJECT_REPORT.md` — short project report.

## 1. Setup

Install Python 3.10 or later. Open this folder in VS Code or a terminal.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 2. Train or regenerate the model

```bash
python train_model.py
```

This creates `iris_model.joblib` in the project folder and prints test metrics.

## 3. Run the web app locally

```bash
streamlit run app.py
```

Streamlit will open the app in your browser. Move the four sliders to change sepal length, sepal width, petal length, and petal width. The app immediately displays the predicted species and class probabilities.

## 4. Deploy online with Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `iris_model.joblib`, and `requirements.txt`. Include `README.md` if desired.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
4. Deploy. Keep the model artifact in the repository root so the app can load it.
5. If you update the code or model, push the changes to GitHub; Streamlit Cloud will rebuild the app.

## Notes

- This project uses the built-in public Iris dataset from scikit-learn; no separate CSV download is needed.
- The displayed test accuracy is measured on a held-out 20% test split. It is not a guarantee of accuracy on every future input.
- `joblib` model files should only be loaded from sources you trust.
