# Banknote Authentication ML API

A machine learning REST API built with **FastAPI** and **scikit-learn** that predicts whether a banknote is authentic or not authentic based on wavelet-transformed image features.

## Overview

- **Model:** `RandomForestClassifier` trained in [`modelTraining.ipynb`](modelTraining.ipynb) (~99.0% test accuracy on a 70/30 train-test split).
- **Dataset:** [`data_banknote_authentication.csv`](data_banknote_authentication.csv) (1,372 samples, 4 numerical features + binary target `class`).
- **API Framework:** FastAPI + Uvicorn with Pydantic request validation.

### Input Features

| Feature    | Type    | Description                               |
| ---------- | ------- | ----------------------------------------- |
| `variance` | `float` | Variance of the Wavelet Transformed image |
| `skewness` | `float` | Skewness of the Wavelet Transformed image |
| `curtosis` | `float` | Curtosis of the Wavelet Transformed image |
| `entropy`  | `float` | Entropy of the image                      |

## Project Structure

```text
ML-Model/
├── app.py                              # FastAPI application & /predict endpoint
├── Banknote.py                         # Pydantic request schema (BankNote)
├── classifier.pkl                      # Pre-trained Random Forest model
├── data_banknote_authentication.csv    # Banknote authentication dataset
├── modelTraining.ipynb                 # Model training & evaluation notebook
├── pyproject.toml                      # Project metadata & dependencies (uv)
├── requirements.txt                    # Pip requirements
├── uv.lock                             # Locked dependency versions
├── LICENSE                             # MIT License
└── README.md
```

## Getting Started

### Prerequisites

- Python `>=3.14` (see [`.python-version`](.python-version))
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### Installation

#### Option 1: Using `uv` (Recommended)

```bash
git clone https://github.com/dineshraja-dr/Ml-Model.git
cd ML-Model
uv sync
```

#### Option 2: Using `venv` + `pip`

```bash
git clone https://github.com/dineshraja-dr/Ml-Model.git
cd ML-Model
python -m venv .venv
```

Activate the virtual environment:

- **PowerShell (Windows):** `.\.venv\Scripts\Activate.ps1`
- **Command Prompt (Windows):** `.venv\Scripts\activate.bat`
- **macOS / Linux / Git Bash:** `source .venv/bin/activate` (or `source .venv/Scripts/activate` on Git Bash)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the API

Start the FastAPI server locally:

```bash
uv run python app.py
```

Or using Uvicorn directly:

```bash
uv run uvicorn app:app --reload
```

Once started, the API is available at `http://127.0.0.1:8000` (Swagger UI at `http://127.0.0.1:8000/docs`).

## Testing the API with Thunder Client

You can test the `POST /predict` endpoint directly inside VS Code / Antigravity IDE using the **Thunder Client** extension:

1. Start the server (`uv run python app.py`).
2. Open **Thunder Client** from the sidebar and click **New Request**.
3. Set the HTTP method to **`POST`** and the URL to:
   ```text
   http://127.0.0.1:8000/predict
   ```
4. Click the **Body** tab and select **JSON**.
5. Paste the following JSON payload:
   ```json
   {
     "variance": 2.3,
     "skewness": 6.7,
     "curtosis": -1.2,
     "entropy": 0.45
   }
   ```
6. Click **Send**.

**Expected Response (`Status: 200 OK`):**

```json
{
  "prediction": "The banknote is authentic"
}
```

> **Note:** Always send the four fields inside the **Body → JSON** tab rather than as query parameters or headers; otherwise FastAPI will return `422 Unprocessable Content` (`"loc": ["body"], "type": "missing"`).

### Additional Test Payload (Not Authentic)

```json
{
  "variance": -1.3971,
  "skewness": 3.3191,
  "curtosis": -1.3927,
  "entropy": -1.9948
}
```

**Expected Response (`Status: 200 OK`):**

```json
{
  "prediction": "The banknote is not authentic"
}
```

## Other Ways to Test

### `curl`

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"variance": 2.3, "skewness": 6.7, "curtosis": -1.2, "entropy": 0.45}'
```

### PowerShell

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"variance": 2.3, "skewness": 6.7, "curtosis": -1.2, "entropy": 0.45}'
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

