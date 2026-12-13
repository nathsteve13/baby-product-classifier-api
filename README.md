# Baby Product Classifier API

A REST API that takes a photo of a baby product and returns its category. It is built with FastAPI and serves a MobileNetV2 model that I fine-tuned on 11 product categories.

This is part of my final-year thesis project at Universitas Surabaya. The main model research (a hybrid autoencoder + CNN) is in [baby-product-classifier](https://github.com/nathsteve13/baby-product-classifier).

[![tests](https://github.com/nathsteve13/baby-product-classifier-api/actions/workflows/tests.yml/badge.svg)](https://github.com/nathsteve13/baby-product-classifier-api/actions/workflows/tests.yml)

## Categories

`backpack`, `bnp`, `boy16y`, `boy36m`, `girl16y`, `girl36m`, `hat`, `shoes`, `socks`, `stroller`, `swimsuit`

## Run it

With Python 3.10 to 3.12:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Or with Docker:

```bash
docker build -t baby-product-classifier-api .
docker run -p 8002:8002 baby-product-classifier-api
```

The API runs at `http://localhost:8002`. Interactive docs are at `/docs` (Swagger) and `/redoc`.

Settings like the port and model path can be changed with environment variables. See `.env.example`.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/v1/predict` | Upload a JPG or PNG as `file` and get the predicted category |
| `GET` | `/health` | Health check |
| `GET` | `/` | API name and status |

Example:

```bash
curl -X POST http://localhost:8002/api/v1/predict -F "file=@hat.jpg"
```

```json
{
  "success": true,
  "filename": "hat.jpg",
  "prediction": "hat",
  "confidence": 0.93,
  "all_predictions": { "hat": 0.93, "backpack": 0.04, "shoes": 0.03, "...": 0.0 }
}
```

A file that isn't a JPG or PNG, or can't be read as an image, returns `400`.

## Project structure

```
app/
  main.py                  app setup, loads the model on startup
  core/config.py           settings and class names
  routers/prediction.py    /predict endpoint
  schemas/prediction.py    response model
  services/model_service.py  image preprocessing and prediction
models/
  mobilenetv2_best.keras   trained model (256x256 input, 11 classes)
tests/                     API tests with a fake model, no TensorFlow needed
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Tech

FastAPI, Uvicorn, TensorFlow / Keras, Pillow, pytest, Docker, GitHub Actions
