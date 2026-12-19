# Skin Image Classification

A Flask application that accepts an image and sends it to a TensorFlow/Keras model for classification. The configured output labels are No Acne, Mild Acne, Moderate Acne, and Severe Acne.

> **Note:** This is an educational prototype, not a medical diagnostic tool. The model's training data and clinical reliability have not been established in this repository. Do not use its output to make health or treatment decisions.

## Features

- Image upload through a Flask web page.
- JPG, JPEG, and PNG file support.
- Upload size limit of 5 MB.
- Image validation and preprocessing with Pillow.
- Model inference using TensorFlow/Keras.
- Display of the predicted label and model output score.

## Project files

- `app.py` – Flask routes, model loading, preprocessing, and prediction.
- `templates/index.html` – upload page and result display.
- `requirements.txt` – Python dependencies.
- `acne_cnn_model.h5` – model file, downloaded separately.
- `tests/test_upload_validation.py` – upload and model-output validation tests.

## Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it, then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the model file from the project link and place it next to `app.py`:

[Download model](https://drive.google.com/file/d/19H6aYr4m2POV7okmZzXwi4JOJQ7Dv5Pn/view?usp=sharing)

## Run

```bash
python app.py
```

Open `http://127.0.0.1:5000` in a browser.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use mocked model behaviour to check upload validation and preprocessing. They do not measure CNN accuracy.

## Model assumptions and limitations

The application expects 126 × 126 RGB input and four model outputs in the order defined in the code. These assumptions should be checked against the model's training setup. The displayed score is not a calibrated probability.

The repository does not include the training script, labelled dataset, class mapping documentation, or an evaluation report. Model performance should not be claimed without testing the exact model on a separate, labelled dataset.
