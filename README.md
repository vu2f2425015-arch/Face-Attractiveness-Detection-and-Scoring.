# Facial Beauty Prediction with MediaPipe + SCUT-FBP5500

Pipeline: MediaPipe Face Landmarker (468 landmarks) -> normalized geometric
ratio features -> LightGBM regressor, trained/evaluated on SCUT-FBP5500's
official fold splits.

## 1. Setup

```bash
pip install -r requirements.txt

# Download the Face Landmarker model (one-time):
wget -O face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## 2. Get the dataset

The code repo (train/test split files, etc.) is on GitHub, but the actual
5,500 images are hosted separately:

- Google Drive: https://drive.google.com/open?id=1w0TorBfTIqbquQVd6k3h_77ypnrvfGwf
- Baidu Pan: https://pan.baidu.com/s/1Ff2W2VLJ1ZbWSeV5JbF0Iw (password: if7p)

Unzip so you have an `Images/` folder containing files like `mty152.jpg`,
matching the names in `data/1/train_1.txt` / `test_1.txt`.

## 3. Extract features (run once per dataset)

```bash
python extract_dataset_features.py \
  --images_dir /path/to/Images \
  --labels_dir /path/to/SCUT-FBP5500-Database-Release-master/data/1 \
  --model_path face_landmarker.task \
  --out features.csv
```

This produces one CSV row per image: filename, score label, the 13
classical-proportion ratio features, and the 936-value normalized landmark
vector (468 points x [x, y]).

Some images may fail face detection (extreme angle, occlusion, etc.) --
these are logged to `failed_files.txt` and skipped.

## 4. Train

```bash
python train_model.py \
  --features features.csv \
  --train_list SCUT-FBP5500-Database-Release-master/data/1/train_1.txt \
  --test_list  SCUT-FBP5500-Database-Release-master/data/1/test_1.txt
```

Trains and evaluates two models for comparison:
- `ratios_only`: just the 13 interpretable proportion features
- `full_features`: proportions + raw landmark shape (usually stronger)

Reports Pearson correlation, MAE, and RMSE on the held-out test split --
same metrics used in the original SCUT-FBP5500 paper, so you can compare
against their AlexNet/ResNet-18/ResNeXt-50 benchmarks (Pearson ~0.82-0.87
in the paper). Repeat for folds 2-5 (`data/2` ... `data/5`) and average
for a full 5-fold cross-validation result.

## 5. Predict on a new photo

```bash
python predict.py --image someone.jpg \
  --model model_full_features.joblib \
  --landmarker_model face_landmarker.task
```

Prints both a predicted score and a plain-language classical-proportion
report (facial thirds, eye spacing, symmetry, lower-third ratio, face
shape) -- descriptive, not a validated attractiveness judgment.

## Notes / limitations

- **Bias**: SCUT-FBP5500's scores come from 60 raters and reflect their
  aesthetic norms. A model trained on it will inherit those norms and is
  not a neutral, generalizable standard -- treat outputs as reflecting
  this dataset's raters, not an objective truth.
- **"Facial thirds" caveat**: MediaPipe's mesh doesn't include the actual
  hairline, so the "upper third" here uses a forehead landmark as a proxy
  and will typically read shorter than a true hairline-to-brow measurement.
- **Face shape** classification is a coarse heuristic (few thresholds on
  two ratios), not a validated typology -- treat it as illustrative.
