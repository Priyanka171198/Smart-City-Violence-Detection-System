# Violence Detection With C3D

Complete PyTorch project for binary violence detection on the Kaggle Real Life Violence Situations dataset.

Dataset:
`mohamedmustafa/real-life-violence-situations-dataset`

## 1. Create environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you use Anaconda and already have PyTorch installed, you can install only the missing packages:

```bash
python3 -m pip install kagglehub opencv-python streamlit scikit-learn tqdm
```

## 2. Download dataset

```bash
python scripts/download_dataset.py
```

The script downloads through `kagglehub` and prints the local dataset path. You can also pass the path manually to training.

Expected dataset layout is detected automatically, including folders named like:

```text
Real Life Violence Dataset/
  Violence/
  NonViolence/
```

## 3. Train

```bash
python scripts/train.py --data-dir /path/to/dataset --epochs 15 --batch-size 4
```

Example using KaggleHub cache automatically:

```bash
python scripts/train.py --download --epochs 15 --batch-size 4
```

Best model is saved to:

```text
checkpoints/best_c3d.pt
```

## 4. Predict one video

```bash
python scripts/predict.py --checkpoint checkpoints/best_c3d.pt --video /path/to/video.mp4
```

## 5. Run web demo

```bash
streamlit run app.py
```

Upload a video and select `checkpoints/best_c3d.pt`.

## Notes

- This is a C3D-style 3D CNN, so it learns from short video clips, not single frames.
- Defaults are CPU friendly: `112x112` frames and `16` frames per clip.
- On Apple Silicon or CUDA, the scripts auto-select the best available device.
- For a stronger model, increase epochs and consider `--frames 32`.

