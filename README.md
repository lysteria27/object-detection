# Object Detection - using Penn-Fudan Dataset

Object detection using Faster R-CNN on Penn-Fudan dataset. Two experiments were performed both tracked with MLFlow. To view results see below.

## --------------------Steps for reproducing this project----------------------

## 1. Clone and enter the repo
```bash
git clone <your-repo-url>
cd object-detection
```

## 2. Set up the environment
```bash
python -m venv venv1
source venv1/Scripts/activate   # Git Bash on Windows; use venv1\Scripts\Activate.ps1 in PowerShell
```

Install PyTorch with CUDA support matched to your GPU driver (check with
`nvidia-smi`, note the max CUDA version shown, pick an equal-or-lower
`cuXXX` build — full compatibility notes in the main README/commit history):
```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
```

Then the rest of the dependencies:
```bash
pip install -r requirements.txt
```

## 3. Download the dataset
```bash
bash scripts/download_data.sh
```
This fetches Penn-Fudan Pedestrian into `data/PennFudanPed`. Safe to
re-run — it skips downloading if the folder already exists.

## 4. Run the experiments
```bash
python src/training/train.py --config configs/exp1_baseline.yaml
python src/training/train.py --config configs/exp2_lowlr_moreepochs.yaml
```
Both configs share the same seed (42) so results are directly comparable —
only learning rate and epoch count differ between them.

## 5. View results in MLflow
```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db
```
1. Open http://localhost:5000
2. Experiments (sidebar) -> pedestrian_detection -> Evaluation runs (sidebar)

Compare both runs' params, per-epoch loss curves, final mAP/mAP@50/mAP@75/mAR, and download logged model weights.

## 6. Reproducing via Docker

Build the image:
```bash
docker build -t mlops-assignment .
```

Run training (uses volumes so MLflow logs/weights persist on your host,
not just inside the ephemeral container):
```bash
docker run \
  -v ${PWD}/mlruns.db:/app/mlruns.db \
  -v ${PWD}/outputs:/app/outputs \
  mlops-assignment
```

To run the second experiment config instead:
```bash
docker run \
  -v ${PWD}/mlruns.db:/app/mlruns.db \
  -v ${PWD}/outputs:/app/outputs \
  mlops-assignment python src/training/train.py --config configs/exp2_lowlr_moreepochs.yaml
```

To view the MLflow UI running *inside* the container, map port 5000 and
override the container's default command:
```bash
docker run \
  -p 5000:5000 \
  -v ${PWD}/mlruns.db:/app/mlruns.db \
  mlops-assignment \
  mlflow ui --backend-store-uri sqlite:///mlruns.db --host 0.0.0.0
```
Then open http://localhost:5000 on your host machine. Note `--host 0.0.0.0`
is required here — MLflow's default `127.0.0.1` binding only listens
inside the container's own network namespace, not reachable from outside
even with the port mapped.
