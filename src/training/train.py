
import argparse
import mlflow
import torch

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.utils.config import load_config, flatten_config
from src.utils.seed import set_seed, seed_worker
from src.data.dataset_load import PennFudanDataset, get_dataset, collate_fn
from src.models.model import build_model
from src.evaluation.evaluate import evaluate

def train_one_epoch(model, optimizer, data_loader, device):
    model.train()
    total_loss = 0.0
    num_batches = 0
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]

        
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        num_batches += 1

    return total_loss / num_batches

def main(config_path):
    config = load_config(config_path)
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data, val_data = get_dataset(root=config["dataset"]["root"], train_split=config["dataset"]["train_split"], seed=config["seed"])

    #Data Loader
    generator = torch.Generator().manual_seed(config["seed"])

    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size = 1,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Model
    model = build_model(
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    )
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=config["training"]["learning_rate"],
        momentum=config["training"]["momentum"],
    )

    #MLflow setup
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    # Create outputs directory if it doesn't exist
    Path("outputs").mkdir(exist_ok=True)

    with mlflow.start_run(run_name=config["mlflow"]["run_name"]):
        mlflow.log_params(flatten_config(config))
        mlflow.log_artifact(config_path)

        for epoch in range(config["training"]["epochs"]):
            train_loss = train_one_epoch(model, optimizer, train_loader, device)
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}")

        val_metrics = evaluate(model, val_loader, device)
        mlflow.log_metrics(val_metrics)
        print(f"Validation metrics: {val_metrics}")

        weights_path = f"outputs/{config['mlflow']['run_name']}.pth"
        torch.save(model.state_dict(), weights_path)
        mlflow.log_artifact(weights_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)