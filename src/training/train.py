
import argparse
import mlflow
import torch

import sys
from pathlib import Path

# Add project root to Python path for module imports
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.utils.config import load_config, flatten_config
from src.utils.seed import set_seed, seed_worker
from src.data.dataset_load import PennFudanDataset, get_dataset, collate_fn
from src.models.model import build_model
from src.evaluation.evaluate import evaluate

# Train the model for one epoch and return average loss
def train_one_epoch(model, optimizer, data_loader, device):
    model.train()
    total_loss = 0.0
    num_batches = 0
    for images, targets in data_loader:
        # Move images and target annotations to the selected device
        images = [img.to(device) for img in images]
        targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]

        # Faster R-CNN returns a dictionary of loss components during training
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # Standard optimization step
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        num_batches += 1

    return total_loss / num_batches

def main(config_path):
    # Load experiment configuration and fix random seeds for reproducibility
    config = load_config(config_path)
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Split Penn-Fudan dataset into training and testing sets
    train_data, test_data = get_dataset(root=config["dataset"]["root"], train_split=config["dataset"]["train_split"], seed=config["seed"])


    # Seed DataLoader shuffling for reproducible experiments
    generator = torch.Generator().manual_seed(config["seed"])

    # Data Loaders
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    test_loader = torch.utils.data.DataLoader(
        test_data,
        batch_size = 1,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Build Faster R-CNN Model
    model = build_model(
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    )
    model.to(device)

    # Optimize only trainable parameters
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=config["training"]["learning_rate"],
        momentum=config["training"]["momentum"],
    )

    # Configure MLflow experiment tracking
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    # Create outputs directory if it doesn't exist
    Path("outputs").mkdir(exist_ok=True)

    with mlflow.start_run(run_name=config["mlflow"]["run_name"]):
        # Log configuration and hyperparameters
        mlflow.log_params(flatten_config(config))
        mlflow.log_artifact(config_path)

        # Training loop
        for epoch in range(config["training"]["epochs"]):
            train_loss = train_one_epoch(model, optimizer, train_loader, device)
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}")

        # Evaluate on the test set
        test_metrics = evaluate(model, test_loader, device)
        mlflow.log_metrics(test_metrics)
        print(f"Test metrics: {test_metrics}")

        # Save and log trained model weights
        weights_path = f"outputs/{config['mlflow']['run_name']}.pth"
        torch.save(model.state_dict(), weights_path)
        mlflow.log_artifact(weights_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)