import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

def evaluate(model, data_loader, device):
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox")

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            predictions = model(images)

            preds_cpu = [
                {"boxes": p["boxes"].detach().cpu(), "scores": p["scores"].detach().cpu(), "labels": p["labels"].detach().cpu()}
                for p in predictions
            ]
            targets_cpu = [
                {"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()}
                for t in targets
            ]

            metric.update(preds_cpu, targets_cpu)

    # Compute the final mean average precision
    results = metric.compute()
    return {"mAP": results["map"].item(), "mAP_50": results["map_50"].item(), "mAP_75": results["map_75"].item(), "mAR_100": results["mar_100"].item()}