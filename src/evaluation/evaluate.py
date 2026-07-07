import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

def evaluate(model, data_loader, device):
    # Eval mode disables training-specific behavior and 
    # switches to model's forward pass for evaluation
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox")

    # No gradients needed for evaluation -- saves memory 
    # since no backward pass is required.
    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]

             # list of per-image prediction dicts (boxes/scores/labels)
             #variable-length boxes per image
            predictions = model(images)

            # Move predictions back to CPU before accumulating
            # metric.update() doesn't compute anything immediately            
            preds_cpu = [
                {"boxes": p["boxes"].detach().cpu(), "scores": p["scores"].detach().cpu(), "labels": p["labels"].detach().cpu()}
                for p in predictions
            ]

            # Ground-truth targets only need boxes/labels for mAP 
            targets_cpu = [
                {"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()}
                for t in targets
            ]

            # Accumulate this batch's predictions/targets 
            # into the internal state of the metric object
            metric.update(preds_cpu, targets_cpu)

    # Compute the final mean average precision
    results = metric.compute()
    return {"mAP": results["map"].item(), "mAP_50": results["map_50"].item(), "mAP_75": results["map_75"].item(), "mAR_100": results["mar_100"].item()}