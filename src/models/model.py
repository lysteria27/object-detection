import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def build_model (num_classes, pretrained=True):

    weights = "DEFAULT" if pretrained else None

    # Load a pre-trained Faster R-CNN model
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)

    # Get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    # Replace the pre-trained head with our num_classes
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model