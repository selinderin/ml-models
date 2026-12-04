import argparse
import time

import torch
import torchvision
from PIL import Image

HUB_REPO = "pytorch/vision:v" + torchvision.__version__.split("+")[0]
WEIGHTS_NAME = "ResNet50_Weights.IMAGENET1K_V2"   # 80.9% top-1 accuracy on ImageNet


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(device):
    """Return the model, its preprocessing transform and the 1000 class names."""
    weights = torch.hub.load(HUB_REPO, "get_weight", name=WEIGHTS_NAME, trust_repo=True)
    model = torch.hub.load(HUB_REPO, "resnet50", weights=weights, trust_repo=True)
    model.eval().to(device)                      # eval(): inference mode
    preprocess = weights.transforms()            # resize 232 -> crop 224 -> normalize
    categories = weights.meta["categories"]      # ImageNet class names
    return model, preprocess, categories


def classify(model, preprocess, categories, image_path, device, top_k=5):
    """Return a list of (class name, probability) for one image."""
    image = Image.open(image_path).convert("RGB")
    batch = preprocess(image).unsqueeze(0).to(device)   # shape [1, 3, 224, 224]
    with torch.no_grad():                               # no gradients needed
        logits = model(batch)
    probabilities = logits.softmax(dim=1)[0]
    top = probabilities.topk(top_k)
    return [(categories[i], p.item()) for p, i in zip(top.values, top.indices)]


def main():
    parser = argparse.ArgumentParser(description="Classify images with ResNet-50")
    parser.add_argument("images", nargs="+", help="Image files (jpg, png, ...)")
    parser.add_argument("--top", type=int, default=5, help="How many classes to show")
    args = parser.parse_args()

    device = get_device()
    print(f"Loading ResNet-50 on {device} ...")
    model, preprocess, categories = load_model(device)

    for path in args.images:
        start = time.perf_counter()
        predictions = classify(model, preprocess, categories, path, device, args.top)
        elapsed = time.perf_counter() - start
        print(f"\n{path}  ({elapsed * 1000:.0f} ms)")
        for name, prob in predictions:
            print(f"  {prob:6.1%}  {name}")


if __name__ == "__main__":
    main()
