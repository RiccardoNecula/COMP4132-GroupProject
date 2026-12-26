"""Zero-shot CLIP teacher: cache its logits for the student-train split.

No training. logits = logit_scale * cosine(image, prompt), in CIFAR-10 class order.
Requires: pip install open_clip_torch
"""
from __future__ import annotations

import argparse
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from torchvision import datasets

from teacher_utils import CLASSES, accuracy, encode, load_split, save_teacher


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="ViT-B-32-quickgelu")
    p.add_argument("--pretrained", default="openai")
    p.add_argument("--prompt", default="a photo of a {}.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--split-file", type=Path, default=Path("splits/cifar10_splits.json"))
    p.add_argument("--out", type=Path, default=Path("artifacts/teachers/clip_student_train_logits.pt"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_idx, val_idx, split_id = load_split(args.split_file)

    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    model.to(device).eval()
    prompts = [args.prompt.format(c) for c in CLASSES]
    with torch.no_grad():
        tokens = open_clip.get_tokenizer(args.model)(prompts).to(device)
        text = F.normalize(model.encode_text(tokens), dim=-1).float().cpu()
        scale = model.logit_scale.exp().item()

    data = datasets.CIFAR10(str(args.data_dir), train=True, download=True, transform=preprocess)
    x_student, y_student = encode(model.encode_image, data, train_idx, args.batch_size, device, "student_train")
    x_val, y_val = encode(model.encode_image, data, val_idx, args.batch_size, device, "val")
    logits = scale * F.normalize(x_student, dim=-1) @ text.T
    val_logits = scale * F.normalize(x_val, dim=-1) @ text.T

    save_teacher("clip_kd", args.out, logits, y_student, accuracy(val_logits, y_val), split_id, {
        "model": f"open_clip {args.model} ({args.pretrained}), zero-shot",
        "open_clip_version": open_clip.__version__,
        "logit_scale": round(scale, 4),
        "prompts": prompts,
    })


if __name__ == "__main__":
    main()
