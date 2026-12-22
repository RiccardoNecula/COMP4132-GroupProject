import torch
import torch.nn as nn


class ControlCNN(nn.Module):
    """Standard 3x3 conv + BatchNorm2d baseline (dilation=1)."""

    def __init__(self, num_classes: int = 10, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class ModifiedCNN(nn.Module):
    """Identical to ControlCNN, with dilation=2 (padding=2) on stride=1 convs."""

    def __init__(self, num_classes: int = 10, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_model(arch: str, num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    arch = arch.lower()
    if arch == "control":
        return ControlCNN(num_classes=num_classes, in_channels=in_channels)
    if arch == "modified":
        return ModifiedCNN(num_classes=num_classes, in_channels=in_channels)
    raise ValueError(f"Unknown architecture: {arch!r}. Expected 'control' or 'modified'.")


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def layer_param_breakdown(model: nn.Module) -> dict[str, int]:
    """Return trainable parameter counts grouped by layer category."""
    counts = {"conv": 0, "bn": 0, "fc": 0, "other": 0}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "fc" in name:
            counts["fc"] += param.numel()
        elif "features" in name and param.ndim == 4:
            counts["conv"] += param.numel()
        elif "features" in name and param.ndim == 1:
            counts["bn"] += param.numel()
        else:
            counts["other"] += param.numel()
    counts["total"] = sum(counts.values())
    return counts


if __name__ == "__main__":
    control = build_model("control")
    modified = build_model("modified")

    c_params = count_trainable_params(control)
    m_params = count_trainable_params(modified)

    print(f"control:  {c_params:,} trainable params")
    print(f"modified: {m_params:,} trainable params")
    assert c_params == m_params, f"Parameter mismatch: {c_params} != {m_params}"

    print("control breakdown:", layer_param_breakdown(control))
    print("modified breakdown:", layer_param_breakdown(modified))

    x = torch.randn(2, 3, 32, 32)
    assert control(x).shape == (2, 10)
    assert modified(x).shape == (2, 10)
    print("Parity and shape check passed.")
