import torch
import torch.nn as nn
from torchvision import models


def build_model(exp_config, num_classes, device):
    family = exp_config["family"]

    if family == "resnet":
        model, optimizer_params = build_resnet(
            exp_config,
            num_classes
        )

    elif family == "mobilenet":
        model, optimizer_params = build_mobilenet(
            exp_config,
            num_classes
        )

    else:
        raise ValueError(f"Familia de modelo no reconocida: {family}")

    model = model.to(device)

    return model, optimizer_params


def build_resnet(exp_config, num_classes):
    arch = exp_config["arch"]
    strategy = exp_config["strategy"]
    dropout = exp_config.get("dropout", 0.3)

    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)

    elif arch == "resnet34":
        weights = models.ResNet34_Weights.IMAGENET1K_V1
        model = models.resnet34(weights=weights)

    elif arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)

    else:
        raise ValueError(f"ResNet no soportada: {arch}")

    # Sustituir capa final
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(num_features, num_classes)
    )

    # Congelar todo inicialmente
    for param in model.parameters():
        param.requires_grad = False

    if strategy == "fc":
        for param in model.fc.parameters():
            param.requires_grad = True

        optimizer_params = [
            {
                "params": model.fc.parameters(),
                "lr": exp_config["lr"]
            }
        ]

    elif strategy == "layer4":
        for param in model.layer4.parameters():
            param.requires_grad = True

        for param in model.fc.parameters():
            param.requires_grad = True

        optimizer_params = [
            {
                "params": model.layer4.parameters(),
                "lr": exp_config["lr_layer4"]
            },
            {
                "params": model.fc.parameters(),
                "lr": exp_config["lr_fc"]
            }
        ]

    elif strategy == "all_layers":
        for param in model.parameters():
            param.requires_grad = True

        optimizer_params = [
            {
                "params": model.parameters(),
                "lr": exp_config["lr"]
            }
        ]

    else:
        raise ValueError(f"Estrategia ResNet no reconocida: {strategy}")

    return model, optimizer_params


def build_mobilenet(exp_config, num_classes):
    arch = exp_config["arch"]
    strategy = exp_config["strategy"]

    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
        model = models.mobilenet_v2(weights=weights)

    elif arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
        model = models.mobilenet_v3_large(weights=weights)

    elif arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = models.mobilenet_v3_small(weights=weights)

    else:
        raise ValueError(f"MobileNet no soportada: {arch}")

    # Sustituir última capa
    num_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(num_features, num_classes)

    for param in model.parameters():
        param.requires_grad = False

    if strategy == "all_layers":
        for param in model.parameters():
            param.requires_grad = True

        optimizer_params = [
            {
                "params": model.parameters(),
                "lr": exp_config["lr"]
            }
        ]

    elif strategy == "last_layers":
        for param in model.features[-3:].parameters():
            param.requires_grad = True

        for param in model.classifier.parameters():
            param.requires_grad = True

        optimizer_params = [
            {
                "params": model.features[-3:].parameters(),
                "lr": exp_config["lr_features"]
            },
            {
                "params": model.classifier.parameters(),
                "lr": exp_config["lr_classifier"]
            }
        ]

    else:
        raise ValueError(f"Estrategia MobileNet no reconocida: {strategy}")

    return model, optimizer_params


def create_optimizer(exp_config, optimizer_params):
    optimizer_name = exp_config["optimizer"]
    weight_decay = exp_config["weight_decay"]

    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            optimizer_params,
            weight_decay=weight_decay
        )

    elif optimizer_name == "sgd":
        return torch.optim.SGD(
            optimizer_params,
            momentum=0.9,
            weight_decay=weight_decay
        )

    else:
        raise ValueError(f"Optimizador no reconocido: {optimizer_name}")


def print_trainable_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("\nParámetros del modelo:")
    print(f"  Totales: {total_params:,}")
    print(f"  Entrenables: {trainable_params:,}")
    print(f"  Porcentaje entrenable: {100 * trainable_params / total_params:.4f}%")