from pathlib import Path

DATA_DIR = Path("/home/alejandroaleman/TFG/clasification/data/final/clasificacion_palmeras")
RESULTS_DIR = Path("/home/alejandroaleman/TFG/clasification/data/results")

COMMON_CONFIG = {
    "img_size": 224,
    "batch_size": 8,
    "num_epochs": 500,
    "patience": 10,
    "random_state": 42,
    "classes_expected": {"canaria", "no_canaria"}
}

# ============================================================
# HIPERPARÁMETROS BASE COMUNES
# ============================================================

DROPOUT = 0.3
OPTIMIZER = "adamw"
LR_HEAD = 1e-4
LR_FEATURES = 1e-5
LR_ALL = 1e-4
WEIGHT_DECAY = 1e-4

EXPERIMENTS = {
    # ========================================================
    # RESNET18: estudio del grado de fine-tuning
    # ========================================================

    "RN18_finetuning_classificationhead": {
        "family": "resnet",
        "arch": "resnet18",
        "strategy": "fc",
        "dropout": DROPOUT,
        "optimizer": OPTIMIZER,
        "lr": LR_HEAD,
        "weight_decay": WEIGHT_DECAY,
    },

    "RN18_finetuning_layer4_classificationhead": {
        "family": "resnet",
        "arch": "resnet18",
        "strategy": "layer4",
        "dropout": DROPOUT,
        "optimizer": OPTIMIZER,
        "lr_layer4": LR_FEATURES,
        "lr_fc": LR_HEAD,
        "weight_decay": WEIGHT_DECAY,
    },

    # ========================================================
    # RESNET34: aplicar estrategias seleccionadas
    # ========================================================

    "RN34_finetuning_layer4_classificationhead": {
        "family": "resnet",
        "arch": "resnet34",
        "strategy": "layer4",
        "dropout": DROPOUT,
        "optimizer": OPTIMIZER,
        "lr_layer4": LR_FEATURES,
        "lr_fc": LR_HEAD,
        "weight_decay": WEIGHT_DECAY,
    },

    "RN34_finetuning_all_layers": {
        "family": "resnet",
        "arch": "resnet34",
        "strategy": "all_layers",
        "dropout": DROPOUT,
        "optimizer": OPTIMIZER,
        "lr": LR_ALL,
        "weight_decay": WEIGHT_DECAY,
    },

    # ========================================================
    # RESNET50: comprobar si mayor profundidad ayuda
    # ========================================================

    "RN50_finetuning_layer4_classificationhead": {
        "family": "resnet",
        "arch": "resnet50",
        "strategy": "layer4",
        "dropout": DROPOUT,
        "optimizer": OPTIMIZER,
        "lr_layer4": LR_FEATURES,
        "lr_fc": LR_HEAD,
        "weight_decay": WEIGHT_DECAY,
    },

    "RN50_finetuning_all_layers": {
        "family": "resnet",
        "arch": "resnet50",
        "strategy": "all_layers",
        "dropout": DROPOUT,
        "optimizer": OPTIMIZER,
        "lr": LR_ALL,
        "weight_decay": WEIGHT_DECAY,
    },

    # ========================================================
    # MOBILENET: arquitectura alternativa eficiente
    # ========================================================

    "MobileNetV2_all_layers": {
        "family": "mobilenet",
        "arch": "mobilenet_v2",
        "strategy": "all_layers",
        "optimizer": OPTIMIZER,
        "lr": LR_ALL,
        "weight_decay": WEIGHT_DECAY,
    },

    "MobileNetV2_last_layers": {
        "family": "mobilenet",
        "arch": "mobilenet_v2",
        "strategy": "last_layers",
        "optimizer": OPTIMIZER,
        "lr_features": LR_FEATURES,
        "lr_classifier": LR_HEAD,
        "weight_decay": WEIGHT_DECAY,
    },

    "MobileNetV3_Small_all_layers": {
        "family": "mobilenet",
        "arch": "mobilenet_v3_small",
        "strategy": "all_layers",
        "optimizer": OPTIMIZER,
        "lr": LR_ALL,
        "weight_decay": WEIGHT_DECAY,
    },

    "MobileNetV3_Small_last_layers": {
        "family": "mobilenet",
        "arch": "mobilenet_v3_small",
        "strategy": "last_layers",
        "optimizer": OPTIMIZER,
        "lr_features": LR_FEATURES,
        "lr_classifier": LR_HEAD,
        "weight_decay": WEIGHT_DECAY,
    },

    "MobileNetV3_Large_all_layers": {
        "family": "mobilenet",
        "arch": "mobilenet_v3_large",
        "strategy": "all_layers",
        "optimizer": OPTIMIZER,
        "lr": LR_ALL,
        "weight_decay": WEIGHT_DECAY,
    },

    "MobileNetV3_Large_last_layers": {
        "family": "mobilenet",
        "arch": "mobilenet_v3_large",
        "strategy": "last_layers",
        "optimizer": OPTIMIZER,
        "lr_features": LR_FEATURES,
        "lr_classifier": LR_HEAD,
        "weight_decay": WEIGHT_DECAY,
    }
}