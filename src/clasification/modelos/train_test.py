import argparse
from pathlib import Path

import torch
import torch.nn as nn

from clasification.modelos.experiments import DATA_DIR, RESULTS_DIR, COMMON_CONFIG, EXPERIMENTS
from clasification.modelos.model_creator import (
    build_model,
    create_optimizer,
    print_trainable_parameters
)

from clasification.modelos.train_test_utils import (
    set_seed,
    get_device,
    create_dataloaders,
    compute_class_weights,
    train_model,
    evaluate_on_test
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=EXPERIMENTS.keys()
    )

    args = parser.parse_args()

    experiment_name = args.experiment
    exp_config = EXPERIMENTS[experiment_name]

    out_dir = RESULTS_DIR / experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n==============================")
    print(f"EXPERIMENTO: {experiment_name}")
    print("==============================")

    set_seed(COMMON_CONFIG["random_state"])
    device = get_device()

    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        data_dir=DATA_DIR,
        img_size=COMMON_CONFIG["img_size"],
        batch_size=COMMON_CONFIG["batch_size"],
        classes_expected=COMMON_CONFIG["classes_expected"],
        out_dir=out_dir
    )

    num_classes = len(class_names)

    class_weights = compute_class_weights(
        train_loader.dataset,
        num_classes,
        device
    )

    model, optimizer_params = build_model(
        exp_config,
        num_classes,
        device
    )

    print_trainable_parameters(model)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = create_optimizer(
        exp_config,
        optimizer_params
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    best_model_wts = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        exp_config=exp_config,
        out_dir=out_dir,
        num_epochs=COMMON_CONFIG["num_epochs"],
        patience=COMMON_CONFIG["patience"],
        class_names=class_names
    )

    model.load_state_dict(best_model_wts)

    evaluate_on_test(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
        out_dir=out_dir,
        class_names=class_names
    )


if __name__ == "__main__":
    main()