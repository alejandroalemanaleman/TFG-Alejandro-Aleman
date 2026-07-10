#!/bin/bash

# Detener la ejecución si algún comando falla
set -e

echo "Iniciando experimentos de entrenamiento..."

#python train.py --experiment RN18_finetuning_layer4
#python train.py --experiment RN18_finetuning_all_layers
#python train.py --experiment RN34_finetuning_layer4
#python train.py --experiment RN34_finetuning_all_layers
#python train.py --experiment RN50_finetuning_layer4
#python train.py --experiment RN50_finetuning_all_layers

python train.py --experiment MobileNetV2_all_layers
python train.py --experiment MobileNetV2_last_layers
python train.py --experiment MobileNetV3_Small_last_layers
python train.py --experiment MobileNetV3_Small_all_layers
python train.py --experiment MobileNetV3_Large_all_layers
python train.py --experiment MobileNetV3_Large_last_layers

echo "Todos los entrenamientos han finalizado con éxito."


