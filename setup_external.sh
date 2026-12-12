#!/bin/bash
# Experiment 2 uses the CIFAR model definitions (ResNet, VGG, MobileNet, DenseNet) of the Chou et al. repository.
# That repository has no license file, so it is not copied here; this script clones it into external/.
set -e
cd "$(dirname "$0")"
mkdir -p external
[ -d external/ood-generalization-geometry ] || git clone https://github.com/chung-neuroai-lab/ood-generalization-geometry external/ood-generalization-geometry
echo "ok: external/ood-generalization-geometry"
