#!/bin/bash
# All geometry baselines (incl. NR 10% and NC1) for 25 architectures x V1/V2, sharded over 8 GPUs.
cd "$(dirname "$0")"
ARCHS="regnet_x_32gf regnet_y_32gf regnet_y_16gf regnet_x_16gf resnext101_32x8d wide_resnet101_2 resnet152 regnet_y_8gf regnet_x_8gf vit_b_16 resnet101 wide_resnet50_2 regnet_y_3_2gf regnet_x_3_2gf resnext50_32x4d resnet50 regnet_x_1_6gf regnet_y_1_6gf efficientnet_b1 regnet_y_800mf regnet_x_800mf mobilenet_v3_large regnet_x_400mf regnet_y_400mf mobilenet_v2"
JOBS=(); for a in $ARCHS; do JOBS+=("$a V1" "$a V2"); done
mkdir -p ../logs
for g in 0 1 2 3 4 5 6 7; do
  ( for ((i=g; i<${#JOBS[@]}; i+=8)); do set -- ${JOBS[$i]}
      python imagenet_markers_extra.py --arch $1 --version $2 --gpu $g --workers 11 >> ../logs/markers_extra_gpu$g.log 2>&1
    done ) &
done
wait
