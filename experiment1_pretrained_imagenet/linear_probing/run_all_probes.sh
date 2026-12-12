#!/bin/bash
# 25 architectures x V1/V2 = 50 jobs, sharded round-robin over 8 GPUs (each GPU runs its jobs sequentially).
cd "$(dirname "$0")"
ARCHS="efficientnet_b1 mobilenet_v2 mobilenet_v3_large regnet_x_400mf regnet_x_800mf regnet_x_1_6gf regnet_x_3_2gf regnet_x_8gf regnet_x_16gf regnet_x_32gf regnet_y_400mf regnet_y_800mf regnet_y_1_6gf regnet_y_3_2gf regnet_y_8gf regnet_y_16gf regnet_y_32gf resnet50 resnet101 resnet152 resnext50_32x4d resnext101_32x8d wide_resnet50_2 wide_resnet101_2 vit_b_16"
JOBS=(); for a in $ARCHS; do JOBS+=("$a V1" "$a V2"); done
mkdir -p ../logs
for g in 0 1 2 3 4 5 6 7; do
  ( for ((i=g; i<${#JOBS[@]}; i+=8)); do set -- ${JOBS[$i]}
      python extract_probe.py --arch $1 --version $2 --gpu $g --workers 11 >> ../logs/gpu$g.log 2>&1
    done ) &
done
wait
