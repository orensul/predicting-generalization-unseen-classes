# Models

Experiment 1 trains nothing. The encoders are torchvision models with published ImageNet-1k weights,
loaded by `build()` in `../linear_probing/extract_probe.py` through `torchvision.models.get_model`.

25 architectures, each in two versions:

```
efficientnet_b1  mobilenet_v2  mobilenet_v3_large
regnet_x_400mf  regnet_x_800mf  regnet_x_1_6gf  regnet_x_3_2gf  regnet_x_8gf  regnet_x_16gf  regnet_x_32gf
regnet_y_400mf  regnet_y_800mf  regnet_y_1_6gf  regnet_y_3_2gf  regnet_y_8gf  regnet_y_16gf  regnet_y_32gf
resnet50  resnet101  resnet152  resnext50_32x4d  resnext101_32x8d  wide_resnet50_2  wide_resnet101_2
vit_b_16
```

| Version | Weights |
|---|---|
| V1 | `IMAGENET1K_V1`: the original training recipe |
| V2 | `IMAGENET1K_V2`: the newer torchvision recipe (longer training, stronger augmentation, label smoothing, ...). For `vit_b_16`, which has no `IMAGENET1K_V2`, V2 is `IMAGENET1K_SWAG_E2E_V1` (384-pixel input). |

Features are the input of the last `nn.Linear` layer. Images are resized to the crop size of the
weights (224, or 384 for the ViT V2) with bicubic interpolation, without centre crop, and normalised
with ImageNet statistics. The weight name, input size, feature width and torchvision's ImageNet top-1
of every encoder are recorded in `../results/<arch>__<version>.json`.
