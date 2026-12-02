# 分割模型 v6 长尾微调记录

## 训练设置

- 起点：`weights/a17_seg_v2_frozen.pt`
- 数据：`data/processed/a17_combined/dataset.yaml`
- 训练集：7113 张，验证集：979 张
- 输入尺寸：1024
- batch：2
- epochs：20
- optimizer：AdamW
- lr0：`1.5e-5`
- lrf：`0.05`
- 学习率计划：cosine
- mosaic、mixup、copy-paste：关闭
- warmup bias learning rate：0
- patience：8
- 训练耗时：约 1.282 小时
- 训练目录：`runs/segment/outputs/train/dacl_seg_finetune_v6_long`

训练脚本：

```text
scripts/train_dacl_seg_finetune_v6.ps1
```

## 模型选择

训练内第 18 个 epoch 的综合指标最高，但使用统一评估器复测后，第 20 个 epoch
的 `last.pt` 在 Mask mAP50 和 Mask mAP50-95 上均优于 `best.pt`。

最终部署权重：

```text
weights/a17_seg_v3_frozen.pt
```

该文件复制自
`runs/segment/outputs/train/dacl_seg_finetune_v6_long/weights/last.pt`，SHA256：

```text
5F4FC464F3FDE058984CC9F8B589276B7C0BFE93513BC1BA298A43A7CBC4F121
```

## 同口径指标对比

统一使用 `imgsz=1024`、`batch=2`、`split=val` 和当前评估器。

| 指标 | v2 冻结模型 | v6 last | 变化 | 相对变化 |
|---|---:|---:|---:|---:|
| Box mAP50 | 0.23555 | 0.23943 | +0.00388 | +1.65% |
| Box mAP50-95 | 0.12121 | 0.12311 | +0.00190 | +1.57% |
| Mask mAP50 | 0.18195 | 0.18358 | +0.00163 | +0.89% |
| Mask mAP50-95 | 0.06951 | 0.07074 | +0.00122 | +1.76% |
| 推理耗时 | 6.20 ms | 6.16 ms | -0.04 ms | 基本持平 |
| FPS | 161.4 | 162.5 | +1.1 | 基本持平 |

## 分类 Mask 指标

| 类别 | v2 Mask mAP50 | v6 Mask mAP50 | v2 Mask mAP50-95 | v6 Mask mAP50-95 |
|---|---:|---:|---:|---:|
| crack | 0.0720 | 0.0724 | 0.02104 | 0.02121 |
| spalling | 0.1870 | 0.1880 | 0.07782 | 0.07883 |
| exposed_rebar | 0.2870 | 0.2900 | 0.10967 | 0.11217 |

## 结果文件

- `outputs/eval/a17_seg_v2_frozen_20261104_metrics.json`
- `outputs/eval/a17_seg_v6_best_metrics.json`
- `outputs/eval/a17_seg_v6_last_metrics.json`
- `runs/segment/outputs/train/dacl_seg_finetune_v6_long/results.csv`
- `runs/segment/outputs/train/dacl_seg_finetune_v6_long/results.png`

## 结论与边界

v6 在四类总体指标上均高于 v2，但提升幅度有限。验证集同时用于早停和模型选择，
因此这些结果不能替代独立测试集。后续应增加未参与训练和调参的现场巡检图片，并
重点评估弱裂缝、不同曝光和跨设备图像。
