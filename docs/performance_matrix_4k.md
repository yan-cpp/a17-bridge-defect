# A17 4K 性能矩阵与 TensorRT 验证

## 结论

- TensorRT 10.13.3.9 已在 RTX 5060 Laptop GPU、CUDA 12.8 驱动上完成真实 engine 构建、加载和推理。
- 静态 FP16 batch=4 engine 与 PyTorch FP16 batch=4 的检测结果一致：F1 1.0、平均匹配框 IoU 0.9988、最大置信度偏差 0.0006。
- 最终复核的 TensorRT 4K 推理与拼接 P50 为 111.26 ms，P95 为 112.29 ms。
- 包含尺寸量化和 ROI 掩膜 PNG 落盘的完整生产路径 P50 为 176.53 ms，P95 为 182.64 ms，约 5.7 张全图/秒。
- 在当前 RTX 5060 Laptop GPU 和本次 4K 测试图片上，完整生产路径 P50/P95 均低于 200 ms 验收目标。
- 优化前静态 TensorRT P50 为 1448.55 ms；最终生产路径延迟下降约 87.8%，对应约 8.2 倍加速。

## 环境与输入

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB |
| 驱动 / CUDA | 572.93 / CUDA 12.8 |
| Python / PyTorch | 3.13.14 / 2.11.0+cu128 |
| TensorRT | 10.13.3.9 |
| 输入图片 | `4128 x 3096` |
| 切片 | `tile=1024`, `overlap=128`, `imgsz=1024`, 20 tiles |
| 测量 | 每组预热后重复 10 次；核心路径包含切片、推理、结果转换与拼接，生产路径额外包含量化和掩膜写盘 |

## 优化后结果

| 路径 | 后端 | 精度 | batch | 平均 ms | P50 ms | P95 ms | 全图 FPS |
|---|---|---|---:|---:|---:|---:|---:|
| 推理 + 拼接 | PyTorch | FP16 | 4 | 130.53 | 130.51 | 132.21 | 7.661 |
| 推理 + 拼接 | TensorRT static | FP16 | 4 | 111.20 | 111.26 | 112.29 | 8.993 |
| 推理 + 拼接 + 量化 + 掩膜写盘 | TensorRT static | FP16 | 4 | 176.89 | 176.53 | 182.64 | 5.653 |

优化前静态 TensorRT 的平均延迟为 1444.78 ms，P50 为 1448.55 ms。核心路径降低到 111.26 ms，减少 92.3%；包含输出写盘的生产路径降低到 176.53 ms，减少 87.8%。

## 优化内容

1. `predict()` 默认会覆盖为 `batch=1`。原实现虽然在外层按 4 张切片分组，内部仍逐张执行；现显式传入 `batch=len(batch)`，使静态 TensorRT engine 真正执行 batch=4。
2. 原实现为每个检出分配并扫描整张 `4128 x 3096` 掩膜。现只截取检测框附近的切片 ROI，并在切块局部坐标中完成去重和拼接。
3. 最终拼接只为同组目标分配联合包围区，不再对每个目标统计整幅 4K 连通域。
4. 掩膜文件保存为 `local_roi` PNG，配套输出 `mask_origin` 和 `mask_size`；消费者按原点回贴即可恢复全图坐标。
5. Demo 和大图 `predict-seg` 统一改用 batch=4 的并行切块路径。

## 切片参数优化

在 4 张高分辨率验证图上比较了不同 tile/overlap，参考配置为 `tile=1024, overlap=128`：

| tile | overlap | 平均切片数 | 输入缩放 | P50 中位数 ms | 匹配 / 参考 | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 128 | 20 | 1.000 | 136.94 | 11 / 11 | 1.000 |
| 1128 | 128 | 12 | 0.908 | 145.75 | 2 / 11 | 0.191 |
| 1152 | 128 | 12 | 0.889 | 179.10 | 1 / 11 | 0.083 |
| 1280 | 128 | 12 | 0.800 | 216.88 | 0 / 11 | 0.000 |
| 1536 | 128 | 9 | 0.667 | 218.91 | 0 / 11 | 0.000 |

在 4128×3096 测试图上单独比较 overlap：

| tile | overlap | 切片数 | P50 ms | F1 | 平均匹配 IoU |
|---:|---:|---:|---:|---:|---:|
| 1024 | 64 | 20 | 129.24 | 0.750 | 0.8068 |
| 1024 | 128 | 20 | 93.46 | 1.000 | 1.0000 |
| 1024 | 256 | 24 | 198.15 | 0.857 | 0.7869 |

结论：

- 更大的 tile 虽然减少切片数量，但会把局部像素降采样到固定 `imgsz=1024`，检出一致性快速下降，且预处理成本不一定降低。
- 在目标图中，overlap 从 128 降到 64 不减少切片数，却会降低接缝处一致性；提高到 256 会增加切片和处理时间。
- 因此生产配置保留 `tile=1024, overlap=128, imgsz=1024, batch=4`，这是当前速度、分辨率和输出一致性的最佳平衡。
- 尾批不足 4 张时通过重复最后一张补齐固定引擎 batch，再截断多余输出，避免静态 engine 的 batch 尺寸错误。

## 优化前矩阵（历史基线）

| 后端 | 精度 | batch | 平均 ms | P50 ms | P95 ms | 全图 FPS |
|---|---|---:|---:|---:|---:|---:|
| PyTorch | FP32 | 1 | 1741.59 | 1736.51 | 1782.46 | 0.574 |
| PyTorch | FP32 | 2 | 1598.37 | 1609.88 | 1654.45 | 0.626 |
| PyTorch | FP32 | 4 | 1549.39 | 1533.64 | 1592.05 | 0.645 |
| PyTorch | FP16 | 1 | 1694.95 | 1689.52 | 1733.38 | 0.590 |
| PyTorch | FP16 | 2 | 1552.88 | 1566.65 | 1591.39 | 0.644 |
| PyTorch | FP16 | 4 | 986.60 | 823.84 | 1392.38 | 1.014 |
| TensorRT dynamic | FP16 | 1 | 1390.12 | 1456.19 | 1475.85 | 0.719 |
| TensorRT dynamic | FP16 | 2 | 1415.64 | 1446.37 | 1530.66 | 0.706 |
| TensorRT dynamic | FP16 | 4 | 1506.06 | 1498.08 | 1557.90 | 0.664 |

动态 engine 为 batch 1–4、空间尺寸 32–2048 的通用 profile。其编译耗时约 549 秒，执行时分配约 815 MiB GPU 工作区。动态 shape 没有带来 batch 扩展收益，反而比静态 batch=4 engine 更慢。

## 优化前静态 engine 对照

| 后端 | 精度 | batch | 平均 ms | P50 ms | P95 ms | 全图 FPS |
|---|---|---:|---:|---:|---:|---:|
| PyTorch | FP32 | 4 | 1554.32 | 1559.68 | 1587.19 | 0.643 |
| PyTorch | FP16 | 4 | 1487.05 | 1494.33 | 1562.65 | 0.672 |
| TensorRT static | FP16 | 4 | 1444.78 | 1448.55 | 1524.23 | 0.692 |

静态 engine 编译耗时约 593 秒，执行时只分配约 113 MiB GPU 工作区，适合固定 `imgsz=1024, batch=4` 的生产路径。

## 校验边界

- 一致性校验使用同类目标、IoU >= 0.5 的贪心框匹配。
- 本次 4K 测试图片只产生 3 个检出，能证明 TensorRT 链路、输出格式和该场景延迟，不足以单独代表完整验证集或所有病害密度的延迟分布。
- 生产路径测量包含量化与掩膜写盘，但重复写入相同路径；首次写入不同磁盘或网络存储时应单独复测。
- TensorRT engine 与 GPU、驱动、TensorRT 版本绑定；换机器后必须重新构建，不能直接复制到不同 GPU 作为可移植模型。
- TensorRT 只证明推理后端可运行且输出一致，不替代完整数据集的 Mask mAP 评估。

## 复现

```powershell
cd D:\zm\newA\a17-bridge-defect
python -m pip install -r requirements-tensorrt.txt
powershell -ExecutionPolicy Bypass -File scripts\run_4k_performance_matrix.ps1
```

静态生产 engine 对照命令：

```powershell
python -m a17.deploy --model weights\a17_seg_v2_frozen.pt `
  --format engine --imgsz 1024 --half --batch 4 --workspace 2 `
  --output weights\a17_seg_v2_frozen.engine --device 0

python -m a17.eval.benchmark_matrix `
  --pytorch-model weights\a17_seg_v2_frozen.pt `
  --engine-model weights\a17_seg_v2_frozen.engine `
  --image data\processed\a17_combined\images\val\dacl10k_v2_validation_0545.jpg `
  --tile 1024 --overlap 128 --imgsz 1024 --batch-sizes 4 --repeat 10 `
  --device 0 --output outputs\benchmark_4k_local_mask

python -m a17.eval.parallel_tile `
  --model weights\a17_seg_v2_frozen.engine `
  --image data\processed\a17_combined\images\val\dacl10k_v2_validation_0545.jpg `
  --tile 1024 --overlap 128 --imgsz 1024 --batch-size 4 --workers 1 `
  --repeat 10 --scale 0.42 --with-outputs --device 0 `
  --output outputs\benchmark_4k_production_roi

python -m a17.eval.benchmark_tiling `
  --model weights\a17_seg_v2_frozen.engine `
  --images path\to\4k-a.jpg path\to\4k-b.jpg `
  --configs 1024:128,1128:128,1152:128,1280:128,1536:128 `
  --reference 1024:128 --repeat 3 --output outputs\benchmark_tiling
```

结果文件：

```text
outputs/benchmark_4k_local_mask/performance_matrix.json
outputs/benchmark_4k_local_mask/performance_matrix.csv
outputs/benchmark_4k_local_mask/performance_matrix.md
outputs/benchmark_4k_production_roi/benchmark.json
outputs/benchmark_tiling/tiling_matrix.json
outputs/benchmark_tiling/tiling_matrix.csv
outputs/benchmark_tiling/tiling_matrix.md
outputs/benchmark_4k_production_final/benchmark.json
outputs/benchmark_4k_matrix_static_b4/performance_matrix.json
outputs/benchmark_4k_matrix_static_b4/performance_matrix.csv
outputs/benchmark_4k_matrix_static_b4/performance_matrix.md
outputs/benchmark_4k_matrix/performance_matrix.json
```
