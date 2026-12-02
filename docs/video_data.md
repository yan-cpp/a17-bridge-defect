# 桥梁巡检视频数据与视频推理

## 推荐数据源

**Curated Dataset and Inference Results for AI-Based Bridge Defect Detection
Using Images and Videos**

- DOI：<https://doi.org/10.5281/zenodo.19268973>
- 发布机构：University of Maryland
- 许可证：CC BY 4.0
- 采集方式：无人机桥梁巡检
- 标注格式：YOLO 实例分割
- 标注类别：Crack、ACrack、Efflorescence、WConccor、Spalling、
  Wetspot、Rust、ExposedRebars

Zenodo 记录包含三个文件：

| 文件 | 大小 | 用途 |
|---|---:|---|
| `01_curated_dataset_images_annotations.zip` | 1.59 GB | 八类病害的训练、验证和测试图像及 YOLO 标注 |
| `02_curated_inference_results_images.zip` | 94.2 MB | 作者模型在测试图像上的推理结果，可与项目结果对照 |
| `03_curated_dataset_bridge_videos.zip` | 18.46 GB | 原始无人机桥梁巡检视频，用于视频链路验证、演示和抽帧 |

数据集说明页：

- <https://rosap.ntl.bts.gov/view/dot/88076>
- <https://rosap.ntl.bts.gov/view/dot/93522>

## 使用边界

该数据集提供的是“带标注图像 + 原始巡检视频”，而不是逐帧标注视频。因此：

- 标注图像可以直接用于检测或实例分割训练。
- 原始视频可以直接输入本项目的 `predict-video`，验证逐帧识别、切块和
  跟踪链路。
- 不能把原始视频直接当作有监督训练集；若要提升视频精度，需要抽取有
  代表性的帧并人工标注，或对高置信度输出进行人工复核后再加入训练。
- 训练集、验证集和测试集应按桥梁或拍摄批次隔离，避免同一巡检片段
  同时出现在多个集合中。

现有 A17 三分类模型的类别映射：

| 源类别 | A17 类别 |
|---|---|
| Crack、ACrack | `crack` |
| Spalling | `spalling` |
| ExposedRebars | `exposed_rebar` |
| Efflorescence、Wetspot | 第二阶段 `efflorescence` |
| Rust、WConccor | 第二阶段 `rust` |

## 下载

只查询文件大小和校验信息：

```powershell
.\scripts\download_bridge_video_dataset.ps1 -Kind Metadata
```

下载标注图像：

```powershell
.\scripts\download_bridge_video_dataset.ps1 -Kind Images
```

下载全部原始视频归档（约 18.46 GB）：

```powershell
.\scripts\download_bridge_video_dataset.ps1 -Kind Videos
```

脚本会输出到 `data/raw/kansas_bridge_defect`，下载完成后进行 MD5 校验。
全部视频归档很大，演示时建议下载后只解压一个巡检视频。

## 视频推理

完整视频：

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m a17 predict-video `
  --model weights/a17_seg_v2_frozen.pt `
  --source data/raw/kansas_bridge_defect/bridge_01.mp4 `
  --output outputs/video_demo/bridge_01 `
  --imgsz 1024 --conf 0.10 --tile 1024 --overlap 128 --half
```

快速检查前 120 个采样帧：

```powershell
python -m a17 predict-video `
  --model weights/a17_seg_v2_frozen.pt `
  --source data/raw/kansas_bridge_defect/bridge_01.mp4 `
  --output outputs/video_demo/quick_check `
  --frame-stride 5 --max-frames 120 --half
```

输出：

- `annotated.mp4`：带 Mask、检测框、类别、置信度和跟踪 ID 的视频。
- `detections.jsonl`：逐帧、逐实例检测结果。
- `video_report.json`：视频元信息、耗时、类别统计和跨帧轨迹汇总。
- `recognition_data.json`：统一结构、每个轨迹一条记录的视频识别结果。
- `recognition_data.csv`：按轨迹展开的表格数据。

`frame_stride` 越大速度越快；默认值 `1` 表示处理每个视频帧。视频本身
不是时间动作分类数据，当前模型采用逐帧实例分割加轻量 IoU 跟踪，因此
不需要重新训练即可识别巡检视频。

## 备选数据源

### 国家基础学科公共科学数据中心：桥梁表观病害视频图像库

- 页面：<https://nbsdc.cn/general/dataDetail?id=60a621eafd80d22c90145b41&type=1>
- CSTR：`CSTR:16666.11.nbsdc.fnhfiwhv`
- 机构：交通运输部公路科学研究所
- 内容：原始桥梁病害视频、病害图像、按类别整理的数据、蜂窝麻面标注数据。
- 数据量：72.3 GB；文件清单包含约 71.88 GB 的
  `桥梁表观病害视频图像库.zip`。
- 许可证：页面标注 CC0。
- 状态：平台显示“完全共享”，但未登录时下载接口返回 `403`，需注册并登录
  国家基础学科公共科学数据中心后下载。数据量很大，仍建议登录后先阅读
  50.84 KB 的数据说明。

### 南沙大桥无人机表观病害数据

- 页面：<https://nbsdc.cn/general/dataDetail?id=66e1d484195d267f2684e4b7&type=1>
- CSTR：`CSTR:16666.11.nbsdc.GslGZ2Sb`
- 机构：东南大学
- 数据量：225.96 MB，125 个文件。
- 内容：无人机原始损伤图像、像素级识别结果、损伤区域几何参数。
- 类别：钢材腐蚀和涂层剥落、混凝土剥落和钢筋暴露、复杂混凝土裂缝、
  钢箱梁疲劳裂纹。
- 格式：TXT、TAR、PTH、PNG、DOCX。
- 许可证：页面标注 CC0；平台文件下载需要登录。
- 适用：数据量远小于 Kansas 数据集，适合补充裂缝、剥落和露筋图像及
  Mask/几何参数，但不是完整连续视频。

### 桥梁道路裂缝识别训练数据

- 页面：<https://nbsdc.cn/general/dataDetail?id=69d67b97f175607ae3f18f2f&type=1>
- CSTR：`CSTR:16666.11.nbsdc.XKF957dg`
- 机构：哈尔滨工业大学
- 数据量：16.87 GB，20,001 个文件。
- 内容：10,000 张真实桥梁/道路裂缝 JPG，以及 10,000 个 YOLO TXT
  边界框标注和一个说明文件。
- 许可证：页面标注 CC0。
- 状态：完全共享，但下载需要登录国家基础学科公共科学数据中心。文件按
  图像和标签分目录组织，可优先下载一部分做抽样验证，不必获取全部
  16.87 GB。

### 汕头大学路面裂缝图像数据集

- 页面：<https://nbsdc.cn/general/dataDetail?id=69b2e336195d2623ac62554c&type=1>
- CSTR：`CSTR:16666.11.nbsdc.RNtp9vQJ`
- 机构：汕头大学
- 数据量：541.29 MB，2 个文件。
- 内容：由真实校园道路巡检视频抽帧得到的 792 张原图和 792 张像素级
  标签图，共 1,584 张，分辨率 640×480。
- 覆盖：横向/纵向普通裂缝、交叉裂缝、块状裂缝和龟裂；包含暗光、强光、
  水渍、阴影、落叶、标线等干扰。
- 用途：适合道路裂缝分割补充训练；原始视频未包含在数据包中。

### 国内平台使用注意事项

国家基础学科公共科学数据中心的下载接口会检查登录状态。未登录访问
文件会返回：

```json
{"code":403,"message":"无法下载该数据集的文件内容。"}
```

因此需要先在 <https://nbsdc.cn/> 注册并登录。建议优先下载 225.96 MB 的
南沙大桥数据、541.29 MB 的汕头大学数据，或从 16.87 GB 的哈工大数据中
按目录抽取子集；不建议直接下载 71.88 GB 视频库。

### RoadDefect-MT

- 论文：<https://doi.org/10.32604/cmc.2025.070563>
- 内容：33 段无人机道路裂缝视频，共 3,390 帧，3840×2160、30 FPS，
  使用 MOT 格式逐帧标注类别、边界框和轨迹。
- 局限：论文明确写明 `Data sharing not applicable`，目前不能公开下载。
  可作为视频病害数据设计规范，不应把论文视频误认为公开数据。

### TASBID 演示视频

- 仓库：<https://github.com/yuli1102/Bridge-Inspection-with-a-Drone>
- 内容：Unity 无人机桥梁巡检模拟演示，单段视频约 7–16 MB，1080p。
- 许可证：仓库未提供明确的数据再分发许可证，仅建议用于本地接口和跟踪
  链路测试，不用于正式训练或再发布。
- 已保存样片：
  `data/raw/tasbid_demo/task_feedback.mp4`（全桥视角）和
  `data/raw/tasbid_demo/damage_inspection.mp4`（桥面病害视角）。

```powershell
python -m a17 predict-video `
  --model weights/a17_seg_v2_frozen.pt `
  --source data/raw/tasbid_demo/task_feedback.mp4 `
  --output outputs/tasbid_demo/task_feedback `
  --frame-stride 3 --max-frames 20 --imgsz 640 --half
```

TASBID 是仿真场景，画面包含桥梁全景、车辆和仿真界面，与当前模型的
近距离混凝土病害训练域不同。它适合验证“视频可以输入并输出”，不能作为
精度指标。

### CUBIT-Det

- 仓库：<https://github.com/CUHK-USR-Group/Defect-Dataset>
- 内容：5,527 张无人机高分辨率图像，包含建筑、道路和桥梁；约 6% 为
  桥梁，病害类别为裂缝、剥落和渗水，提供边界框标注。
- 下载：仓库 README 中提供 SharePoint 链接，访问码为 `cubit-det`。
- 适用：补充桥梁、剥落和裂缝图像；使用前需核对数据使用条款和引用要求。

同一仓库还汇总了 CBID、KrakN、BCL、CCIC-600、CODEBRIM 等桥梁图像数据
的 Google Drive 或百度网盘地址，适合按类别和标注格式进一步筛选。

### CODEBRIM

- DOI：<https://doi.org/10.5281/zenodo.2620293>
- 内容：桥梁混凝土多标签病害分类数据，约 1,590 张图像。
- 许可证：非商业使用。
- 注意：官方文件为 7.5–11.6 GB，且仍托管在 Zenodo；在当前网络条件下
  不一定比 Kansas 数据集更快。

### U-AInSPECT Bridge Use Case

- DOI：<https://doi.org/10.5281/zenodo.17477130>
- 内容：UAS 桥梁巡检、AI 病害检测和三维重建结果。
- 状态：元数据公开，但文件受访问控制，需要登录后申请权限。
