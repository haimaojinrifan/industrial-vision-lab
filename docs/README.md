# Industrial Vision Defect Detection & Measurement System

基于 **C++17 / OpenCV 4 / ONNX Runtime / Qt6 / SQLite** 构建的工业零件缺陷检测与尺寸测量系统，实现了从 **传统 OpenCV 预处理 → 自训练 NEU-DET 轻量级 YOLO 推理 → Qt 多线程实时界面显示 → SQLite 缺陷数据存库与导出** 的完整闭环，同时集成相机标定、畸变校正与四点单应尺寸测量能力。

---

## 运行界面预览（NEU-DET 钢材表面缺陷实测）

![工业零件缺陷检测系统 Qt6 运行界面](assets/ui_preview.png)

---

## 核心亮点

- **自训练 NEU-DET 钢材表面缺陷模型**：基于 RTX 3060 在清洗版 NEU-DET 数据集（1,797 张图，6 类表面缺陷，`train=1437 / val=180 / test=180` 严格独立划分）上微调训练 `YOLOv8n`（640×640，100 epochs）并导出简化 ONNX（opset 12，`[1, 10, 8400]`）：验证集 **mAP@0.5 = 78.0%**，独立测试集 **mAP@0.5 = 76.6%**（Precision **70.0%**，Recall **72.9%**；划痕 AP **94.4%**、斑块 **92.1%**）。
- **ONNX Runtime YOLO 推理封装**：基于 ONNX Runtime C/C++ API（v1.32.0，不依赖 `opencv_dnn`）实现推理封装与 Letterbox / NCHW / 自研 NMS 管线，自动兼容 **YOLOv8 / YOLO11**（`[1, 4+C, N]`）与 **YOLOv5**（`[1, N, 5+C]`）输出布局。在 AMD Ryzen 7 6800H（CPU 4 线程、640×640）下，5 次预热 + 30 帧实测 `neu_det_yolov8n.onnx` **推理均值 32.99 ms**（推理 P95 **41.80 ms**）、后处理 **0.06 ms**、**端到端均值 36.06 ms**，支持界面热切换任意自训练 ONNX 模型。
- **传统视觉 + 深度学习融合**：推理前引入可配置的传统 OpenCV 预处理管线（高斯/双边保边去噪、Lab 空间 L 通道 CLAHE 光照均衡、Unsharp Mask 划痕锐化），有效抑制金属反光与光照不均，并可联动传统几何尺寸测量。
- **Qt6 多线程实时架构**：独立 `QThread`（`InspectionWorker`）承载预处理、测量与推理任务；相机 30 fps 实时流下采用原子忙状态丢帧策略（latest-frame-wins），防止推理队列堆积，保持界面响应流畅。
- **SQLite 缺陷数据闭环**：基于 `Qt6::Sql`（`QSQLITE`，开启 WAL 模式与外键约束）设计 `inspections`（检测汇总）与 `defects`（缺陷明细）双表事务写入；支持实时 OK/NG 良率看板、状态筛选、NG 自动存图与双击回看、UTF-8 BOM CSV 导出。
- **算法与界面模块解耦**：核心视觉算法抽离为纯 C++ 静态库 `vision_core`（无 Qt 依赖、无文件/终端 IO 耦合），可供桌面端、CLI 工具及自动化测试复用。

---

## 系统架构

```text
                       ┌────────────────────────────────────────────────────┐
                       │          Qt6 主界面 (MainWindow / UI 线程)          │
                       │  预览视图切换(检测/预处理/原图) · 参数配置 · 良率看板  │
                       │  SQLite 缺陷记录表 · NG 截图回看 · CSV 导出          │
                       └─────────────▲──────────────────────────┬───────────┘
                                     │ 信号回传结果               │ 异步投递帧 (latest-frame-wins)
                       ┌─────────────┴──────────────────────────▼───────────┐
                       │         独立推理线程 (QThread / InspectionWorker)    │
                       │  1. OpenCV 预处理 (去噪 → Lab-CLAHE → Unsharp 锐化)  │
                       │  2. 可选：RectMeasurer 几何尺寸测量 / 单应校正        │
                       │  3. ONNX Runtime YOLO 推理 (Letterbox → 推理 → NMS) │
                       └──────────────────────────┬─────────────────────────┘
                                                  │
                       ┌──────────────────────────▼─────────────────────────┐
                       │         数据持久化层 (DefectDatabase / SQLite)       │
                       │  inspections 汇总表 + defects 明细表 + NG 截图归档   │
                       └────────────────────────────────────────────────────┘
```

---

## NEU-DET 缺陷检测评估结果（YOLOv8n · 640×640）

数据集划分：NEU-DET-corrected 共 1,797 张钢材表面图像，`train = 1,437 / val = 180 / test = 180`（8:1:1 严格独立测试集），RTX 3060 6GB 微调 100 epochs，导出 `data/models/neu_det_yolov8n.onnx`（12.2 MB）。

| 评估集 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| **Val（180 张）** | 70.5% | 74.1% | **78.0%** | 44.4% |
| **Test（180 张 / 420 实例）** | **70.0%** | **72.9%** | **76.6%** | 44.1% |

**独立测试集（Test）各类别 AP@0.5**：

| 缺陷类别 | scratches（划痕） | patches（斑块） | inclusion（夹杂） | pitted_surface（麻点） | rolled-in_scale（氧化皮） | crazing（龟裂） |
|---|---:|---:|---:|---:|---:|---:|
| **Test AP@0.5** | **94.4%** | **92.1%** | **81.8%** | **81.1%** | **71.0%** | 39.2% |

---

## 关键模块与实测指标

| 模块 | 核心实现 | 实测指标（含测试上下文） |
|---|---|---|
| **深度学习缺陷检测** | ONNX Runtime 1.32.0 + 自训练 `neu_det_yolov8n.onnx`（640×640，6 类） | AMD Ryzen 7 6800H / CPU 4 线程（5 次预热 + 30 帧）：**推理均值 32.99 ms**（推理 P95 **41.80 ms**），后处理 **0.06 ms**，端到端均值 **36.06 ms**；Test **mAP@0.5 = 76.6%** |
| **传统 OpenCV 预处理** | 高斯/双边滤波 + Lab-CLAHE 光照均衡 + Unsharp Mask 锐化 | 640×480 均值 **3.72 ms**（P95 4.55 ms）；200×200 均值 **1.01 ms** |
| **传统形态学检测** | BlackHat（暗缺陷）+ TopHat（亮缺陷）+ 良品图分位数自适应阈值 | 2 档对比度（1.0× / 0.45×）合成工件样本可行性验证（5 处缺陷全检出、0 误检） |
| **相机标定与畸变校正** | 9×6 内角点棋盘格标定（21 张有效视角）、直线度弯曲量评估 | 重投影 **RMS 1.07 px**，校正后直线弯曲量 **0.32 px** |
| **尺寸测量与四点单应** | 轮廓贴边过滤、像素当量标定、四点单应映射正视图（0.1 mm/px） | 合成矩形误差 **+0.18%**，斜拍单应误差 **+0.39%**，30 次同机位重复性标准差 **σ = 0.014 mm** |
| **多线程与数据持久化** | `QThread` 异步推理 + SQLite WAL 事务双表存储 + CSV 导出 | 30 fps 相机预览下保持界面响应流畅，支持 OK/NG 良率统计与 NG 截图回看 |

---

## 目录结构

```text
├── CMakeLists.txt                     根工程构建脚本（CLI 工具 + vision_core）
├── cmake/copy_runtime_dlls.cmake      Windows 运行时依赖自动收集脚本
├── include/vision/                    vision_core 对外头文件（纯 C++，无 Qt 依赖）
│   ├── preprocessor.h                 传统 OpenCV 预处理管线接口
│   ├── yolo_detector.h                ONNX Runtime YOLO 推理封装接口
│   ├── rect_measurer.h                矩形尺寸测量、像素当量标定与四点单应接口
│   └── rect_self_test.h               测量与单应算法合成图自检接口
├── src/
│   ├── vision/                        vision_core 核心实现
│   ├── qt/                            Qt6 多线程工业缺陷检测桌面端（独立 CMake 工程）
│   │   ├── main.cpp / mainwindow.*    主界面、参数配置、良率看板与回看交互
│   │   ├── inspection_worker.*        后台 QThread 推理工作单元（latest-frame-wins）
│   │   ├── defect_database.*          SQLite 双表持久化与 CSV 导出
│   │   ├── e2e_test.cpp               无头端到端闭环自检与 30 帧基准测试
│   │   └── CMakeLists.txt / deploy_qt.cmake
│   ├── calib.cpp / check.cpp / straight.cpp / detect.cpp / measure.cpp / homography.cpp
├── tools/                             合成工件/标定图生成器与算法自检工具
├── data/
│   ├── calib_final.yaml               标定相机内参与畸变参数
│   └── models/                        默认自训练模型（neu_det_yolov8n.onnx / neu_det.names）及备用 COCO 权重
└── docs/
    ├── README.md
    ├── assets/ui_preview.png          Qt6 桌面端实机缺陷检出界面截图
    └── CALIB.md                       相机标定技术文档
```

---

## 快速构建与运行

```powershell
# 1. 构建 Qt6 多线程工业缺陷检测桌面端
cmake -S src/qt -B build/qt-app -G Ninja `
      -DCMAKE_PREFIX_PATH=<QT_DIR> `
      -DOpenCV_DIR=<OPENCV_DIR> `
      -DONNXRUNTIME_ROOT=<ONNXRUNTIME_ROOT> `
      -DCMAKE_CXX_COMPILER=<MINGW_BIN>/g++.exe
cmake --build build/qt-app -j 8

# 启动桌面端（默认自动加载 data/models/neu_det_yolov8n.onnx 与 data/defects.db）
.\build\qt-app\qt_skeleton.exe

# 运行无头端到端闭环自检与 30 帧性能基准测试
.\build\qt-app\vision_e2e_test.exe
```

---

## 典型工程问题与解决方案

1. **跨 DLL 线程模型 ABI 一致性**：Qt 官方 MinGW 基于 posix 线程模型（`sizeof(std::mutex) == 8`），混用 win32 线程模型编译的 OpenCV（`sizeof(std::mutex) == 40`）会导致跨库内存越界。统一使用同套 MinGW posix 工具链编译 OpenCV 与 Qt 目标，并选用导出纯 C ABI 的 ONNX Runtime，避免跨库 ABI 冲突。
2. **Windows `System32\onnxruntime.dll` 版本劫持**：Windows 系统目录自带旧版 `onnxruntime.dll`（API v10），CMake 依赖扫描默认跳过 `System32`，导致运行时报 API 版本不兼容。在 `POST_BUILD` 阶段显式拷贝新版 SDK 的 `onnxruntime.dll` 至可执行文件同级目录，规避系统目录劫持。
3. **实时视频流推理队列堆积**：30 fps 相机取流速度高于单帧 CPU 推理速度，通过 `InspectionWorker` 原子忙状态标志位实现 latest-frame-wins 丢帧策略，防止队列积压与内存增长。
4. **相机标定欠约束与测量轮廓贴边误判**：通过覆盖全画幅与多距离视角避免径向畸变模型折叠；尺寸测量引入外接框贴边闸门，自动过滤被画幅裁切的目标或背景边框。
