# Industrial Vision Defect Detection & Measurement System

基于 **C++17 / OpenCV 4 / ONNX Runtime / Qt6 / SQLite** 构建的工业零件缺陷检测与尺寸测量系统，实现了从 **传统 OpenCV 预处理 → 深度学习 YOLO 推理 → Qt 多线程实时界面显示 → SQLite 缺陷数据存库与导出** 的完整闭环，同时集成相机标定、畸变校正与四点单应尺寸测量能力。

---

## 运行界面预览

![工业零件缺陷检测系统 Qt6 运行界面](assets/ui_preview.png)

---

## 核心亮点

- **传统视觉 + 深度学习融合**：在推理前引入可配置的传统 OpenCV 预处理管线（高斯/双边保边去噪、Lab 空间 L 通道 CLAHE 光照均衡、Unsharp Mask 划痕锐化），有效抑制金属反光与光照不均，并可联动传统几何尺寸测量。
- **ONNX Runtime YOLO 推理封装**：基于 ONNX Runtime C/C++ API 实现推理封装与前后处理管线（不依赖 `opencv_dnn`），自动兼容 **YOLOv8 / YOLO11**（`[1, 4+C, N]`）与 **YOLOv5**（`[1, N, 5+C]`）输出布局；完整实现 Letterbox 等比缩放、NCHW 归一化、自研 NMS 与坐标反映射。在 AMD Ryzen 7 6800H（CPU 4 线程、ONNX Runtime 1.32.0、640×640）下，5 次预热后 30 帧实测推理均值 **34.84 ms**（P95 **44.74 ms**），支持界面一键热切换自训练工业缺陷模型（如 NEU-DET、PCB 缺陷等）。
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
│   │   ├── preprocessor.cpp
│   │   ├── yolo_detector.cpp
│   │   ├── rect_measurer.cpp
│   │   └── rect_self_test.cpp
│   ├── qt/                            Qt6 多线程工业缺陷检测桌面端（独立 CMake 工程）
│   │   ├── main.cpp
│   │   ├── mainwindow.h / .cpp        主界面与交互逻辑
│   │   ├── inspection_worker.h / .cpp 后台多线程推理工作单元
│   │   ├── defect_database.h / .cpp   SQLite 双表持久化与 CSV 导出
│   │   ├── e2e_test.cpp               无头端到端闭环自检与 30 帧基准测试
│   │   └── CMakeLists.txt / deploy_qt.cmake
│   ├── calib.cpp                      张正友棋盘格相机标定（含合成真值自检）
│   ├── check.cpp / straight.cpp       畸变位移可视化与直线度检验
│   ├── detect.cpp                     传统形态学缺陷检测（BlackHat / TopHat）
│   ├── measure.cpp                    尺寸测量与四点单应 CLI
│   └── homography.cpp                 四点单应校正工具
├── tools/                             合成工件/标定图生成器与算法自检工具
├── data/
│   ├── calib_final.yaml               标定相机内参与畸变参数
│   └── models/                        默认模型与类别表（yolov8n.onnx / coco.names）
└── docs/
    ├── README.md
    ├── assets/ui_preview.png          Qt6 桌面端实机运行界面截图
    └── CALIB.md                       相机标定技术文档
```

---

## 关键功能与实测指标

| 模块 | 核心实现 | 实测指标（含测试上下文） |
|---|---|---|
| **深度学习缺陷检测** | ONNX Runtime 1.32.0 + `yolov8n.onnx`（640×640），Letterbox + NCHW + 自研 NMS | AMD Ryzen 7 6800H / CPU 4 线程（5 次预热 + 30 帧）：推理均值 **34.84 ms**（P50 **33.73 ms**，P95 **44.74 ms**），后处理 **0.55 ms**，端到端均值 **42.02 ms** |
| **传统 OpenCV 预处理** | 高斯/双边滤波 + Lab-CLAHE 光照均衡 + Unsharp Mask 锐化 | 640×480 图像 30 帧均值 **3.72 ms**（P95 **4.55 ms**），支持界面实时切换原图/预处理图/检测图对比 |
| **传统形态学检测** | BlackHat（暗缺陷）+ TopHat（亮缺陷）+ 良品图分位数自适应阈值 | 2 档对比度（1.0× / 0.45×）合成工件样本（暗斑/划痕/亮点共 5 处）**5/5 命中、0 误检** |
| **相机标定与畸变校正** | 9×6 内角点棋盘格标定（21 张有效视角）、直线度弯曲量评估 | 重投影 **RMS 1.07 px**，校正后直线弯曲量 **0.32 px** |
| **尺寸测量与四点单应** | 轮廓贴边过滤、像素当量标定、四点单应映射正视图（0.1 mm/px） | 合成矩形误差 **+0.18%**，3 场景斜拍单应误差 **+0.39%**，30 次同机位重复性 std **0.014 mm** |
| **多线程与数据持久化** | `QThread` 异步推理 + SQLite WAL 事务双表存储 + CSV 导出 | 30 fps 相机预览下保持界面响应流畅，支持 OK/NG 良率统计与 NG 截图回看 |

---

## 快速构建与运行

### 环境依赖

- **OS**：Windows 10 / 11（64-bit）
- **编译器**：MinGW-w64 GCC 13.1+（posix 线程模型，需与 Qt 工具链一致）
- **构建工具**：CMake ≥ 3.21，Ninja 或 MinGW Makefiles
- **依赖库**：OpenCV 4.x、Qt 6（`Widgets`、`Sql`）、ONNX Runtime Windows x64 SDK

### 1. 构建并运行 Qt 多线程缺陷检测系统

```powershell
cmake -S src/qt -B build/qt-app -G Ninja `
      -DCMAKE_PREFIX_PATH=<QT_DIR> `
      -DOpenCV_DIR=<OPENCV_DIR> `
      -DONNXRUNTIME_ROOT=<ONNXRUNTIME_ROOT> `
      -DCMAKE_CXX_COMPILER=<MINGW_BIN>/g++.exe

cmake --build build/qt-app -j 8

# 启动桌面端（自动加载 data/models/yolov8n.onnx 与 data/defects.db）
.\build\qt-app\qt_skeleton.exe

# 运行无头端到端闭环自检与 30 帧性能基准测试（OpenCV 预处理 → ONNX YOLO → SQLite → CSV）
.\build\qt-app\vision_e2e_test.exe
```

### 2. 替换自定义工业缺陷 YOLO 模型

无需修改代码或重新编译：
1. 使用 Ultralytics 导出模型：`yolo export model=best.pt format=onnx opset=12`
2. 将 `best.onnx` 与同名类别文件 `best.names`（每行一个缺陷类别名）放入 `data/models/`
3. 在界面点击 **「加载 ONNX 模型...」** 即可热切换。

### 3. 构建 CLI 标定与测量工具

```powershell
cmake -S . -B build -G Ninja `
      -DOpenCV_DIR=<OPENCV_DIR> `
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8

# 运行无相机算法自检
.\build\calib.exe --synth
.\build\measure.exe --self-test
```

---

## 典型工程问题与解决方案

1. **跨 DLL 线程模型 ABI 一致性**
   Qt 官方 MinGW 发行版基于 GCC posix 线程模型（`sizeof(std::mutex) == 8`），若混用 win32 线程模型编译的 OpenCV（`sizeof(std::mutex) == 40`）会导致跨库内存越界。本项目统一使用同一套 MinGW posix 工具链编译 OpenCV 与 Qt 目标，并选用导出纯 C ABI 的 ONNX Runtime，避免跨库 ABI 冲突。
2. **Windows `System32\onnxruntime.dll` 版本劫持**
   Windows 系统目录自带旧版 `onnxruntime.dll`（API v10），CMake 依赖扫描默认跳过 `System32` 目录，导致运行时触发 API 版本不兼容错误。在 `CMakeLists.txt` 的 `POST_BUILD` 阶段显式拷贝新版 SDK 的 `onnxruntime.dll` 至可执行文件同级目录，规避系统目录劫持。
3. **实时视频流推理队列堆积**
   30 fps 相机取流速度高于单帧深度学习 CPU 推理速度，直接排队会导致显示延迟持续增大。通过 `InspectionWorker` 的原子忙状态标志位实现 latest-frame-wins 丢帧策略，保证界面始终展示最新检测结果且内存稳定。
4. **相机标定欠约束与测量轮廓贴边误判**
   标定阶段通过覆盖全画幅与多距离视角避免焦距/畸变参数欠约束导致的径向模型折叠；尺寸测量阶段加入外接框贴边闸门，自动过滤被画幅裁切的目标或背景边框，避免产生虚假的“零方差”测量结果。
