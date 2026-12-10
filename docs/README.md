# 工业零件缺陷检测与尺寸测量系统

C++17 / OpenCV 4.12 / ONNX Runtime / Qt6 / SQLite 实现的工业视觉系统：
- **底层几何与传统视觉链路**：相机标定 → 畸变校正 → 光照归一化 → 传统缺陷检测 → 亚像素尺寸测量与四点单应校正
- **桌面端缺陷检测完整闭环**：**传统 OpenCV 预处理（去噪 + Lab-CLAHE + Unsharp 锐化）→ ONNX Runtime 轻量级 YOLO 推理 → Qt 多线程实时显示 → SQLite 缺陷数据存库与 CSV 导出**

```
传统几何/标定链路：
calib  ──►  check / straight  ──►  detect  ──►  measure
棋盘格标定     畸变校正是否可信         传统缺陷检测     像素 → 毫米（--rectify 四点单应）

Qt 桌面端深度学习完整闭环（src/qt）：
Camera/Image ──► [QThread InspectionWorker] ──► OpenCV 预处理 ──► ONNX Runtime YOLO ──► UI 实时预览 + OK/NG 看板
                                                                                           └─► SQLite 存库 + NG 存图 + CSV 导出
```

---

## 目录结构

```
cv_1/
├── CMakeLists.txt
├── cmake/copy_runtime_dlls.cmake   构建后自动把 OpenCV 运行库拷到输出目录
├── include/vision/                 对外接口（纯 C++ 算法库，不依赖 Qt）
│   ├── rect_measurer.h             RectMeasurer / RectResult / MeasureOptions
│   ├── rect_self_test.h            合成图自检接口
│   ├── preprocessor.h              传统 OpenCV 预处理（高斯/双边去噪、Lab-CLAHE、Unsharp 锐化）
│   └── yolo_detector.h             ONNX Runtime YOLO 推理引擎（兼容 YOLOv8/v11 与 YOLOv5）
├── src/                            主线 CLI 程序（每个对应一个阶段）
│   ├── hello.cpp                   环境自检
│   ├── mat.cpp                     cv::Mat 内存模型实验
│   ├── cap.cpp                     VideoCapture / VideoWriter 取流与帧率
│   ├── calib.cpp                   棋盘格标定（含 --synth 合成自检）
│   ├── check.cpp                   畸变校正的位移可视化
│   ├── straight.cpp                直线度检验（判断标定能不能用于测量）
│   ├── detect.cpp                  传统缺陷检测（黑帽 + 顶帽 + 形态学）
│   ├── measure.cpp                 尺寸测量 CLI（解析参数 → 读图 → 调 vision_core → 打印）
│   ├── homography.cpp              四点单应校正实验
│   └── vision/                     vision_core 库实现：不读文件、不打印、不知道路径
│       ├── rect_measurer.cpp       分割 / 矩形拟合 / 像素当量 / 四点单应
│       ├── rect_self_test.cpp      合成图自检
│       ├── preprocessor.cpp        传统 OpenCV 预处理实现
│       └── yolo_detector.cpp       ONNX Runtime Letterbox / NCHW / NMS / 可视化实现
├── src/qt/                         Qt6 多线程工业缺陷检测桌面端（独立 CMake 工程）
│   ├── mainwindow.h / .cpp         主界面（预览视图切换、参数配置、良率看板、历史表、CSV 导出）
│   ├── inspection_worker.h / .cpp  QThread 独立推理线程（实时流防堆积丢帧）
│   ├── defect_database.h / .cpp    SQLite 缺陷数据库（inspections + defects 双表、WAL、事务）
│   ├── e2e_test.cpp                无头端到端闭环验证（预处理 → ONNX YOLO → SQLite → CSV）
│   └── CMakeLists.txt / deploy_qt.cmake
├── tools/                          生成器 + 调试探针
│   ├── gen_workpiece.cpp           合成带缺陷的工件图
│   ├── gen_circle.cpp              合成圆点标定图
│   ├── self_test.cpp               测量模块独立自检
│   └── probe_*.cpp                 15 个一次性探针，每个对应一次问题定位
├── data/
│   ├── calib_final.yaml            定稿的相机内参
│   ├── calib_alt_simple.yaml       备选模型（k1,k2 两参数，未采用）
│   └── models/                     轻量级 YOLO 模型与类别表（yolov8n.onnx / coco.names）
└── docs/
    ├── README.md
    ├── CALIB.md                    标定的完整记录与已知风险
    └── NOTES.md                    尚未完全想清楚的问题
```

`tools/probe_*.cpp` 不是垃圾文件：每一次数值异常都是先写一个探针把中间量打出来才定位到的。它们记录了调试过程。

---

## 环境

| 项 | 版本 |
|---|---|
| 系统 | Windows 10 / 11 |
| 编译器 | `E:\Qt\Tools\mingw1310_64\bin`（GCC 13.1.0，posix 线程 / msvcrt / SEH） |
| 构建 | CMake ≥ 3.21，生成器 `MinGW Makefiles` 或 `Ninja` |
| OpenCV | 4.12.0，源码自编（`C:\Users\cxk\vision-deps\install`，与 Qt 同一套工具链） |
| ONNX Runtime | 1.32.0 Windows x64 SDK（`C:\Users\cxk\vision-deps\onnxruntime`，纯 C ABI 直接链接 `onnxruntime.dll`） |
| Qt / 数据库 | Qt 6.11.0（`Qt6::Widgets` + `Qt6::Sql` + `QSQLITE` 驱动） |

> **工具链必须统一**：Qt 的 `mingw_64` 二进制是用 GCC 13.1 / posix 线程编的，OpenCV 也必须用同一套编译。`E:\mingw64` 的 GCC 15.2 是 win32 线程，`std::mutex` 为 40 字节（posix 侧是 8 字节），跨 DLL 混用会让一侧按错误的大小操作内存，随机崩溃且轻量压测难以复现。

> 注意：Debug 版 OpenCV 与 Release 可执行文件混用可能在 `cvtColor` 里崩溃（vcpkg 的 Debug 包尤其明显）。本项目用 `CMAKE_MAP_IMPORTED_CONFIG_DEBUG RELEASE` 强制 OpenCV 始终使用 Release 库，并把运行库直接拷到输出目录，不依赖 PATH。

## 构建

```powershell
cmake -S . -B build-qt -G "MinGW Makefiles" `
      -DCMAKE_CXX_COMPILER=E:/Qt/Tools/mingw1310_64/bin/g++.exe `
      -DCMAKE_C_COMPILER=E:/Qt/Tools/mingw1310_64/bin/gcc.exe `
      -DOpenCV_DIR=C:/Users/cxk/vision-deps/install/x64/mingw/lib `
      -DCMAKE_BUILD_TYPE=Release
cmake --build build-qt -j
```

需要调试探针时加 `-DBUILD_PROBES=ON`（默认关闭，避免拖慢常规构建）。

### Qt 多线程缺陷检测桌面端（`src/qt`）

```powershell
cmake -S src/qt -B build/qt-app -G Ninja `
      -DCMAKE_PREFIX_PATH=E:/Qt/6.11.0/mingw_64 `
      -DCMAKE_CXX_COMPILER=E:/Qt/Tools/mingw1310_64/bin/g++.exe
cmake --build build/qt-app -j 8

# 启动桌面端（自动加载 data/models/yolov8n.onnx 与 data/defects.db）
.\build\qt-app\qt_skeleton.exe            # 也可传入图片路径作为参数

# 运行无头端到端闭环自检（OpenCV 预处理 → ONNX YOLO → SQLite → CSV）
.\build\qt-app\vision_e2e_test.exe <onnx_path> <labels_path> <image_path>
```

**核心功能**：
- **传统 OpenCV 预处理**：支持高斯 / 双边去噪、Lab-CLAHE 光照均衡、Unsharp 划痕锐化，界面支持实时切换「检测结果 / 预处理图 / 原图」视图，并可联动 `RectMeasurer` 几何尺寸测量。
- **ONNX Runtime 轻量级 YOLO 推理**：默认加载 `data/models/yolov8n.onnx`（640×640，CPU 实测推理 ~39 ms），支持点击「加载 ONNX 模型...」热切换自训练的工业缺陷模型（如 NEU-DET / PCB 缺陷模型，自动兼容 YOLOv8/v11 与 YOLOv5 输出格式，并自动匹配同目录 `.names` / `.txt` 类别表）。
- **Qt 多线程防卡顿**：`InspectionWorker` 运行在独立 `QThread`，相机 30 fps 实时流下采用原子忙标志位丢帧策略（latest-frame-wins），避免推理队列堆积。
- **SQLite 缺陷数据闭环**：`DefectDatabase` 通过 `Qt6::Sql` + `QSQLITE`（WAL 模式 + 外键约束 + 事务写入）持久化每次检测的汇总与缺陷框明细，提供实时 OK/NG 良率看板、状态筛选、双击记录回看 NG 截图与 UTF-8 BOM CSV 导出。

> **整条链现在是一套工具链**：Qt 6.11.0 的 `mingw_64` 二进制、`src/qt` 的界面代码、`vision_core`、
> 以及 `C:\Users\cxk\vision-deps\install` 里的 OpenCV 4.12.0，全部由 `E:\Qt\Tools\mingw1310_64`
> （GCC 13.1 / posix 线程 / msvcrt / SEH）编译，运行时共用同一个 `libstdc++-6.dll`。
> 因此整条链只有一个线程模型，跨 DLL 传递 `std::mutex` 之类的对象是安全的。
>
> 不要再用 vcpkg 的 `x64-mingw-dynamic`（GCC 15.2 / win32 线程）：同名 `libstdc++-6.dll`
> 一个进程只能加载一个，两个模型的对象布局对不上。实测 `sizeof`：
>
> | 类型 | win32 模型（GCC 15.2） | posix 模型（GCC 13.1） |
> |---|---|---|
> | `std::mutex` | **40** | **8** |
> | `std::condition_variable` | 8 | 8 |
> | `std::thread` | 8 | 8 |
>
> `std::mutex` 由一种模型分配、另一种模型加锁，等于写越界 32 字节，踩坏相邻堆内存，
> 表现为随机崩溃——而且轻量压测往往测不出来。
> `std::condition_variable` 虽然大小相同，但内部实现（`pthread_cond_t` vs `CONDITION_VARIABLE`）
> 完全不同，跨边界传递同样属于未定义行为。两者都只能靠"整条链同一个模型"来保证。
>
> 构建目录别和根工程共用：`build/` 给根工程，Qt 壳用 `build/qt-app`。

---

## 快速验证（不需要相机）

全部在 `build` 目录下执行：

| 程序 | 命令 | 期望输出 |
|---|---|---|
| 环境自检 | `.\hello.exe` | 弹出测试图案窗口，标题带 OpenCV 版本 |
| 标定自检 | `.\calib.exe --synth` | 12/12 视角检出，`fx≈604`，`RMS≈0.12 px` |
| 传统缺陷检测 | `.\gen_workpiece.exe workpiece.png`<br>`.\gen_workpiece.exe good.png 0`<br>`.\detect.exe workpiece.png good.png` | 画出 5 个框（4 暗 + 1 亮），0 误检；良品图上 0 框 |
| 尺寸测量 | `.\measure.exe --self-rect` | `long 601.5 / short 380.0`，`err +0.18 %` |
| 单应校正 | `.\measure.exe --self-homography` | 3 个场景全 `[PASS]`：角点误差 2.2 px，标记间距 +0.4 %，`[SELF] PASS`（退出码 0） |
| 库自检 | `.\measure.exe --self-test` | 上面两项 + 标定闭环（当量误差 +0.12 %），末行 `[SELF-TEST] PASS`（退出码 0） |
| 深度学习全闭环 | `.\qt-app\vision_e2e_test.exe` | OpenCV 预处理 + ONNX Runtime YOLOv8n 推理（~39 ms）+ SQLite 写入查询 + CSV 导出全 `[PASS]` |

---

## 实测结果

### 1. 相机标定（`data/calib_final.yaml`）

| 参数 | 值 |
|---|---|
| fx / fy | 550.91 / 552.76 px |
| cx / cy | 360.94 / 217.12 px |
| k1, k2, k3 | −0.0897, −0.0869, 0.1180 |
| p1, p2 | 0.00044, −0.00045 |
| 重投影 RMS | **1.07 px** |
| 有效视角 | 21 张，棋盘格 spanX 26.7 % ~ 71.1 % |

自检：换成两参数模型（k1,k2）后 fx 只变 0.36 %（稳定）；直线度检验校正后弯曲量 0.317 px。
**已知风险**：主点偏离画面中心 40.9 px（6.4 % 画幅），测量前必须用标准件对标，详见 `docs/CALIB.md`。

### 2. 传统缺陷检测（`detect`）

合成工件上 **5/5 命中、0 误检**（3 处暗斑 + 1 条划痕 + 1 处亮点）。

黑帽（BlackHat）负责暗缺陷，顶帽（TopHat）负责亮点，本质是把"绝对灰度"换成"相对邻域差"，从而消除 90 个灰阶的光照梯度。

**检出结果与真值逐项对照**（真值见 `workpiece_gt.txt`）：

| 真值 | `workpiece.png`（对比度 1.0×） | `workpiece_dim.png`（0.45×） |
|---|---|---|
| dark (150,140) r=6 | (150,140) 15×15 | (150,140) 14×15 |
| dark (330,300) r=11 | (330,300) 25×25 | (330,300) 25×25 |
| dark (480,110) r=4 | (480,110) 11×11 | (481,110) 10×11 |
| scratch (200,380)→(420,350) | (310,365) 225×35 | (310,365) 223×34 |
| bright (500,380) r=7 | (500,380) 17×17 | (500,380) 16×16 |
| **误检** | **0** | **0** |

两个阈值都是相对量，不写死：

| | `workpiece.png` | `workpiece_dim.png` |
|---|---|---|
| blackhat 峰值 | 61 | 31 |
| blackhat 阈值 | **12.2** = 0.2 × 61 | **8.0** = 0.2 × 31，被下限 8 兜住 |
| tophat 峰值 | 54 | 27 |
| tophat 阈值 | **13.5** = 0.25 × 54 | **8.0** = 0.25 × 27，被下限 8 兜住 |

> 弱对比那一列值得注意：两个阈值都撞在下限 `8.0` 上——`0.2×31 = 6.2`、`0.25×27 = 6.75` 都被 `std::max()` 吃掉。也就是说那张图里真正起作用的是**固定值 8.0**，相对阈值并没有生效。**真正的瓶颈是 floor，不是 ratio**；要再压一档对比度（`gen_workpiece.exe workpiece_dim2.png 0.30`）才能把这条边界测出来。

`good` 模式（推荐用于产线）不用待检图自己算阈值，而是拿**良品图黑帽响应的 99.9 分位数 ×3**（`detect.exe <part.png> <good.png>`，第二个参数是良品图，尺寸需一致）。合成数据上 `p99.9 = 7` → `thr ≈ 21`：待检图 4/4 暗缺陷 + 1/1 亮点，良品图自身 **0 框**。良品图怎么来：`gen_workpiece.exe good.png 0` 把缺陷幅值置 0，光照/纹理/噪声分布与待检图完全一致。
阈值策略四选一，用 `--thr=<mode>` 选（`auto` = 给了良品图走 `good`，否则走 `relmax`），运行时末行打印实际生效的值：`[thr] blackhat=12.2 tophat=13.5`。顶帽也已改为同样的相对阈值 `max(8, 0.25 × max)`，不再是固定的 20。

| 场景 | `relmax`（0.2×max） | `p999`（待检图 99.9 分位×3） | `fixed`（12） | `good`（良品图分位×3） |
|---|---|---|---|---|
| `workpiece.png`（正常缺陷） | 12.2 → 4+1 ✅ | 171 → **0** ❌ | 12 → 4+1 ✅ | 21 → 4+1 ✅ |
| `workpiece_dim.png`（缺陷幅值 0.5×） | 8.0 → 4+1 ✅ | 81 → **0** ❌ | 12 → 4+1 ✅ | 21 → 3+1 ⚠️ |
| 良品（无缺陷） | 8.0 → 0 ✅ | 21 → 0 ✅ | 12 → 0 ✅ | 21 → 0 ✅ |
| 良品 + N(0,6) 噪声 | 8.0 → **19 误检** ❌ | 42 → 0 ✅ | 12 → 0 ✅ | — |

结论：**在两图上都稳的是 `relmax`**，`p999` 直接崩——划痕像素占 ROI 的 0.28 %，已经超过 0.1 % 的尾部，分位数被缺陷自己顶到 27~57，乘 3 之后暗缺陷一个都出不来（这一版已经给 `p999` 放宽到只统计 ROI 内，仍救不回来）。
但 `relmax` 本质是"跟着最强缺陷走"，它不知道噪声底：良品图加噪声后 `0.2×max` 掉到下限 8，而噪声尾部已经到 14，于是 19 个误检（σ=10 时 251 个）。要同时具备"弱的缺陷能测"和"噪声大也不误检"，还是得回到良品图统计（`good`）：`workpiece_dim.png` 少 1 个是 3× 噪声裕量的正常代价，把倍数从 3 降到 2 就能补上，但误检裕量同时变薄。

### 3. 尺寸测量（`measure`）

测量算法已经独立成库 `vision_core`（`include/vision/rect_measurer.h` + `src/vision/rect_measurer.cpp`），`measure.cpp` 只剩 CLI：

```cpp
vision::RectMeasurer m;                       // 默认 Otsu + 暗目标
vision::RectResult   r;
if (m.measure(src, r)) m.report(r, std::cout, "SINGLE");   // 不读文件、不打印
```

库里没有 `imread` / `imwrite` / `printf` / `std::cout`，也不知道任何文件路径：调用方给 `cv::Mat`，拿 `RectResult`（含 `vis` 可视化和 `notes` 诊断文本）自己决定怎么存、怎么显示。Qt 界面直接 include 这个头文件即可，不用再 `system("measure.exe ...")`。自检也一样：`runMeasureSelfTest(os)` 一个文件都不写，只有显式给前缀（CLI 传 `"self"`）时才落 `self_rect.png` / `self_homography_*.png`。重构前后 `--single / --calib / --rectify / --batch-fixed / --self-rect / --self-homography` 的输出逐字节一致（`fc /b` 校验，PNG 也一致），只有 `--help` 多了 `--self-test` 一行；之后的贴边闸门是有意改行为，见下。

| 场景 | 结果 |
|---|---|
| 合成矩形自检 | long 601.467 px（+1.467）、short 379.977 px（+1.613）；当量 0.142319 mm/px，短边预测误差 **+0.18 %** |
| 真实卡片（`quad_src_cap_0.png`，大角度俯拍） | long 253.00 / short 99.00 px，ratio 2.556（真值 1.586，`[geom]` 告警 **+61 %**）；短边预测 33.50 mm vs 真值 53.98 mm，误差 **−37.9 %** |

**2026-11-15 修正：之前的 `long 259.40 / short 134.58`（−17.7 %）作废。** 那批数字根本不是卡：分割抓到的是**贴着画幅边缘的暗带**（在 `quad_src_cap_0.png` 上是 `bbox [0,0,640×283]`，面积 28.5 %，比卡片大，面积闸门 1 %~60 % 拦不住），于是 `long = 639 px = 640 − 1`、量的是背景。现在轮廓外接框碰到任何一条画幅边就直接丢弃，并在 `[seg]` 行报出丢弃数量：

```
[seg] mode=3  fg=40.3%  contours=9  accepted area=22766 (7.4% of frame)
[seg] 1 contour(s) ignored: they touch the frame edge (clipped part / background)
```

如果所有候选都贴边，`--single` 会直说"目标被画幅裁掉了、轮廓不全，从它算出的尺寸是假的"，而不是给一个数。改正之后剩下的 −37.9 % **确实是相机不垂直**（ratio 2.556 vs 1.586，反推镜头轴与卡片法线差得更多），`[geom]` 告警照旧拦下它。

批量统计不需要每张都存可视化图时可以关掉那一次整图分配（640×480×3 ≈ 900 KB/张）：

```cpp
vision::MeasureOptions opt;
opt.wantVis = false;                          // vis 留空，数字不变
```

### 4. 四点单应校正（`measure --rectify`）

`--rectify` 把卡片的四个真实角点（`approxPolyDP` 取出，`atan2` 绕质心排序 + 把 x+y 最小的点转到首位）单应映射到 856 × 540，也就是"卡片真实尺寸 × 10"。**目标尺寸一固定，当量就变成常数 0.1 mm/px**，不需要再拿标定板换算。

| 场景（合成斜拍卡片） | 角点误差 | 校正后标记间距 | 结论 |
|---|---|---|---|
| 普通斜拍（对边差 13.4 % / 3.5 %） | 2.24 px | 768.8 vs 765.9 px，**+0.39 %** | 透视被抹平，标记回到原位置（偏差 1.6 px） |
| 大偏航（长边被压到比短边还短） | 2.24 px | +0.39 % | 边长比已经无法判断朝向，单应仍能还原真实长宽比 |
| 竖拍卡片（配合 `--card-portrait`） | 2.24 px | +0.36 % | 不轮转角点会横向拉伸 1.586 倍 |

同一张斜拍图先用 `--single` 量：`ratio 1.363`，短边 62.8 mm（真值 53.98，**+16.4 %**）—— 这是**透视**（梯形外轮廓被 `minAreaRect` 撑宽），和上面那条"量到画幅边缘"的假数据无关；用 `--rectify` 校正后当量恒为 0.1 mm/px，透视这项误差直接消失。剩下的 2.2 px 角点偏差来自 `approxPolyDP` 的像素量化，折算成比例约 0.4 % —— 这是下一步换亚像素边缘拟合要消掉的部分。

---

## 完成度

| 模块 | 状态 | 说明 |
|---|---|---|
| 环境与构建 | 完成 | 一键构建，运行库自动部署 |
| cv::Mat 内存模型 | 完成 | 浅拷贝 / ROI / 连续性的实测数据在 `mat` 输出里 |
| 相机取流与曝光 | 完成 | DSHOW 640×480，手动曝光 −3（max 192 不削顶），8 fps |
| 相机标定 | 完成 | RMS 1.07 px，主点偏移属已知风险 |
| 缺陷检测 | 完成 | 5/5 命中 0 误检；阈值 = `max(8, 0.2 × max响应)`，两档对比度（1.0× / 0.45×）同参数通过；弱对比下真正起作用的是下限 8 |
| 尺寸测量 | **未完成** | 合成数据 +0.18 %；真实采集的短边误差来自相机不垂直（贴画幅边的假数据已由贴边闸门拦掉）；四点单应把透视误差清零（正视图 0.1 mm/px），仍缺标准件对标 |
| 重复性统计 | 完成 | 同机位 30 次：长边 std 0.014 mm、短边 std 0.035 mm；三个角度间差 1.7 % |
| Qt 多线程 + ONNX YOLO + SQLite | 完成 | 传统 OpenCV 预处理 + ONNX Runtime YOLOv8n（CPU ~39 ms）+ `QThread` 防堆积实时推理 + SQLite 双表事务存库 / 良率看板 / CSV 导出 |

---

## 踩坑记录

1. **标准件在画面里占比太小，RMS 好看但标定是错的**
   20 张里只有 13 张检出，棋盘格 spanX 最大 46.9 %，从来没碰到画面边缘。重投影 RMS 0.3114 px 很低，但四角畸变位移在 0.94 ~ 14.48 px 之间乱跳（物理上不可能），换成 4 种畸变模型 fx 在 674 ~ 708 之间摆动 —— 典型的**欠约束**。

2. **模型会为了拟合而"折叠"**
   覆盖度提到 57 % 后，k3 解出 −19.99，径向函数 g(r)=1+k1r²+k2r⁴+k3r⁶ 在 r≈0.68 处变负，角落 `undistortPoints` 直接不收敛、返回原值。**"角落位移 0.00 px" 不是没有畸变，是求解器放弃了。**

3. **距离没有变化时，fx 可以错 3 倍**
   19 张全部拍在 26~28 cm，fx 解出 359.5（真实约 550）。透视投影 u = fx·X/Z 中 fx 与 Z 只以比值出现，距离恒定时两者可以同比缩放而残差几乎不变。所以标定必须**远近都拍**。

4. **`std` 接近 0 不是精度高，是在量同一个东西**
   批量测量 10 张，`w_px mean=1279 std=0.0001`。1280×720 的画面，1279×719 正好是"图像边框"—— 分割把背景当成了工件，而边框在每张图里像素级一致，方差自然是 0。

5. **`RotatedRect` 只交换 width/height 会画出旋转 90° 的框**
   `size` 和 `angle` 是一组。只把 `size.width/height` 换个位置而不给 `angle` 加 90°，`points()` 给出的四个角点是错的 —— 数字全对，框是歪的。画框必须用原始的 `RotatedRect`。

6. **最小外接矩形有 +1.5 px 的系统性外扩**
   同一批点，`minAreaRect` 比四点直线拟合稳定偏大 1.5 px，因为它是由最外侧那一个像素点决定的。

7. **实测到帧率被曝光时间卡死**
   DSHOW 下 `CAP_PROP_EXPOSURE = log2(秒)`：−4 → 1/16 s = 62.5 ms → 16 fps；−5 → 1/32 s → 30 fps 上限。帧间隔必须 ≥ 曝光时间，所以"想更亮"和"想更快"在硬件上直接冲突。

8. **`atan2` 排序只解决"绕一圈"，起点和朝向还得自己定**
   质心 + `atan2` 升序给出的是固定方向的循环顺序（图像坐标下顺时针），但第一个点是任意的，而且**矩形转 90° 和矩形被斜着拍，外轮廓可以一模一样**。所以排序只能靠"x+y 最小的点当左上"来定起点，朝向（长边该落在哪个轴）必须由人给 `--card-portrait`，程序猜不出来 —— 自检里的 `extreme-yaw` 场景就是把长边压到比短边还短的情况，边长比完全误导。

9. **`approxPolyDP` 的四角有 2 px 量级的系统偏差**
   自检中真实角点已知，检出角点最大偏 2.24 px；单应放大后表现为标记间距 +0.39 %（768.8 vs 765.9 px）。透视误差消掉了，但"取角点"这一步的量化误差进了测量结果，只能靠亚像素边缘拟合压下去。

10. **Windows `System32\onnxruntime.dll` 版本劫持**
    Windows 系统目录自带旧版 `onnxruntime.dll`（API v10）。CMake 的 `file(GET_RUNTIME_DEPENDENCIES)` 会优先解析到 `System32` 并跳过拷贝，导致运行时报 `The given version [32] is not supported, only version 1 to 10 is supported`。解法是在 `POST_BUILD` 中显式将 SDK 目录下的新版 `onnxruntime.dll` 拷贝到可执行文件同级目录。

---

## 下一步

1. **标准件对标**：把 100 mm 量块放在卡面上，用 `--rectify` 输出的 0.1 mm/px 正视图量一次，给出边缘区域真实误差
2. **先 undistort 再做单应**：单应只能消姿态，消不掉镜头畸变，边缘区域还得用 `calib_final.yaml` 校正一遍
3. **亚像素边缘拟合**：用四点直线拟合替代 `minAreaRect` / `approxPolyDP`，消掉 +1.5 px 外扩和 2 px 角点量化
4. **重复性统计**：固定相机与光照，同一工件重摆 30 次，给出标准差
5. **自建数据集**：把仿真工件换成真实采样（缺陷 200~500 张 + 良品 200 张），覆盖真实光照与材质

## 参考

- OpenCV 官方文档：Camera Calibration and 3D Reconstruction

