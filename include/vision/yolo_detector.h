// yolo_detector.h —— 基于 ONNX Runtime 的轻量级 YOLO 推理引擎（纯 C++ 库接口）
//
// 特点：
//   - 直接基于 ONNX Runtime C/C++ API，不依赖 opencv_dnn
//   - 自动兼容 YOLOv8 / YOLO11 ([1, 4+C, N]) 与 YOLOv5 ([1, N, 5+C]) 输出格式
//   - 完整实现 Letterbox 等比缩放、NCHW 归一化、置信度过滤、自研 NMS、坐标反映射
//   - 支持加载自定义工业缺陷类别表 (.names / .txt)，也可默认使用 COCO 类别名
#pragma once

#include <opencv2/core.hpp>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace vision {

struct Detection
{
    int         classId    = -1;
    std::string className;
    float       confidence = 0.0f;
    cv::Rect    box;                      // 原图坐标系下的边界框
};

struct YoloConfig
{
    float confThreshold = 0.35f;          // 置信度阈值
    float nmsThreshold  = 0.45f;          // NMS IoU 阈值
    int   intraOpThreads = 4;             // ONNX Runtime CPU 推理线程数
    int   inputWidth    = 640;            // 默认输入宽（会按模型实际静态维度自动覆盖）
    int   inputHeight   = 640;            // 默认输入高
};

struct InferResult
{
    bool                   ok = false;
    std::vector<Detection> detections;
    double                 letterboxMs = 0.0;
    double                 inferMs     = 0.0;
    double                 postprocMs  = 0.0;
    double                 totalMs     = 0.0;
    std::string            error;
};

class YoloDetector
{
public:
    YoloDetector();
    ~YoloDetector();

    YoloDetector(const YoloDetector&) = delete;
    YoloDetector& operator=(const YoloDetector&) = delete;

    // 加载 ONNX 模型与可选的类别文件（每行一个类别名）
    bool loadModel(const std::string& onnxPath,
                   const std::string& labelsPath = "",
                   const YoloConfig& cfg = YoloConfig(),
                   std::string* errOut = nullptr);

    bool loadLabels(const std::string& labelsPath);

    bool isLoaded() const;
    std::string modelName() const;
    std::string modelPath() const;
    int inputWidth() const;
    int inputHeight() const;
    const std::vector<std::string>& classNames() const;

    void setThresholds(float confThreshold, float nmsThreshold);
    float confThreshold() const;
    float nmsThreshold() const;

    // 线程安全推理入口
    InferResult detect(const cv::Mat& bgr) const;

    // 在图像上绘制检测框、类别名、置信度与 OK/NG 状态角标
    static cv::Mat drawDetections(const cv::Mat& bgr,
                                  const std::vector<Detection>& detections,
                                  double totalMs = 0.0,
                                  bool showStatusBanner = true);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable std::mutex mutex_;
};

} // namespace vision
