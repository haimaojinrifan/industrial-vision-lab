// inspection_worker.h —— Qt 多线程检测工作线程（不阻塞主 UI 线程）
//
// 职责：
//   在独立 QThread 中串联执行完整视觉闭环：
//     1. 传统 OpenCV 预处理（去噪 + Lab-CLAHE 光照均衡 + Unsharp 锐化）
//     2. 可选：传统几何尺寸测量（RectMeasurer）
//     3. 深度学习推理（ONNX Runtime + 轻量级 YOLO）
//     4. 渲染结果可视化图并通过信号回传给 MainWindow
//
// 实时流防堆积设计：
//   submitFrame() 使用原子标志位 + 单槽最新帧覆盖（latest-frame-wins），
//   相机 30fps 推帧时若推理尚未完成，旧帧会被丢弃，保证显示低延迟且内存不暴涨。
#pragma once

#include "vision/preprocessor.h"
#include "vision/rect_measurer.h"
#include "vision/yolo_detector.h"

#include <QMetaType>
#include <QMutex>
#include <QObject>
#include <QString>

#include <opencv2/core.hpp>

#include <atomic>
#include <vector>

struct InspectionParams
{
    vision::PreprocessConfig preprocess;
    float confThreshold  = 0.35f;
    float nmsThreshold   = 0.45f;
    bool  runRectMeasure = false;       // 是否同时运行传统矩形尺寸测量
};

struct InspectionOutput
{
    bool    ok           = false;
    QString error;
    QString source;                     // "camera" 或图片路径名
    QString timestamp;
    QString modelName;
    QString preprocessSummary;
    bool    saveToDb     = true;        // 本次结果是否写入 SQLite

    cv::Mat rawImage;                   // 原始帧
    cv::Mat preprocessedImage;          // 传统 OpenCV 预处理后的图
    cv::Mat annotatedImage;             // 叠加 YOLO 检测框 + OK/NG 角标后的图

    std::vector<vision::Detection> detections;
    bool   rectOk       = false;
    double rectLongPx   = 0.0;
    double rectShortPx  = 0.0;
    double rectRatio    = 0.0;

    double preprocessMs = 0.0;
    double inferMs      = 0.0;
    double postprocMs   = 0.0;
    double totalMs      = 0.0;
};

Q_DECLARE_METATYPE(InspectionOutput)
Q_DECLARE_METATYPE(InspectionParams)

class InspectionWorker : public QObject
{
    Q_OBJECT

public:
    explicit InspectionWorker(QObject* parent = nullptr);
    ~InspectionWorker() override = default;

    // 线程安全：更新推理与预处理参数
    void setParams(const InspectionParams& params);

    // 线程安全：提交待检测帧。
    // dropIfBusy=true 用于相机实时流（忙时丢弃避免队列堆积）；
    // dropIfBusy=false 用于手动单次检测（保证一定执行）。
    bool submitFrame(const cv::Mat& bgr,
                     const QString& source,
                     bool saveToDb,
                     bool dropIfBusy);

    bool isBusy() const { return busy_.load(); }

public slots:
    // 在工作线程中加载 ONNX 模型（避免模型初始化卡死界面）
    void loadModel(const QString& onnxPath, const QString& labelsPath);

signals:
    void modelLoaded(bool ok, const QString& modelName, int inW, int inH, const QString& message);
    void inspectionFinished(const InspectionOutput& output);

private slots:
    void processPending();

private:
    vision::YoloDetector detector_;
    vision::RectMeasurer measurer_;

    mutable QMutex   paramMutex_;
    InspectionParams params_;

    QMutex  taskMutex_;
    cv::Mat pendingFrame_;
    QString pendingSource_;
    bool    pendingSaveToDb_ = true;
    bool    hasPending_      = false;

    std::atomic<bool> busy_{false};
};
