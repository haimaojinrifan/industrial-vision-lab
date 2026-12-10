#include "inspection_worker.h"

#include <QDateTime>
#include <QMetaObject>
#include <QMutexLocker>

#include <opencv2/imgproc.hpp>

#include <chrono>

InspectionWorker::InspectionWorker(QObject* parent)
    : QObject(parent)
{
}

void InspectionWorker::setParams(const InspectionParams& params)
{
    QMutexLocker lk(&paramMutex_);
    params_ = params;
}

bool InspectionWorker::submitFrame(const cv::Mat& bgr,
                                   const QString& source,
                                   bool saveToDb,
                                   bool dropIfBusy)
{
    if (bgr.empty()) return false;
    if (dropIfBusy && busy_.load()) {
        return false;
    }

    {
        QMutexLocker lk(&taskMutex_);
        pendingFrame_    = bgr.clone();
        pendingSource_   = source;
        pendingSaveToDb_ = saveToDb;
        hasPending_      = true;
    }

    QMetaObject::invokeMethod(this, "processPending", Qt::QueuedConnection);
    return true;
}

void InspectionWorker::loadModel(const QString& onnxPath, const QString& labelsPath)
{
    InspectionParams p;
    {
        QMutexLocker lk(&paramMutex_);
        p = params_;
    }

    vision::YoloConfig cfg;
    cfg.confThreshold  = p.confThreshold;
    cfg.nmsThreshold   = p.nmsThreshold;
    cfg.intraOpThreads = 4;

    std::string err;
    const bool ok = detector_.loadModel(onnxPath.toStdString(),
                                        labelsPath.toStdString(),
                                        cfg, &err);
    if (ok) {
        emit modelLoaded(true,
                         QString::fromStdString(detector_.modelName()),
                         detector_.inputWidth(),
                         detector_.inputHeight(),
                         QStringLiteral("模型加载成功：%1 (%2x%3, 类别数=%4)")
                             .arg(QString::fromStdString(detector_.modelName()))
                             .arg(detector_.inputWidth())
                             .arg(detector_.inputHeight())
                             .arg(static_cast<int>(detector_.classNames().size())));
    } else {
        emit modelLoaded(false, QString(), 0, 0,
                         QStringLiteral("模型加载失败：%1").arg(QString::fromStdString(err)));
    }
}

void InspectionWorker::processPending()
{
    cv::Mat frame;
    QString source;
    bool saveToDb = true;

    {
        QMutexLocker lk(&taskMutex_);
        if (!hasPending_ || pendingFrame_.empty()) return;
        frame       = std::move(pendingFrame_);
        source      = pendingSource_;
        saveToDb    = pendingSaveToDb_;
        hasPending_ = false;
    }

    busy_.store(true);
    const auto t0 = std::chrono::steady_clock::now();

    InspectionParams p;
    {
        QMutexLocker lk(&paramMutex_);
        p = params_;
    }

    InspectionOutput out;
    out.source    = source;
    out.timestamp = QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-dd HH:mm:ss.zzz"));
    out.saveToDb  = saveToDb;
    out.rawImage  = frame;
    out.modelName = QString::fromStdString(detector_.modelName());

    // 1. 传统 OpenCV 预处理
    vision::Preprocessor pre(p.preprocess);
    vision::PreprocessResult preRes = pre.process(frame);
    out.preprocessedImage = preRes.output;
    out.preprocessMs      = preRes.elapsedMs;
    out.preprocessSummary = QString::fromStdString(preRes.summary);

    // 2. 可选：传统 OpenCV 矩形几何尺寸测量
    if (p.runRectMeasure) {
        vision::RectResult rr;
        if (measurer_.measure(preRes.output, rr)) {
            out.rectOk      = true;
            out.rectLongPx  = rr.longPx;
            out.rectShortPx = rr.shortPx;
            out.rectRatio   = rr.ratio;
        }
    }

    // 3. 深度学习推理（ONNX Runtime + YOLO）
    if (!detector_.isLoaded()) {
        out.ok             = false;
        out.error          = QStringLiteral("尚未加载 ONNX 模型");
        out.annotatedImage = preRes.output.clone();
    } else {
        detector_.setThresholds(p.confThreshold, p.nmsThreshold);
        vision::InferResult inferRes = detector_.detect(preRes.output);
        if (!inferRes.ok) {
            out.ok             = false;
            out.error          = QString::fromStdString(inferRes.error);
            out.annotatedImage = preRes.output.clone();
        } else {
            out.ok         = true;
            out.detections = std::move(inferRes.detections);
            out.inferMs    = inferRes.inferMs;
            out.postprocMs = inferRes.postprocMs;

            const auto t1 = std::chrono::steady_clock::now();
            out.totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

            out.annotatedImage = vision::YoloDetector::drawDetections(
                preRes.output, out.detections, out.totalMs, true);

            // 若同时开启了传统几何测量且成功，在左上角附带标注像素尺寸
            if (out.rectOk) {
                const std::string dimText =
                    "Rect: " + std::to_string(static_cast<int>(out.rectLongPx + 0.5)) +
                    "x" + std::to_string(static_cast<int>(out.rectShortPx + 0.5)) + " px";
                cv::putText(out.annotatedImage, dimText, cv::Point(12, 62),
                            cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
            }
        }
    }

    if (out.totalMs <= 0.0) {
        const auto t1 = std::chrono::steady_clock::now();
        out.totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    busy_.store(false);
    emit inspectionFinished(out);
}
