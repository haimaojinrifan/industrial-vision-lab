// e2e_test.cpp —— 全闭环无头验证：OpenCV 预处理 -> ONNX Runtime YOLOv8n -> SQLite 存库与查询
#include "defect_database.h"
#include "vision/preprocessor.h"
#include "vision/yolo_detector.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QTextStream>

#include <opencv2/imgcodecs.hpp>

#include <iostream>

int main(int argc, char *argv[])
{
    QCoreApplication app(argc, argv);

    const QString root = QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("../.."));
    const QString onnxPath   = (argc > 1) ? QString::fromLocal8Bit(argv[1])
                                          : QDir(root).filePath(QStringLiteral("data/models/yolov8n.onnx"));
    const QString labelsPath = (argc > 2) ? QString::fromLocal8Bit(argv[2])
                                          : QDir(root).filePath(QStringLiteral("data/models/coco.names"));
    const QString imgPath    = (argc > 3) ? QString::fromLocal8Bit(argv[3])
                                          : QDir(root).filePath(QStringLiteral("data/samples/calib_imgs/view_00.png"));

    std::cout << "[E2E] Model : " << onnxPath.toStdString() << "\n"
              << "[E2E] Labels: " << labelsPath.toStdString() << "\n"
              << "[E2E] Image : " << imgPath.toStdString() << std::endl;

    cv::Mat src = cv::imread(imgPath.toStdString(), cv::IMREAD_COLOR);
    if (src.empty()) {
        std::cerr << "[FAIL] Failed to load image: " << imgPath.toStdString() << std::endl;
        return 1;
    }

    // 1. 传统 OpenCV 预处理
    vision::PreprocessConfig preCfg;
    preCfg.denoiseMode   = vision::DenoiseMode::Gaussian;
    preCfg.enableClahe   = true;
    preCfg.enableSharpen = true;
    vision::Preprocessor pre(preCfg);
    vision::PreprocessResult preRes = pre.process(src);
    std::cout << "[PASS] OpenCV Preprocess (" << preRes.summary << "): "
              << preRes.elapsedMs << " ms, size="
              << preRes.output.cols << "x" << preRes.output.rows << std::endl;

    // 2. ONNX Runtime YOLO 推理
    vision::YoloDetector det;
    vision::YoloConfig ycfg;
    ycfg.confThreshold = 0.25f;
    ycfg.nmsThreshold  = 0.45f;
    std::string err;
    if (!det.loadModel(onnxPath.toStdString(), labelsPath.toStdString(), ycfg, &err)) {
        std::cerr << "[FAIL] loadModel failed: " << err << std::endl;
        return 2;
    }
    std::cout << "[PASS] Loaded ONNX model: " << det.modelName()
              << " (" << det.inputWidth() << "x" << det.inputHeight()
              << ", classes=" << det.classNames().size() << ")" << std::endl;

    vision::InferResult infer = det.detect(preRes.output);
    if (!infer.ok) {
        std::cerr << "[FAIL] detect failed: " << infer.error << std::endl;
        return 3;
    }
    std::cout << "[PASS] YOLO Inference: detections=" << infer.detections.size()
              << ", letterbox=" << infer.letterboxMs << " ms"
              << ", infer=" << infer.inferMs << " ms"
              << ", post=" << infer.postprocMs << " ms"
              << ", total=" << infer.totalMs << " ms" << std::endl;

    for (const auto& d : infer.detections) {
        std::cout << "       -> " << d.className << " (" << d.confidence << ") "
                  << "[" << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height << "]"
                  << std::endl;
    }

    // 保存可视化结果图
    const QString outVis = QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("e2e_result.png"));
    cv::Mat vis = vision::YoloDetector::drawDetections(preRes.output, infer.detections,
                                                       preRes.elapsedMs + infer.totalMs, true);
    cv::imwrite(outVis.toStdString(), vis);

    // 3. SQLite 存库与查询
    const QString dbPath = QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("e2e_test.db"));
    QFile::remove(dbPath);
    DefectDatabase db;
    QString dbErr;
    if (!db.open(dbPath, &dbErr)) {
        std::cerr << "[FAIL] SQLite open failed: " << dbErr.toStdString() << std::endl;
        return 4;
    }

    InspectionRecord rec;
    rec.timestamp    = QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-dd HH:mm:ss.zzz"));
    rec.source       = QFileInfo(imgPath).fileName();
    rec.status       = infer.detections.empty() ? QStringLiteral("OK") : QStringLiteral("NG");
    rec.defectCount  = static_cast<int>(infer.detections.size());
    rec.summary      = infer.detections.empty() ? QStringLiteral("无缺陷")
                                                : QString::fromStdString(infer.detections.front().className);
    rec.preprocessMs = preRes.elapsedMs;
    rec.inferMs      = infer.inferMs;
    rec.totalMs      = preRes.elapsedMs + infer.totalMs;
    rec.modelName    = QString::fromStdString(det.modelName());
    rec.snapshotPath = outVis;

    const qint64 rowId = db.insertInspection(rec, infer.detections, &dbErr);
    if (rowId <= 0) {
        std::cerr << "[FAIL] SQLite insert failed: " << dbErr.toStdString() << std::endl;
        return 5;
    }

    const QVector<InspectionRecord> rows = db.queryRecent(10);
    const DatabaseStats stats = db.queryStats();
    std::cout << "[PASS] SQLite Persistence: inserted id=" << rowId
              << ", queried rows=" << rows.size()
              << ", stats(total=" << stats.totalCount
              << ", ok=" << stats.okCount
              << ", ng=" << stats.ngCount
              << ", yield=" << stats.yieldRate << "%)" << std::endl;

    const QString csvPath = QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("e2e_export.csv"));
    if (!db.exportCsv(csvPath, &dbErr)) {
        std::cerr << "[FAIL] CSV export failed: " << dbErr.toStdString() << std::endl;
        return 6;
    }
    std::cout << "[PASS] CSV Export: " << csvPath.toStdString() << std::endl;

    return 0;
}
