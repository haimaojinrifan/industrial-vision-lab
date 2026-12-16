// e2e_test.cpp —— 全闭环无头验证与性能基准：
//   OpenCV 预处理 -> ONNX Runtime YOLOv8n (5次预热 + 30帧均值/P50/P95) -> SQLite 存库与 CSV 导出
#include "defect_database.h"
#include "vision/preprocessor.h"
#include "vision/yolo_detector.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

cv::Mat makeSyntheticPart(int w = 640, int h = 480)
{
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(185, 190, 195));
    // 模拟金属表面光照梯度
    for (int y = 0; y < h; ++y) {
        cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; ++x) {
            const int grad = static_cast<int>((x * 45.0 / w) - 22.0);
            for (int c = 0; c < 3; ++c) {
                row[x][c] = cv::saturate_cast<uchar>(row[x][c] + grad);
            }
        }
    }
    // 矩形工件主体与模拟表面划痕/暗斑
    cv::rectangle(img, cv::Rect(110, 90, 420, 300), cv::Scalar(118, 122, 126), cv::FILLED);
    cv::rectangle(img, cv::Rect(110, 90, 420, 300), cv::Scalar(75, 78, 82), 2);
    cv::line(img, cv::Point(180, 290), cv::Point(390, 255), cv::Scalar(58, 60, 62), 3, cv::LINE_AA);
    cv::circle(img, cv::Point(290, 180), 12, cv::Scalar(65, 65, 68), cv::FILLED);
    cv::circle(img, cv::Point(440, 230), 7, cv::Scalar(225, 225, 230), cv::FILLED);
    return img;
}

double percentile(std::vector<double> vals, double p)
{
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t idx = std::min(vals.size() - 1,
                                static_cast<size_t>(std::ceil(p * static_cast<double>(vals.size()))) - 1);
    return vals[idx];
}

double meanOf(const std::vector<double>& vals)
{
    if (vals.empty()) return 0.0;
    return std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
}

} // namespace

int main(int argc, char *argv[])
{
    QCoreApplication app(argc, argv);

    const QString root = QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("../.."));
    const QString onnxPath   = (argc > 1) ? QString::fromLocal8Bit(argv[1])
                                          : QDir(root).filePath(QStringLiteral("data/models/neu_det_yolov8n.onnx"));
    const QString labelsPath = (argc > 2) ? QString::fromLocal8Bit(argv[2])
                                          : QDir(root).filePath(QStringLiteral("data/models/neu_det.names"));
    const QString imgPath    = (argc > 3) ? QString::fromLocal8Bit(argv[3]) : QString();
    const int benchRuns      = (argc > 4) ? std::max(1, std::atoi(argv[4])) : 30;

    cv::Mat src;
    QString sourceName;
    if (!imgPath.isEmpty() && QFileInfo::exists(imgPath)) {
        src = cv::imread(imgPath.toStdString(), cv::IMREAD_COLOR);
        sourceName = QFileInfo(imgPath).fileName();
    }
    if (src.empty()) {
        src = makeSyntheticPart(640, 480);
        sourceName = QStringLiteral("synthetic_part_640x480.png");
    }

    std::cout << "[E2E] Model : " << onnxPath.toStdString() << "\n"
              << "[E2E] Labels: " << labelsPath.toStdString() << "\n"
              << "[E2E] Image : " << sourceName.toStdString()
              << " (" << src.cols << "x" << src.rows << ")\n"
              << "[E2E] Bench : 5 warmup + " << benchRuns << " measured runs (4 threads)" << std::endl;

    // 1. 传统 OpenCV 预处理
    vision::PreprocessConfig preCfg;
    preCfg.denoiseMode   = vision::DenoiseMode::Gaussian;
    preCfg.enableClahe   = true;
    preCfg.enableSharpen = true;
    vision::Preprocessor pre(preCfg);

    // 2. 加载 ONNX Runtime YOLO 模型
    vision::YoloDetector det;
    vision::YoloConfig ycfg;
    ycfg.confThreshold  = 0.25f;
    ycfg.nmsThreshold   = 0.45f;
    ycfg.intraOpThreads = 4;
    std::string err;
    if (!det.loadModel(onnxPath.toStdString(), labelsPath.toStdString(), ycfg, &err)) {
        std::cerr << "[FAIL] loadModel failed: " << err << std::endl;
        return 2;
    }
    std::cout << "[PASS] Loaded ONNX model: " << det.modelName()
              << " (" << det.inputWidth() << "x" << det.inputHeight()
              << ", classes=" << det.classNames().size() << ")" << std::endl;

    // 5 次预热
    for (int i = 0; i < 5; ++i) {
        auto preW = pre.process(src);
        det.detect(preW.output);
    }

    std::vector<double> preMsList, lbMsList, inferMsList, postMsList, totalMsList;
    preMsList.reserve(benchRuns);
    lbMsList.reserve(benchRuns);
    inferMsList.reserve(benchRuns);
    postMsList.reserve(benchRuns);
    totalMsList.reserve(benchRuns);

    vision::PreprocessResult lastPre;
    vision::InferResult lastInfer;
    for (int i = 0; i < benchRuns; ++i) {
        lastPre = pre.process(src);
        lastInfer = det.detect(lastPre.output);
        if (!lastInfer.ok) {
            std::cerr << "[FAIL] detect failed: " << lastInfer.error << std::endl;
            return 3;
        }
        preMsList.push_back(lastPre.elapsedMs);
        lbMsList.push_back(lastInfer.letterboxMs);
        inferMsList.push_back(lastInfer.inferMs);
        postMsList.push_back(lastInfer.postprocMs);
        totalMsList.push_back(lastPre.elapsedMs + lastInfer.totalMs);
    }

    std::cout << std::fixed << std::setprecision(2)
              << "[BENCH] OpenCV Preprocess (" << lastPre.summary << "): "
              << "mean=" << meanOf(preMsList) << " ms, P50=" << percentile(preMsList, 0.50)
              << " ms, P95=" << percentile(preMsList, 0.95) << " ms\n"
              << "[BENCH] YOLO Letterbox  : mean=" << meanOf(lbMsList) << " ms\n"
              << "[BENCH] YOLO Inference  : mean=" << meanOf(inferMsList)
              << " ms, P50=" << percentile(inferMsList, 0.50)
              << " ms, P95=" << percentile(inferMsList, 0.95) << " ms\n"
              << "[BENCH] YOLO Postproc   : mean=" << meanOf(postMsList) << " ms\n"
              << "[BENCH] End-to-End Total: mean=" << meanOf(totalMsList)
              << " ms, P50=" << percentile(totalMsList, 0.50)
              << " ms, P95=" << percentile(totalMsList, 0.95) << " ms" << std::endl;

    std::cout << "[PASS] Detections=" << lastInfer.detections.size() << std::endl;
    for (const auto& d : lastInfer.detections) {
        std::cout << "       -> " << d.className << " (" << d.confidence << ") "
                  << "[" << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height << "]"
                  << std::endl;
    }

    // 保存可视化结果图
    const QString outVis = QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("e2e_result.png"));
    cv::Mat vis = vision::YoloDetector::drawDetections(
        lastPre.output, lastInfer.detections, meanOf(totalMsList), true);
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
    rec.source       = sourceName;
    rec.status       = lastInfer.detections.empty() ? QStringLiteral("OK") : QStringLiteral("NG");
    rec.defectCount  = static_cast<int>(lastInfer.detections.size());
    rec.summary      = lastInfer.detections.empty() ? QStringLiteral("无缺陷")
                                                    : QString::fromStdString(lastInfer.detections.front().className);
    rec.preprocessMs = meanOf(preMsList);
    rec.inferMs      = meanOf(inferMsList);
    rec.totalMs      = meanOf(totalMsList);
    rec.modelName    = QString::fromStdString(det.modelName());
    rec.snapshotPath = outVis;

    const qint64 rowId = db.insertInspection(rec, lastInfer.detections, &dbErr);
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
