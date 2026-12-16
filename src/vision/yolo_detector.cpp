#include "vision/yolo_detector.h"

#include <onnxruntime_cxx_api.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace vision {

namespace {

#ifdef _WIN32
std::wstring utf8ToWide(const std::string& utf8)
{
    if (utf8.empty()) return {};
    const int len = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
    if (len <= 0) {
        // Fallback to ACP if not valid UTF-8
        const int acpLen = MultiByteToWideChar(CP_ACP, 0, utf8.c_str(), -1, nullptr, 0);
        if (acpLen <= 0) return {};
        std::wstring ws(static_cast<size_t>(acpLen - 1), L'\0');
        MultiByteToWideChar(CP_ACP, 0, utf8.c_str(), -1, &ws[0], acpLen);
        return ws;
    }
    std::wstring ws(static_cast<size_t>(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, &ws[0], len);
    return ws;
}
#endif

std::string basenameOf(const std::string& path)
{
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

struct LetterboxInfo
{
    cv::Mat image;
    float   scale = 1.0f;
    int     padX  = 0;
    int     padY  = 0;
};

LetterboxInfo letterbox(const cv::Mat& src, int targetW, int targetH)
{
    LetterboxInfo info;
    const float r = std::min(static_cast<float>(targetW) / static_cast<float>(src.cols),
                             static_cast<float>(targetH) / static_cast<float>(src.rows));
    const int newW = std::max(1, static_cast<int>(std::round(src.cols * r)));
    const int newH = std::max(1, static_cast<int>(std::round(src.rows * r)));

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);

    const int padW = targetW - newW;
    const int padH = targetH - newH;
    const int left = padW / 2;
    const int top  = padH / 2;

    cv::copyMakeBorder(resized, info.image, top, padH - top, left, padW - left,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    info.scale = r;
    info.padX  = left;
    info.padY  = top;
    return info;
}

float boxIoU(const cv::Rect& a, const cv::Rect& b)
{
    const int interX1 = std::max(a.x, b.x);
    const int interY1 = std::max(a.y, b.y);
    const int interX2 = std::min(a.x + a.width, b.x + b.width);
    const int interY2 = std::min(a.y + a.height, b.y + b.height);
    const int interW = std::max(0, interX2 - interX1);
    const int interH = std::max(0, interY2 - interY1);
    const float interArea = static_cast<float>(interW * interH);
    const float unionArea = static_cast<float>(a.area() + b.area()) - interArea;
    return unionArea > 0.0f ? (interArea / unionArea) : 0.0f;
}

std::vector<Detection> applyNms(std::vector<Detection>& candidates, float iouThresh)
{
    std::sort(candidates.begin(), candidates.end(),
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });

    std::vector<bool> suppressed(candidates.size(), false);
    std::vector<Detection> kept;
    kept.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) continue;
        kept.push_back(candidates[i]);
        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j]) continue;
            if (candidates[i].classId != candidates[j].classId) continue;
            if (boxIoU(candidates[i].box, candidates[j].box) > iouThresh) {
                suppressed[j] = true;
            }
        }
    }
    return kept;
}

cv::Scalar colorForClass(int classId)
{
    static const cv::Scalar kPalette[] = {
        {60, 76, 231},   // 红
        {18, 156, 243},  // 橙
        {113, 204, 46},  // 绿
        {219, 152, 52},  // 蓝
        {182, 89, 155},  // 紫
        {156, 188, 26},  // 青
        {15, 196, 241},  // 黄
        {127, 140, 141}, // 灰
    };
    const int n = static_cast<int>(sizeof(kPalette) / sizeof(kPalette[0]));
    return kPalette[(classId >= 0 ? classId : 0) % n];
}

} // namespace

struct YoloDetector::Impl
{
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "vision_yolo"};
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::string inputName;
    std::string outputName;
    std::string modelPath;
    std::string modelName;

    int   inputW        = 640;
    int   inputH        = 640;
    float confThreshold = 0.35f;
    float nmsThreshold  = 0.45f;

    std::vector<std::string> classNames;
};

YoloDetector::YoloDetector()
    : impl_(std::make_unique<Impl>())
{
}

YoloDetector::~YoloDetector() = default;

bool YoloDetector::loadModel(const std::string& onnxPath,
                             const std::string& labelsPath,
                             const YoloConfig& cfg,
                             std::string* errOut)
{
    std::lock_guard<std::mutex> lk(mutex_);
    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(std::max(1, cfg.intraOpThreads));
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
        const std::wstring wpath = utf8ToWide(onnxPath);
        auto sess = std::make_unique<Ort::Session>(impl_->env, wpath.c_str(), opts);
#else
        auto sess = std::make_unique<Ort::Session>(impl_->env, onnxPath.c_str(), opts);
#endif

        Ort::AllocatorWithDefaultOptions allocator;
        auto inName = sess->GetInputNameAllocated(0, allocator);
        auto outName = sess->GetOutputNameAllocated(0, allocator);

        int inW = cfg.inputWidth > 0 ? cfg.inputWidth : 640;
        int inH = cfg.inputHeight > 0 ? cfg.inputHeight : 640;
        auto inTypeInfo = sess->GetInputTypeInfo(0);
        auto tensorInfo = inTypeInfo.GetTensorTypeAndShapeInfo();
        auto inShape = tensorInfo.GetShape();
        if (inShape.size() == 4) {
            if (inShape[2] > 0) inH = static_cast<int>(inShape[2]);
            if (inShape[3] > 0) inW = static_cast<int>(inShape[3]);
        }

        impl_->session = std::move(sess);
        impl_->inputName = inName.get();
        impl_->outputName = outName.get();
        impl_->modelPath = onnxPath;
        impl_->modelName = basenameOf(onnxPath);
        impl_->inputW = inW;
        impl_->inputH = inH;
        impl_->confThreshold = cfg.confThreshold;
        impl_->nmsThreshold = cfg.nmsThreshold;

        if (!labelsPath.empty()) {
            std::ifstream ifs(labelsPath);
            if (ifs.is_open()) {
                impl_->classNames.clear();
                std::string line;
                while (std::getline(ifs, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
                        line.pop_back();
                    if (!line.empty())
                        impl_->classNames.push_back(line);
                }
            }
        }
        return true;
    } catch (const Ort::Exception& e) {
        if (errOut) *errOut = std::string("ONNX Runtime error: ") + e.what();
        return false;
    } catch (const std::exception& e) {
        if (errOut) *errOut = e.what();
        return false;
    }
}

bool YoloDetector::loadLabels(const std::string& labelsPath)
{
    std::lock_guard<std::mutex> lk(mutex_);
    std::ifstream ifs(labelsPath);
    if (!ifs.is_open()) return false;
    impl_->classNames.clear();
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
            line.pop_back();
        if (!line.empty())
            impl_->classNames.push_back(line);
    }
    return !impl_->classNames.empty();
}

bool YoloDetector::isLoaded() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    return impl_->session != nullptr;
}

std::string YoloDetector::modelName() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    return impl_->modelName;
}

std::string YoloDetector::modelPath() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    return impl_->modelPath;
}

int YoloDetector::inputWidth() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    return impl_->inputW;
}

int YoloDetector::inputHeight() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    return impl_->inputH;
}

const std::vector<std::string>& YoloDetector::classNames() const
{
    return impl_->classNames;
}

void YoloDetector::setThresholds(float confThreshold, float nmsThreshold)
{
    std::lock_guard<std::mutex> lk(mutex_);
    impl_->confThreshold = std::clamp(confThreshold, 0.01f, 0.99f);
    impl_->nmsThreshold  = std::clamp(nmsThreshold, 0.05f, 0.95f);
}

float YoloDetector::confThreshold() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    return impl_->confThreshold;
}

float YoloDetector::nmsThreshold() const
{
    std::lock_guard<std::mutex> lk(mutex_);
    return impl_->nmsThreshold;
}

InferResult YoloDetector::detect(const cv::Mat& bgr) const
{
    InferResult res;
    if (bgr.empty()) {
        res.error = "输入图像为空";
        return res;
    }

    std::lock_guard<std::mutex> lk(mutex_);
    if (!impl_->session) {
        res.error = "尚未加载 ONNX 模型";
        return res;
    }

    const auto tStart = std::chrono::steady_clock::now();

    // 1. Letterbox + BGR2RGB + NCHW float32 [0, 1]
    cv::Mat src3;
    if (bgr.type() == CV_8UC3) {
        src3 = bgr;
    } else if (bgr.type() == CV_8UC1) {
        cv::cvtColor(bgr, src3, cv::COLOR_GRAY2BGR);
    } else if (bgr.type() == CV_8UC4) {
        cv::cvtColor(bgr, src3, cv::COLOR_BGRA2BGR);
    } else {
        res.error = "不支持的图像通道/位深";
        return res;
    }

    const int inW = impl_->inputW;
    const int inH = impl_->inputH;
    const LetterboxInfo lb = letterbox(src3, inW, inH);

    cv::Mat rgb;
    cv::cvtColor(lb.image, rgb, cv::COLOR_BGR2RGB);

    const size_t planeSize = static_cast<size_t>(inW) * static_cast<size_t>(inH);
    std::vector<float> inputTensorValues(3 * planeSize);
    float* chR = inputTensorValues.data();
    float* chG = chR + planeSize;
    float* chB = chG + planeSize;

    for (int y = 0; y < inH; ++y) {
        const uint8_t* row = rgb.ptr<uint8_t>(y);
        const size_t rowOffset = static_cast<size_t>(y) * static_cast<size_t>(inW);
        for (int x = 0; x < inW; ++x) {
            const size_t idx = rowOffset + static_cast<size_t>(x);
            chR[idx] = static_cast<float>(row[x * 3 + 0]) * (1.0f / 255.0f);
            chG[idx] = static_cast<float>(row[x * 3 + 1]) * (1.0f / 255.0f);
            chB[idx] = static_cast<float>(row[x * 3 + 2]) * (1.0f / 255.0f);
        }
    }

    const auto tAfterLb = std::chrono::steady_clock::now();

    // 2. ONNX Runtime 推理
    std::vector<Ort::Value> outputTensors;
    try {
        const std::array<int64_t, 4> inputShape = {1, 3, inH, inW};
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            impl_->memInfo, inputTensorValues.data(), inputTensorValues.size(),
            inputShape.data(), inputShape.size());

        const char* inNames[]  = {impl_->inputName.c_str()};
        const char* outNames[] = {impl_->outputName.c_str()};

        outputTensors = impl_->session->Run(
            Ort::RunOptions{nullptr}, inNames, &inputTensor, 1, outNames, 1);
    } catch (const Ort::Exception& e) {
        res.error = std::string("推理异常: ") + e.what();
        return res;
    }

    const auto tAfterInfer = std::chrono::steady_clock::now();

    // 3. 后处理：自动识别 YOLOv8/v11 ([1, 4+C, N]) 或 YOLOv5 ([1, N, 5+C])
    if (outputTensors.empty() || !outputTensors[0].IsTensor()) {
        res.error = "模型未返回有效张量";
        return res;
    }

    const auto outInfo  = outputTensors[0].GetTensorTypeAndShapeInfo();
    const auto outShape = outInfo.GetShape();
    const float* data   = outputTensors[0].GetTensorData<float>();

    if (outShape.size() != 3 || outShape[0] != 1) {
        std::ostringstream oss;
        oss << "不支持的输出张量维度: rank=" << outShape.size();
        res.error = oss.str();
        return res;
    }

    const int64_t d1 = outShape[1];
    const int64_t d2 = outShape[2];
    const float confTh = impl_->confThreshold;

    std::vector<Detection> candidates;
    candidates.reserve(64);

    auto mapBox = [&](float cx, float cy, float w, float h) -> cv::Rect {
        const float x1 = (cx - 0.5f * w - static_cast<float>(lb.padX)) / lb.scale;
        const float y1 = (cy - 0.5f * h - static_cast<float>(lb.padY)) / lb.scale;
        const float x2 = (cx + 0.5f * w - static_cast<float>(lb.padX)) / lb.scale;
        const float y2 = (cy + 0.5f * h - static_cast<float>(lb.padY)) / lb.scale;

        const int ix1 = std::clamp(static_cast<int>(std::round(x1)), 0, src3.cols - 1);
        const int iy1 = std::clamp(static_cast<int>(std::round(y1)), 0, src3.rows - 1);
        const int ix2 = std::clamp(static_cast<int>(std::round(x2)), 0, src3.cols - 1);
        const int iy2 = std::clamp(static_cast<int>(std::round(y2)), 0, src3.rows - 1);
        return cv::Rect(ix1, iy1, std::max(0, ix2 - ix1), std::max(0, iy2 - iy1));
    };

    auto labelFor = [&](int cid) -> std::string {
        if (cid >= 0 && static_cast<size_t>(cid) < impl_->classNames.size()) {
            return impl_->classNames[static_cast<size_t>(cid)];
        }
        return "class_" + std::to_string(cid);
    };

    if (d1 < d2) {
        // YOLOv8 / YOLO11: [1, 4 + numClasses, numAnchors]
        const int numClasses = static_cast<int>(d1 - 4);
        const int numAnchors = static_cast<int>(d2);
        if (numClasses <= 0) {
            res.error = "输出类别数为 0";
            return res;
        }
        for (int a = 0; a < numAnchors; ++a) {
            int bestClass = -1;
            float bestScore = confTh;
            for (int c = 0; c < numClasses; ++c) {
                const float score = data[static_cast<size_t>(4 + c) * numAnchors + a];
                if (score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }
            if (bestClass < 0) continue;

            const float cx = data[0 * numAnchors + a];
            const float cy = data[1 * numAnchors + a];
            const float w  = data[2 * numAnchors + a];
            const float h  = data[3 * numAnchors + a];
            cv::Rect box = mapBox(cx, cy, w, h);
            if (box.width < 2 || box.height < 2) continue;

            Detection det;
            det.classId = bestClass;
            det.className = labelFor(bestClass);
            det.confidence = bestScore;
            det.box = box;
            candidates.push_back(std::move(det));
        }
    } else {
        // YOLOv5: [1, numAnchors, 5 + numClasses]
        const int numAnchors = static_cast<int>(d1);
        const int stride     = static_cast<int>(d2);
        const int numClasses = stride - 5;
        if (numClasses <= 0) {
            res.error = "输出类别数为 0";
            return res;
        }
        for (int a = 0; a < numAnchors; ++a) {
            const float* row = data + static_cast<size_t>(a) * stride;
            const float objConf = row[4];
            if (objConf < confTh) continue;

            int bestClass = -1;
            float bestClsScore = 0.0f;
            for (int c = 0; c < numClasses; ++c) {
                if (row[5 + c] > bestClsScore) {
                    bestClsScore = row[5 + c];
                    bestClass = c;
                }
            }
            const float score = objConf * bestClsScore;
            if (score < confTh || bestClass < 0) continue;

            cv::Rect box = mapBox(row[0], row[1], row[2], row[3]);
            if (box.width < 2 || box.height < 2) continue;

            Detection det;
            det.classId = bestClass;
            det.className = labelFor(bestClass);
            det.confidence = score;
            det.box = box;
            candidates.push_back(std::move(det));
        }
    }

    res.detections = applyNms(candidates, impl_->nmsThreshold);
    const auto tEnd = std::chrono::steady_clock::now();

    res.ok          = true;
    res.letterboxMs = std::chrono::duration<double, std::milli>(tAfterLb - tStart).count();
    res.inferMs     = std::chrono::duration<double, std::milli>(tAfterInfer - tAfterLb).count();
    res.postprocMs  = std::chrono::duration<double, std::milli>(tEnd - tAfterInfer).count();
    res.totalMs     = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
    return res;
}

cv::Mat YoloDetector::drawDetections(const cv::Mat& bgr,
                                     const std::vector<Detection>& detections,
                                     double totalMs,
                                     bool showStatusBanner)
{
    if (bgr.empty()) return {};

    // 对低分辨率工业图像（如 NEU-DET 200x200）在可视化副本上等比放大，确保标签清晰不遮挡目标
    float visScale = 1.0f;
    cv::Mat vis;
    const int minSide = std::min(bgr.cols, bgr.rows);
    if (minSide > 0 && minSide < 520) {
        visScale = 600.0f / static_cast<float>(minSide);
        cv::resize(bgr, vis,
                   cv::Size(static_cast<int>(std::round(bgr.cols * visScale)),
                            static_cast<int>(std::round(bgr.rows * visScale))),
                   0, 0, cv::INTER_CUBIC);
    } else {
        vis = bgr.clone();
    }

    for (const auto& det : detections) {
        const cv::Scalar col = colorForClass(det.classId);
        const cv::Rect sbox(
            static_cast<int>(std::round(det.box.x * visScale)),
            static_cast<int>(std::round(det.box.y * visScale)),
            static_cast<int>(std::round(det.box.width * visScale)),
            static_cast<int>(std::round(det.box.height * visScale)));
        cv::rectangle(vis, sbox, col, 2, cv::LINE_AA);

        std::ostringstream oss;
        oss.setf(std::ios::fixed);
        oss.precision(2);
        oss << det.className << " " << det.confidence;
        const std::string label = oss.str();

        int baseline = 0;
        const cv::Size textSz = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);
        int top = sbox.y;
        if (top - textSz.height - 8 < 42) {
            // 框靠近顶部时将标签画在框内顶部，避免与顶部状态栏重叠
            top = std::min(vis.rows - 4, sbox.y + textSz.height + 10);
        }
        const int left = std::clamp(sbox.x, 0, std::max(0, vis.cols - textSz.width - 10));
        cv::rectangle(vis,
                      cv::Point(left, top - textSz.height - 6),
                      cv::Point(left + textSz.width + 8, top),
                      col, cv::FILLED);
        cv::putText(vis, label,
                    cv::Point(left + 4, top - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }

    if (showStatusBanner) {
        const bool isNg = !detections.empty();
        const cv::Scalar badgeCol = isNg ? cv::Scalar(48, 59, 232) : cv::Scalar(68, 178, 46);
        std::ostringstream banner;
        banner.setf(std::ios::fixed);
        banner.precision(1);
        banner << (isNg ? "NG" : "OK")
               << " | Defects: " << detections.size();
        if (totalMs > 0.0) {
            banner << " | " << totalMs << " ms";
        }
        const std::string text = banner.str();
        int baseline = 0;
        const cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.58, 2, &baseline);
        cv::rectangle(vis, cv::Point(10, 10), cv::Point(22 + sz.width, 20 + sz.height), badgeCol, cv::FILLED);
        cv::putText(vis, text, cv::Point(16, 15 + sz.height),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    }

    return vis;
}

} // namespace vision
