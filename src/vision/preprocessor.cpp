#include "vision/preprocessor.h"

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <sstream>
#include <vector>

namespace vision {

Preprocessor::Preprocessor(PreprocessConfig cfg)
    : cfg_(cfg)
{
}

PreprocessResult Preprocessor::process(const cv::Mat& src) const
{
    PreprocessResult res;
    if (src.empty()) {
        res.summary = "empty";
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();

    cv::Mat cur;
    if (src.type() == CV_8UC3) {
        cur = src.clone();
    } else if (src.type() == CV_8UC1) {
        cv::cvtColor(src, cur, cv::COLOR_GRAY2BGR);
    } else if (src.type() == CV_8UC4) {
        cv::cvtColor(src, cur, cv::COLOR_BGRA2BGR);
    } else {
        src.convertTo(cur, CV_8U);
        if (cur.channels() == 1) {
            cv::cvtColor(cur, cur, cv::COLOR_GRAY2BGR);
        }
    }

    std::ostringstream desc;
    bool first = true;
    auto appendStep = [&](const std::string& s) {
        if (!first) desc << " -> ";
        desc << s;
        first = false;
    };

    // 1. 去噪
    if (cfg_.denoiseMode == DenoiseMode::Gaussian) {
        int k = cfg_.gaussianKsize;
        if (k < 3) k = 3;
        if ((k % 2) == 0) ++k;
        cv::Mat blurred;
        cv::GaussianBlur(cur, blurred, cv::Size(k, k), 0.0);
        cur = std::move(blurred);
        appendStep("Gaussian(" + std::to_string(k) + "x" + std::to_string(k) + ")");
    } else if (cfg_.denoiseMode == DenoiseMode::Bilateral) {
        cv::Mat filtered;
        cv::bilateralFilter(cur, filtered, cfg_.bilateralD, cfg_.bilateralSigma, cfg_.bilateralSigma);
        cur = std::move(filtered);
        appendStep("Bilateral(d=" + std::to_string(cfg_.bilateralD) + ")");
    }

    // 2. 光照均衡：Lab 颜色空间仅对 L（亮度）通道做 CLAHE，避免色偏
    if (cfg_.enableClahe) {
        cv::Mat lab;
        cv::cvtColor(cur, lab, cv::COLOR_BGR2Lab);
        std::vector<cv::Mat> channels;
        cv::split(lab, channels);

        const int tile = cfg_.claheTileSize < 2 ? 8 : cfg_.claheTileSize;
        const double clip = cfg_.claheClipLimit <= 0.0 ? 2.0 : cfg_.claheClipLimit;
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(clip, cv::Size(tile, tile));
        clahe->apply(channels[0], channels[0]);

        cv::merge(channels, lab);
        cv::cvtColor(lab, cur, cv::COLOR_Lab2BGR);
        appendStep("CLAHE(Lab-L)");
    }

    // 3. Unsharp Mask 锐化：增强细微划痕与边缘对比度
    if (cfg_.enableSharpen && cfg_.sharpenAmount > 0.0) {
        cv::Mat blur;
        cv::GaussianBlur(cur, blur, cv::Size(0, 0), 1.5);
        cv::Mat sharp;
        cv::addWeighted(cur, 1.0 + cfg_.sharpenAmount, blur, -cfg_.sharpenAmount, 0.0, sharp);
        cur = std::move(sharp);
        appendStep("UnsharpMask");
    }

    if (first) {
        desc << "PassThrough";
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.output = std::move(cur);
    res.elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.summary = desc.str();
    return res;
}

} // namespace vision
