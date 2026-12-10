// preprocessor.h —— 传统 OpenCV 工业视觉预处理管线
//
// 纯算法库接口，不依赖 Qt：
//   调用方传入原始 BGR 图像和 PreprocessConfig，返回预处理后的 BGR 图像及各阶段耗时。
//   典型工业场景：
//     1. 去噪（高斯滤波 / 双边滤波保边去噪）
//     2. 光照均衡（Lab 空间 L 通道 CLAHE，抑制金属反光/光照不均）
//     3. 细节锐化（Unsharp Mask，增强划痕/裂纹/毛刺边缘）
//     4. 可选：边缘增强叠加（仅作视觉辅助）
#pragma once

#include <opencv2/core.hpp>

#include <string>

namespace vision {

enum class DenoiseMode
{
    None = 0,
    Gaussian = 1,
    Bilateral = 2,
};

struct PreprocessConfig
{
    DenoiseMode denoiseMode    = DenoiseMode::Gaussian;
    int         gaussianKsize  = 3;      // 奇数 >= 3
    int         bilateralD     = 5;      // 双边滤波邻域直径
    double      bilateralSigma = 35.0;   // 双边滤波颜色/空间 sigma

    bool        enableClahe    = true;   // Lab 空间 L 通道 CLAHE 光照均衡
    double      claheClipLimit = 2.0;
    int         claheTileSize  = 8;

    bool        enableSharpen  = false;  // Unsharp Mask 锐化，增强微小裂纹/划痕
    double      sharpenAmount  = 0.6;    // 锐化强度 [0.1, 2.0]
};

struct PreprocessResult
{
    cv::Mat     output;                  // 预处理后的 CV_8UC3 (BGR) 图像
    double      elapsedMs = 0.0;         // 预处理总耗时 (ms)
    std::string summary;                 // 启用的算子摘要，用于日志/UI 展示
};

class Preprocessor
{
public:
    explicit Preprocessor(PreprocessConfig cfg = PreprocessConfig());

    void setConfig(const PreprocessConfig& cfg) { cfg_ = cfg; }
    const PreprocessConfig& config() const { return cfg_; }

    // 对输入图像执行传统 OpenCV 预处理；非 8UC3 会自动转为 BGR 8UC3。
    PreprocessResult process(const cv::Mat& src) const;

private:
    PreprocessConfig cfg_;
};

} // namespace vision
