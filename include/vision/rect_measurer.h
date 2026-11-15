// rect_measurer.h —— 像素当量标定 + 矩形工件尺寸测量（可复用的库接口）
//
// 这个头文件只描述"测量"这件事，不认识文件、不认识命令行、不写日志：
//   调用方给 cv::Mat，拿一个 RectResult 回去，想怎么排版、怎么保存都随它。
//
// 典型用法（单张测量，卡片尺寸已知）：
//     vision::RectMeasurer m;                       // 默认 Otsu + 暗目标
//     vision::RectResult   r;
//     if (m.measure(src, r)) {
//         m.report(r, std::cout, "SINGLE");         // 纯像素
//         vision::RectMeasurer cal;
//         cal.calibrate(r, vision::kCardLongMm, vision::kCardShortMm);
//         cal.report(r, std::cout, "SINGLE");       // 带 mm
//     }
#pragma once

#include <opencv2/core.hpp>

#include <ostream>
#include <string>
#include <vector>

namespace vision {

// 标准件（ISO/IEC 7810 ID-1 卡片）的物理尺寸。默认长宽比、单应校正的目标
// 坐标系都由它推出来。
constexpr double kCardLongMm  = 85.60;
constexpr double kCardShortMm = 53.98;
constexpr double kCardRatio   = kCardLongMm / kCardShortMm;   // 1.5858

// 校正后的目标坐标系：真实尺寸 × 10 -> 856 x 540 px（53.98 × 10 = 539.8 取整 540，
// 长宽比因此差 0.04 %，可以忽略）。校正后 1 px 恒等于 0.1 mm。
constexpr double kRectPxPerMm = 10.0;
constexpr int    kRectWidth   = static_cast<int>(kCardLongMm  * kRectPxPerMm + 0.5);  // 856
constexpr int    kRectHeight  = static_cast<int>(kCardShortMm * kRectPxPerMm + 0.5);  // 540

// 一次矩形测量的全部结果。像素量永远有；毫米量只有标定过之后才有。
struct RectResult
{
    bool            ok = false;
    cv::RotatedRect rr;                       // 像素坐标下的外接矩形（width = 长边）
    double          longPx  = 0, shortPx = 0;
    double          longMm  = 0, shortMm = 0;
    double          ratio   = 0;              // longPx / shortPx
    double          scaleMmPerPx = 0;         // 本次测量用的当量（未标定为 0）
    cv::Mat         vis;                      // 带红框的可视化图（wantVis=false 时为空）
    std::string     notes;                    // 分割/几何诊断文本，调用方决定打到哪
};

struct MeasureOptions
{
    int    segMode      = 3;                  // 0 = adaptive  1 = 黑帽+顶帽  3 = Otsu
    bool   invert       = true;               // true: 暗目标 / 亮背景
    double minAreaRatio = 0.01;               // 轮廓面积下限（占全图）
    double maxAreaRatio = 0.60;               // 轮廓面积上限（再大就是背景/边框）
    double expectRatio  = kCardRatio;         // 形状闸门 / 姿态告警用的长宽比
    // false = 不生成 vis（省掉唯一一次整图分配：640x480x3 ≈ 900 KB/张）。
    // 批量统计只关心数字时关掉它；要存 batch_vis_*.png 的那几张再打开。
    bool   wantVis      = true;
};

// 四点检测 → 排序 → 单应校正的结果。
struct QuadResult
{
    enum Corner { TL = 0, TR = 1, BR = 2, BL = 3 };
    cv::Point2f pt[4];                        // 左上 → 右上 → 右下 → 左下
    cv::Mat     vis;                          // 带四角编号的可视化图
    bool        ok = false;
    std::string notes;
};

class RectMeasurer
{
public:
    explicit RectMeasurer(MeasureOptions opt = MeasureOptions());

    void setOptions(const MeasureOptions& o) { opt_ = o; }
    const MeasureOptions& options() const { return opt_; }

    // 用已知尺寸的标准件标定当量：调用方给图、给真实毫米数。
    // 当量只由长边给出 —— 短边最容易被透视压短，拿它定标会把误差摊到每一次测量上；
    // shortMm 只参与入参校验。
    bool   calibrate(const cv::Mat& reference, double longMm, double shortMm);
    // 同一件事，但省掉一次分割：调用方已经测过标准件时用这个。
    bool   calibrate(const RectResult& reference, double longMm, double shortMm);
    double scaleMmPerPx() const { return scaleMmPerPx_; }

    // 纯测量：不读文件、不打印、不知道路径。标定过的话 mm 字段一起填好；
    // opt.wantVis = false 时 vis 留空（不 clone 整图）。
    bool measure(const cv::Mat& src, RectResult& out) const;

    // 四点单应：把卡片拉正到 kRectWidth × kRectHeight 的正视图，H = 像素→像素。
    bool rectify(const cv::Mat& src, QuadResult& quad, cv::Mat& rectified, cv::Mat& H,
                 bool rotateSrc = false) const;

    // 排版交给调用方决定：给个 ostream，别用 printf。tag 是行首标签（SINGLE / CALIB / ...）。
    // 库只负责"数字怎么写成字"，目的地由调用方给。
    void report(const RectResult& r, std::ostream& os, const char* tag = "RECT") const;

    // 四点单应那一路的报告：角点、边长、透视量、H、当量。
    void report(const QuadResult& q, const cv::Mat& H, bool rotateSrc, std::ostream& os) const;

    // 一批测量的重复性统计：mean / std / cv。给当量就把 mm 一起换算。
    void report(const std::vector<RectResult>& batch, std::ostream& os,
                double scaleMmPerPx = 0.0) const;

private:
    MeasureOptions opt_;
    double         scaleMmPerPx_ = 0.0;
};

} // namespace vision
