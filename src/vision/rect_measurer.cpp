// rect_measurer.cpp —— 测量算法的实现。这个文件不做任何 I/O：不读文件、不存文件、
// 也不往终端写一个字符 —— 路径和输出位置是调用方的知识，不是测量算法的知识。
#include "vision/rect_measurer.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <vector>

namespace vision {

namespace {

// 形状闸门：卡片的已知长宽比是 1.586，细长条（阴影、桌缝）直接被踢掉。
// 透视会把长宽比拉开，所以上限放到 2.60。
const double kMinAspect = 1.15;
const double kMaxAspect = 2.60;

// 测出来的长宽比和卡片差多少就认为"相机没摆正"
const double kRatioWarnFrac = 0.03;

struct SegResult
{
    cv::RotatedRect rr;      // 长边一定是 rr.size.width
    cv::Mat         vis;     // 带红框的可视化图
    bool            ok = false;
    std::string     notes;
};

// 轮廓的外接框碰到画幅任何一边 = 它被画幅裁掉了（或者它本来就是画幅/边上的暗带）。
// 这种轮廓永远不能拿来量尺寸：缺的那一段轮廓只能靠猜。
bool touchesBorder(const std::vector<cv::Point>& c, int cols, int rows)
{
    const cv::Rect bb = cv::boundingRect(c);
    return bb.x <= 0 || bb.y <= 0 || bb.x + bb.width >= cols || bb.y + bb.height >= rows;
}

// 二值化：segmentRect / segmentQuad 共用。返回前景占比（%）
double binarize(const cv::Mat& src, cv::Mat& bin, const MeasureOptions& opt)
{
    cv::Mat gray, blur;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);

    int tflag = opt.invert ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;

    if (opt.segMode == 0)
    {
        cv::adaptiveThreshold(blur, bin, 255, cv::ADAPTIVE_THRESH_MEAN_C, tflag, 31, 5);
    }
    else if (opt.segMode == 1)
    {
        cv::Mat blackhat, tophat, combine;
        cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(15, 15));
        cv::morphologyEx(gray, blackhat, cv::MORPH_BLACKHAT, k);
        cv::morphologyEx(gray, tophat, cv::MORPH_TOPHAT, k);
        cv::add(blackhat, tophat, combine);
        cv::threshold(combine, bin, 10, 255, cv::THRESH_BINARY);
    }
    else
    {
        // Otsu：阈值由直方图自动决定，能适应亮度变化
        cv::threshold(blur, bin, 0, 255, tflag | cv::THRESH_OTSU);
    }

    return 100.0 * cv::countNonZero(bin) / (double)src.total();
}

// inv = true  : 暗目标 / 亮背景（蓝卡放白纸上）
// inv = false : 亮目标 / 暗背景
bool segmentRect(const cv::Mat& src, const MeasureOptions& opt, SegResult& out)
{
    cv::Mat bin;
    const double total = (double)src.total();
    const double fgPct = binarize(src, bin, opt);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    double bestArea = 0;
    cv::RotatedRect bestRR;
    bool found = false;
    int  borderSkipped = 0;

    for (const auto& c : contours)
    {
        double area = cv::contourArea(c);
        if (area < opt.minAreaRatio * total) continue;   // 太小：噪声
        if (area > opt.maxAreaRatio * total) continue;   // 太大：这是背景 / 画面边框

        // 贴边轮廓：要么是画幅自己（压暗的上/下带、整块背景），要么是被画幅裁掉的
        // 目标。两者都不可测 —— 真实轮廓不在画面里，从它算出的长宽比和毫米数全是假的。
        // 面积闸门拦不住这条：一条 bbox 0,0,640x283 的暗带只占 28 %，比卡片还"合理"。
        if (touchesBorder(c, src.cols, src.rows)) { ++borderSkipped; continue; }

        // 形状闸门：卡片的已知长宽比是 1.586，细长条（阴影、桌缝）直接被踢掉
        cv::RotatedRect cand = cv::minAreaRect(c);
        double cw = std::max(cand.size.width, cand.size.height);
        double ch = std::min(cand.size.width, cand.size.height);
        if (ch <= 1.0) continue;
        double cratio = cw / ch;
        if (cratio < kMinAspect || cratio > kMaxAspect) continue;

        if (area > bestArea)
        {
            bestArea = area;
            bestRR = cand;
            found = true;
        }
    }

    std::ostringstream os;
    os << "[seg] mode=" << opt.segMode << "  fg=" << std::fixed << std::setprecision(1)
       << fgPct << "%  contours=" << contours.size();
    if (found)
        os << "  accepted area=" << std::setprecision(0) << bestArea
           << " (" << std::setprecision(1) << 100.0 * bestArea / total << "% of frame)";
    os << "\n";
    if (borderSkipped > 0)
        os << "[seg] " << borderSkipped
           << " contour(s) ignored: they touch the frame edge (clipped part / background)\n";

    if (!found)
    {
        if (borderSkipped > 0)
            os << "[hint] the only big contours touch the frame edge: the part is clipped by\n"
                  "       the picture, so its outline (and every size derived from it) is fake.\n"
                  "       Fit the whole part inside the frame and re-shoot.\n";
        else if (fgPct > 60.0)
            os << "[hint] foreground covers " << std::setprecision(0) << fgPct
               << "% -> polarity looks INVERTED. try --bright-target\n";
        else
            os << "[hint] nothing big enough: move the card fully inside the frame\n";
        out.notes = os.str();
        return false;
    }

    // 画框必须用"原始"的 RotatedRect：直接交换 size.width/height 会让
    // points() 画出一个旋转 90° 的框（长宽对调，角度没跟着转）。
    cv::RotatedRect drawRR  = bestRR;
    double longPx  = std::max(bestRR.size.width, bestRR.size.height);
    double shortPx = std::min(bestRR.size.width, bestRR.size.height);

    out.rr = bestRR;
    out.rr.size.width  = (float)longPx;    // 只影响报告，不影响画框
    out.rr.size.height = (float)shortPx;

    if (opt.wantVis)                       // 唯一一次整图分配，按需才做
    {
        out.vis = src.clone();
        if (out.vis.channels() == 1) cv::cvtColor(out.vis, out.vis, cv::COLOR_GRAY2BGR);

        cv::Point2f p[4];
        drawRR.points(p);
        for (int i = 0; i < 4; ++i)
            cv::line(out.vis, p[i], p[(i + 1) % 4], cv::Scalar(0, 0, 255), 2);
        cv::putText(out.vis,
                    cv::format("long %.1f  short %.1f", longPx, shortPx),
                    cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
    }

    out.ok = true;

    double gotRatio = out.rr.size.width / out.rr.size.height;
    if (std::fabs(gotRatio - opt.expectRatio) / opt.expectRatio > kRatioWarnFrac)
    {
        os << "[geom] bbox ratio " << std::fixed << std::setprecision(3) << gotRatio
           << " vs card " << opt.expectRatio << "  = "
           << std::showpos << (gotRatio - opt.expectRatio) / opt.expectRatio * 100.0
           << std::noshowpos << " %\n"
              "       -> camera is NOT perpendicular to the card: the short edge is\n"
              "          foreshortened. Re-shoot from straight above, or the short\n"
              "          edge measurement is meaningless.\n";
    }

    out.notes = os.str();
    return true;
}

// 四个角点排序。atan2 只保证"绕质心一圈"的先后（图像坐标下方向固定），
// 起点是任意的；再把 x+y 最小的点（最靠左上）转到首位。
void orderQuad(std::vector<cv::Point>& q)
{
    cv::Point2f c(0.f, 0.f);
    for (const auto& p : q) c += cv::Point2f(p);
    c *= 1.0f / (float)q.size();

    std::sort(q.begin(), q.end(), [&](const cv::Point& a, const cv::Point& b) {
        return std::atan2(a.y - c.y, a.x - c.x) < std::atan2(b.y - c.y, b.x - c.x);
    });

    auto it = std::min_element(q.begin(), q.end(),
                               [](const cv::Point& a, const cv::Point& b) {
                                   return (a.x + a.y) < (b.x + b.y);
                               });
    std::rotate(q.begin(), it, q.end());
}

// 多边形逼近取真实四角。没有 SVD 拟合，四角误差在 1 px 量级，
// 但足够让单应把"透视压缩"从测量误差里去掉。
bool segmentQuad(const cv::Mat& src, const MeasureOptions& opt, QuadResult& out)
{
    cv::Mat bin;
    const double total = (double)src.total();
    const double fgPct = binarize(src, bin, opt);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    double bestArea = 0;
    std::vector<cv::Point> best;
    int borderSkipped = 0;

    for (const auto& c : contours)
    {
        double area = cv::contourArea(c);
        if (area < opt.minAreaRatio * total) continue;   // 太小：噪声
        if (area > opt.maxAreaRatio * total) continue;   // 太大：这是背景 / 画面边框
        if (touchesBorder(c, src.cols, src.rows)) { ++borderSkipped; continue; }  // 被画幅裁掉

        std::vector<cv::Point> approx;
        double peri = cv::arcLength(c, true);
        cv::approxPolyDP(c, approx, 0.02 * peri, true);
        if (approx.size() != 4) continue;            // 不是四边形，跳过
        if (!cv::isContourConvex(approx)) continue;  // 凹的说明分割溢出了

        orderQuad(approx);

        // 透视会把长宽比从 1.586 拉开，闸门放宽到和 minAreaRect 那条一致
        double w = (cv::norm(approx[1] - approx[0]) + cv::norm(approx[2] - approx[3])) * 0.5;
        double h = (cv::norm(approx[2] - approx[1]) + cv::norm(approx[3] - approx[0])) * 0.5;
        if (std::min(w, h) <= 1.0) continue;
        double qr = std::max(w, h) / std::min(w, h);
        if (qr < kMinAspect || qr > kMaxAspect) continue;

        if (area > bestArea) { bestArea = area; best = approx; }
    }

    std::ostringstream os;
    os << "[quad] mode=" << opt.segMode << "  fg=" << std::fixed << std::setprecision(1)
       << fgPct << "%  contours=" << contours.size();
    if (best.empty())
    {
        if (borderSkipped > 0)
            os << "\n[quad] " << borderSkipped << " contour(s) ignored: they touch the frame edge\n"
                  "[hint] every candidate is either clipped by the picture (its outline is\n"
                  "       incomplete) or not a convex 4-point shape: fit the whole card inside\n"
                  "       the frame, and raise the contrast (gate: area 1%~60%, aspect 1.15~2.60)\n";
        else
            os << "\n[hint] no 4-point contour: keep the whole card inside the frame,\n"
                  "       or raise the contrast (the gate is area 1%~60%, aspect 1.15~2.60)\n";
        out.notes = os.str();
        return false;
    }
    os << "  area=" << std::setprecision(0) << bestArea << " ("
       << std::setprecision(1) << 100.0 * bestArea / total << "% of frame)\n";
    if (borderSkipped > 0)
        os << "[quad] " << borderSkipped
           << " contour(s) ignored: they touch the frame edge (clipped part / background)\n";

    for (int i = 0; i < 4; ++i) out.pt[i] = cv::Point2f(best[i]);

    if (opt.wantVis)
    {
        out.vis = src.clone();
        if (out.vis.channels() == 1) cv::cvtColor(out.vis, out.vis, cv::COLOR_GRAY2BGR);
        std::vector<cv::Point> poly(best.begin(), best.end());
        cv::polylines(out.vis, poly, true, cv::Scalar(0, 255, 0), 2);
        const char* name[4] = { "TL", "TR", "BR", "BL" };
        for (int i = 0; i < 4; ++i)
        {
            cv::circle(out.vis, best[i], 5, cv::Scalar(0, 0, 255), -1);
            cv::putText(out.vis, name[i], best[i] + cv::Point(8, -8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2);
        }
    }

    out.ok = true;
    out.notes = os.str();
    return true;
}

} // namespace

RectMeasurer::RectMeasurer(MeasureOptions opt) : opt_(opt) {}

bool RectMeasurer::calibrate(const cv::Mat& reference, double longMm, double shortMm)
{
    RectResult r;
    if (!measure(reference, r)) return false;
    return calibrate(r, longMm, shortMm);
}

bool RectMeasurer::calibrate(const RectResult& reference, double longMm, double shortMm)
{
    if (!reference.ok || longMm <= 0.0 || shortMm <= 0.0 ||
        reference.longPx <= 0.0 || reference.shortPx <= 0.0)
    {
        scaleMmPerPx_ = 0.0;
        return false;
    }
    scaleMmPerPx_ = longMm / reference.longPx;   // 只按长边，短边不许参与定标
    return true;
}

// 沿法向在 q 附近 ±R 采样灰度，找 50% 灰阶跨越的亚像素位置。
// 阈值化轮廓总落在过渡带外侧，这一步把它拉回过渡带中点（约 0.5 px）。
static bool subpixCross(const cv::Mat& g8, cv::Point2f q, cv::Point2f n,
                        double R, cv::Point2f& out)
{
    const int N = (int)(2.0 * R) + 1;
    std::vector<double> t(N), v(N);
    for (int i = 0; i < N; ++i)
    {
        t[i] = -R + (double)i;
        const cv::Point2f p(q.x + n.x * (float)t[i], q.y + n.y * (float)t[i]);
        const int x0 = (int)std::floor(p.x), y0 = (int)std::floor(p.y);
        if (x0 < 0 || y0 < 0 || x0 + 1 >= g8.cols || y0 + 1 >= g8.rows) return false;
        const float fx = p.x - x0, fy = p.y - y0;
        const uchar* r0 = g8.ptr<uchar>(y0);
        const uchar* r1 = g8.ptr<uchar>(y0 + 1);
        v[i] = (1 - fx) * (1 - fy) * r0[x0] + fx * (1 - fy) * r0[x0 + 1]
             + (1 - fx) * fy * r1[x0] + fx * fy * r1[x0 + 1];
    }

    std::vector<double> head(v.begin(), v.begin() + 6);
    std::vector<double> tail(v.end() - 6, v.end());
    std::sort(head.begin(), head.end());
    std::sort(tail.begin(), tail.end());
    const double dark  = std::min(head[head.size() / 2], tail[tail.size() / 2]);
    const double light = std::max(head[head.size() / 2], tail[tail.size() / 2]);
    if (light - dark < 25.0) return false;

    const double half = 0.5 * (dark + light);
    for (int i = 0; i + 1 < N; ++i)
    {
        const double a = v[i] - half, b = v[i + 1] - half;
        if (a * b < 0.0)
        {
            const double f  = a / (a - b);
            const double ts = t[i] + f * (t[i + 1] - t[i]);
            out = cv::Point2f(q.x + n.x * (float)ts, q.y + n.y * (float)ts);
            return true;
        }
    }
    return false;
}

static bool lineCross(const cv::Vec4f& a, const cv::Vec4f& b, cv::Point2f& out)
{
    const double det = a[0] * (-b[1]) - (-b[0]) * a[1];
    if (std::fabs(det) < 1e-9) return false;
    const double rx = b[2] - a[2], ry = b[3] - a[3];
    const double tt = (rx * (-b[1]) - (-b[0]) * ry) / det;
    out.x = (float)(a[2] + tt * a[0]);
    out.y = (float)(a[3] + tt * a[1]);
    return true;
}

// 四条边各取若干法向剖面定位亚像素边缘点，拟合直线后相邻求交
static bool subpixQuad(const cv::Mat& g8, const cv::Point2f in[4], double R,
                       std::vector<cv::Point2f>& out)
{
    cv::Point2f c(0.f, 0.f);
    for (int i = 0; i < 4; ++i) c += in[i];
    c *= 0.25f;

    cv::Vec4f lines[4];
    for (int k = 0; k < 4; ++k)
    {
        const cv::Point2f p0 = in[k], p1 = in[(k + 1) % 4];
        cv::Point2f d = p1 - p0;
        const double L = cv::norm(d);
        if (L < 8.0) return false;
        d *= (float)(1.0 / L);

        cv::Point2f nrm(d.y, -d.x);
        if ((p0 + (p1 - p0) * 0.5f - c).dot(nrm) < 0.f) nrm = -nrm;

        std::vector<cv::Point2f> pts;
        pts.reserve(21);
        for (int s = 0; s < 21; ++s)
        {
            const double u = 0.15 + 0.70 * (double)s / 20.0;
            cv::Point2f e;
            if (subpixCross(g8, p0 + (p1 - p0) * (float)u, nrm, R, e)) pts.push_back(e);
        }
        if (pts.size() < 8) return false;
        cv::fitLine(pts, lines[k], cv::DIST_L2, 0, 0.01, 0.01);
    }

    out.assign(4, cv::Point2f());
    for (int k = 0; k < 4; ++k)
        if (!lineCross(lines[(k + 3) % 4], lines[k], out[k])) return false;
    return true;
}

bool RectMeasurer::measure(const cv::Mat& src, RectResult& out) const
{
    out = RectResult();
    if (src.empty()) return false;

    SegResult seg;
    const bool ok = segmentRect(src, opt_, seg);
    out.notes = seg.notes;           // 成功失败都有：诊断信息是测量的一部分
    if (!ok) return false;

    out.ok      = true;
    out.rr      = seg.rr;
    out.longPx  = seg.rr.size.width;
    out.shortPx = seg.rr.size.height;
    out.ratio   = out.longPx / out.shortPx;
    out.vis     = seg.vis;

    // ---- 亚像素边缘：把阈值轮廓的外扩偏置消掉 ----
    // 源图上边缘过渡带只有 2~3 px，所以扫描半径取 4 px 就够。
    {
        cv::Mat g8;
        if (src.channels() == 3) cv::cvtColor(src, g8, cv::COLOR_BGR2GRAY);
        else                     g8 = src;
        cv::GaussianBlur(g8, g8, cv::Size(5, 5), 0);

        cv::Point2f p[4];
        seg.rr.points(p);

        std::vector<cv::Point2f> spq;
        if (subpixQuad(g8, p, 4.0, spq))
        {
            const double l1 = cv::norm(spq[1] - spq[0]);
            const double l2 = cv::norm(spq[2] - spq[3]);
            const double s1 = cv::norm(spq[3] - spq[0]);
            const double s2 = cv::norm(spq[2] - spq[1]);
            double nl = 0.5 * (l1 + l2), ns = 0.5 * (s1 + s2);
            if (nl < ns) std::swap(nl, ns);

            std::ostringstream os;
            os << cv::format("\n[subpix] raw=%.2f/%.2f px  refined=%.2f/%.2f px  "
                             "delta=%+.2f/%+.2f px",
                             out.longPx, out.shortPx, nl, ns,
                             nl - out.longPx, ns - out.shortPx);
            out.notes += os.str();

            out.longPx  = nl;
            out.shortPx = ns;
            out.ratio   = (ns > 0.0) ? nl / ns : 0.0;
        }
        else
        {
            out.notes += "\n[subpix] skipped (weak contrast or too few edge points)";
        }
    }

    if (scaleMmPerPx_ > 0.0)
    {
        out.scaleMmPerPx = scaleMmPerPx_;
        out.longMm       = out.longPx  * scaleMmPerPx_;
        out.shortMm      = out.shortPx * scaleMmPerPx_;
    }
    return true;
}

// 检测 → 排序 → 单应。rect = 正视图（kRectWidth × kRectHeight），
// H = 像素→像素的 3x3 矩阵。
//
// rotateSrc 由用户给（--card-portrait）：卡片竖着放时，检测到的"第一条边"其实是
// 卡片的短边，直接映射到 856 会把画面横向拉伸 1.586 倍。旋转一位源角点即可。
// 这件事不能自动判断：一个矩形转 90° 和它被斜着拍，外轮廓完全可能一模一样，
// 单靠四条边看不出区别（自检 --self-homography 的 extreme-yaw 就是这个例子）。
bool RectMeasurer::rectify(const cv::Mat& src, QuadResult& quad, cv::Mat& rectified, cv::Mat& H,
                           bool rotateSrc) const
{
    quad = QuadResult();
    if (!segmentQuad(src, opt_, quad)) return false;

    const int shift = rotateSrc ? 1 : 0;
    cv::Point2f src4[4];
    for (int i = 0; i < 4; ++i) src4[i] = quad.pt[(i + shift) % 4];

    cv::Point2f dst4[4] = { { 0, 0 },
                            { (float)kRectWidth, 0 },
                            { (float)kRectWidth, (float)kRectHeight },
                            { 0, (float)kRectHeight } };

    H = cv::getPerspectiveTransform(src4, dst4);
    cv::warpPerspective(src, rectified, H, cv::Size(kRectWidth, kRectHeight),
                        cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return true;
}

void RectMeasurer::report(const RectResult& r, std::ostream& os, const char* tag) const
{
    const double w = r.longPx;
    const double h = r.shortPx;
    const double scale = (r.scaleMmPerPx > 0.0) ? r.scaleMmPerPx : scaleMmPerPx_;

    os << std::fixed << std::setprecision(3);
    os << "[" << tag << "] long=" << w << " px  short=" << h << " px"
       << "  ratio=" << std::setprecision(4) << w / h << "\n";

    if (scale > 0.0)
    {
        os << std::setprecision(3)
           << "        scale=" << std::setprecision(6) << scale << " mm/px"
           << "  long=" << w * scale << " mm  short=" << h * scale << " mm\n";
    }
}

void RectMeasurer::report(const QuadResult& q, const cv::Mat& H, bool rotateSrc, std::ostream& os) const
{
    double e[4];                                    // top right bottom left
    for (int i = 0; i < 4; ++i) e[i] = cv::norm(q.pt[(i + 1) % 4] - q.pt[i]);

    const char* name[4] = { "TL", "TR", "BR", "BL" };
    os << std::fixed;
    os << "[quad] " << name[0] << " (" << std::setprecision(1) << q.pt[0].x
       << ", " << q.pt[0].y << ")  " << name[1] << " (" << q.pt[1].x
       << ", " << q.pt[1].y << ")  " << name[2] << " (" << q.pt[2].x
       << ", " << q.pt[2].y << ")  " << name[3] << " (" << q.pt[3].x
       << ", " << q.pt[3].y << ")\n";
    os << std::setprecision(2)
       << "[quad] edges  top=" << e[0] << "  right=" << e[1]
       << "  bottom=" << e[2] << "  left=" << e[3] << " px\n"
       << std::setprecision(1)
       << "[quad] opposite edges differ by " << std::fabs(e[0] - e[2]) / e[0] * 100.0
       << " % (top/bottom) and " << std::fabs(e[1] - e[3]) / e[1] * 100.0
       << " % (left/right)  (non-zero = perspective, removed by the homography)\n";

    if (rotateSrc)
        os << "[note] --card-portrait: source corners rotated one step so the long\n"
              "       physical edge lands on the 856 axis (result may be upside down)\n";
    else if (e[1] > e[0])
        os << "[hint] the 856-axis edge is the SHORTER one: either the card is just\n"
              "       tilted (the homography handles it) or it lies in portrait --\n"
              "       the outline alone cannot tell those apart, so if the rectified\n"
              "       image looks stretched, re-run with --card-portrait\n";

    os << "[H] source px -> rectified px\n";
    for (int r = 0; r < 3; ++r)
        os << cv::format("      [%10.5f %10.5f %10.5f]\n",
                         H.at<double>(r, 0), H.at<double>(r, 1), H.at<double>(r, 2));

    const double scale = kCardLongMm / kRectWidth;  // 目标尺寸是真实尺寸 ×10
    os << "[warp] " << kRectWidth << " x " << kRectHeight << " px  =  "
       << std::setprecision(2) << kCardLongMm << " x " << kCardShortMm
       << " mm  ->  " << std::setprecision(6) << scale
       << " mm/px  (constant everywhere, no calibration needed)\n";
}

void RectMeasurer::report(const std::vector<RectResult>& batch, std::ostream& os,
                          double scaleMmPerPx) const
{
    auto stat = [](const std::vector<double>& v, double& mean, double& sd) {
        mean = 0; for (double x : v) mean += x; mean /= v.size();
        double s2 = 0; for (double x : v) s2 += (x - mean) * (x - mean);
        sd = std::sqrt(s2 / v.size());
    };

    std::vector<double> wList, hList;
    for (const auto& r : batch) { wList.push_back(r.longPx); hList.push_back(r.shortPx); }

    double mw, sw, mh, sh;
    stat(wList, mw, sw);
    stat(hList, mh, sh);

    os << "\n[RECT BATCH SUMMARY]  valid = " << batch.size() << "\n";
    os << std::fixed << std::setprecision(3);
    os << "  long_px  mean = " << mw << "  std = " << sw
       << "  cv = " << (100.0 * sw / mw) << " %\n";
    os << "  short_px mean = " << mh << "  std = " << sh
       << "  cv = " << (100.0 * sh / mh) << " %\n";

    if (scaleMmPerPx > 0.0)
    {
        double predH = mh * scaleMmPerPx;
        double err   = (predH - kCardShortMm) / kCardShortMm * 100.0;
        os << "  scale = " << std::setprecision(6) << scaleMmPerPx << " mm/px\n";
        os << std::setprecision(3)
           << "  long_mm  = " << mw * scaleMmPerPx << "  +/- " << sw * scaleMmPerPx << "\n"
           << "  short_mm = " << mh * scaleMmPerPx << "  +/- " << sh * scaleMmPerPx
           << "   (truth " << kCardShortMm << ", err "
           << std::showpos << err << std::noshowpos << " %)\n";
    }

    if (sw < 1e-3 && sh < 1e-3)
        os << "\n[warn] std is ~0 -> every image produced the SAME rectangle.\n"
              "       That usually means the detector locked onto the image border.\n"
              "       Open batch_vis_*.png and check the red box.\n";
}

} // namespace vision
