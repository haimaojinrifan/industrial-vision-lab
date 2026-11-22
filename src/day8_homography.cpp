// day8_homography.cpp —— 四点单应校正：把倾斜拍摄的平面工件映射回正面视图
//
// 用法:
//   day8_homography.exe <img 或 目录> [--canvas 1400x900] [--offset 300]
//
// 原理:
//   卡片真实尺寸 85.60 x 53.98 mm，放大 10 倍当作目标坐标系 -> 856 x 540 单位，
//   于是校正后 1 单位 = 0.1 mm，当量是常数。
//   注意：不能把目标画布就设成 856x540，那样会把卡片以外的物体全部裁掉。
//   这里把卡片映射到画布内的一块区域（默认从 (300,200) 开始），四周留出余量，
//   同一平面上比卡片大的物体也能被量到。
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <map>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

static double       CARD_W_MM = 85.60;                   // 基准物的真实宽度（可用 --ref 覆盖）
static double       CARD_H_MM = 53.98;
static const double UNITS_PER_MM = 10.0;                 // 1 unit = 0.1 mm
static int          CARD_W_U = (int)std::lround(CARD_W_MM * UNITS_PER_MM);  // 856
static int          CARD_H_U = (int)std::lround(CARD_H_MM * UNITS_PER_MM);  // 540

// ---------------------------------------------------------------------------
// 找到卡片轮廓 -> 多边形逼近成 4 个角
// ---------------------------------------------------------------------------
static bool refineQuad(const std::vector<cv::Point>& contour, const std::vector<cv::Point>& approx, std::vector<cv::Point2f>& quad);

static bool detectQuad(const cv::Mat& src, std::vector<cv::Point2f>& quad)
{
    // 优先按颜色找卡片：蓝卡有饱和度，参照物（黑纸/黑屏/白卡）没有。
    // 这样场景里同时有卡片和参照物时，不会认错对象。
    {
        cv::Mat hsv, mask;
        cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
        std::vector<cv::Mat> ch;
        cv::split(hsv, ch);
        cv::threshold(ch[1], mask, 60, 255, cv::THRESH_BINARY);

        cv::Mat kk = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kk);

        std::vector<std::vector<cv::Point>> cs;
        cv::findContours(mask, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

        const double tt = (double)src.total();
        double ba = 0;
        std::vector<cv::Point> bc;
        for (const auto& c : cs)
        {
            double a = cv::contourArea(c);
            if (a < 0.02 * tt || a > 0.60 * tt) continue;
            if (a > ba) { ba = a; bc = c; }
        }

        if (!bc.empty())
        {
            cv::RotatedRect rr = cv::minAreaRect(bc);
            double w = std::max(rr.size.width, rr.size.height);
            double h = std::min(rr.size.width, rr.size.height);
            double aspect = (h > 1.0) ? w / h : 0.0;

            // 长宽比必须像卡片，否则说明这块颜色不是卡
            if (aspect > 1.15 && aspect < 2.20)
            {
                cv::Point2f p[4];
                rr.points(p);
                std::vector<cv::Point> q4;
                for (int i = 0; i < 4; ++i)
                    q4.emplace_back((int)std::lround(p[i].x), (int)std::lround(p[i].y));

                if (refineQuad(bc, q4, quad)) return true;
            }
        }
    }
    cv::Mat gray, edges;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(5, 5), 0);
    cv::Canny(gray, edges, 40, 110);

    cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::dilate(edges, edges, k);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);

    const double total = (double)src.total();
    double bestScore = 0;
    std::vector<cv::Point> best;
    std::vector<cv::Point> bestC;

    for (const auto& c : contours)
    {
        double area = cv::contourArea(c);
        if (area < 0.02 * total || area > 0.60 * total) continue;

        double peri = cv::arcLength(c, true);
        std::vector<cv::Point> approx;
        cv::approxPolyDP(c, approx, 0.03 * peri, true);
        if (approx.size() != 4 || !cv::isContourConvex(approx)) continue;

        cv::Rect br = cv::boundingRect(approx);
        double rect = area / std::max(1.0, (double)br.width * br.height);
        if (rect < 0.60) continue;

        // 场景里可能同时有卡片和参照物，靠"长宽比最接近 1.586"来认卡片。
        // 参照物若是 100x50（2.0）会被自动排除。
        double e0 = std::hypot(approx[1].x - approx[0].x, approx[1].y - approx[0].y);
        double e1 = std::hypot(approx[2].x - approx[1].x, approx[2].y - approx[1].y);
        double e2 = std::hypot(approx[3].x - approx[2].x, approx[3].y - approx[2].y);
        double e3 = std::hypot(approx[0].x - approx[3].x, approx[0].y - approx[3].y);
        double longSide  = 0.5 * (std::max(e0, e2) + std::max(e1, e3));
        double shortSide = 0.5 * (std::min(e0, e2) + std::min(e1, e3));
        if (shortSide < 1.0) continue;
        double aspect = longSide / shortSide;
        if (aspect < 1.0) aspect = 1.0 / aspect;

        double aspectPenalty = 1.0 + 4.0 * std::fabs(std::log(aspect / (CARD_W_MM / CARD_H_MM)));

        double score = area * rect / aspectPenalty;
        if (score > bestScore) { bestScore = score; best = approx; bestC = c; }
    }

    if (best.empty()) return false;

    // 先试亚像素（四边拟合求交）；点不够或退化就退回像素级四点
    if (refineQuad(bestC, best, quad)) return true;

    quad.clear();
    for (auto& p : best) quad.emplace_back((float)p.x, (float)p.y);
    return true;
}
// 两条直线求交，直线用 fitLine 的 (vx, vy, x0, y0) 表示
static bool intersectLines(const cv::Vec4f& a, const cv::Vec4f& b, cv::Point2f& out)
{
    double ax = a[0], ay = a[1], ax0 = a[2], ay0 = a[3];
    double bx = b[0], by = b[1], bx0 = b[2], by0 = b[3];

    double det = ax * (-by) - (-bx) * ay;
    if (std::fabs(det) < 1e-9) return false;

    double rx = bx0 - ax0, ry = by0 - ay0;
    double tt = (rx * (-by) - (-bx) * ry) / det;

    out.x = (float)(ax0 + tt * ax);
    out.y = (float)(ay0 + tt * ay);
    return true;
}

// 四条边各自拟合直线再求交 —— 这是把角点精度做到亚像素的关键
static bool refineQuad(const std::vector<cv::Point>& contour,
                       const std::vector<cv::Point>& approx,
                       std::vector<cv::Point2f>& quad)
{
    cv::Vec4f lines[4];
    int nline = 0;

    for (int i = 0; i < 4; ++i)
    {
        cv::Point2f a((float)approx[i].x, (float)approx[i].y);
        cv::Point2f b((float)approx[(i + 1) % 4].x, (float)approx[(i + 1) % 4].y);
        cv::Point2f d(b - a);
        double len = std::hypot(d.x, d.y);
        if (len < 1e-6) return false;
        d.x /= (float)len; d.y /= (float)len;

        std::vector<cv::Point2f> pts;
        pts.reserve(contour.size());

        for (const auto& p : contour)
        {
            cv::Point2f v((float)p.x - a.x, (float)p.y - a.y);
            double t = v.x * d.x + v.y * d.y;              // 沿边的投影
            if (t < 0.15 * len || t > 0.85 * len) continue; // 避开角附近的圆弧
            double dist = std::fabs(v.x * d.y - v.y * d.x); // 到直线的垂距
            if (dist < 3.0) pts.push_back(cv::Point2f((float)p.x, (float)p.y));
        }

        if (pts.size() < 10) return false;                  // 点太少，退回粗结果
        cv::fitLine(pts, lines[nline], cv::DIST_L2, 0, 0.01, 0.01);
        nline++;
    }

    if (nline != 4) return false;

    quad.clear();
    for (int i = 0; i < 4; ++i)
    {
        cv::Point2f q;
        if (!intersectLines(lines[i], lines[(i + 1) % 4], q)) return false;
        quad.push_back(q);
    }
    return true;
}
// 四个角排序成 左上 / 右上 / 右下 / 左下（图像坐标 y 向下）
static bool orderQuad(std::vector<cv::Point2f>& q)
{
    if (q.size() != 4) return false;

    // 先按绕质心的极角排序，得到稳定的顺时针顺序（图像坐标 y 向下）
    cv::Point2f c(0, 0);
    for (const auto& p : q) c += p;
    c *= 0.25f;

    std::sort(q.begin(), q.end(), [&](const cv::Point2f& a, const cv::Point2f& b)
    {
        return std::atan2(a.y - c.y, a.x - c.x) < std::atan2(b.y - c.y, b.x - c.x);
    });

    // 再旋转到以"左上角"（x+y 最小）开头，得到 TL,TR,BR,BL
    int best = 0;
    float bestSum = 1e18f;
    for (int i = 0; i < 4; ++i)
    {
        float s = q[i].x + q[i].y;
        if (s < bestSum) { bestSum = s; best = i; }
    }

    std::vector<cv::Point2f> out;
    for (int i = 0; i < 4; ++i) out.push_back(q[(best + i) % 4]);
    q = out;

    // 退化检查：任意两点重合（<5 px）说明这四个点构不成四边形
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            if (cv::norm(q[i] - q[j]) < 5.0) return false;

    return true;
}

// 在校正后的画布上找"卡片以外"的四边形物体
struct Measured
{
    double w_mm = 0, h_mm = 0;
    cv::RotatedRect rr;
    bool ok = false;
};

static bool gUndist = false;          // --undistort <yaml> : 先按标定去畸变再建单应
static cv::Mat gK, gD;
static bool gDebugSeg = false;        // --debug-seg : 打印每个候选轮廓的过滤原因
static bool gBright = false;   // 被测物是「暗背景上的亮物体」时置 true
static int  gDilateIter = 0;   // --dilate N : 膨胀次数，每加一轮轮廓外扩 1 px（左右各一次）

// 沿法向 n 在 q 附近 ±R 采样灰度剖面，找 50% 灰阶跨越的亚像素位置。
// 阈值化得到的轮廓总是落在灰度过渡带的外侧（把半亮半暗的像素也算成前景），
// 这个函数把边界拉回到过渡带的中点 —— 这就是那 0.5 mm/边 偏置的来源。
static bool subpixEdgeCross(const cv::Mat& g8, cv::Point2f q, cv::Point2f n,
                            double R, cv::Point2f& out)
{
    const int N = (int)(2.0 * R) + 1;
    std::vector<double> t(N), v(N);
    for (int i = 0; i < N; ++i)
    {
        t[i] = -R + (double)i;
        const cv::Point2f p(q.x + n.x * t[i], q.y + n.y * t[i]);
        const int x0 = (int)std::floor(p.x), y0 = (int)std::floor(p.y);
        if (x0 < 0 || y0 < 0 || x0 + 1 >= g8.cols || y0 + 1 >= g8.rows) return false;
        const double fx = p.x - x0, fy = p.y - y0;
        const uchar* r0 = g8.ptr<uchar>(y0);
        const uchar* r1 = g8.ptr<uchar>(y0 + 1);
        v[i] = (1 - fx) * (1 - fy) * r0[x0] + fx * (1 - fy) * r0[x0 + 1]
             + (1 - fx) * fy * r1[x0] + fx * fy * r1[x0 + 1];
    }

    // 两端各取 8 个样本求中位数，谁暗谁亮由数值决定 ——
    // 不能靠"翻转数组"，那样只是把两端换了个名字，暗/亮还是反的。
    std::vector<double> head(v.begin(), v.begin() + 8);
    std::vector<double> tail(v.end() - 8, v.end());
    std::sort(head.begin(), head.end());
    std::sort(tail.begin(), tail.end());
    const double medA = head[head.size() / 2];
    const double medB = tail[tail.size() / 2];
    const double dark = std::min(medA, medB);
    const double light = std::max(medA, medB);
    if (light - dark < 25.0) return false;      // 对比度太低，亚像素没有意义
    const double half = 0.5 * (dark + light);

    if (gDebugSeg)
    {
        static int dbg = 0;
        if (dbg < 4)
        {
            ++dbg;
            std::cout << "  [prof] dark=" << (int)dark << " light=" << (int)light
                      << " half=" << (int)half << "  v:";
            for (int i = 0; i < N; ++i) std::cout << " " << (int)v[i];
            std::cout << "\n";
        }
    }

    for (int i = 0; i + 1 < N; ++i)
    {
        const double a = v[i] - half, b = v[i + 1] - half;
        if (a * b < 0.0)
        {
            const double f = a / (a - b);
            const double ts = t[i] + f * (t[i + 1] - t[i]);
            out = cv::Point2f(q.x + n.x * (float)ts, q.y + n.y * (float)ts);
            return true;
        }
    }
    return false;
}

// 用亚像素边缘重拟合四条边、再求交，得到亚像素级的四个角。
// 输入输出都是画布坐标（unit），顺序沿四边形一圈。
static bool subpixQuad(const cv::Mat& g8, const cv::Point2f in[4],
                       std::vector<cv::Point2f>& out)
{
    cv::Point2f center(0.f, 0.f);
    for (int i = 0; i < 4; ++i) center += in[i];
    center *= 0.25f;

    cv::Vec4f lines[4];
    for (int k = 0; k < 4; ++k)
    {
        const cv::Point2f p0 = in[k], p1 = in[(k + 1) % 4];
        cv::Point2f d = p1 - p0;
        const double L = cv::norm(d);
        if (L < 20.0) return false;
        d *= (float)(1.0 / L);

        cv::Point2f nrm(d.y, -d.x);
        const cv::Point2f mid = p0 + (p1 - p0) * 0.5f;
        if ((mid - center).dot(nrm) < 0.f) nrm = -nrm;   // 法向一律朝外

        std::vector<cv::Point2f> pts;
        pts.reserve(25);
        for (int s = 0; s < 25; ++s)
        {
            const double u = 0.15 + 0.70 * (double)s / 24.0;   // 避开两端角区
            const cv::Point2f q = p0 + (p1 - p0) * (float)u;
            cv::Point2f e;
            if (subpixEdgeCross(g8, q, nrm, 25.0, e)) pts.push_back(e);
        }
        if (gDebugSeg)
            std::cout << "  [subpix] side" << k << " edgeL=" << (int)L
                      << " pts=" << pts.size() << "\n";
        if (pts.size() < 10) return false;
        cv::fitLine(pts, lines[k], cv::DIST_L2, 0, 0.01, 0.01);
    }

    out.assign(4, cv::Point2f());
    for (int k = 0; k < 4; ++k)
        if (!intersectLines(lines[(k + 3) % 4], lines[k], out[k])) return false;
    return true;
}

static std::vector<Measured> measureOthers(const cv::Mat& rectified, cv::Rect cardBox,
                                           const cv::Mat& valid, cv::Mat& vis)
{
    std::vector<Measured> out;
    vis = rectified.clone();

    cv::Mat gray;
    cv::cvtColor(rectified, gray, cv::COLOR_BGR2GRAY);

    // 画布边缘是"照片之外"补的黑边，必须涂白，否则会和画面里的黑色物体连成一片
    if (!valid.empty())
        gray.setTo(gBright ? 0 : 255, valid == 0);

    cv::Mat blur;
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);

    // 关键：Otsu 必须在「有效像素」上统计，不能把画布补边算进去。
    // 之前把补边涂成 255，直方图在 255 处堆了一座山，Otsu 阈值被推到 250 左右，
    // 于是整张图几乎全被判成前景 —— 黑纸反而淹没在一个巨大的连通域里。
    double otsuT = 0.0;
    {
        std::vector<uchar> vals;
        vals.reserve((size_t)blur.total());
        for (int y = 0; y < blur.rows; ++y)
        {
            const uchar* p = blur.ptr<uchar>(y);
            const uchar* v = valid.empty() ? nullptr : valid.ptr<uchar>(y);
            for (int x = 0; x < blur.cols; ++x)
                if (!v || v[x]) vals.push_back(p[x]);
        }
        if (!vals.empty())
        {
            cv::Mat s(1, (int)vals.size(), CV_8U, vals.data());
            otsuT = cv::threshold(s, s, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        }
    }

    cv::Mat bin;
    cv::threshold(blur, bin, otsuT, 255,
                  gBright ? cv::THRESH_BINARY : cv::THRESH_BINARY_INV);
    if (!valid.empty())
        bin.setTo(0, valid == 0);          // 画布外一律算背景

    // 铅笔线常常断成几段，先膨胀把它们连成一个闭合轮廓
    // 开运算先断开「被测物与深色背景之间」的细连接，
    // 否则两者会连成一个巨大轮廓，被测物永远出不来。
    cv::Mat kOpen = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9));
    cv::morphologyEx(bin, bin, cv::MORPH_OPEN, kOpen);

    cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::dilate(bin, bin, k, cv::Point(-1, -1), gDilateIter);

    std::vector<std::vector<cv::Point>> contours;
    if (gDebugSeg) cv::imwrite("seg_bin.png", bin);
    cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    const double total = (double)rectified.total();

    // ---- 场景闸门 ----------------------------------------------------------
    // 只要画面边界上挂着一大片前景（桌面、阴影、另一张深色纸），被测物就可能
    // 被并进那个巨大的连通域里：RETR_EXTERNAL 只返回外壳，物体永远不会出现在
    // 候选列表中，而程序还会若无其事地给出别的数字。
    // 工业测量的基本要求是「数据可疑时拒绝出数」，不是「给一个看起来合理的值」。
    {
        double borderArea = 0.0;
        for (const auto& c : contours)
        {
            cv::Rect br = cv::boundingRect(c);
            const bool touches = br.x <= 1 || br.y <= 1
                              || br.x + br.width  >= rectified.cols - 1
                              || br.y + br.height >= rectified.rows - 1;
            if (touches)
                borderArea = std::max(borderArea, cv::contourArea(c));
        }

        const double limit = 0.20 * total;
        if (borderArea > limit)
        {
            std::cout << "        [FATAL] background not clean: a " << (long)borderArea
                      << "-px region touches the frame ("
                      << cv::format("%.1f", 100.0 * borderArea / total)
                      << "% of canvas, limit 20%)\n"
                         "                -> put white paper around the target so nothing dark "
                         "reaches the image border, then re-shoot\n";
            vis = rectified.clone();
            return out;                     // 不出数据
        }
    }

    int cand = 0;
    for (const auto& c : contours)
    {
        ++cand;
        double area = cv::contourArea(c);
        cv::Rect br = cv::boundingRect(c);
        cv::RotatedRect rr = cv::minAreaRect(c);
        double fill = area / std::max(1.0, (double)rr.size.width * rr.size.height);
        double w = std::max(rr.size.width, rr.size.height);
        double h = std::min(rr.size.width, rr.size.height);

        const char* why = nullptr;
        if (area < 0.005 * total) why = "too small";
        else
        {
            cv::Rect inter = br & cardBox;
            double interArea = (double)inter.area();
            if (br.x <= 1 || br.y <= 1 || br.x + br.width >= rectified.cols - 1 || br.y + br.height >= rectified.rows - 1)
                                                                 why = "touches border";
            else if (interArea > 0.5 * br.area())                why = "overlaps card";
            else if (interArea > 0.5 * cardBox.area())           why = "overlaps card";
            else if (rr.size.height < 30)                        why = "thin (<3mm)";
            else if (fill < 0.70)                                why = "low fill";
            else if (h < 20)                                     why = "short side <2mm";
        }

        if (gDebugSeg)
            std::cout << "  [seg#" << cand << "] area=" << (long)area
                      << " br=(" << br.x << "," << br.y << " " << br.width << "x" << br.height
                      << ") wh=" << (int)w << "x" << (int)h
                      << " fill=" << fill
                      << " -> " << (why ? why : "ACCEPT") << "\n";

        if (why) continue;

        Measured m;
        m.rr = rr;

        cv::Point2f p[4];
        rr.points(p);

        const double rawW = w / UNITS_PER_MM;
        const double rawH = h / UNITS_PER_MM;
        double sw = rawW, sh = rawH;

        std::vector<cv::Point2f> spq;
        if (subpixQuad(blur, p, spq))
        {
            sw = 0.5 * (cv::norm(spq[1] - spq[0]) + cv::norm(spq[2] - spq[3])) / UNITS_PER_MM;
            sh = 0.5 * (cv::norm(spq[3] - spq[0]) + cv::norm(spq[2] - spq[1])) / UNITS_PER_MM;
            if (sw < sh) std::swap(sw, sh);
        }

        std::cout << cv::format("        [RECT] raw=%.2f x %.2f  subpix=%.2f x %.2f  "
                                "delta=%+.2f/%+.2f mm\n",
                                rawW, rawH, sw, sh, sw - rawW, sh - rawH);

        m.w_mm = sw;
        m.h_mm = sh;
        m.ok = true;
        out.push_back(m);

        for (int i = 0; i < 4; ++i)
            cv::line(vis, p[i], p[(i + 1) % 4], cv::Scalar(0, 0, 255), 2);
        if (spq.size() == 4)
            for (int i = 0; i < 4; ++i)
            {
                cv::line(vis, spq[i], spq[(i + 1) % 4], cv::Scalar(255, 0, 255), 1);
                cv::circle(vis, spq[i], 3, cv::Scalar(0, 255, 0), -1);
            }
        cv::putText(vis, cv::format("%.1f x %.1f mm", m.w_mm, m.h_mm),
                    cv::Point((int)rr.center.x - 60, (int)rr.center.y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2);
    }

    std::sort(out.begin(), out.end(),
              [](const Measured& a, const Measured& b) { return a.w_mm * a.h_mm > b.w_mm * b.h_mm; });
    return out;
}

static bool gManual = false;
static std::map<std::string, std::vector<cv::Point2f>> gQuads;
static bool gHasQuads = false;
static bool gQuadAll = false;
static std::string gSaveQuads;

struct ClickState
{
    cv::Mat src;
    cv::Mat img;
    std::vector<cv::Point2f> pts;
    std::string win;
};

static void redrawQuad(ClickState* s)
{
    s->img = s->src.clone();
    for (size_t i = 0; i < s->pts.size(); ++i)
    {
        cv::circle(s->img, s->pts[i], 5, cv::Scalar(0, 0, 255), -1);
        cv::Point tp((int)s->pts[i].x + 8, (int)s->pts[i].y - 8);
        cv::putText(s->img, std::to_string(i + 1), tp, cv::FONT_HERSHEY_SIMPLEX,
                    0.7, cv::Scalar(0, 255, 255), 2);
        if (i > 0) cv::line(s->img, s->pts[i - 1], s->pts[i], cv::Scalar(0, 255, 0), 2);
    }
    if (s->pts.size() == 4) cv::line(s->img, s->pts[3], s->pts[0], cv::Scalar(0, 255, 0), 2);
    cv::imshow(s->win, s->img);
}

static void onMouse(int ev, int x, int y, int, void* ud)
{
    ClickState* s = (ClickState*)ud;
    if (ev == cv::EVENT_LBUTTONDOWN && s->pts.size() < 4)
    {
        s->pts.emplace_back((float)x, (float)y);
        redrawQuad(s);
    }
    else if (ev == cv::EVENT_RBUTTONDOWN && !s->pts.empty())
    {
        s->pts.pop_back();
        redrawQuad(s);
    }
}

static bool pickQuadManual(const cv::Mat& src, std::vector<cv::Point2f>& quad)
{
    ClickState st;
    st.src = src.clone();
    st.img = src.clone();
    st.win = "pick 4 corners  L=add  R=undo  ENTER=ok  ESC=skip";

    cv::namedWindow(st.win, cv::WINDOW_AUTOSIZE);
    cv::setMouseCallback(st.win, onMouse, &st);
    cv::imshow(st.win, st.img);

    while (true)
    {
        int k = cv::waitKey(30);
        if (k == 27) break;
        if ((k == 13 || k == 10) && st.pts.size() == 4) break;
        if (k == 'r' || k == 'R')
        {
            st.pts.clear();
            redrawQuad(&st);
        }
    }

    cv::setMouseCallback(st.win, nullptr, nullptr);
    cv::destroyWindow(st.win);

    quad = st.pts;
    return quad.size() == 4;
}
// ---- 棋盘格基准：内角点由 cornerSubPix 给到 0.1 px 量级 ----
// 手点卡片四角的人工误差是 3 %~23 %（实测），棋盘格内角是几何定义，误差 0.1 px。
static const int    kBoardCols = 9;
static const int    kBoardRows = 6;
static double       gBoardSquareMm = 0.0;   // >0 表示启用棋盘格基准

static bool detectBoardQuad(const cv::Mat& src, std::vector<cv::Point2f>& quad)
{
    cv::Mat gray;
    if (src.channels() == 3) cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    else                     gray = src;

    std::vector<cv::Point2f> cs;
    int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
    if (!cv::findChessboardCorners(gray, cv::Size(kBoardCols, kBoardRows), cs, flags))
        return false;
    if ((int)cs.size() != kBoardCols * kBoardRows)
        return false;

    cv::cornerSubPix(gray, cs, cv::Size(11, 11), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.1));

    // findChessboardCorners 按行优先返回，取四个最外的内角
    const int N = kBoardCols * kBoardRows;
    quad.clear();
    quad.push_back(cs[0]);                  // 左上
    quad.push_back(cs[kBoardCols - 1]);     // 右上
    quad.push_back(cs[N - 1]);              // 右下
    quad.push_back(cs[N - kBoardCols]);     // 左下
    return true;
}

static void processOne(const std::string& path, int canvasW, int canvasH,
                       int ox, int oy, const std::string& tag)
{
    cv::Mat src = cv::imread(path);
    if (src.empty()) { std::cout << "read fail: " << path << "\n"; return; }

    // 可选：先用标定结果去畸变，再建单应。
    // 棋盘格在画面中央（畸变小），被测物常在边角（畸变大），
    // 用中央标定的单应去量边角目标会带来系统性比例误差。
    if (gUndist && !gK.empty())
    {
        cv::Mat u;
        cv::undistort(src, u, gK, gD);
        src = u;
    }

    std::vector<cv::Point2f> quad;
    std::string base = fs::path(path).filename().string();

    if (gHasQuads)
    {
        auto it = gQuads.find(base);
        if (it == gQuads.end()) it = gQuads.find(fs::path(path).stem().string());
        if (it == gQuads.end() && gQuadAll && !gQuads.empty()) it = gQuads.begin();
        if (it != gQuads.end()) quad = it->second;
    }

    if (quad.size() == 4)
    {
        // 已经有点选好的四角，直接用
    }
    else if (gManual)
    {
        if (!pickQuadManual(src, quad))
        {
            std::cout << "[" << tag << "] " << fs::path(path).filename().string()
                      << "  -> skipped by user\n";
            return;
        }
    }
    else if (gBoardSquareMm > 0)
    {
        if (!detectBoardQuad(src, quad))
        {
            std::cout << "[" << tag << "] " << fs::path(path).filename().string()
                      << "  -> chessboard 9x6 NOT found\n";
            return;
        }
    }
    else if (!detectQuad(src, quad))
    {
        std::cout << "[" << tag << "] " << fs::path(path).filename().string()
                  << "  -> card quad NOT found\n";
        return;
    }
    if (!orderQuad(quad))
    {
        std::cout << "[" << tag << "] " << fs::path(path).filename().string()
                  << "  -> degenerate quad (two corners coincide), skipped\n";
        return;
    }

    if (!gSaveQuads.empty())
    {
        std::ofstream fo(gSaveQuads, std::ios::app);
        fo << base;
        for (auto& p : quad) fo << " " << p.x << " " << p.y;
        fo << "\n";
    }

    // 把检出的四角画回原图：先看对不对，再谈精度
    {
        cv::Mat dbg = src.clone();
        std::vector<cv::Point> poly;
        for (auto& q : quad) poly.emplace_back((int)std::lround(q.x), (int)std::lround(q.y));
        std::vector<std::vector<cv::Point>> polys{ poly };
        cv::polylines(dbg, polys, true, cv::Scalar(0, 0, 255), 2);
        for (size_t i = 0; i < poly.size(); ++i)
        {
            cv::circle(dbg, poly[i], 4, cv::Scalar(0, 255, 0), -1);
            cv::putText(dbg, cv::format("%zu", i), poly[i] + cv::Point(6, -6),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
        }
        // 边长打印：矩形物体对边应该几乎相等
        for (int i = 0; i < 4; ++i)
        {
            cv::Point2f a = quad[i], b = quad[(i + 1) % 4];
            cv::putText(dbg, cv::format("%.1f", std::hypot(b.x - a.x, b.y - a.y)),
                        (a + b) * 0.5f, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                        cv::Scalar(255, 0, 255), 1);
        }
        cv::imwrite("quad_src_" + fs::path(path).stem().string() + ".png", dbg);
    }

    cv::Point2f dst4[4] = {
        {(float)ox,          (float)oy},
        {(float)(ox + CARD_W_U), (float)oy},
        {(float)(ox + CARD_W_U), (float)(oy + CARD_H_U)},
        {(float)ox,          (float)(oy + CARD_H_U)}
    };

    cv::Mat H = cv::getPerspectiveTransform(quad.data(), dst4);
    cv::Mat rectified;
    cv::warpPerspective(src, rectified, H, cv::Size(canvasW, canvasH));

    cv::Mat validSrc(src.size(), CV_8UC1, cv::Scalar(255));
    cv::Mat valid;
    cv::warpPerspective(validSrc, valid, H, cv::Size(canvasW, canvasH),
                        cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));

    cv::Rect cardBox(ox, oy, CARD_W_U, CARD_H_U);
    cv::Mat vis;
    auto objs = measureOthers(rectified, cardBox, valid, vis);

    cv::rectangle(vis, cardBox, cv::Scalar(0, 255, 0), 2);

    std::cout << "[" << tag << "] " << fs::path(path).filename().string() << "\n";
    std::cout << "        card corners: ";
    for (auto& p : quad) std::cout << "(" << std::setprecision(1) << p.x << "," << p.y << ") ";
    std::cout << "\n";

    // 卡片自身的比例：恒等于 856/540，只是证明"这是定义不是验证"
    std::cout << std::fixed << std::setprecision(4)
              << "        card ratio in rectified = " << (double)CARD_W_U / CARD_H_U
              << "  (by construction, NOT a check)\n";

    if (objs.empty())
    {
        std::cout << "        other objects: none found\n";
    }
    else
    {
        for (size_t i = 0; i < objs.size(); ++i)
            std::cout << std::fixed << std::setprecision(2)
                      << "        obj[" << i << "]  " << objs[i].w_mm << " x "
                      << objs[i].h_mm << " mm   ratio "
                      << (objs[i].w_mm / objs[i].h_mm) << "\n";
    }

    std::string stem = fs::path(path).stem().string();
    cv::imwrite("homo_vis_" + stem + ".png", vis);
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cout << "usage: day8_homography <img|dir> [--manual] [--quads file] [--canvas WxH] [--offset X,Y] [--bright]\n";
        return 0;
    }

    std::string target = argv[1];
    int cw = 2400, chh = 1400, ox = -1, oy = -1;

    for (int i = 2; i < argc; ++i)
    {
        std::string s(argv[i]);
        if (s == "--canvas" && i + 1 < argc)
        {
            std::string v(argv[++i]);
            auto pos = v.find('x');
            if (pos != std::string::npos) { cw = std::stoi(v.substr(0, pos)); chh = std::stoi(v.substr(pos + 1)); }
        }
        else if (s == "--manual") { gManual = true; }
        else if (s == "--quads" && i + 1 < argc)
        {
            std::ifstream f(argv[++i]);
            std::string line;
            while (std::getline(f, line))
            {
                std::istringstream is(line);
                std::string name;
                is >> name;
                std::vector<cv::Point2f> q;
                double x, y;
                while (q.size() < 4 && (is >> x >> y)) q.emplace_back((float)x, (float)y);
                if (q.size() == 4) gQuads[name] = q;
            }
            gHasQuads = !gQuads.empty();
        }
        else if (s == "--quad-all") { gQuadAll = true; }
        else if (s == "--bright") { gBright = true; }
        else if (s == "--debug-seg") { gDebugSeg = true; }
    else if (s == "--dilate")   { gDilateIter = std::max(0, std::atoi(argv[++i])); }
        else if (s == "--undistort" && i + 1 < argc)
        {
            cv::FileStorage fs(argv[++i], cv::FileStorage::READ);
            if (fs.isOpened())
            {
                fs["camera_matrix"] >> gK;
                fs["distortion_coefficients"] >> gD;
                gUndist = !gK.empty() && !gD.empty();
                std::cout << "[undistort] loaded " << argv[i]
                          << "  fx=" << gK.at<double>(0,0) << "  k1=" << gD.at<double>(0,0) << "\n";
            }
            else std::cout << "[undistort] cannot open " << argv[i] << "\n";
        }
        else if (s == "--ref" && i + 1 < argc)
        {
            std::string v(argv[++i]);
            auto pos = v.find('x');
            if (pos == std::string::npos) pos = v.find('X');
            if (pos != std::string::npos)
            {
                CARD_W_MM = std::stod(v.substr(0, pos));
                CARD_H_MM = std::stod(v.substr(pos + 1));
                CARD_W_U = (int)std::lround(CARD_W_MM * UNITS_PER_MM);
                CARD_H_U = (int)std::lround(CARD_H_MM * UNITS_PER_MM);
            }
        }
        else if (s == "--board" && i + 1 < argc)
        {
            // --board 25 表示 9x6 内角、方格边长 25 mm
            // 四个最外内角围成的矩形 = 8 格 x 5 格
            gBoardSquareMm = std::stod(argv[++i]);
            CARD_W_MM = (kBoardCols - 1) * gBoardSquareMm;
            CARD_H_MM = (kBoardRows - 1) * gBoardSquareMm;
            CARD_W_U = (int)std::lround(CARD_W_MM * UNITS_PER_MM);
            CARD_H_U = (int)std::lround(CARD_H_MM * UNITS_PER_MM);
        }
        else if (s == "--save-quads" && i + 1 < argc) { gSaveQuads = argv[++i]; }
        else if (s == "--offset" && i + 1 < argc)
        {
            std::string v(argv[++i]);
            auto pos = v.find(',');
            if (pos != std::string::npos) { ox = std::stoi(v.substr(0, pos)); oy = std::stoi(v.substr(pos + 1)); }
        }
    }

    // 未指定偏移时把卡片放到画布正中央，四周留出等量余量
    if (ox < 0) ox = (cw - CARD_W_U) / 2;
    if (oy < 0) oy = (chh - CARD_H_U) / 2;

    if (fs::is_directory(target))
    {
        std::vector<std::string> files;
        for (const auto& e : fs::directory_iterator(target))
        {
            auto ext = e.path().extension().string();
            if (ext == ".png" || ext == ".jpg" || ext == ".jpeg")
                files.push_back(e.path().string());
        }
        std::sort(files.begin(), files.end());
        for (auto& f : files)
            processOne(f, cw, chh, ox, oy, "DIR");
    }
    else
    {
        processOne(target, cw, chh, ox, oy, "IMG");
    }
    return 0;
}
