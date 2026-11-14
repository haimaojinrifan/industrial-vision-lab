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

static std::vector<Measured> measureOthers(const cv::Mat& rectified, cv::Rect cardBox,
                                           const cv::Mat& valid, cv::Mat& vis)
{
    std::vector<Measured> out;
    vis = rectified.clone();

    cv::Mat gray;
    cv::cvtColor(rectified, gray, cv::COLOR_BGR2GRAY);

    // 画布边缘是"照片之外"补的黑边，必须涂白，否则会和画面里的黑色物体连成一片
    if (!valid.empty())
        gray.setTo(255, valid == 0);

    cv::Mat blur;
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);

    // 大块实心目标要用全局 Otsu。自适应阈值在"大片均匀暗区"的内部
    // 局部均值同样偏暗，只有边缘会被判成前景 → 得到的是一个空心的轮廓圈。
    cv::Mat bin;
    cv::threshold(blur, bin, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);

    // 铅笔线常常断成几段，先膨胀把它们连成一个闭合轮廓
    cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::dilate(bin, bin, k, cv::Point(-1, -1), 2);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    const double total = (double)rectified.total();

    for (const auto& c : contours)
    {
        double area = cv::contourArea(c);
        if (area < 0.005 * total) continue;

        cv::Rect br = cv::boundingRect(c);
        // 跳过卡片本体（以及和它大幅重叠的轮廓）
        cv::Rect inter = br & cardBox;
        double interArea = (double)inter.area();
        if (interArea > 0.5 * br.area()) continue;
        if (interArea > 0.5 * cardBox.area()) continue;

        cv::RotatedRect rr = cv::minAreaRect(c);
        if (rr.size.height < 30) continue;        // 小于 3 mm 的不算目标

        // 只收"实体矩形"：轮廓面积应接近外接矩形面积。
        // 阴影带、细长条纹填充率很低，会被这一步挡掉。
        double fill = area / std::max(1.0, (double)rr.size.width * rr.size.height);
        if (fill < 0.70) continue;
        double w = std::max(rr.size.width, rr.size.height);
        double h = std::min(rr.size.width, rr.size.height);
        if (h < 20) continue;

        Measured m;
        m.rr = rr;
        m.w_mm = w / UNITS_PER_MM;
        m.h_mm = h / UNITS_PER_MM;
        m.ok = true;
        out.push_back(m);

        cv::Point2f p[4];
        rr.points(p);
        for (int i = 0; i < 4; ++i)
            cv::line(vis, p[i], p[(i + 1) % 4], cv::Scalar(0, 0, 255), 2);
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
static void processOne(const std::string& path, int canvasW, int canvasH,
                       int ox, int oy, const std::string& tag)
{
    cv::Mat src = cv::imread(path);
    if (src.empty()) { std::cout << "read fail: " << path << "\n"; return; }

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
        std::cout << "usage: day8_homography <img|dir> [--manual] [--quads file] [--canvas WxH] [--offset X,Y]\n";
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
