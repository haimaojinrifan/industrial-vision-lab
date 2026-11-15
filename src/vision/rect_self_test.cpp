// rect_self_test.cpp —— 自检驱动：合成图 + 真值，不用相机、不用样例图片。
#include "vision/rect_self_test.h"

#include "vision/rect_measurer.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <vector>

namespace vision {

namespace {

// 合成一个精确已知尺寸的实心矩形（深色卡面 + 白背景）
cv::Mat makeRectImage(double longPx, double shortPx, float angleDeg)
{
    cv::Mat img(1000, 1000, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::RotatedRect rr(cv::Point2f(500, 500),
                       cv::Size2f((float)longPx, (float)shortPx), angleDeg);
    cv::Point2f p[4];
    rr.points(p);
    std::vector<cv::Point> ip;
    for (auto& q : p) ip.emplace_back(cvRound(q.x), cvRound(q.y));
    std::vector<std::vector<cv::Point>> polys{ ip };
    cv::fillPoly(img, polys, cv::Scalar(40, 40, 40), cv::LINE_AA);
    return img;
}

} // namespace

// 合成一个精确已知尺寸的实心矩形，用来验证测量链路
bool runMeasureSelfTest(std::ostream& os, const std::string& outPrefix)
{
    const double trueLong  = 600.0;
    const double trueShort = trueLong * kCardShortMm / kCardLongMm;

    cv::Mat img = makeRectImage(trueLong, trueShort, 8.0f);
    if (!outPrefix.empty()) cv::imwrite(outPrefix + "_rect.png", img);

    RectMeasurer m;
    RectResult r;
    const bool ok = m.measure(img, r);
    os << r.notes;                                   // [seg] / [hint] 原样交给调用方
    if (!ok)
    {
        os << "[SELF] FAILED to detect the synthetic rectangle\n";
        return false;
    }

    os << std::fixed << std::setprecision(3);
    os << "\n==== SELF TEST ====\n";
    os << "true  long  = " << trueLong  << " px\n";
    os << "true  short = " << trueShort << " px\n";
    os << "meas  long  = " << r.longPx  << " px  (err "
       << std::showpos << r.longPx - trueLong << std::noshowpos << ")\n";
    os << "meas  short = " << r.shortPx << " px  (err "
       << std::showpos << r.shortPx - trueShort << std::noshowpos << ")\n";

    RectMeasurer cal;
    if (!cal.calibrate(r, kCardLongMm, kCardShortMm))
    {
        os << "[SELF] FAILED to calibrate on the synthetic rectangle\n";
        return false;
    }
    const double scale = cal.scaleMmPerPx();
    const double predH = r.shortPx * scale;
    os << "simulated calib: scale = " << std::setprecision(6) << scale
       << " mm/px, pred short = " << std::setprecision(3) << predH
       << " mm, err = " << std::showpos
       << (predH - kCardShortMm) / kCardShortMm * 100.0
       << std::noshowpos << " %\n";
    return true;
}

// 已知当量的标准件（8 px/mm）-> 标定 -> 再测同一张，mm 必须回到标称值。
// 这条链路是 Qt 界面将来唯一要用的那条：不读文件，全部在内存里完成。
bool runCalibrationSelfTest(std::ostream& os)
{
    const double pxPerMm = 8.0;
    const double longPx  = kCardLongMm  * pxPerMm;   // 684.8
    const double shortPx = kCardShortMm * pxPerMm;   // 431.84

    os << "\n==== SELF TEST: calibration ====\n";
    os << std::fixed << std::setprecision(3)
       << "true  card  = " << kCardLongMm << " x " << kCardShortMm << " mm  @ "
       << std::setprecision(6) << pxPerMm << " px/mm\n";

    cv::Mat img = makeRectImage(longPx, shortPx, 0.0f);

    RectMeasurer cal;                               // 标定器：喂已知尺寸的标准件
    RectResult   ref;
    if (!cal.measure(img, ref) || !cal.calibrate(ref, kCardLongMm, kCardShortMm))
    {
        os << ref.notes << "[FAIL] calibration did not converge\n";
        return false;
    }

    RectResult r;                                   // 量一次：mm 字段必须自动填好
    if (!cal.measure(img, r))
    {
        os << r.notes << "[FAIL] measure after calibration failed\n";
        return false;
    }

    const double scaleErrPct = (r.scaleMmPerPx - 1.0 / pxPerMm) / (1.0 / pxPerMm) * 100.0;
    const double longErrPct  = (r.longMm  - kCardLongMm)  / kCardLongMm  * 100.0;
    const double shortErrPct = (r.shortMm - kCardShortMm) / kCardShortMm * 100.0;

    os << std::setprecision(6)
       << "scale = " << r.scaleMmPerPx << " mm/px  (truth " << 1.0 / pxPerMm << ", err "
       << std::showpos << scaleErrPct << std::noshowpos << " %)\n"
       << std::setprecision(3)
       << "long  = " << r.longMm  << " mm  (truth " << kCardLongMm  << ", err "
       << std::showpos << longErrPct  << std::noshowpos << " %)\n"
       << "short = " << r.shortMm << " mm  (truth " << kCardShortMm << ", err "
       << std::showpos << shortErrPct << std::noshowpos << " %)\n";

    bool ok = std::fabs(scaleErrPct) < 0.5 && std::fabs(longErrPct) < 0.5 &&
              std::fabs(shortErrPct) < 0.5;
    os << (ok ? "[PASS] calibration loop" : "[FAIL] calibration loop off by > 0.5 %") << "\n";
    return ok;
}

// 合成"斜拍"的卡片，验证 检测 → 排序 → 单应 → 当量 整条链路
bool runHomographySelfTest(std::ostream& os, const std::string& outPrefix)
{
    os << "\n==== SELF TEST: homography ====\n";

    // 卡片坐标系（就是校正后的目标坐标系）：深色卡面 + 两个大小不同的白标记
    cv::Mat card(kRectHeight, kRectWidth, CV_8UC3, cv::Scalar(60, 60, 60));
    const cv::Rect markA(40, 40, 80, 80);                              // 大：靠左上
    const cv::Rect markB(kRectWidth - 120, kRectHeight - 120, 40, 40); // 小：靠右下
    cv::rectangle(card, markA, cv::Scalar(230, 230, 230), -1);
    cv::rectangle(card, markB, cv::Scalar(230, 230, 230), -1);

    cv::Point2f cardCorner[4] = { { 0, 0 },
                                  { (float)kRectWidth, 0 },
                                  { (float)kRectWidth, (float)kRectHeight },
                                  { 0, (float)kRectHeight } };

    // 把卡片投到画布上：对应关系由 corr 给出（必须是顺时针一圈，否则是镜像）
    auto makeCanvas = [&](const cv::Point2f quad[4], const int corr[4]) {
        cv::Point2f src4[4];
        for (int i = 0; i < 4; ++i) src4[i] = cardCorner[corr[i]];
        cv::Mat H = cv::getPerspectiveTransform(src4, quad);
        cv::Mat canvas(750, 1000, CV_8UC3, cv::Scalar(245, 245, 245));
        cv::warpPerspective(card, canvas, H, canvas.size(), cv::INTER_LINEAR,
                            cv::BORDER_CONSTANT, cv::Scalar(245, 245, 245));
        cv::GaussianBlur(canvas, canvas, cv::Size(3, 3), 0);

        // 加一点零均值噪声，别让自检只在"完美合成图"上成立
        cv::Mat noise(canvas.size(), CV_16SC3);
        cv::randn(noise, 0, 5);
        cv::Mat f;
        canvas.convertTo(f, CV_16SC3);
        f += noise;
        f.convertTo(canvas, CV_8UC3);
        return canvas;
    };

    const cv::Point2f markAc = { markA.x + markA.width * 0.5f, markA.y + markA.height * 0.5f };
    const cv::Point2f markBc = { markB.x + markB.width * 0.5f, markB.y + markB.height * 0.5f };
    const double trueDist  = cv::norm(markBc - markAc);
    const double trueAreaA = (double)markA.area();
    const double trueAreaB = (double)markB.area();

    RectMeasurer m;                                  // 默认 Otsu + 暗目标

    auto runCase = [&](const char* tag, const cv::Point2f quad[4], const int corr[4],
                       bool portrait, bool expectUpright) {
        cv::Mat canvas = makeCanvas(quad, corr);
        cv::Mat rect, H;
        QuadResult q;
        os << "\n-- " << tag << " --\n";
        if (!m.rectify(canvas, q, rect, H, portrait))
        {
            os << q.notes << "[FAIL] " << tag << ": quad not detected\n";
            return false;
        }
        os << q.notes;

        bool ok = true;

        // 角点：和真值做无序最近点比较（顺序对不对由下面的标记位置单独判）
        double maxCornerErr = 0;
        for (int i = 0; i < 4; ++i)
        {
            double best = 1e9;
            for (int j = 0; j < 4; ++j)
                best = std::min(best, (double)cv::norm(q.pt[i] - quad[j]));
            maxCornerErr = std::max(maxCornerErr, best);
        }
        os << std::fixed << std::setprecision(2)
           << "  corner error (max) = " << maxCornerErr << " px\n";
        if (maxCornerErr > 3.0) { os << "  [FAIL] corners off by > 3 px\n"; ok = false; }

        // 标记：两斑的面积和间距都是旋转不变的，被拉伸/镜像都会露馅
        cv::Mat gray, mark;
        cv::cvtColor(rect, gray, cv::COLOR_BGR2GRAY);
        cv::threshold(gray, mark, 160, 255, cv::THRESH_BINARY);

        cv::Mat lbl, stats, cent;
        int n = cv::connectedComponentsWithStats(mark, lbl, stats, cent, 8, CV_32S);
        struct Blob { double area; cv::Point2f c; };
        std::vector<Blob> blobs;
        for (int i = 1; i < n; ++i)
        {
            int x = stats.at<int>(i, cv::CC_STAT_LEFT);
            int y = stats.at<int>(i, cv::CC_STAT_TOP);
            int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
            int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            double a = (double)stats.at<int>(i, cv::CC_STAT_AREA);
            if (a < 600.0) continue;                       // 噪声
            if (x < 6 || y < 6 || x + w > kRectWidth - 6 || y + h > kRectHeight - 6)
                continue;                                  // 画面边框的反光
            blobs.push_back({ a, cv::Point2f((float)cent.at<double>(i, 0),
                                             (float)cent.at<double>(i, 1)) });
        }
        std::sort(blobs.begin(), blobs.end(),
                  [](const Blob& a, const Blob& b) { return a.area > b.area; });

        if (blobs.size() < 2)
        {
            os << "  [FAIL] found " << blobs.size() << " marker(s), expected 2\n";
            ok = false;
        }
        else
        {
            double dist = cv::norm(blobs[1].c - blobs[0].c);
            os << "  markers: area " << std::setprecision(0) << blobs[0].area
               << " / " << blobs[1].area << " px2  (truth "
               << trueAreaA << " / " << trueAreaB << ")\n"
               << std::setprecision(2)
               << "           distance " << dist << " px  (truth " << trueDist
               << ", err " << std::showpos << (dist - trueDist) / trueDist * 100.0
               << std::noshowpos << " %)\n";

            if (std::fabs(dist - trueDist) / trueDist > 0.02)
            {
                os << "  [FAIL] marker distance off by > 2 % -> image is stretched\n";
                ok = false;
            }
            if (std::fabs(blobs[0].area - trueAreaA) / trueAreaA > 0.20)
            {
                os << "  [FAIL] big marker area off by > 20 % -> image is stretched\n";
                ok = false;
            }

            if (expectUpright)
            {
                // 角点顺序错了（镜像/转 90°）会直接表现在标记位置上
                double eA = cv::norm(blobs[0].c - markAc);
                double eB = cv::norm(blobs[1].c - markBc);
                os << "           marker offset " << eA << " / " << eB << " px\n";
                if (eA > 15.0 || eB > 15.0)
                {
                    os << "  [FAIL] markers not at their original corners "
                          "-> corner order is wrong\n";
                    ok = false;
                }
            }
        }

        os << (ok ? "  [PASS] " : "  [FAIL] ") << tag << "\n";
        if (!outPrefix.empty())
        {
            cv::imwrite(outPrefix + "_homography_" + tag + "_canvas.png", canvas);
            cv::imwrite(outPrefix + "_homography_" + tag + "_rect.png", rect);
        }
        return ok;
    };

    // 1) 普通斜拍：卡片长边仍然朝画面水平方向
    const cv::Point2f shotTilt[4] = { {150, 120}, {830, 90}, {880, 640}, {110, 690} };
    // 2) 大偏航：透视把长边压到比短边还短。边长比已经无法判断朝向，
    //    只能靠单应把真实的长宽比找回来（这正是"不能自动判断竖拍"的证据）
    const cv::Point2f shotYaw[4]  = { {400, 80}, {700, 60}, {720, 660}, {380, 680} };
    // 3) 卡片竖着放在画面里：长边落在竖直方向，必须显式给 --card-portrait
    const cv::Point2f shotPort[4] = { {400, 80}, {720, 60}, {700, 660}, {380, 680} };
    const int corrIdentity[4]  = { 0, 1, 2, 3 };
    // 卡 TL -> 画面右上、TR -> 右下、BR -> 左下、BL -> 左上（顺时针一圈，不是镜像）
    const int corrRotated90[4] = { 3, 0, 1, 2 };

    bool ok = true;
    ok = runCase("tilt",        shotTilt, corrIdentity,  false, true) && ok;
    ok = runCase("extreme-yaw", shotYaw,  corrIdentity,  false, true) && ok;
    ok = runCase("portrait",    shotPort, corrRotated90, true,  true) && ok;

    if (!outPrefix.empty())
        os << "\n[vis] " << outPrefix << "_homography_*_canvas.png / _rect.png\n";
    os << (ok ? "[SELF] PASS\n" : "[SELF] FAIL\n");
    return ok;
}

} // namespace vision
