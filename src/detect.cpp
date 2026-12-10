#include <opencv2/opencv.hpp>
#include <algorithm>
#include <vector>
#include <cmath>

// 取 roi 内响应的 q 分位数。缺陷像素占比远小于 1-q，所以高分位数统计的是
// 良品表面的纹理/噪声底，随光照、材料自动缩放。
static double percentileInRoi(const cv::Mat& resp, const cv::Rect& roi, double q)
{
    std::vector<float> v;
    // ROI 是子矩阵、不连续，reshape 前必须先 clone
    resp(roi).clone().reshape(1, 1).convertTo(v, CV_32F);
    if (v.empty()) return 0.0;
    size_t k = std::min(v.size() - 1, (size_t)(v.size() * q));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

// roi 内响应的最大值（避开 ROI 外的倒角/背景响应）
static double maxInRoi(const cv::Mat& resp, const cv::Rect& roi)
{
    double mn, mx;
    cv::minMaxLoc(resp(roi), &mn, &mx);
    return mx;
}

// 亮斑检测：圆形度 + 面积 + ROI，细长条纹不再无条件放行
static int detectAndDrawBright(const cv::Mat& resp, cv::Mat& dst, cv::Scalar color,
    double thr, double minA, double maxA, double minCirc, int margin = 10)
{
    int found = 0;
    cv::Mat bin, morph;
    cv::threshold(resp, bin, thr, 255, cv::THRESH_BINARY);
    cv::Mat k_small = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(bin, morph, cv::MORPH_OPEN, k_small);

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(morph, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    for (auto& c : contours)
    {
        double area = cv::contourArea(c);
        if (area < minA || area > maxA) continue;

        double peri = cv::arcLength(c, true);
        double circ = (peri < 1e-6) ? 0.0 : (4 * CV_PI * area) / (peri * peri);
        if (circ < minCirc) continue;

        cv::Rect r = cv::boundingRect(c);
        if (r.x < margin || r.y < margin ||
            (r.x + r.width) > resp.cols - margin ||
            (r.y + r.height) > resp.rows - margin)
            continue;

        double w = r.width;
        double h = r.height;
        double ratio = std::max(w, h) / (std::min(w, h) + 1e-6);
        // 限制长宽比，不允许无限细长
        if (ratio > 4.0) continue;

        cv::rectangle(dst, r, color, 2);
        printf("  [bright] c=(%d,%d) %dx%d area=%.0f\n",
               r.x + r.width / 2, r.y + r.height / 2, r.width, r.height, area);
        ++found;
    }
    return found;
}

int main(int argc, char** argv)
{
    const std::string path = (argc > 1) ? argv[1] : "workpiece_dim.png";
    std::string good_path;
    if (argc > 2 && std::string(argv[2]).compare(0, 2, "--") != 0)
        good_path = argv[2];
    std::string thr_mode = "auto";
    bool no_wait = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a(argv[i]);
        if (a.compare(0, 6, "--thr=") == 0) thr_mode = a.substr(6);
        if (a == "--nw") no_wait = true;
    }
    cv::Mat src = cv::imread(path);
    if (src.empty())
    {
        printf("image read fail: %s\n", path.c_str());
        return -1;
    }
    cv::Mat gray, blur, dst;
    src.copyTo(dst);

    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    // 改成 3x3，保护细划痕幅值
    cv::GaussianBlur(gray, blur, cv::Size(3, 3), 0);

    // ROI，之后用来清零外围
    cv::Rect inner_roi(65, 65, gray.cols - 130, gray.rows - 130);
    cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8UC1);
    mask(inner_roi).setTo(255);

    // ========== 暗缺陷：BlackHat，核31 ==========
    cv::Mat k_blackhat = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(31, 31));
    cv::Mat blackhat;
    cv::morphologyEx(blur, blackhat, cv::MORPH_BLACKHAT, k_blackhat);

    // ========== 暗缺陷阈值：四种策略，用 --thr=<mode> 选 ==========
    //   good   : 良品图黑帽响应的 99.9 分位 ×3（噪声感知）
    //   p999   : 3 × 待检图 ROI 内黑帽的 99.9 分位（只依赖待检图）
    //   relmax : max(8, 0.2 × 待检图 ROI 内黑帽最大值)（只依赖待检图）
    //   fixed  : 12（原写死值，留作对照）
    // auto = 给了良品图走 good，否则走 relmax。
    // 实测：p999 拿待检图算会被缺陷自己污染（划痕占 ROI 的 0.28 % > 0.1 % 尾部），
    // 阈值冲到 81~171，暗缺陷一个都出不来；relmax 对两张缺陷图都稳（12.2 / 8.0 → 4/4），
    // 但它看不见噪声底，良品图加 σ=6 噪声就掉到下限 8、冒 19 个误检。详见 docs/README.md。
    const double kThrScale = 3.0;
    const double kThrQuantile = 0.999;
    const double kLegacyThr = 12.0;
    const double kRelMaxFloor = 8.0;
    const double kRelMaxRatio = 0.2;

    if (thr_mode == "auto")
        thr_mode = good_path.empty() ? "relmax" : "good";

    double thr_dark = kLegacyThr;
    if (thr_mode == "p999" || thr_mode == "relmax")
    {
        if (thr_mode == "p999")
        {
            const double p = percentileInRoi(blackhat, inner_roi, kThrQuantile);
            thr_dark = std::max(kThrScale * p, 1.0);
            printf("dark thr = %.2f  = %.1f x p%.1f(input blackhat) = %.1f x %.2f\n",
                   thr_dark, kThrScale, kThrQuantile * 100.0, kThrScale, p);
        }
        else
        {
            const double mx = maxInRoi(blackhat, inner_roi);
            thr_dark = std::max(kRelMaxFloor, kRelMaxRatio * mx);
            printf("dark thr = %.2f  = max(%.1f, %.1f x max(input blackhat) %.1f)\n",
                   thr_dark, kRelMaxFloor, kRelMaxRatio, mx);
        }
    }
    else if (thr_mode == "fixed")
    {
        printf("dark thr = %.2f  = fixed\n", thr_dark);
    }
    else
    {
        // 良品图统计：缺陷像素占比远小于 0.1 %，所以 99.9 分位只反映良品表面的纹理/噪声底。
        // 注意别拿待检图自己算这个分位数——划痕占 ROI 的 0.28 %，会把分位数顶到缺陷幅值上。
        cv::Mat good = good_path.empty() ? cv::Mat() : cv::imread(good_path);
        if (good.empty() || good.size() != src.size())
        {
            const double mx = maxInRoi(blackhat, inner_roi);
            thr_dark = std::max(kRelMaxFloor, kRelMaxRatio * mx);
            printf("[warn] no usable good image (%s), fall back to relmax\n",
                   good_path.empty() ? "none given" : good_path.c_str());
            printf("dark thr = %.2f  = max(%.1f, %.1f x max(input blackhat) %.1f)\n",
                   thr_dark, kRelMaxFloor, kRelMaxRatio, mx);
        }
        else
        {
            cv::Mat g_gray, g_blur, g_blackhat;
            cv::cvtColor(good, g_gray, cv::COLOR_BGR2GRAY);
            cv::GaussianBlur(g_gray, g_blur, cv::Size(3, 3), 0);
            cv::morphologyEx(g_blur, g_blackhat, cv::MORPH_BLACKHAT, k_blackhat);

            const double p_good = percentileInRoi(g_blackhat, inner_roi, kThrQuantile);
            thr_dark = std::max(kThrScale * p_good, 1.0);   // 下限 1：极干净图别让阈值塌到 0
            printf("dark thr = %.2f  = %.1f x p%.1f(good blackhat) = %.1f x %.2f\n",
                   thr_dark, kThrScale, kThrQuantile * 100.0, kThrScale, p_good);
        }
    }

    cv::Mat bin_dark;
    cv::threshold(blackhat, bin_dark, thr_dark, 255, cv::THRESH_BINARY);
    bin_dark.setTo(0, ~mask);   // 先全图二值，再抹掉 ROI 外，避免邻域掺黑

    cv::Mat k_morph = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(bin_dark, bin_dark, cv::MORPH_OPEN, k_morph);

    std::vector<std::vector<cv::Point>> contours_dark;
    cv::findContours(bin_dark, contours_dark, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const double min_area_dark = 25.0;
    const double max_area = 8000.0;
    const int margin = 10;

    int n_dark = 0;
    for (auto& c : contours_dark)
    {
        double area = cv::contourArea(c);
        if (area < min_area_dark || area > max_area)
            continue;

        cv::Rect r = cv::boundingRect(c);
        if (r.x < margin || r.y < margin ||
            (r.x + r.width) > bin_dark.cols - margin ||
            (r.y + r.height) > bin_dark.rows - margin)
            continue;

        double w = r.width;
        double h = r.height;
        double ratio = std::max(w, h) / (std::min(w, h) + 1e-6);
        if (ratio > 12.0) continue; // 划痕允许更长，但限制极端长条噪声

        cv::rectangle(dst, r, cv::Scalar(0, 0, 255), 2);
        printf("  [dark]   c=(%d,%d) %dx%d area=%.0f\n",
               r.x + r.width / 2, r.y + r.height / 2, r.width, r.height, area);
        ++n_dark;
    }

    // ========== 亮缺陷：TopHat，去掉 CLAHE，核31，阈值 20（暂未做相对化）==========
    cv::Mat k_tophat = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(31, 31));
    cv::Mat tophat;
    cv::morphologyEx(blur, tophat, cv::MORPH_TOPHAT, k_tophat);
    tophat.setTo(0, ~mask);

    const double kBrightFloor = 8.0;
    const double kBrightRatio = 0.25;
    const double tophat_max = maxInRoi(tophat, inner_roi);
    const double thr_bright = std::max(kBrightFloor, kBrightRatio * tophat_max);
    printf("bright thr = %.2f  = max(%.1f, %.2f x max(input tophat) %.1f)\n",
           thr_bright, kBrightFloor, kBrightRatio, tophat_max);
    const double min_area_bright = 25.0;
    const double min_circularity = 0.45;
    int n_bright = detectAndDrawBright(tophat, dst, cv::Scalar(0, 255, 0), thr_bright,
        min_area_bright, max_area, min_circularity, margin);
    printf("boxes: dark = %d, bright = %d\n", n_dark, n_bright);
    printf("[thr] blackhat=%.1f tophat=%.1f\n", thr_dark, thr_bright);

    const size_t slash = path.find_last_of("/\\");
    std::string stem = (slash == std::string::npos) ? path : path.substr(slash + 1);
    const size_t dot = stem.find_last_of('.');
    if (dot != std::string::npos) stem = stem.substr(0, dot);
    cv::imwrite("detect_vis_" + stem + ".png", dst);

    if (!no_wait)
    {
        cv::imshow("src", src);
        cv::imshow("mask", mask);
        cv::imshow("bin_dark", bin_dark);
        cv::imshow("blackhat", blackhat);
        cv::imshow("tophat_bright", tophat);
        cv::imshow("result", dst);
        cv::waitKey(0);
    }
    return 0;
}
