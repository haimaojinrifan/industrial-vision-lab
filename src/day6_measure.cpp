// day6_measure.cpp —— CLI 外壳：解析参数 → 读图 → 调 vision::RectMeasurer → 打印。用法见 --help。
// 测量算法全在 include/vision/rect_measurer.h + src/vision/rect_measurer.cpp，这个文件不碰算法。
#include "vision/rect_measurer.h"
#include "vision/rect_self_test.h"
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using vision::kCardLongMm;
using vision::kCardShortMm;

static void runSingle(const std::string& imgPath, const vision::MeasureOptions& opt)
{
    cv::Mat src = cv::imread(imgPath);
    if (src.empty()) { std::cerr << "read fail: " << imgPath << "\n"; return; }
    vision::RectMeasurer m(opt);
    vision::RectResult   r;
    if (!m.measure(src, r)) { std::cout << r.notes; std::cerr << "no valid rectangle\n"; return; }
    std::cout << r.notes;
    vision::RectMeasurer cal(opt);                  // 卡片尺寸已知：长边当场定当量
    cal.calibrate(r, kCardLongMm, kCardShortMm);
    cal.report(r, std::cout, "SINGLE");

    const double predH  = r.shortPx * cal.scaleMmPerPx();
    const double errPct = (predH - kCardShortMm) / kCardShortMm * 100.0;
    std::cout << std::setprecision(3) << "        short edge predicted = " << predH
              << " mm  (truth " << kCardShortMm << ")  err = "
              << std::showpos << errPct << std::noshowpos << " %\n";
    cv::imwrite("measure_vis.png", r.vis);
    std::cout << "[vis] measure_vis.png\n";
}

static void runCalib(const std::string& imgPath, const vision::MeasureOptions& opt)
{
    cv::Mat src = cv::imread(imgPath);
    if (src.empty()) { std::cerr << "read fail: " << imgPath << "\n"; return; }
    vision::RectMeasurer m(opt);
    vision::RectResult   r;
    if (!m.measure(src, r)) { std::cout << r.notes; std::cerr << "calib: no valid rectangle\n"; return; }
    std::cout << r.notes;
    vision::RectMeasurer cal(opt);
    cal.calibrate(r, kCardLongMm, kCardShortMm);
    cal.report(r, std::cout, "CALIB");

    const double predH  = r.shortPx * cal.scaleMmPerPx();
    const double errPct = (predH - kCardShortMm) / kCardShortMm * 100.0;
    std::cout << std::setprecision(6) << "[CALIB RECT] scale = " << cal.scaleMmPerPx()
              << " mm/px   (from long edge " << kCardLongMm << " mm)\n";
    std::cout << std::setprecision(3) << "        short edge predicted = " << predH
              << " mm   err = " << std::showpos << errPct << std::noshowpos << " %\n";
    cv::imwrite("calib_vis.png", r.vis);
    std::cout << "[vis] calib_vis.png\n";
}

static bool runRectify(const std::string& imgPath, const vision::MeasureOptions& opt, bool portrait)
{
    cv::Mat src = cv::imread(imgPath);
    if (src.empty()) { std::cerr << "read fail: " << imgPath << "\n"; return false; }
    vision::RectMeasurer m(opt);
    vision::QuadResult   q;
    cv::Mat rect, H;
    if (!m.rectify(src, q, rect, H, portrait))
        { std::cout << q.notes; std::cerr << "rectify: no valid quad\n"; return false; }
    std::cout << q.notes;
    m.report(q, H, portrait, std::cout);
    cv::imwrite("rectified.png", rect);  cv::imwrite("rectify_vis.png", q.vis);
    std::cout << "[vis] rectify_vis.png  +  rectified.png\n";
    return true;
}

static void runBatch(const std::string& folder, const vision::MeasureOptions& opt, double scale)
{
    std::vector<vision::RectResult> batch;
    vision::MeasureOptions iopt = opt;  vision::RectMeasurer m(iopt);   // iopt 每张都要改
    int saved = 0;
    for (const auto& entry : fs::directory_iterator(folder))
    {
        const auto p   = entry.path();
        const auto ext = p.extension().string();
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg") continue;
        cv::Mat src = cv::imread(p.string());
        if (src.empty()) continue;
        iopt.wantVis = (saved < 3);  m.setOptions(iopt);   // 只有要存图的 3 张才拷整图
        vision::RectResult r;
        if (!m.measure(src, r))
            { std::cout << r.notes << "  skip " << p.filename().string() << " (no rect)\n"; continue; }
        std::cout << r.notes;
        if (saved < 3) cv::imwrite(cv::format("batch_vis_%02d.png", saved++), r.vis);
        if (batch.size() < 3)
            std::cout << "  ok " << p.filename().string()
                      << "  long=" << std::fixed << std::setprecision(2) << r.longPx
                      << "  short=" << r.shortPx << "\n";
        batch.push_back(r);
    }
    if (batch.size() < 2)
        { std::cerr << "need at least 2 valid images, got " << batch.size() << "\n"; return; }
    m.report(batch, std::cout, scale);
}

// 预览直到按下回车（开始拍）或 ESC（取消）；返回 false 表示用户取消
static bool previewUntilEnter(cv::VideoCapture& cap, const std::string& win)
{
    while (true)
    {
        cv::Mat frame;  cap >> frame;
        if (frame.empty()) { std::cerr << "camera read fail\n"; return false; }
        cv::putText(frame, "ENTER = start capture    ESC = quit", cv::Point(10, 25),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        cv::imshow(win, frame);
        const int k = cv::waitKey(1) & 0xFF;
        if (k == 13 || k == 10) return true;              // 回车（\r / \n 两种编码）
        if (k == 27) { std::cout << "capture cancelled\n"; return false; }
    }
}

// 两张之间保持预览刷新：既让用户看到画面，也把采集缓冲里的旧帧读掉
static bool previewFor(cv::VideoCapture& cap, const std::string& win, double sec,
                       const std::string& hint)
{
    const double t0 = static_cast<double>(cv::getTickCount());
    while (true)
    {
        cv::Mat frame;  cap >> frame;
        if (!frame.empty())
        {
            if (!hint.empty())
                cv::putText(frame, hint, cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                            cv::Scalar(0, 255, 0), 2);
            cv::imshow(win, frame);
        }
        if ((cv::waitKey(1) & 0xFF) == 27) { std::cout << "capture stopped by ESC\n"; return false; }
        if ((static_cast<double>(cv::getTickCount()) - t0) / cv::getTickFrequency() >= sec) return true;
    }
}

static void runCapture(const std::string& folder, int n, double exposure)
{
    fs::create_directories(folder);
    cv::VideoCapture cap(0, cv::CAP_DSHOW);
    if (!cap.isOpened()) { std::cerr << "camera open fail\n"; return; }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);  cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_AUTO_EXPOSURE, 0);  cap.set(cv::CAP_PROP_EXPOSURE, exposure);  // 手动曝光
    for (int i = 0; i < 10; ++i) { cv::Mat t; cap >> t; }   // 前几帧还是旧参数，丢掉

    const std::string win = "capture preview";
    cv::namedWindow(win, cv::WINDOW_AUTOSIZE);
    std::cout << "[capture] preview: ENTER = start, ESC = quit\n";

    bool ok = previewUntilEnter(cap, win);
    for (int i = 0; ok && i < n; ++i)
    {
        cv::Mat frame;  cap >> frame;
        if (frame.empty()) break;
        cv::Mat gray;  cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::Scalar mu, sd;  cv::meanStdDev(gray, mu, sd);
        double mx = 0;  cv::minMaxLoc(gray, nullptr, &mx);

        std::string name = folder + "/cap_" + std::to_string(i) + ".png";
        cv::imwrite(name, frame);
        std::cout << "saved " << name << "  " << frame.cols << "x" << frame.rows
                  << "  mean=" << std::fixed << std::setprecision(1) << mu[0]
                  << "  max=" << std::setprecision(0) << mx
                  << (mx >= 253 ? "   <-- CLIPPED, lower exposure" : "") << "\n";
        ok = previewFor(cap, win, 1.0,
                        "saved " + std::to_string(i + 1) + "/" + std::to_string(n) + "    ESC = stop");
    }
    cv::destroyWindow(win);
}

static void showHelp()
{
    std::cout << R"(
usage:
  --self-test                           all synthetic self tests, no image file needed
  --self-rect                           only the rectangle measure self test
  --self-homography                     only the quad + homography self test
  --capture <dir> <n> [exposure]        live preview; ENTER starts the n stills,
                                        ESC quits (default exposure -3)
  --single  <img> [--mode 3]            measure one image, writes measure_vis.png
  --calib   <img> [--mode 3]            print scale (mm/px), writes calib_vis.png
  --batch-fixed <dir> [--mode 3] [--scale s]   repeatability stats
  --rectify <img> [--mode 3]            warp the card to a 856x540 front view
                                        (10 px/mm), writes rectified.png
options:
  --mode 0|1|3    0 adaptive  1 black/top hat  3 otsu (default, for a big card)
  --scale <mm/px>
  --bright-target target is BRIGHTER than background (default: darker)
  --card-portrait the card is lying in portrait in the image (rotate the 4
                  source corners one step; needed when the rectified image
                  comes out stretched)
)";
}

int main(int argc, char** argv)
{
    std::string action, imgPath, folderPath;
    vision::MeasureOptions opt;
    int capN = 0;  double scale = 0.0, exposure = -3.0;  bool portrait = false;

    for (int i = 1; i < argc; ++i)
    {
        std::string s(argv[i]);
        if (s == "--single" && i + 1 < argc)      { action = "single"; imgPath = argv[++i]; }
        else if (s == "--calib" && i + 1 < argc)  { action = "calib";  imgPath = argv[++i]; }
        else if (s == "--batch-fixed" && i + 1 < argc) { action = "batch"; folderPath = argv[++i]; }
        else if (s == "--rectify" && i + 1 < argc) { action = "rectify"; imgPath = argv[++i]; }
        else if (s == "--capture" && i + 2 < argc)
        {
            action = "capture"; folderPath = argv[++i]; capN = std::stoi(argv[++i]);
            if (i + 1 < argc && argv[i + 1][0] != '-') exposure = std::stod(argv[++i]);
        }
        else if (s == "--self-rect")              { action = "self"; }
        else if (s == "--self-homography")        { action = "self-homography"; }
        else if (s == "--self-test")              { action = "self-test"; }
        else if (s == "--mode" && i + 1 < argc)   { opt.segMode = std::stoi(argv[++i]); }
        else if (s == "--scale" && i + 1 < argc)  { scale = std::stod(argv[++i]); }
        else if (s == "--exposure" && i + 1 < argc) { exposure = std::stod(argv[++i]); }
        else if (s == "--bright-target")          { opt.invert = false; }
        else if (s == "--card-portrait")          { portrait = true; }
    }
    if (action == "self")            { vision::runMeasureSelfTest(std::cout, "self"); return 0; }
    if (action == "self-homography") { return vision::runHomographySelfTest(std::cout, "self") ? 0 : 1; }
    if (action == "self-test")
    {
        bool ok = vision::runMeasureSelfTest(std::cout, "self");
        ok = vision::runCalibrationSelfTest(std::cout) && ok;
        ok = vision::runHomographySelfTest(std::cout, "self") && ok;
        std::cout << (ok ? "\n[SELF-TEST] PASS\n" : "\n[SELF-TEST] FAIL\n");
        return ok ? 0 : 1;
    }
    if (action == "capture") { runCapture(folderPath, capN, exposure); return 0; }
    if (action == "single")  { runSingle(imgPath, opt); return 0; }
    if (action == "calib")   { runCalib(imgPath, opt); return 0; }
    if (action == "batch")   { runBatch(folderPath, opt, scale); return 0; }
    if (action == "rectify") { return runRectify(imgPath, opt, portrait) ? 0 : 1; }
    showHelp();
    return 0;
}
