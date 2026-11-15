// rect_self_test.h —— 合成图自检：走 RectMeasurer 的公开接口，不读任何图片文件。
//
// 这些函数只做一件事：造一张尺寸已知的图，把库跑一遍，用真值判对错。
// 返回值 true = 通过。诊断文本写进调用方给的 ostream，本文件不碰 std::cout。
#pragma once

#include <ostream>
#include <string>

namespace vision {

// outPrefix 是可视化图的文件名前缀；空字符串 = 一个文件都不写。
// 库不往当前工作目录扔东西：要不要留证据、留在哪，是调用方决定的。
//   CLI: vision::runMeasureSelfTest(std::cout, "self");   -> self_rect.png
//   Qt : vision::runMeasureSelfTest(os);                  -> 不产生任何文件
bool runMeasureSelfTest(std::ostream& os, const std::string& outPrefix = "");

// 已知当量的标准件 -> calibrate -> 毫米闭环：mm 必须回到标称值。不产生文件。
bool runCalibrationSelfTest(std::ostream& os);

// 合成"斜拍"的卡片：检测 → 排序 → 单应 → 当量整条链路。
// outPrefix 非空时写出 <prefix>_homography_<case>_canvas.png / _rect.png 供肉眼复查。
bool runHomographySelfTest(std::ostream& os, const std::string& outPrefix = "");

} // namespace vision
