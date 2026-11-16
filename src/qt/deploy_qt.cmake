# Qt + OpenCV 运行时部署（由 CMakeLists.txt 的 POST_BUILD 调用）
#
#   EXE          —— 目标可执行文件
#   DEST         —— 输出目录
#   WINDEPLOYQT  —— windeployqt 路径（可为空：没找到就跳过 Qt 部分）
#   SEARCH_DIRS  —— OpenCV / 编译器 bin 目录，用 | 分隔
#
# 两个动作合成一个 cmake -P 调用：如果拆成两条 POST_BUILD COMMAND，
# CMake 会把它们串进同一个 cmd /C 里，嵌套引号会把 -DSEARCH_DIRS 的
# 值切碎（表现为 "'C:' is not recognized"）。

if(WINDEPLOYQT AND EXISTS "${WINDEPLOYQT}")
    execute_process(
        COMMAND "${WINDEPLOYQT}" --no-translations --no-compiler-runtime "${EXE}"
        RESULT_VARIABLE _wdq_result)
    if(NOT _wdq_result EQUAL 0)
        message(FATAL_ERROR "windeployqt failed with ${_wdq_result}")
    endif()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/copy_runtime_dlls.cmake")
