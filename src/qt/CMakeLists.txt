cmake_minimum_required(VERSION 3.21)
project(qt_skeleton LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Qt + OpenCV 桌面壳：单独配置单独构建（别和根目录工程共用构建目录）。
#
#   cmake -S src/qt -B build/qt-app -G Ninja ^
#         -DCMAKE_PREFIX_PATH=E:/Qt/6.11.0/mingw_64 ^
#         -DCMAKE_C_COMPILER=E:/Qt/Tools/mingw1310_64/bin/gcc.exe ^
#         -DCMAKE_CXX_COMPILER=E:/Qt/Tools/mingw1310_64/bin/g++.exe
#   cmake --build build/qt-app
#
# 必须用 Qt 自带的 mingw1310（GCC 13.1 / posix 线程 / msvcrt / SEH）：
# Qt 的 DLL 就是用这套编的，OpenCV（vision-deps）也已经用同一套重编过，
# 所以 std::mutex 等类型的布局两边一致（都是 8 字节）。
# 不要换回 vcpkg 的 x64-mingw-dynamic —— 那是 GCC 15.2 / win32 线程，
# std::mutex 是 40 字节，跨 DLL 用 std::condition_variable 会死锁。
# ---------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# vcpkg 的 x64-mingw-dynamic 是 GCC 15.2 / win32 线程编的，和 Qt 的 std::mutex
# 布局（40 vs 8 字节）对不上。这里用同一套 mingw1310 从源码重编的 OpenCV。
set(OpenCV_DIR "C:/Users/cxk/vision-deps/install/x64/mingw/lib" CACHE PATH
    "OpenCV 的 CMake 配置目录（必须和 Qt 用同一套工具链编出来）")

find_package(Qt6 REQUIRED COMPONENTS Widgets)
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

# ---------------------------------------------------------------------------
# 测量算法库：用和 Qt 目标相同的编译器重编一份，不复用 build/ 里
# GCC 15.2 生成的静态库。
# ---------------------------------------------------------------------------
add_library(vision_core STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../vision/rect_measurer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vision/rect_self_test.cpp)
target_include_directories(vision_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(vision_core PUBLIC ${OpenCV_LIBS})

add_executable(qt_skeleton
    main.cpp
    mainwindow.cpp
    mainwindow.h)

target_link_libraries(qt_skeleton PRIVATE Qt6::Widgets vision_core ${OpenCV_LIBS})

# ---------------------------------------------------------------------------
# 运行时部署
# ---------------------------------------------------------------------------
# Qt 运行时/平台插件 + OpenCV DLL 及其依赖 + libstdc++/libgcc/libwinpthread
# （取自 mingw1310，和 Qt 保持一致）。合成一条自定义命令，见 deploy_qt.cmake。
if(WIN32)
    set(_windeployqt "")
    if(TARGET Qt6::windeployqt)
        set(_windeployqt "$<TARGET_FILE:Qt6::windeployqt>")
    endif()

    set(_runtime_dirs)
    if(OpenCV_INSTALL_PATH)
        list(APPEND _runtime_dirs "${OpenCV_INSTALL_PATH}/bin"
                                  "${OpenCV_INSTALL_PATH}/debug/bin")
    endif()
    # OpenCV DLL 的实际目录：直接从导入目标取，兼容不同 install 布局
    # （vcpkg 是 <prefix>/bin，源码安装是 <prefix>/x64/mingw/bin）
    get_target_property(_ocv_core_dll opencv_core IMPORTED_LOCATION_RELEASE)
    if(NOT _ocv_core_dll)
        get_target_property(_ocv_core_dll opencv_core IMPORTED_LOCATION)
    endif()
    if(_ocv_core_dll)
        get_filename_component(_ocv_bin "${_ocv_core_dll}" DIRECTORY)
        list(APPEND _runtime_dirs "${_ocv_bin}")
    endif()
    get_filename_component(_compiler_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    list(APPEND _runtime_dirs "${_compiler_bin}")

    # 不要把参数直接拼到 POST_BUILD 命令行上：Ninja 会把命令塞进
    # cmd /C "cd /D ... && ..." ，带引号的 -DSEARCH_DIRS 会把嵌套引号拆坏。
    # 改成生成一个脚本，命令行里只剩一个路径。
    string(REPLACE ";" "|" _search_joined "${_runtime_dirs}")
    set(_deploy_script "${CMAKE_CURRENT_BINARY_DIR}/deploy_$<CONFIG>.cmake")
    file(GENERATE OUTPUT "${_deploy_script}" CONTENT
"set(EXE \"$<TARGET_FILE:qt_skeleton>\")
set(DEST \"$<TARGET_FILE_DIR:qt_skeleton>\")
set(WINDEPLOYQT \"${_windeployqt}\")
set(SEARCH_DIRS \"${_search_joined}\")
include(\"${CMAKE_CURRENT_SOURCE_DIR}/deploy_qt.cmake\")
")

    add_custom_command(TARGET qt_skeleton POST_BUILD
        COMMAND ${CMAKE_COMMAND} -P ${_deploy_script}
        COMMENT "Deploying Qt + OpenCV runtime for qt_skeleton"
        VERBATIM)
endif()
