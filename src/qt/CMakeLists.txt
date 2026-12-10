cmake_minimum_required(VERSION 3.21)
project(qt_skeleton LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Qt + OpenCV + ONNX Runtime + SQLite 工业零件缺陷检测桌面端
#
#   cmake -S src/qt -B build/qt-app -G Ninja ^
#         -DCMAKE_PREFIX_PATH=E:/Qt/6.11.0/mingw_64 ^
#         -DCMAKE_C_COMPILER=E:/Qt/Tools/mingw1310_64/bin/gcc.exe ^
#         -DCMAKE_CXX_COMPILER=E:/Qt/Tools/mingw1310_64/bin/g++.exe
#   cmake --build build/qt-app
#
# 必须用 Qt 自带的 mingw1310（GCC 13.1 / posix 线程 / msvcrt / SEH）：
# Qt 的 DLL 和自编 OpenCV 都用这套工具链；ONNX Runtime 导出纯 C ABI，
# MinGW 可直接链接 onnxruntime.dll 并使用 header-only 的 onnxruntime_cxx_api.h。
# ---------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(OpenCV_DIR "C:/Users/cxk/vision-deps/install/x64/mingw/lib" CACHE PATH
    "OpenCV 的 CMake 配置目录（必须和 Qt 用同一套工具链编出来）")
set(ONNXRUNTIME_ROOT "C:/Users/cxk/vision-deps/onnxruntime" CACHE PATH
    "ONNX Runtime Windows x64 SDK 根目录（含 include/ 和 lib/onnxruntime.dll）")

find_package(Qt6 REQUIRED COMPONENTS Widgets Sql)
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

set(ORT_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
set(ORT_DLL         "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll")
if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h" OR NOT EXISTS "${ORT_DLL}")
    message(FATAL_ERROR "未找到 ONNX Runtime SDK，请检查 ONNXRUNTIME_ROOT=${ONNXRUNTIME_ROOT}")
endif()
message(STATUS "ONNX Runtime from ${ONNXRUNTIME_ROOT}")

# ---------------------------------------------------------------------------
# vision_core —— 纯 C++ 视觉算法库（传统测量 + OpenCV 预处理 + ONNX YOLO 推理）
# ---------------------------------------------------------------------------
add_library(vision_core STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../vision/rect_measurer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vision/rect_self_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vision/preprocessor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vision/yolo_detector.cpp)
target_include_directories(vision_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${ORT_INCLUDE_DIR})
# MinGW 可直接链接 onnxruntime.dll（纯 C ABI，避免 MSVC .lib 格式差异）
target_link_libraries(vision_core PUBLIC ${OpenCV_LIBS} "${ORT_DLL}")

# ---------------------------------------------------------------------------
# 主桌面程序：Qt6 多线程工业缺陷检测系统
# ---------------------------------------------------------------------------
add_executable(qt_skeleton
    main.cpp
    mainwindow.cpp
    mainwindow.h
    defect_database.cpp
    defect_database.h
    inspection_worker.cpp
    inspection_worker.h)

target_link_libraries(qt_skeleton PRIVATE
    Qt6::Widgets
    Qt6::Sql
    vision_core
    ${OpenCV_LIBS})

# ---------------------------------------------------------------------------
# 自动化端到端闭环自检程序（无头模式：OpenCV 预处理 -> ONNX YOLO -> SQLite）
# ---------------------------------------------------------------------------
add_executable(vision_e2e_test
    e2e_test.cpp
    defect_database.cpp
    defect_database.h)

target_link_libraries(vision_e2e_test PRIVATE
    Qt6::Core
    Qt6::Sql
    vision_core
    ${OpenCV_LIBS})

# ---------------------------------------------------------------------------
# 运行时部署（Qt Widgets + Qt6Sql/qsqlite + OpenCV + ONNX Runtime + MinGW 运行库）
# ---------------------------------------------------------------------------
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
    get_target_property(_ocv_core_dll opencv_core IMPORTED_LOCATION_RELEASE)
    if(NOT _ocv_core_dll)
        get_target_property(_ocv_core_dll opencv_core IMPORTED_LOCATION)
    endif()
    if(_ocv_core_dll)
        get_filename_component(_ocv_bin "${_ocv_core_dll}" DIRECTORY)
        list(APPEND _runtime_dirs "${_ocv_bin}")
    endif()
    list(APPEND _runtime_dirs "${ONNXRUNTIME_ROOT}/lib")
    get_filename_component(_compiler_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    list(APPEND _runtime_dirs "${_compiler_bin}")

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
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_DLL}" "$<TARGET_FILE_DIR:qt_skeleton>"
        COMMAND ${CMAKE_COMMAND} -P ${_deploy_script}
        COMMENT "Deploying Qt + OpenCV + ONNX Runtime for qt_skeleton"
        VERBATIM)
    if(EXISTS "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_shared.dll")
        add_custom_command(TARGET qt_skeleton POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_shared.dll"
                    "$<TARGET_FILE_DIR:qt_skeleton>"
            VERBATIM)
    endif()
endif()
