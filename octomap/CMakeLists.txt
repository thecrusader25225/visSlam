
cmake_minimum_required(VERSION 3.16)

project(stereo_octomap LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# ------------------------------------------------
# ORB-SLAM3 installation
# ------------------------------------------------

if(NOT DEFINED ORB_SLAM3_ROOT)
    set(
        ORB_SLAM3_ROOT
        "$ENV{HOME}/slam/ORB_SLAM3"
        CACHE PATH "ORB-SLAM3 source directory"
    )
endif()

get_filename_component(
    ORB_SLAM3_ROOT
    "${ORB_SLAM3_ROOT}"
    ABSOLUTE
)

set(ORB_SLAM3_LIBRARY
    "${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so"
)

if(NOT EXISTS "${ORB_SLAM3_LIBRARY}")
    message(FATAL_ERROR
        "ORB-SLAM3 library not found: ${ORB_SLAM3_LIBRARY}\n"
        "Build ORB-SLAM3 first."ctomap$ pkg-config --modversion epoxy
pkg-config --cflags --libs epoxy
1.5.10
-lepoxy
(venv) xenoz@xenobook:~/slam/octomap$ 
    )
endif()

if(NOT EXISTS "${ORB_SLAM3_ROOT}/include/System.h")
    message(FATAL_ERROR
        "ORB-SLAM3 System.h not found under ${ORB_SLAM3_ROOT}"
    )
endif()

# ------------------------------------------------
# Dependencies
# ------------------------------------------------

find_package(OpenCV 4.4 REQUIRED COMPONENTS
    core
    imgproc
    highgui
    videoio
    calib3d
    flann
)

find_package(Eigen3 3.1 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(EPOXY REQUIRED IMPORTED_TARGET epoxy)
find_path(
    OCTOMAP_INCLUDE_DIR
    NAMES octomap/OcTree.h
    REQUIRED
)

find_library(
    OCTOMAP_LIBRARY
    NAMES octomap
    REQUIRED
)

find_library(
    OCTOMATH_LIBRARY
    NAMES octomath
    REQUIRED
)

# ------------------------------------------------
# ORB-SLAM3 dependencies and include paths
# ------------------------------------------------

set(ORB_INCLUDE_DIRS
    "${ORB_SLAM3_ROOT}"
    "${ORB_SLAM3_ROOT}/include"
    "${ORB_SLAM3_ROOT}/include/CameraModels"
    "${ORB_SLAM3_ROOT}/Thirdparty/Sophus"
    "${ORB_SLAM3_ROOT}/Thirdparty/DBoW2"
    "${ORB_SLAM3_ROOT}/Thirdparty/g2o"
)

foreach(dir ${ORB_INCLUDE_DIRS})
    if(NOT EXISTS "${dir}")
        message(FATAL_ERROR "ORB-SLAM3 include directory missing: ${dir}")
    endif()
endforeach()

# ------------------------------------------------
# Executable
# ------------------------------------------------

add_executable(stereo_depth
    src/stereo_depth.cpp
)

target_include_directories(stereo_depth PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
    ${OCTOMAP_INCLUDE_DIR}
    ${ORB_INCLUDE_DIRS}
)

target_compile_definitions(stereo_depth PRIVATE HAVE_EPOXY)

target_link_libraries(stereo_depth PRIVATE
    ${OpenCV_LIBS}
    ${OCTOMAP_LIBRARY}
    ${OCTOMATH_LIBRARY}
    "${ORB_SLAM3_LIBRARY}"
    PkgConfig::EPOXY
    pango_core
    pango_opengl
    pango_display
    pthread
)

target_compile_options(stereo_depth PRIVATE
    -O3
    -Wall
    -Wextra
)

# ------------------------------------------------
# Runtime shared-library lookup
# ------------------------------------------------

set_target_properties(stereo_depth PROPERTIES
    BUILD_RPATH
    "${ORB_SLAM3_ROOT}/lib;${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib;${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib"

    INSTALL_RPATH
    "${ORB_SLAM3_ROOT}/lib;${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib;${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib"
)
