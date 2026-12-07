
cmake_minimum_required(VERSION 3.10)
project(orbslam3_webcam LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

if(NOT DEFINED ORB_SLAM3_ROOT)
    message(FATAL_ERROR "Pass -DORB_SLAM3_ROOT=/absolute/path/to/ORB_SLAM3")
endif()

find_package(OpenCV 4.4 REQUIRED)
find_package(Eigen3 3.1 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc highgui videoio calib3d)

find_library(PANGOLIN_DISPLAY
    NAMES pango_display
    PATHS /usr/local/lib
    REQUIRED
)

find_library(PANGOLIN_CORE
    NAMES pango_core
    PATHS /usr/local/lib
    REQUIRED
)

find_library(PANGOLIN_OPENGL
    NAMES pango_opengl
    PATHS /usr/local/lib
    REQUIRED
)

set(ORB_LIB "${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so")

if(NOT EXISTS "${ORB_LIB}")
    message(FATAL_ERROR "Cannot find ${ORB_LIB}. Build ORB-SLAM3 first.")
endif()

# Shared include directories
set(ORB_INCLUDE_DIRS
    "${ORB_SLAM3_ROOT}"
    "${ORB_SLAM3_ROOT}/include"
    "${ORB_SLAM3_ROOT}/include/CameraModels"
    "${ORB_SLAM3_ROOT}/Thirdparty/Sophus"
    ${EIGEN3_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

# Shared libraries
set(ORB_LINK_LIBRARIES
    "${ORB_LIB}"
    ${OpenCV_LIBS}
    GLEW::GLEW
    OpenGL::GL
    "${PANGOLIN_DISPLAY}"
    "${PANGOLIN_OPENGL}"
    "${PANGOLIN_CORE}"
    pthread
)

# Monocular executable
add_executable(webcam_mono src/webcam_mono.cpp)

# Stereo executable
add_executable(webcam_stereo src/webcam_stereo.cpp)

add_executable(stereo_depth src/stereo_depth.cpp)

# Configure both targets identically
foreach(target webcam_mono webcam_stereo)

    target_include_directories(${target} PRIVATE
        ${ORB_INCLUDE_DIRS}
    )

    target_link_libraries(${target} PRIVATE
        ${ORB_LINK_LIBRARIES}
    )

    target_link_libraries(stereo_depth PRIVATE ${OpenCV_LIBS})
    target_compile_options(stereo_depth PRIVATE -O3 -Wall -Wextra -Wpedantic)

    set_target_properties(${target} PROPERTIES
        BUILD_RPATH
        "${ORB_SLAM3_ROOT}/lib;${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib;${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib"

        INSTALL_RPATH
        "${ORB_SLAM3_ROOT}/lib;${ORB_SLAM3_ROOT}/Thirdparty/DBoW2/lib;${ORB_SLAM3_ROOT}/Thirdparty/g2o/lib"
    )

endforeach()
