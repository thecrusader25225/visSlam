#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
constexpr int CAP_W = 2560;
constexpr int CAP_H = 800;
constexpr int CAM_W = CAP_W / 2;
constexpr int CAM_H = CAP_H;
constexpr int PROC_SCALE = 2;          // Process 640x400 per eye on the Pi 5.
constexpr int PROC_W = CAM_W / PROC_SCALE;
constexpr int PROC_H = CAM_H / PROC_SCALE;
constexpr int NUM_DISPARITIES = 96;    // Must be divisible by 16.
constexpr int BLOCK_SIZE = 5;
constexpr int POINT_STEP = 2;
constexpr float MIN_DEPTH_M = 0.25f;
constexpr float MAX_DEPTH_M = 8.0f;

bool writePly(const std::string& path, const std::vector<cv::Vec3f>& points) {
    std::ofstream out(path);
    if (!out) return false;
    out << "ply\nformat ascii 1.0\nelement vertex " << points.size()
        << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
    out << std::fixed << std::setprecision(5);
    for (const auto& p : points) out << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
    return static_cast<bool>(out);
}

cv::Mat toGray(const cv::Mat& src) {
    cv::Mat gray;
    if (src.channels() == 1) gray = src;
    else if (src.channels() == 3) cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    else if (src.channels() == 4) cv::cvtColor(src, gray, cv::COLOR_BGRA2GRAY);
    else throw std::runtime_error("Unsupported camera pixel format");
    return gray;
}
}

int main(int argc, char** argv) {
    const std::string device = argc > 1 ? argv[1] : "/dev/video4";
    const std::string calibration = argc > 2 ? argv[2] : "config/stereo_calibration.yml";

    cv::FileStorage fs(calibration, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Cannot open calibration file: " << calibration << '\n';
        return 1;
    }
    // Read the scalar calibration format in config/ov9281_stereo.yaml.
    auto readScalar = [&](const std::string& key, double& value) -> bool {
        const cv::FileNode node = fs[key];
        if (node.empty()) return false;
        node >> value;
        return true;
    };

    double fx1, fy1, cx1, cy1, k1_1, k2_1, p1_1, p2_1, k3_1;
    double fx2, fy2, cx2, cy2, k1_2, k2_2, p1_2, p2_2, k3_2;
    const bool intrinsicsOk =
        readScalar("Camera1.fx", fx1) && readScalar("Camera1.fy", fy1) &&
        readScalar("Camera1.cx", cx1) && readScalar("Camera1.cy", cy1) &&
        readScalar("Camera1.k1", k1_1) && readScalar("Camera1.k2", k2_1) &&
        readScalar("Camera1.p1", p1_1) && readScalar("Camera1.p2", p2_1) &&
        readScalar("Camera1.k3", k3_1) &&
        readScalar("Camera2.fx", fx2) && readScalar("Camera2.fy", fy2) &&
        readScalar("Camera2.cx", cx2) && readScalar("Camera2.cy", cy2) &&
        readScalar("Camera2.k1", k1_2) && readScalar("Camera2.k2", k2_2) &&
        readScalar("Camera2.p1", p1_2) && readScalar("Camera2.p2", p2_2) &&
        readScalar("Camera2.k3", k3_2);

    cv::Mat T_stereo;
    fs["Stereo.T_c1_c2"] >> T_stereo;
    if (!intrinsicsOk || T_stereo.empty() || T_stereo.rows != 4 || T_stereo.cols != 4) {
        std::cerr << "Calibration YAML must contain Camera1/Camera2 intrinsics and "
                     "a 4x4 Stereo.T_c1_c2 matrix.\n";
        return 1;
    }

    cv::Mat K1 = (cv::Mat_<double>(3,3) << fx1, 0.0, cx1, 0.0, fy1, cy1, 0.0, 0.0, 1.0);
    cv::Mat K2 = (cv::Mat_<double>(3,3) << fx2, 0.0, cx2, 0.0, fy2, cy2, 0.0, 0.0, 1.0);
    cv::Mat D1 = (cv::Mat_<double>(1,5) << k1_1, k2_1, p1_1, p2_1, k3_1);
    cv::Mat D2 = (cv::Mat_<double>(1,5) << k1_2, k2_2, p1_2, p2_2, k3_2);

    // This file's Stereo.T_c1_c2 has the conventional OpenCV stereo
    // extrinsics for left->right: X_right = R * X_left + T.
    // Its translation is approximately -61.77 mm along X.
    T_stereo.convertTo(T_stereo, CV_64F);
    cv::Mat R = T_stereo(cv::Rect(0, 0, 3, 3)).clone();
    cv::Mat T = T_stereo(cv::Rect(3, 0, 1, 3)).clone();

    // Scale intrinsics for the processing resolution; distortion and extrinsics stay unchanged.
    K1.convertTo(K1, CV_64F); K2.convertTo(K2, CV_64F);
    D1.convertTo(D1, CV_64F); D2.convertTo(D2, CV_64F);
    R.convertTo(R, CV_64F); T.convertTo(T, CV_64F);
    K1.at<double>(0,0) /= PROC_SCALE; K1.at<double>(1,1) /= PROC_SCALE;
    K1.at<double>(0,2) /= PROC_SCALE; K1.at<double>(1,2) /= PROC_SCALE;
    K2.at<double>(0,0) /= PROC_SCALE; K2.at<double>(1,1) /= PROC_SCALE;
    K2.at<double>(0,2) /= PROC_SCALE; K2.at<double>(1,2) /= PROC_SCALE;

    cv::Mat R1, R2, P1, P2, Q;
    cv::stereoRectify(K1, D1, K2, D2, cv::Size(PROC_W, PROC_H), R, T,
                      R1, R2, P1, P2, Q, cv::CALIB_ZERO_DISPARITY, 0.0,
                      cv::Size(PROC_W, PROC_H));
    cv::Mat map1x, map1y, map2x, map2y;
    cv::initUndistortRectifyMap(K1, D1, R1, P1, cv::Size(PROC_W, PROC_H),
                                CV_32FC1, map1x, map1y);
    cv::initUndistortRectifyMap(K2, D2, R2, P2, cv::Size(PROC_W, PROC_H),
                                CV_32FC1, map2x, map2y);

    const int p1 = 8 * BLOCK_SIZE * BLOCK_SIZE;
    const int p2 = 32 * BLOCK_SIZE * BLOCK_SIZE;
    auto matcher = cv::StereoSGBM::create(0, NUM_DISPARITIES, BLOCK_SIZE,
        p1, p2, 1, 31, 10, 100, 2, cv::StereoSGBM::MODE_SGBM_3WAY);
    matcher->setPreFilterCap(31);
    matcher->setUniquenessRatio(10);
    matcher->setSpeckleWindowSize(100);
    matcher->setSpeckleRange(2);

    cv::VideoCapture cap(device, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "Cannot open " << device << ". Check permissions and close other camera apps.\n";
        return 1;
    }
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, CAP_W);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAP_H);
    cap.set(cv::CAP_PROP_FPS, 25);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    const int actualW = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int actualH = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    std::cout << "Camera negotiated " << actualW << 'x' << actualH
              << " @ " << cap.get(cv::CAP_PROP_FPS) << " FPS\n";
    if (actualW != CAP_W || actualH != CAP_H) {
        std::cerr << "Expected 2560x800 side-by-side input; refusing mismatched geometry.\n";
        return 1;
    }

    std::cout << "Processing each eye at " << PROC_W << 'x' << PROC_H
              << "; depth range " << MIN_DEPTH_M << "-" << MAX_DEPTH_M
              << " m. Press S to save a point cloud, Q/ESC to quit.\n";

    cv::Mat raw, leftFull, rightFull, left, right, rectL, rectR;
    cv::Mat disparity16, disparity, xyz, depth8, depthColor, validMask;
    std::vector<cv::Vec3f> points;
    points.reserve((PROC_W / POINT_STEP) * (PROC_H / POINT_STEP));
    auto lastReport = std::chrono::steady_clock::now();
    int frames = 0;
    double fps = 0.0;

    while (true) {
        if (!cap.read(raw) || raw.empty()) {
            std::cerr << "Frame capture failed.\n";
            break;
        }
        if (raw.cols != CAP_W || raw.rows != CAP_H) {
            std::cerr << "Unexpected frame " << raw.cols << 'x' << raw.rows << '\n';
            break;
        }
        leftFull = raw(cv::Rect(0, 0, CAM_W, CAM_H));
        rightFull = raw(cv::Rect(CAM_W, 0, CAM_W, CAM_H));
        cv::Mat grayL = toGray(leftFull), grayR = toGray(rightFull);
        cv::resize(grayL, left, cv::Size(PROC_W, PROC_H), 0, 0, cv::INTER_AREA);
        cv::resize(grayR, right, cv::Size(PROC_W, PROC_H), 0, 0, cv::INTER_AREA);
        cv::remap(left, rectL, map1x, map1y, cv::INTER_LINEAR);
        cv::remap(right, rectR, map2x, map2y, cv::INTER_LINEAR);
        matcher->compute(rectL, rectR, disparity16);
        disparity16.convertTo(disparity, CV_32F, 1.0 / 16.0);
        cv::reprojectImageTo3D(disparity, xyz, Q, true, CV_32F);

        points.clear();
        int validCount = 0;
        for (int y = 0; y < PROC_H; y += POINT_STEP) {
            for (int x = 0; x < PROC_W; x += POINT_STEP) {
                const float d = disparity.at<float>(y, x);
                if (!std::isfinite(d) || d <= 0.5f) continue;
                const cv::Vec3f p = xyz.at<cv::Vec3f>(y, x);
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
                    !std::isfinite(p[2]) || p[2] < MIN_DEPTH_M || p[2] > MAX_DEPTH_M) continue;
                points.push_back(p);
                ++validCount;
            }
        }

        ++frames;
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - lastReport).count();
        if (elapsed >= 1.0) {
            fps = frames / elapsed;
            frames = 0;
            lastReport = now;
        }

        cv::Mat disparityVis;
        disparity.convertTo(disparityVis, CV_8U, 255.0 / NUM_DISPARITIES);
        cv::applyColorMap(disparityVis, depthColor, cv::COLORMAP_TURBO);
        cv::putText(depthColor, cv::format("FPS %.1f | valid points %zu", fps, points.size()),
                    cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    cv::Scalar(255,255,255), 2, cv::LINE_AA);
        cv::imshow("Stereo depth (colour = disparity)", depthColor);
        cv::imshow("Rectified left", rectL);

        const int key = cv::waitKey(1) & 0xff;
        if (key == 's' || key == 'S') {
            const std::string name = "stereo_depth_" + std::to_string(
                std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count()) + ".ply";
            if (writePly(name, points)) std::cout << "Saved " << name << " (" << points.size() << " points)\n";
            else std::cerr << "Failed to write " << name << '\n';
        }
        if (key == 'q' || key == 'Q' || key == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
