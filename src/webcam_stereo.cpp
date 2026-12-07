#include <GL/glew.h>
#include <System.h>
#include <opencv2/opencv.hpp>

#include <Eigen/Core>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

volatile std::sig_atomic_t running = 1;
void signalHandler(int) { running = 0; }

struct VoxelKey {
    int x, y, z;
    bool operator==(const VoxelKey& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct VoxelHash {
    std::size_t operator()(const VoxelKey& k) const {
        std::size_t h = std::hash<int>{}(k.x);
        h ^= std::hash<int>{}(k.y) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.z) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct Point3f { float x, y, z; };

static bool readMat(cv::FileStorage& fs, const std::string& key, cv::Mat& out) {
    fs[key] >> out;
    return !out.empty();
}

static bool writePLY(const std::string& path,
                     const std::unordered_map<VoxelKey, Point3f, VoxelHash>& voxels) {
    std::ofstream f(path);
    if (!f) return false;
    f << "ply\nformat ascii 1.0\n";
    f << "element vertex " << voxels.size() << "\n";
    f << "property float x\nproperty float y\nproperty float z\n";
    f << "end_header\n";
    for (const auto& item : voxels) {
        const auto& p = item.second;
        f << p.x << " " << p.y << " " << p.z << "\n";
    }
    return static_cast<bool>(f);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./webcam_stereo vocabulary.txt settings.yaml [device]\n";
        return 1;
    }

    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);

    const std::string vocabulary = argv[1];
    const std::string settings = argv[2];
    const std::string device = argc >= 4 ? argv[3] : "/dev/video4";

    constexpr int W = 2560, H = 800, EW = 1280, EH = 800;
    constexpr int PIXEL_STEP = 5;
    constexpr int FRAME_STEP = 5;
    constexpr float VOXEL_SIZE_M = 0.02f;

    // Read calibration from the ORB-SLAM3 settings file.
    cv::FileStorage fs(settings, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Cannot open settings: " << settings << "\n";
        return 1;
    }

    cv::Mat K1(3, 3, CV_64F), K2(3, 3, CV_64F);
    cv::Mat D1(1, 5, CV_64F), D2(1, 5, CV_64F);
    cv::Mat T_orb;
    if (!readMat(fs, "Stereo.T_c1_c2", T_orb)) {
        std::cerr << "Missing Stereo.T_c1_c2 in settings.\n";
        return 1;
    }

    K1 = (cv::Mat_<double>(3,3) <<
        (double)fs["Camera1.fx"], 0, (double)fs["Camera1.cx"],
        0, (double)fs["Camera1.fy"], (double)fs["Camera1.cy"],
        0, 0, 1);
    K2 = (cv::Mat_<double>(3,3) <<
        (double)fs["Camera2.fx"], 0, (double)fs["Camera2.cx"],
        0, (double)fs["Camera2.fy"], (double)fs["Camera2.cy"],
        0, 0, 1);

    D1 = (cv::Mat_<double>(1,5) <<
        (double)fs["Camera1.k1"], (double)fs["Camera1.k2"],
        (double)fs["Camera1.p1"], (double)fs["Camera1.p2"],
        (double)fs["Camera1.k3"]);
    D2 = (cv::Mat_<double>(1,5) <<
        (double)fs["Camera2.k1"], (double)fs["Camera2.k2"],
        (double)fs["Camera2.p1"], (double)fs["Camera2.p2"],
        (double)fs["Camera2.k3"]);

    // ORB-SLAM3's settings file stores T_c1_c2 in its expected convention.
    // OpenCV stereoRectify needs the transform from left camera to right camera.
    // The YAML stores Stereo.T_c1_c2 as a 32-bit float matrix,
    // while K1/K2 and D1/D2 above are 64-bit doubles.
    // OpenCV calibration functions require matching matrix types.
    cv::Mat T_orb64;
    T_orb.convertTo(T_orb64, CV_64F);

    cv::Mat T_lr = T_orb64.inv();
    cv::Mat R_lr = T_lr(cv::Rect(0, 0, 3, 3)).clone();
    cv::Mat t_lr = T_lr(cv::Rect(3, 0, 1, 3)).clone();

    cv::Mat R1, R2, P1, P2, Q;
    cv::stereoRectify(
        K1, D1, K2, D2, cv::Size(EW, EH),
        R_lr, t_lr, R1, R2, P1, P2, Q,
        cv::CALIB_ZERO_DISPARITY, 0, cv::Size(EW, EH)
    );

    cv::Mat map1x, map1y, map2x, map2y;
    cv::initUndistortRectifyMap(
        K1, D1, R1, P1, cv::Size(EW, EH),
        CV_32FC1, map1x, map1y
    );
    cv::initUndistortRectifyMap(
        K2, D2, R2, P2, cv::Size(EW, EH),
        CV_32FC1, map2x, map2y
    );

    // Dense stereo matcher. Tune numDisparities for the required near range.
    cv::Ptr<cv::StereoSGBM> matcher = cv::StereoSGBM::create(
        0, 160, 5, 8 * 1 * 25, 32 * 1 * 25,
        1, 31, 10, 100, 2, cv::StereoSGBM::MODE_SGBM_3WAY
    );

    cv::VideoCapture cap(device, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "Cannot open camera " << device << "\n";
        return 1;
    }
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, W);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, H);
    cap.set(cv::CAP_PROP_FPS, 25);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

    ORB_SLAM3::System slam(
        vocabulary, settings, ORB_SLAM3::System::STEREO, true
    );

    std::unordered_map<VoxelKey, Point3f, VoxelHash> fused;
    fused.reserve(500000);

    cv::Mat raw, left, right, leftGray, rightGray;
    cv::Mat rectL, rectR, disp16, disp32, xyz;
    const auto t0 = std::chrono::steady_clock::now();
    int frame = 0;

    std::cout << "Dense stereo running. Press Q/ESC or Ctrl+C to stop.\n";
    std::cout << "Voxel size: " << VOXEL_SIZE_M
              << " m; pixel step: " << PIXEL_STEP
              << "; integrate every " << FRAME_STEP << " frames.\n";

    while (running) {
        if (!cap.read(raw) || raw.empty()) break;
        if (raw.cols != W || raw.rows != H) {
            std::cerr << "Unexpected capture size: "
                      << raw.cols << "x" << raw.rows << "\n";
            break;
        }

        left = raw(cv::Rect(0, 0, EW, EH));
        right = raw(cv::Rect(EW, 0, EW, EH));
        cv::cvtColor(left, leftGray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(right, rightGray, cv::COLOR_BGR2GRAY);

        const double timestamp =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0
            ).count();

        // TrackStereo returns Tcw: world coordinates -> left-camera coordinates.
        Sophus::SE3f Tcw = slam.TrackStereo(leftGray, rightGray, timestamp);

        cv::remap(leftGray, rectL, map1x, map1y, cv::INTER_LINEAR);
        cv::remap(rightGray, rectR, map2x, map2y, cv::INTER_LINEAR);
        matcher->compute(rectL, rectR, disp16);
        disp16.convertTo(disp32, CV_32F, 1.0 / 16.0);
        cv::reprojectImageTo3D(disp32, xyz, Q, true, CV_32F);

        const int state = slam.GetTrackingState();
        const bool poseValid = Tcw.translation().allFinite();

        int validDepth = 0;
        if (frame % FRAME_STEP == 0 && poseValid && state == 2) {
            Eigen::Matrix3f R_rect_to_left;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    R_rect_to_left(r, c) =
                        static_cast<float>(R1.at<double>(c, r));
                }
            }

            const Sophus::SE3f Twc = Tcw.inverse();

            for (int y = 0; y < EH; y += PIXEL_STEP) {
                for (int x = 0; x < EW; x += PIXEL_STEP) {
                    const float d = disp32.at<float>(y, x);
                    if (!std::isfinite(d) || d < 1.0f) continue;

                    const cv::Vec3f p = xyz.at<cv::Vec3f>(y, x);
                    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
                        !std::isfinite(p[2]) || p[2] < 0.25f || p[2] > 8.0f)
                        continue;

                    // Q gives points in the rectified-left frame.
                    Eigen::Vector3f pRect(p[0], p[1], p[2]);
                    Eigen::Vector3f pLeft = R_rect_to_left * pRect;
                    Eigen::Vector3f pWorld = Twc * pLeft;

                    if (!pWorld.allFinite()) continue;

                    VoxelKey key {
                        static_cast<int>(std::floor(pWorld.x() / VOXEL_SIZE_M)),
                        static_cast<int>(std::floor(pWorld.y() / VOXEL_SIZE_M)),
                        static_cast<int>(std::floor(pWorld.z() / VOXEL_SIZE_M))
                    };

                    fused.emplace(key, Point3f{
                        pWorld.x(), pWorld.y(), pWorld.z()
                    });
                    ++validDepth;
                }
            }
        }

        if (frame % 15 == 0) {
            std::cout << "[FRAME " << frame << "] state=" << state
                      << " disparity-depth samples=" << validDepth
                      << " fused voxels=" << fused.size() << "\n";
        }

        // Depth preview: nearer valid depths are brighter.
        cv::Mat depth8, depthColor;
        disp32.convertTo(depth8, CV_8U, 2.0);
        cv::applyColorMap(depth8, depthColor, cv::COLORMAP_TURBO);
        // cv::imshow("Rectified Left", rectL);
        cv::imshow("Dense Stereo Depth (disparity view)", depthColor);

        int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;
        ++frame;
    }

    std::cout << "\nStopping capture and SLAM...\n";
    cap.release();
    cv::destroyAllWindows();
    slam.Shutdown();

    std::cout << "Writing fused dense surface cloud...\n";
    if (!writePLY("dense_stereo_voxels.ply", fused)) {
        std::cerr << "Failed to write dense_stereo_voxels.ply\n";
        return 1;
    }

    std::cout << "Saved dense_stereo_voxels.ply with "
              << fused.size() << " occupied surface voxels.\n";
    std::cout << "Done. These are observed surface voxels; absent voxels "
                 "are unknown, not confirmed free space.\n";
    return 0;
}
