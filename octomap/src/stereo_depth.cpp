#include <fstream>
#include <iomanip>
#include <opencv2/opencv.hpp>
#include <System.h>

#include <octomap/OcTree.h>
#include <octomap/Pointcloud.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int CAP_W = 2560;
constexpr int CAP_H = 800;

constexpr int CAM_W = 1280;
constexpr int CAM_H = 800;

constexpr int SCALE = 2;
constexpr int W = CAM_W / SCALE;
constexpr int H = CAM_H / SCALE;

constexpr int NUM_DISPARITIES = 96;
constexpr int BLOCK_SIZE = 5;
constexpr int POINT_STEP = 3;

constexpr float MIN_DEPTH = 0.5f;
constexpr float MAX_DEPTH = 12.0f;

constexpr float LR_MAX_ERROR = 1.0f;
constexpr float MIN_TEXTURE = 2.0f;

constexpr float DISPARITY_SIGMA = 0.5f;
constexpr float MAX_DEPTH_SIGMA = 0.20f;

constexpr float MAP_RESOLUTION = 0.05f;
constexpr float MAP_MAX_RANGE = 12.0f;

using Clock = std::chrono::steady_clock;

cv::Mat toGray(const cv::Mat& src) {
    cv::Mat gray;

    if (src.channels() == 1)
        gray = src;
    else if (src.channels() == 3)
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    else if (src.channels() == 4)
        cv::cvtColor(src, gray, cv::COLOR_BGRA2GRAY);
    else
        throw std::runtime_error("Unsupported camera format");

    return gray;
}

bool readCalibration(
    const std::string& path,
    cv::Mat& K1,
    cv::Mat& K2,
    cv::Mat& D1,
    cv::Mat& D2,
    cv::Mat& R,
    cv::Mat& T
) {
    cv::FileStorage fs(path, cv::FileStorage::READ);

    if (!fs.isOpened()) {
        std::cerr << "Cannot open calibration: " << path << '\n';
        return false;
    }

    auto read = [&](const std::string& key, double& value) {
        cv::FileNode node = fs[key];

        if (node.empty())
            return false;

        node >> value;
        return true;
    };

    double fx1, fy1, cx1, cy1;
    double fx2, fy2, cx2, cy2;

    double k1_1, k2_1, p1_1, p2_1, k3_1;
    double k1_2, k2_2, p1_2, p2_2, k3_2;

    bool ok =
        read("Camera1.fx", fx1) &&
        read("Camera1.fy", fy1) &&
        read("Camera1.cx", cx1) &&
        read("Camera1.cy", cy1) &&

        read("Camera1.k1", k1_1) &&
        read("Camera1.k2", k2_1) &&
        read("Camera1.p1", p1_1) &&
        read("Camera1.p2", p2_1) &&
        read("Camera1.k3", k3_1) &&

        read("Camera2.fx", fx2) &&
        read("Camera2.fy", fy2) &&
        read("Camera2.cx", cx2) &&
        read("Camera2.cy", cy2) &&

        read("Camera2.k1", k1_2) &&
        read("Camera2.k2", k2_2) &&
        read("Camera2.p1", p1_2) &&
        read("Camera2.p2", p2_2) &&
        read("Camera2.k3", k3_2);

    fs["Stereo.T_c1_c2"] >> T;

    if (!ok || T.empty() || T.rows != 4 || T.cols != 4) {
        std::cerr << "Invalid stereo calibration YAML\n";
        return false;
    }

    K1 = (cv::Mat_<double>(3, 3) <<
        fx1, 0, cx1,
        0, fy1, cy1,
        0, 0, 1
    );

    K2 = (cv::Mat_<double>(3, 3) <<
        fx2, 0, cx2,
        0, fy2, cy2,
        0, 0, 1
    );

    D1 = (cv::Mat_<double>(1, 5) <<
        k1_1, k2_1, p1_1, p2_1, k3_1
    );

    D2 = (cv::Mat_<double>(1, 5) <<
        k1_2, k2_2, p1_2, p2_2, k3_2
    );

    T.convertTo(T, CV_64F);

    R = T(cv::Rect(0, 0, 3, 3)).clone();
    T = T(cv::Rect(3, 0, 1, 3)).clone();

    // Calibration is at 1280x800 per camera.
    // Processing is at 640x400.
    K1.at<double>(0, 0) /= SCALE;
    K1.at<double>(1, 1) /= SCALE;
    K1.at<double>(0, 2) /= SCALE;
    K1.at<double>(1, 2) /= SCALE;

    K2.at<double>(0, 0) /= SCALE;
    K2.at<double>(1, 1) /= SCALE;
    K2.at<double>(0, 2) /= SCALE;
    K2.at<double>(1, 2) /= SCALE;

    return true;
}

// ORB-SLAM3 receives already rectified images.
// Therefore use the rectified camera model, not the original
// distorted pinhole calibration.
bool writeOrbSettings(
    const std::string& path,
    const cv::Mat& P1,
    const cv::Mat& P2,
    const cv::Mat& R1,
    const cv::Mat& R2,
    const cv::Mat& R,
    const cv::Mat& T,
    float baseline
) {
    std::ofstream fs(path);

    if (!fs.is_open()) {
        std::cerr << "Cannot write ORB settings: "
                  << path << '\n';
        return false;
    }

    // Transform original stereo extrinsics into rectified coordinates.
    cv::Mat Rrect = R2 * R * R1.t();
    cv::Mat Trect = R2 * T;

    Rrect.convertTo(Rrect, CV_64F);
    Trect.convertTo(Trect, CV_64F);

    fs << "%YAML:1.0\n";
    fs << "---\n";
    fs << std::fixed << std::setprecision(10);

    fs << "File.version: \"1.0\"\n";
    fs << "Camera.type: \"PinHole\"\n";

    // Rectified Camera 1 intrinsics.
    fs << "Camera1.fx: " << P1.at<double>(0, 0) << '\n';
    fs << "Camera1.fy: " << P1.at<double>(1, 1) << '\n';
    fs << "Camera1.cx: " << P1.at<double>(0, 2) << '\n';
    fs << "Camera1.cy: " << P1.at<double>(1, 2) << '\n';

    // Rectified Camera 2 intrinsics.
    fs << "Camera2.fx: " << P2.at<double>(0, 0) << '\n';
    fs << "Camera2.fy: " << P2.at<double>(1, 1) << '\n';
    fs << "Camera2.cx: " << P2.at<double>(0, 2) << '\n';
    fs << "Camera2.cy: " << P2.at<double>(1, 2) << '\n';

    // Rectified images have zero residual distortion.
    for (int camera = 1; camera <= 2; ++camera) {
        fs << "Camera" << camera << ".k1: 0.0\n";
        fs << "Camera" << camera << ".k2: 0.0\n";
        fs << "Camera" << camera << ".p1: 0.0\n";
        fs << "Camera" << camera << ".p2: 0.0\n";
        fs << "Camera" << camera << ".k3: 0.0\n";
    }

    fs << "Camera.width: " << W << '\n';
    fs << "Camera.height: " << H << '\n';
    fs << "Camera.fps: 25\n";
    fs << "Camera.RGB: 0\n";

    fs << "Stereo.b: " << baseline << '\n';
    fs << "Stereo.ThDepth: 40.0\n";

    // Mandatory 4x4 rectified stereo transformation.
    fs << "Stereo.T_c1_c2: !!opencv-matrix\n";
    fs << "   rows: 4\n";
    fs << "   cols: 4\n";
    fs << "   dt: d\n";
    fs << "   data: [";

    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            double value;

            if (r < 3 && c < 3)
                value = Rrect.at<double>(r, c);
            else if (r < 3 && c == 3)
                value = Trect.at<double>(r, 0);
            else
                value = (r == 3 && c == 3) ? 1.0 : 0.0;

            fs << value;

            if (r != 3 || c != 3)
                fs << ", ";
        }
    }

    fs << "]\n";

    fs << "ORBextractor.nFeatures: 2500\n";
    fs << "ORBextractor.scaleFactor: 1.2\n";
    fs << "ORBextractor.nLevels: 8\n";
    fs << "ORBextractor.iniThFAST: 20\n";
    fs << "ORBextractor.minThFAST: 7\n";

    fs << "Viewer.KeyFrameSize: 0.05\n";
    fs << "Viewer.KeyFrameLineWidth: 1.0\n";
    fs << "Viewer.GraphLineWidth: 0.9\n";
    fs << "Viewer.PointSize: 2.0\n";
    fs << "Viewer.CameraSize: 0.08\n";
    fs << "Viewer.CameraLineWidth: 3.0\n";

    fs << "Viewer.ViewpointX: 0.0\n";
    fs << "Viewer.ViewpointY: -0.7\n";
    fs << "Viewer.ViewpointZ: -1.8\n";
    fs << "Viewer.ViewpointF: 500.0\n";

    fs.close();

    return fs.good();
}

std::shared_ptr<cv::StereoSGBM> makeMatcher(int minDisparity) {
    const int p1 = 8 * BLOCK_SIZE * BLOCK_SIZE;
    const int p2 = 32 * BLOCK_SIZE * BLOCK_SIZE;

    auto matcher = cv::StereoSGBM::create(
        minDisparity,
        NUM_DISPARITIES,
        BLOCK_SIZE,
        p1,
        p2,
        1,
        31,
        10,
        100,
        2,
        cv::StereoSGBM::MODE_SGBM_3WAY
    );

    matcher->setPreFilterCap(31);
    matcher->setUniquenessRatio(10);
    matcher->setSpeckleWindowSize(100);
    matcher->setSpeckleRange(2);

    return matcher;
}

// Convert ORB-SLAM3's Tcw into Twc.
// Tcw transforms world coordinates into camera coordinates.
// Twc transforms camera coordinates into world coordinates.
bool getCameraPose(
    const cv::Mat& Tcw,
    cv::Mat& Twc
) {
    if (Tcw.empty() || Tcw.rows != 4 || Tcw.cols != 4)
        return false;

    cv::Mat pose;

    Tcw.convertTo(pose, CV_64F);

    if (!cv::checkRange(pose))
        return false;

    Twc = pose.inv();

    return cv::checkRange(Twc);
}

octomap::point3d transformPoint(
    const cv::Mat& Twc,
    const cv::Point3f& p
) {
    const double x =
        Twc.at<double>(0, 0) * p.x +
        Twc.at<double>(0, 1) * p.y +
        Twc.at<double>(0, 2) * p.z +
        Twc.at<double>(0, 3);

    const double y =
        Twc.at<double>(1, 0) * p.x +
        Twc.at<double>(1, 1) * p.y +
        Twc.at<double>(1, 2) * p.z +
        Twc.at<double>(1, 3);

    const double z =
        Twc.at<double>(2, 0) * p.x +
        Twc.at<double>(2, 1) * p.y +
        Twc.at<double>(2, 2) * p.z +
        Twc.at<double>(2, 3);

    return octomap::point3d(
        static_cast<float>(x),
        static_cast<float>(y),
        static_cast<float>(z)
    );
}

octomap::point3d cameraOrigin(const cv::Mat& Twc) {
    return octomap::point3d(
        static_cast<float>(Twc.at<double>(0, 3)),
        static_cast<float>(Twc.at<double>(1, 3)),
        static_cast<float>(Twc.at<double>(2, 3))
    );
}

bool saveMap(
    octomap::OcTree& tree,
    const std::string& prefix
) {
    tree.updateInnerOccupancy();

    const std::string binaryPath = prefix + ".bt";
    const std::string fullPath = prefix + ".ot";

    const bool binaryOk = tree.writeBinary(binaryPath);
    const bool fullOk = tree.write(fullPath);

    if (binaryOk)
        std::cout << "Saved binary map: " << binaryPath << '\n';

    if (fullOk)
        std::cout << "Saved full map: " << fullPath << '\n';

    return binaryOk && fullOk;
}

} // namespace

int main(int argc, char** argv) {
    const std::string device =
        argc > 1 ? argv[1] : "/dev/video4";

    const std::string calibration =
        argc > 2 ? argv[2] : "config/ov9281_stereo.yaml";

    const std::string orbRoot =
        argc > 3 ? argv[3] : std::string(std::getenv("HOME")) + "/slam/ORB_SLAM3";

    const std::string vocabulary =
        orbRoot + "/Vocabulary/ORBvoc.txt";

    const std::string orbSettings =
        "/tmp/ov9281_orb_rectified.yaml";

    // ---------------------------------------------------------
    // 1. Load stereo calibration
    // ---------------------------------------------------------

    cv::Mat K1, K2, D1, D2, R, T;

    if (!readCalibration(
        calibration,
        K1, K2, D1, D2, R, T
    )) {
        return 1;
    }

    const float baseline =
        static_cast<float>(cv::norm(T));

    if (!std::isfinite(baseline) || baseline <= 0.001f) {
        std::cerr << "Invalid stereo baseline\n";
        return 1;
    }

    std::cout << "Stereo baseline: "
              << baseline << " m\n";

    // ---------------------------------------------------------
    // 2. Stereo rectification
    // ---------------------------------------------------------

    cv::Mat R1, R2, P1, P2, Q;

    cv::stereoRectify(
        K1, D1,
        K2, D2,
        cv::Size(W, H),
        R, T,
        R1, R2,
        P1, P2,
        Q,
        cv::CALIB_ZERO_DISPARITY,
        0.0,
        cv::Size(W, H)
    );

    cv::Mat map1x, map1y;
    cv::Mat map2x, map2y;

    cv::initUndistortRectifyMap(
        K1, D1, R1, P1,
        cv::Size(W, H),
        CV_32FC1,
        map1x, map1y
    );

    cv::initUndistortRectifyMap(
        K2, D2, R2, P2,
        cv::Size(W, H),
        CV_32FC1,
        map2x, map2y
    );

    // ---------------------------------------------------------
    // 3. Generate ORB-SLAM3 settings for rectified images
    // ---------------------------------------------------------

    if (!writeOrbSettings(
    orbSettings,
    P1,
    P2,
    R1,
    R2,
    R,
    T,
    baseline
)) {
    std::cerr << "Cannot write ORB settings\n";
    return 1;
}

    // ---------------------------------------------------------
    // 4. Initialize SGBM
    // ---------------------------------------------------------

    auto leftMatcher = makeMatcher(0);
    auto rightMatcher = makeMatcher(-NUM_DISPARITIES);

    // ---------------------------------------------------------
    // 5. Initialize ORB-SLAM3
    // ---------------------------------------------------------

    std::cout << "Starting ORB-SLAM3...\n";
    std::cout << "Vocabulary: " << vocabulary << '\n';
    std::cout << "Settings: " << orbSettings << '\n';

    std::unique_ptr<ORB_SLAM3::System> slam;

    try {
        slam = std::make_unique<ORB_SLAM3::System>(
            vocabulary,
            orbSettings,
            ORB_SLAM3::System::STEREO,
            true
        );
    } catch (const std::exception& e) {
        std::cerr << "ORB-SLAM3 initialization failed: "
                  << e.what() << '\n';
        return 1;
    }

    // ---------------------------------------------------------
    // 6. Initialize OctoMap
    // ---------------------------------------------------------

    octomap::OcTree tree(MAP_RESOLUTION);

    tree.setProbHit(0.70);
    tree.setProbMiss(0.40);
    tree.setClampingThresMin(0.12);
    tree.setClampingThresMax(0.97);
    tree.setOccupancyThres(0.50);

    // ---------------------------------------------------------
    // 7. Initialize camera
    // ---------------------------------------------------------

    cv::VideoCapture cap(device, cv::CAP_V4L2);

    if (!cap.isOpened()) {
        std::cerr << "Cannot open camera: "
                  << device << '\n';

        slam->Shutdown();
        return 1;
    }

    cap.set(
        cv::CAP_PROP_FOURCC,
        cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
    );

    cap.set(cv::CAP_PROP_FRAME_WIDTH, CAP_W);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAP_H);
    cap.set(cv::CAP_PROP_FPS, 25);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

    const int actualW =
        static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));

    const int actualH =
        static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    std::cout << "Camera: "
              << actualW << "x" << actualH << '\n';

    if (actualW != CAP_W || actualH != CAP_H) {
        std::cerr
            << "Expected 2560x800 side-by-side frames. "
            << "Check the camera mode.\n";

        cap.release();
        slam->Shutdown();
        return 1;
    }

    // ---------------------------------------------------------
    // 8. Runtime state
    // ---------------------------------------------------------

    cv::Mat raw;
    cv::Mat left, right;
    cv::Mat rectL, rectR;

    cv::Mat disparityLeft16;
    cv::Mat disparityRight16;

    cv::Mat disparityLeft;
    cv::Mat disparityRight;

    cv::Mat xyz;

    cv::Mat gradX, gradY;
    cv::Mat gradient, texture;

    cv::Mat disparityDisplay;
    cv::Mat depthColor;

    int frameNumber = 0;
    int trackingFailures = 0;

    int integratedFrames = 0;
    size_t lastAcceptedPoints = 0;

    double fps = 0.0;

    auto fpsStart = Clock::now();
    int fpsFrames = 0;

    std::string trackingStatus = "INITIALIZING";

    std::cout << "\nMapping started.\n"
              << "S: save OctoMap\n"
              << "C: clear occupancy map\n"
              << "Q/ESC: save and quit\n\n";

    // ---------------------------------------------------------
    // 9. Main processing loop
    // ---------------------------------------------------------

    while (true) {
        if (!cap.read(raw) || raw.empty()) {
            std::cerr << "Camera frame capture failed\n";
            break;
        }

        if (raw.cols != CAP_W || raw.rows != CAP_H) {
            std::cerr << "Unexpected frame dimensions\n";
            break;
        }

        // Split side-by-side stereo frame.
        cv::Mat leftFull =
            raw(cv::Rect(0, 0, CAM_W, CAM_H));

        cv::Mat rightFull =
            raw(cv::Rect(CAM_W, 0, CAM_W, CAM_H));

        // Convert to grayscale.
        cv::Mat grayL = toGray(leftFull);
        cv::Mat grayR = toGray(rightFull);

        // Resize to processing resolution.
        cv::resize(
            grayL, left,
            cv::Size(W, H),
            0, 0,
            cv::INTER_AREA
        );

        cv::resize(
            grayR, right,
            cv::Size(W, H),
            0, 0,
            cv::INTER_AREA
        );

        // Rectify both images.
        cv::remap(
            left, rectL,
            map1x, map1y,
            cv::INTER_LINEAR
        );

        cv::remap(
            right, rectR,
            map2x, map2y,
            cv::INTER_LINEAR
        );

        // -----------------------------------------------------
        // A. ORB-SLAM3 camera tracking
        // -----------------------------------------------------

        const double timestamp =
            std::chrono::duration<double>(
                Clock::now().time_since_epoch()
            ).count();

        cv::Mat Tcw(4, 4, CV_64F);

try {
    const auto TcwPose = slam->TrackStereo(
        rectL,
        rectR,
        timestamp
    );

    const auto TcwEigen = TcwPose.matrix();

    // Convert Eigen matrix to OpenCV matrix.
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            Tcw.at<double>(r, c) =
                static_cast<double>(TcwEigen(r, c));
        }
    }

} catch (const std::exception& e) {
    std::cerr << "TrackStereo error: "
              << e.what() << '\n';

    ++trackingFailures;
    ++frameNumber;
    continue;
}

cv::Mat Twc;

const bool trackingOk =
    getCameraPose(Tcw, Twc);

        if (!trackingOk) {
            trackingStatus = "LOST";
            ++trackingFailures;

            // Do not insert points without a valid pose.
            cv::putText(
                rectL,
                "TRACKING LOST - MAP NOT UPDATED",
                cv::Point(15, 30),
                cv::FONT_HERSHEY_SIMPLEX,
                0.65,
                cv::Scalar(255),
                2
            );

            cv::imshow("Rectified left", rectL);

            int key = cv::waitKey(1) & 0xff;

            if (key == 'q' || key == 'Q' || key == 27)
                break;

            ++frameNumber;
            continue;
        }

        trackingStatus = "TRACKING";

        // -----------------------------------------------------
        // B. Stereo SGBM disparity
        // -----------------------------------------------------

        leftMatcher->compute(
            rectL,
            rectR,
            disparityLeft16
        );

        rightMatcher->compute(
            rectR,
            rectL,
            disparityRight16
        );

        disparityLeft16.convertTo(
            disparityLeft,
            CV_32F,
            1.0 / 16.0
        );

        disparityRight16.convertTo(
            disparityRight,
            CV_32F,
            1.0 / 16.0
        );

        // -----------------------------------------------------
        // C. Texture validation
        // -----------------------------------------------------

        cv::Sobel(
            rectL,
            gradX,
            CV_32F,
            1, 0, 3
        );

        cv::Sobel(
            rectL,
            gradY,
            CV_32F,
            0, 1, 3
        );

        cv::magnitude(
            gradX,
            gradY,
            gradient
        );

        cv::boxFilter(
            gradient,
            texture,
            CV_32F,
            cv::Size(BLOCK_SIZE, BLOCK_SIZE)
        );

        // -----------------------------------------------------
        // D. Reconstruct 3D points
        // -----------------------------------------------------

        cv::reprojectImageTo3D(
            disparityLeft,
            xyz,
            Q,
            false,
            CV_32F
        );

        const float fxRect =
            static_cast<float>(P1.at<double>(0, 0));

        if (!std::isfinite(fxRect) || fxRect <= 0.0f) {
            std::cerr << "Invalid rectified focal length\n";
            break;
        }

        // -----------------------------------------------------
        // E. Validate and integrate 3D points
        // -----------------------------------------------------

        octomap::Pointcloud cloud;

        cloud.reserve(
            (W / POINT_STEP) * (H / POINT_STEP)
        );

        size_t tested = 0;
        size_t rejectedDisparity = 0;
        size_t rejectedLR = 0;
        size_t rejectedTexture = 0;
        size_t rejectedGeometry = 0;
        size_t rejectedUncertainty = 0;

        for (int y = 0; y < H; y += POINT_STEP) {
            for (int x = 0; x < W; x += POINT_STEP) {
                ++tested;

                const float d =
                    disparityLeft.at<float>(y, x);

                if (!std::isfinite(d) ||
                    d <= 0.5f ||
                    d >= NUM_DISPARITIES - 1.0f) {
                    ++rejectedDisparity;
                    continue;
                }

                const int xr =
                    static_cast<int>(
                        std::lround(static_cast<float>(x) - d)
                    );

                if (xr < 0 || xr >= W) {
                    ++rejectedLR;
                    continue;
                }

                const float dr =
                    disparityRight.at<float>(y, xr);

                if (!std::isfinite(dr) ||
                    dr >= -0.5f ||
                    std::abs(d + dr) > LR_MAX_ERROR) {
                    ++rejectedLR;
                    continue;
                }

                const float textureStrength =
                    texture.at<float>(y, x);

                if (!std::isfinite(textureStrength) ||
                    textureStrength < MIN_TEXTURE) {
                    ++rejectedTexture;
                    continue;
                }

                const cv::Point3f p =
                    xyz.at<cv::Point3f>(y, x);

                if (!std::isfinite(p.x) ||
                    !std::isfinite(p.y) ||
                    !std::isfinite(p.z) ||
                    p.z < MIN_DEPTH ||
                    p.z > MAX_DEPTH) {
                    ++rejectedGeometry;
                    continue;
                }

                // Z = fB/d
                // sigma_Z ~= Z^2 * sigma_d / (fB)
                const float depthSigma =
                    (p.z * p.z * DISPARITY_SIGMA) /
                    (fxRect * baseline);

                if (!std::isfinite(depthSigma) ||
                    depthSigma > MAX_DEPTH_SIGMA) {
                    ++rejectedUncertainty;
                    continue;
                }

                // Points are still in the rectified left-camera frame.
                // Transform into the ORB-SLAM3 world frame.
                const octomap::point3d worldPoint =
                    transformPoint(Twc, p);

                if (!std::isfinite(worldPoint.x()) ||
                    !std::isfinite(worldPoint.y()) ||
                    !std::isfinite(worldPoint.z())) {
                    continue;
                }

                cloud.push_back(worldPoint);
            }
        }

        // -----------------------------------------------------
        // F. Insert point cloud into OctoMap
        // -----------------------------------------------------

        if (cloud.size() > 0)  {
            const octomap::point3d sensorOrigin =
                cameraOrigin(Twc);

            tree.insertPointCloud(
                cloud,
                sensorOrigin,
                MAP_MAX_RANGE,
                false,
                false
            );

            ++integratedFrames;
            lastAcceptedPoints = cloud.size();
        }

        // -----------------------------------------------------
        // G. Runtime statistics
        // -----------------------------------------------------

        ++frameNumber;
        ++fpsFrames;

        const auto now = Clock::now();

        const double elapsed =
            std::chrono::duration<double>(
                now - fpsStart
            ).count();

        if (elapsed >= 1.0) {
            fps = fpsFrames / elapsed;
            fpsFrames = 0;
            fpsStart = now;
        }

        const double camX = Twc.at<double>(0, 3);
        const double camY = Twc.at<double>(1, 3);
        const double camZ = Twc.at<double>(2, 3);

        // -----------------------------------------------------
        // H. Visualization
        // -----------------------------------------------------

        disparityLeft.convertTo(
            disparityDisplay,
            CV_8U,
            255.0 / NUM_DISPARITIES
        );

        cv::applyColorMap(
            disparityDisplay,
            depthColor,
            cv::COLORMAP_TURBO
        );

        cv::putText(
            depthColor,
            cv::format(
                "FPS %.1f | frame %d",
                fps,
                frameNumber
            ),
            cv::Point(10, 24),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(255, 255, 255),
            2
        );

        cv::putText(
            depthColor,
            cv::format(
                "%s | map nodes %zu",
                trackingStatus.c_str(),
                tree.size()
            ),
            cv::Point(10, 48),
            cv::FONT_HERSHEY_SIMPLEX,
            0.48,
            cv::Scalar(255, 255, 255),
            2
        );

        cv::putText(
            depthColor,
            cv::format(
                "Camera XYZ: %.2f %.2f %.2f m",
                camX, camY, camZ
            ),
            cv::Point(10, 72),
            cv::FONT_HERSHEY_SIMPLEX,
            0.45,
            cv::Scalar(255, 255, 255),
            1
        );

        cv::putText(
            depthColor,
            cv::format(
                "Points %zu | integrated frames %d",
                cloud.size(),
                integratedFrames
            ),
            cv::Point(10, 94),
            cv::FONT_HERSHEY_SIMPLEX,
            0.43,
            cv::Scalar(255, 255, 255),
            1
        );

        cv::putText(
            depthColor,
            cv::format(
                "Rejected D:%zu LR:%zu T:%zu G:%zu U:%zu",
                rejectedDisparity,
                rejectedLR,
                rejectedTexture,
                rejectedGeometry,
                rejectedUncertainty
            ),
            cv::Point(10, 116),
            cv::FONT_HERSHEY_SIMPLEX,
            0.38,
            cv::Scalar(255, 255, 255),
            1
        );

        cv::imshow("Stereo SGBM Depth", depthColor);
        cv::imshow("Rectified left", rectL);

        // -----------------------------------------------------
        // I. Controls
        // -----------------------------------------------------

        const int key = cv::waitKey(1) & 0xff;

        if (key == 's' || key == 'S') {
            tree.updateInnerOccupancy();

            const std::string prefix =
                "octomap_" + std::to_string(frameNumber);

            saveMap(tree, prefix);

        } else if (key == 'c' || key == 'C') {
            tree.clear();

            std::cout
                << "OctoMap cleared. ORB-SLAM3 tracking continues.\n";

        } else if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }

        if (frameNumber % 100 == 0) {
            std::cout
                << "Frame: " << frameNumber
                << " | FPS: " << fps
                << " | Points: " << lastAcceptedPoints
                << " | OctoMap nodes: " << tree.size()
                << " | Camera: "
                << camX << ", "
                << camY << ", "
                << camZ
                << " | Tracking failures: "
                << trackingFailures
                << '\n';
        }
    }
    std::string mapPath = "output_map.bt";

if (octree.writeBinary(mapPath)) {
    std::cout << "OctoMap saved to: " << mapPath << std::endl;
} else {
    std::cerr << "Failed to save OctoMap" << std::endl;
}

    // ---------------------------------------------------------
    // 10. Shutdown and save
    // ---------------------------------------------------------

    std::cout << "\nShutting down camera...\n";

    cap.release();
    cv::destroyAllWindows();

    std::cout << "Saving final OctoMap...\n";

    saveMap(tree, "stereo_world_map");

    if (slam) {
        slam->Shutdown();
    }

    std::cout
        << "\nFinished.\n"
        << "Frames processed: " << frameNumber << '\n'
        << "Frames integrated: " << integratedFrames << '\n'
        << "OctoMap nodes: " << tree.size() << '\n'
        << "Tracking failures: " << trackingFailures << '\n';

    return 0;
}
