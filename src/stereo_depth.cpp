#include <opencv2/opencv.hpp>
#include <opencv2/flann.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr int CAP_W = 2560, CAP_H = 800;
constexpr int CAM_W = CAP_W / 2, CAM_H = CAP_H;
constexpr int PROC_SCALE = 2;
constexpr int PROC_W = CAM_W / PROC_SCALE, PROC_H = CAM_H / PROC_SCALE;
constexpr int NUM_DISPARITIES = 96, BLOCK_SIZE = 5, POINT_STEP = 2;
constexpr float MIN_DEPTH_M = 0.5f, MAX_DEPTH_M = 12.0f;

// Stereo correspondence validation
constexpr float LR_MAX_ERROR_PX = 1.0f;
constexpr float MIN_TEXTURE_GRAD = 2.0f;

// Reject depth estimates with excessive propagated uncertainty.
// Assumes approximately 0.5 px disparity uncertainty.
constexpr float MAX_DEPTH_SIGMA_M = 0.20f;
constexpr float ASSUMED_DISPARITY_SIGMA_PX = 0.5f;

// ICP is deliberately run on a smaller sample than the depth/map integration.
constexpr int ICP_SAMPLE_STEP = 8;
constexpr int ICP_MAX_ITERATIONS = 12;
constexpr float ICP_MAX_CORRESPONDENCE_M = 0.20f;
constexpr int ICP_MIN_CORRESPONDENCES = 250;
constexpr float MAX_FRAME_TRANSLATION_M = 0.35f;
constexpr float MAX_FRAME_ROTATION_DEG = 25.0f;

// A bounded voxel map. One representative point is retained per voxel.
constexpr float MAP_VOXEL_M = 0.025f;
constexpr size_t MAP_MAX_VOXELS = 500000;

using Point = cv::Vec3f;
struct VoxelKey {
    int x, y, z;
    bool operator==(const VoxelKey& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};
struct VoxelHash {
    size_t operator()(const VoxelKey& k) const {
        size_t h = std::hash<int>{}(k.x);
        h ^= std::hash<int>{}(k.y) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.z) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};
VoxelKey voxelKey(const Point& p) {
    return {static_cast<int>(std::floor(p[0] / MAP_VOXEL_M)),
            static_cast<int>(std::floor(p[1] / MAP_VOXEL_M)),
            static_cast<int>(std::floor(p[2] / MAP_VOXEL_M))};
}

bool writePly(const std::string& path, const std::vector<Point>& points) {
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
Point transformPoint(const cv::Matx33f& R, const Point& t, const Point& p) {
    return R * p + t;
}
float rotationAngleDeg(const cv::Matx33f& R) {
    const float raw = (R(0,0) + R(1,1) + R(2,2) - 1.0f) * 0.5f;
const float c = std::max(-1.0f, std::min(1.0f, raw));
    return std::acos(c) * 180.0f / static_cast<float>(CV_PI);
}

// Estimate target ~= R * source + t using FLANN nearest-neighbour correspondences
// and a point-to-point SVD rigid fit. source/target are already spatially sampled.
bool runIcp(const std::vector<Point>& source,
            const std::vector<Point>& target,
            cv::Matx33f& R_total, Point& t_total,
            float& rmse, int& correspondences) {
    if (source.size() < ICP_MIN_CORRESPONDENCES ||
        target.size() < ICP_MIN_CORRESPONDENCES) return false;

    cv::Mat targetMat(static_cast<int>(target.size()), 3, CV_32F);
    for (int i = 0; i < targetMat.rows; ++i) {
        targetMat.at<float>(i,0) = target[i][0];
        targetMat.at<float>(i,1) = target[i][1];
        targetMat.at<float>(i,2) = target[i][2];
    }
    cv::flann::Index index(targetMat, cv::flann::KDTreeIndexParams(4));

    R_total = cv::Matx33f::eye();
    t_total = Point(0,0,0);
    const float maxD2 = ICP_MAX_CORRESPONDENCE_M * ICP_MAX_CORRESPONDENCE_M;
    rmse = 0.0f;
    correspondences = 0;

    for (int iteration = 0; iteration < ICP_MAX_ITERATIONS; ++iteration) {
        std::vector<Point> a, b;
        a.reserve(source.size());
        b.reserve(source.size());
        cv::Mat query(static_cast<int>(source.size()), 3, CV_32F);
        for (int i = 0; i < query.rows; ++i) {
            Point p = transformPoint(R_total, t_total, source[i]);
            query.at<float>(i,0) = p[0];
            query.at<float>(i,1) = p[1];
            query.at<float>(i,2) = p[2];
        }
        // Forward nearest-neighbour matching:
// transformed source -> target
cv::Mat indices(query.rows, 1, CV_32S);
cv::Mat dists(query.rows, 1, CV_32F);

index.knnSearch(
    query,
    indices,
    dists,
    1,
    cv::flann::SearchParams(32)
);

// Build an index of the transformed source.
// This lets us check the reverse correspondence.
cv::flann::Index reverseIndex(
    query,
    cv::flann::KDTreeIndexParams(4)
);

cv::Mat reverseQuery(
    query.rows,
    3,
    CV_32F
);

cv::Mat reverseIndices(
    query.rows,
    1,
    CV_32S
);

cv::Mat reverseDists(
    query.rows,
    1,
    CV_32F
);

for (int i = 0; i < query.rows; ++i) {

    const int j = indices.at<int>(i, 0);

    reverseQuery.at<float>(i, 0) = target[j][0];
    reverseQuery.at<float>(i, 1) = target[j][1];
    reverseQuery.at<float>(i, 2) = target[j][2];
}

reverseIndex.knnSearch(
    reverseQuery,
    reverseIndices,
    reverseDists,
    1,
    cv::flann::SearchParams(32)
);

// Accept only reciprocal, geometrically close matches.
for (int i = 0; i < query.rows; ++i) {

    if (dists.at<float>(i, 0) > maxD2)
        continue;

    // Reverse match must return to the original source point.
    if (reverseIndices.at<int>(i, 0) != i)
        continue;

    if (reverseDists.at<float>(i, 0) > maxD2)
        continue;

    const int j = indices.at<int>(i, 0);

    a.emplace_back(
        query.at<float>(i, 0),
        query.at<float>(i, 1),
        query.at<float>(i, 2)
    );

    b.push_back(target[j]);
}
        correspondences = static_cast<int>(a.size());
        if (correspondences < ICP_MIN_CORRESPONDENCES) return false;

        Point ca(0,0,0), cb(0,0,0);
        for (size_t i = 0; i < a.size(); ++i) { ca += a[i]; cb += b[i]; }
        ca *= 1.0f / static_cast<float>(a.size());
        cb *= 1.0f / static_cast<float>(b.size());

        cv::Mat H = cv::Mat::zeros(3, 3, CV_32F);
        double error2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            Point x = a[i] - ca, y = b[i] - cb;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    H.at<float>(r,c) += x[r] * y[c];
        }
        cv::Mat w, u, vt;
        cv::SVD::compute(H, w, u, vt);
        cv::Mat Rm = vt.t() * u.t();
        if (cv::determinant(Rm) < 0.0) {
            cv::Mat vtFixed = vt.clone();
            vtFixed.row(2) *= -1.0;
            Rm = vtFixed.t() * u.t();
        }
        cv::Matx33f dR;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                dR(r,c) = Rm.at<float>(r,c);
        Point dt = cb - dR * ca;

        R_total = dR * R_total;
        t_total = dR * t_total + dt;

        for (size_t i = 0; i < a.size(); ++i) {
            Point e = transformPoint(dR, dt, a[i]) - b[i];
            error2 += e.dot(e);
        }
        rmse = static_cast<float>(std::sqrt(error2 / a.size()));
        if (cv::norm(cv::Mat(dR - cv::Matx33f::eye())) < 1e-4 &&
            cv::norm(cv::Mat(dt)) < 1e-4) break;
    }
    return std::isfinite(rmse) && rmse < 0.08f;
}

std::vector<Point> sampleForIcp(const std::vector<Point>& points) {
    std::vector<Point> out;
    out.reserve(points.size() / ICP_SAMPLE_STEP + 1);
    for (size_t i = 0; i < points.size(); i += ICP_SAMPLE_STEP) out.push_back(points[i]);
    return out;
}
}

int main(int argc, char** argv) {
    const std::string device = argc > 1 ? argv[1] : "/dev/video4";
    const std::string calibration = argc > 2 ? argv[2] : "config/ov9281_stereo.yaml";

    cv::FileStorage fs(calibration, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Cannot open calibration file: " << calibration << '\n';
        return 1;
    }
    auto readScalar = [&](const std::string& key, double& value) -> bool {
        const cv::FileNode node = fs[key];
        if (node.empty()) return false;
        node >> value;
        return true;
    };
    double fx1, fy1, cx1, cy1, k1_1, k2_1, p1_1, p2_1, k3_1;
    double fx2, fy2, cx2, cy2, k1_2, k2_2, p1_2, p2_2, k3_2;
    const bool intrinsicsOk =
        readScalar("Camera1.fx",fx1) && readScalar("Camera1.fy",fy1) &&
        readScalar("Camera1.cx",cx1) && readScalar("Camera1.cy",cy1) &&
        readScalar("Camera1.k1",k1_1) && readScalar("Camera1.k2",k2_1) &&
        readScalar("Camera1.p1",p1_1) && readScalar("Camera1.p2",p2_1) &&
        readScalar("Camera1.k3",k3_1) &&
        readScalar("Camera2.fx",fx2) && readScalar("Camera2.fy",fy2) &&
        readScalar("Camera2.cx",cx2) && readScalar("Camera2.cy",cy2) &&
        readScalar("Camera2.k1",k1_2) && readScalar("Camera2.k2",k2_2) &&
        readScalar("Camera2.p1",p1_2) && readScalar("Camera2.p2",p2_2) &&
        readScalar("Camera2.k3",k3_2);
    cv::Mat T_stereo;
    fs["Stereo.T_c1_c2"] >> T_stereo;
    if (!intrinsicsOk || T_stereo.empty() || T_stereo.rows != 4 || T_stereo.cols != 4) {
        std::cerr << "Calibration YAML missing Camera1/Camera2 intrinsics or 4x4 Stereo.T_c1_c2.\n";
        return 1;
    }
    cv::Mat K1 = (cv::Mat_<double>(3,3) << fx1,0,cx1, 0,fy1,cy1, 0,0,1);
    cv::Mat K2 = (cv::Mat_<double>(3,3) << fx2,0,cx2, 0,fy2,cy2, 0,0,1);
    cv::Mat D1 = (cv::Mat_<double>(1,5) << k1_1,k2_1,p1_1,p2_1,k3_1);
    cv::Mat D2 = (cv::Mat_<double>(1,5) << k1_2,k2_2,p1_2,p2_2,k3_2);
    T_stereo.convertTo(T_stereo, CV_64F);
    cv::Mat R = T_stereo(cv::Rect(0,0,3,3)).clone();
    cv::Mat T = T_stereo(cv::Rect(3,0,1,3)).clone();

    K1.at<double>(0,0) /= PROC_SCALE; K1.at<double>(1,1) /= PROC_SCALE;
    K1.at<double>(0,2) /= PROC_SCALE; K1.at<double>(1,2) /= PROC_SCALE;
    K2.at<double>(0,0) /= PROC_SCALE; K2.at<double>(1,1) /= PROC_SCALE;
    K2.at<double>(0,2) /= PROC_SCALE; K2.at<double>(1,2) /= PROC_SCALE;

    cv::Mat R1,R2,P1,P2,Q;
    cv::stereoRectify(K1,D1,K2,D2,cv::Size(PROC_W,PROC_H),R,T,R1,R2,P1,P2,Q,
                      cv::CALIB_ZERO_DISPARITY,0.0,cv::Size(PROC_W,PROC_H));
    cv::Mat map1x,map1y,map2x,map2y;
    cv::initUndistortRectifyMap(K1,D1,R1,P1,cv::Size(PROC_W,PROC_H),CV_32FC1,map1x,map1y);
    cv::initUndistortRectifyMap(K2,D2,R2,P2,cv::Size(PROC_W,PROC_H),CV_32FC1,map2x,map2y);

    const int p1 = 8 * BLOCK_SIZE * BLOCK_SIZE;
const int p2 = 32 * BLOCK_SIZE * BLOCK_SIZE;

auto configureMatcher = [&](int minDisparity) {
    auto m = cv::StereoSGBM::create(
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

    m->setPreFilterCap(31);
    m->setUniquenessRatio(10);
    m->setSpeckleWindowSize(100);
    m->setSpeckleRange(2);

    return m;
};

// Left image -> right image
auto matcher = configureMatcher(0);

// Right image -> left image.
// The right disparity is negative under this convention.
auto rightMatcher = configureMatcher(-NUM_DISPARITIES);


    cv::VideoCapture cap(device,cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "Cannot open " << device << ". Close other camera applications and check permissions.\n";
        return 1;
    }
    cap.set(cv::CAP_PROP_FOURCC,cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH,CAP_W);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT,CAP_H);
    cap.set(cv::CAP_PROP_FPS,25);
    cap.set(cv::CAP_PROP_BUFFERSIZE,1);
    const int actualW = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int actualH = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    std::cout << "Camera: " << actualW << 'x' << actualH << " @ " << cap.get(cv::CAP_PROP_FPS) << " FPS\n";
    if (actualW != CAP_W || actualH != CAP_H) {
        std::cerr << "Expected 2560x800 side-by-side input.\n";
        return 1;
    }

    std::vector<Point> previousFrame, currentFrame, icpPrevious, icpCurrent;
    std::unordered_map<VoxelKey, Point, VoxelHash> voxelMap;
    voxelMap.reserve(MAP_MAX_VOXELS);
    cv::Matx33f worldR = cv::Matx33f::eye();
    Point worldT(0,0,0);
    bool havePrevious = false;
    int trackingFailures = 0;
    int frameNumber = 0;
    auto reportTime = std::chrono::steady_clock::now();
    int reportFrames = 0;
    double fps = 0.0;
    float lastRmse = 0.0f;
    int lastInliers = 0;
    std::string trackingStatus = "INITIALIZING";

    cv::Mat raw,left,right,grayL,grayR,rectL,rectR,disp16,disp,xyz;
    cv::Mat dispVis,depthColor;
    std::cout << "Depth + frame-to-frame ICP accumulation started.\n"
              << "S: save accumulated map | C: clear/restart map | Q/ESC: quit\n";

    while (true) {
        if (!cap.read(raw) || raw.empty()) { std::cerr << "Frame capture failed.\n"; break; }
        if (raw.cols != CAP_W || raw.rows != CAP_H) { std::cerr << "Unexpected camera frame size.\n"; break; }

        cv::Mat leftFull = raw(cv::Rect(0,0,CAM_W,CAM_H));
        cv::Mat rightFull = raw(cv::Rect(CAM_W,0,CAM_W,CAM_H));
        grayL = toGray(leftFull); grayR = toGray(rightFull);
        cv::resize(grayL,left,cv::Size(PROC_W,PROC_H),0,0,cv::INTER_AREA);
        cv::resize(grayR,right,cv::Size(PROC_W,PROC_H),0,0,cv::INTER_AREA);
        cv::remap(left,rectL,map1x,map1y,cv::INTER_LINEAR);
        cv::remap(right,rectR,map2x,map2y,cv::INTER_LINEAR);
        
// --------------------------------------------------
// 1. Calculate disparities in both directions
// --------------------------------------------------

cv::Mat dispRight16;
cv::Mat dispRight;

matcher->compute(rectL, rectR, disp16);
rightMatcher->compute(rectR, rectL, dispRight16);

disp16.convertTo(disp, CV_32F, 1.0 / 16.0);
dispRight16.convertTo(dispRight, CV_32F, 1.0 / 16.0);

// --------------------------------------------------
// 2. Calculate local texture strength
// --------------------------------------------------

cv::Mat gradX, gradY, gradient, texture;

cv::Sobel(rectL, gradX, CV_32F, 1, 0, 3);
cv::Sobel(rectL, gradY, CV_32F, 0, 1, 3);

cv::magnitude(gradX, gradY, gradient);

cv::boxFilter(
    gradient,
    texture,
    CV_32F,
    cv::Size(BLOCK_SIZE, BLOCK_SIZE)
);

// --------------------------------------------------
// 3. Reproject into 3D
// --------------------------------------------------

cv::reprojectImageTo3D(disp, xyz, Q, false, CV_32F);

// Calibration geometry for uncertainty estimation
const float fxRect = static_cast<float>(P1.at<double>(0, 0));
const float baseline = static_cast<float>(cv::norm(T));

if (!std::isfinite(fxRect) || fxRect <= 0 ||
    !std::isfinite(baseline) || baseline <= 1e-6f) {
    throw std::runtime_error("Invalid stereo focal length or baseline");
}

// --------------------------------------------------
// 4. Validate every sampled correspondence
// --------------------------------------------------

currentFrame.clear();
currentFrame.reserve(
    (PROC_W / POINT_STEP) * (PROC_H / POINT_STEP)
);

size_t tested = 0;
size_t rejectedDisparity = 0;
size_t rejectedBounds = 0;
size_t rejectedLR = 0;
size_t rejectedTexture = 0;
size_t rejectedGeometry = 0;
size_t rejectedUncertainty = 0;

for (int y = 0; y < PROC_H; y += POINT_STEP) {

    for (int x = 0; x < PROC_W; x += POINT_STEP) {

        ++tested;

        const float d = disp.at<float>(y, x);

        // Reject invalid or out-of-search-range disparities
        if (!std::isfinite(d) ||
            d <= 0.5f ||
            d >= NUM_DISPARITIES - 1.0f) {

            ++rejectedDisparity;
            continue;
        }

        // --------------------------------------------------
        // 5. Left-right consistency
        // --------------------------------------------------

        const float rightX = static_cast<float>(x) - d;
        const int xr = static_cast<int>(std::lround(rightX));

        if (xr < 0 || xr >= PROC_W) {
            ++rejectedBounds;
            continue;
        }

        const float dr = dispRight.at<float>(y, xr);

        // Right disparity must be negative
        if (!std::isfinite(dr) || dr >= -0.5f) {
            ++rejectedLR;
            continue;
        }

        // The two independently calculated disparities
        // must agree within the configured tolerance.
        const float lrError = std::abs(d + dr);

        if (lrError > LR_MAX_ERROR_PX) {
            ++rejectedLR;
            continue;
        }

        // --------------------------------------------------
        // 6. Texture validation
        // --------------------------------------------------

        const float textureStrength = texture.at<float>(y, x);

        if (!std::isfinite(textureStrength) ||
            textureStrength < MIN_TEXTURE_GRAD) {

            ++rejectedTexture;
            continue;
        }

        // --------------------------------------------------
        // 7. Geometric reconstruction
        // --------------------------------------------------

        const Point p = xyz.at<Point>(y, x);

        if (!std::isfinite(p[0]) ||
            !std::isfinite(p[1]) ||
            !std::isfinite(p[2]) ||
            p[2] < MIN_DEPTH_M ||
            p[2] > MAX_DEPTH_M) {

            ++rejectedGeometry;
            continue;
        }

        // --------------------------------------------------
        // 8. Propagated depth uncertainty
        // --------------------------------------------------

        // Z = fB / d
        // sigma_Z ~= Z^2 * sigma_d / (fB)

        const float depthSigma =
            (p[2] * p[2] * ASSUMED_DISPARITY_SIGMA_PX) /
            (fxRect * baseline);

        if (!std::isfinite(depthSigma) ||
            depthSigma > MAX_DEPTH_SIGMA_M) {

            ++rejectedUncertainty;
            continue;
        }

        // Only validated 3D points reach ICP and mapping.
        currentFrame.push_back(p);
    }
}
float minAcceptedZ = 1e9f;
float maxAcceptedZ = 0.0f;

for (const auto& p : currentFrame) {
    minAcceptedZ = std::min(minAcceptedZ, p[2]);
    maxAcceptedZ = std::max(maxAcceptedZ, p[2]);
}

std::cout << "Accepted points: " << currentFrame.size()
          << " | Z range: " << minAcceptedZ
          << " - " << maxAcceptedZ << " m\n";


        bool integrated = false;
        if (!havePrevious) {
            worldR = cv::Matx33f::eye(); worldT = Point(0,0,0);
            trackingStatus = "INITIALIZED";
            integrated = true;
            havePrevious = true;
        } else {
            icpPrevious = sampleForIcp(previousFrame);
            icpCurrent = sampleForIcp(currentFrame);
            cv::Matx33f curToPrevR;
            Point curToPrevT;
            float rmse = 999.0f;
            int inliers = 0;
            bool ok = runIcp(icpCurrent,icpPrevious,curToPrevR,curToPrevT,rmse,inliers);
            const float translation = static_cast<float>(cv::norm(curToPrevT));
            const float rotation = rotationAngleDeg(curToPrevR);
            if (ok && translation <= MAX_FRAME_TRANSLATION_M && rotation <= MAX_FRAME_ROTATION_DEG) {
                // T_world_current = T_world_previous * T_previous_current.
                worldT = worldR * curToPrevT + worldT;
                worldR = worldR * curToPrevR;
                trackingStatus = "TRACKING";
                lastRmse = rmse;
                lastInliers = inliers;
                integrated = true;
                trackingFailures = 0;
            } else {
                trackingStatus = "ICP REJECTED";
                ++trackingFailures;
            }
        }

        if (integrated) {
            for (const Point& p : currentFrame) {
                Point worldP = worldR * p + worldT;
                VoxelKey key = voxelKey(worldP);
                if (voxelMap.find(key) == voxelMap.end()) {
                    if (voxelMap.size() >= MAP_MAX_VOXELS) continue;
                    voxelMap.emplace(key,worldP);
                }
            }
        }

        // Advance the registration reference only after an accepted pose.
        // If ICP rejects a frame, retain the last accepted frame so we never
        // integrate later frames relative to an unknown/frozen world pose.
        if (integrated) {
            previousFrame = currentFrame;
            havePrevious = true;
        }
        ++frameNumber;
        ++reportFrames;
        auto now = std::chrono::steady_clock::now();
        double seconds = std::chrono::duration<double>(now-reportTime).count();
        if (seconds >= 1.0) {
            fps = reportFrames / seconds;
            reportFrames = 0;
            reportTime = now;
        }

        disp.convertTo(dispVis,CV_8U,255.0/NUM_DISPARITIES);
        cv::applyColorMap(dispVis,depthColor,cv::COLORMAP_TURBO);
        cv::putText(depthColor,cv::format("FPS %.1f | frame pts %zu",fps,currentFrame.size()),
                    cv::Point(10,24),cv::FONT_HERSHEY_SIMPLEX,0.55,cv::Scalar(255,255,255),2);
        cv::putText(depthColor,cv::format("%s | map %zu | ICP %.3fm / %d",
                    trackingStatus.c_str(),voxelMap.size(),lastRmse,lastInliers),
                    cv::Point(10,49),cv::FONT_HERSHEY_SIMPLEX,0.48,cv::Scalar(255,255,255),2);
        cv::putText(
    depthColor,
    cv::format(
        "Rejected: LR %d | Texture %d | Geometry %d | Uncertainty %d",
        static_cast<int>(rejectedLR),
        static_cast<int>(rejectedTexture),
        static_cast<int>(rejectedGeometry),
        static_cast<int>(rejectedUncertainty)
    ),
    cv::Point(10, 74),
    cv::FONT_HERSHEY_SIMPLEX,
    0.42,
    cv::Scalar(255, 255, 255),
    1
);

cv::putText(
    depthColor,
    cv::format(
        "Accepted %d / Tested %d",
        static_cast<int>(currentFrame.size()),
        static_cast<int>(tested)
    ),
    cv::Point(10, 96),
    cv::FONT_HERSHEY_SIMPLEX,
    0.42,
    cv::Scalar(255, 255, 255),
    1
);
        cv::imshow("Stereo depth",depthColor);
        cv::imshow("Rectified left",rectL);

        int key = cv::waitKey(1)&0xff;
        if (key=='s'||key=='S') {
            std::vector<Point> mapPoints;
            mapPoints.reserve(voxelMap.size());
            for (const auto& item : voxelMap) mapPoints.push_back(item.second);
            const std::string name = "stereo_accumulated_" +
                std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                    now.time_since_epoch()).count()) + ".ply";
            if (writePly(name,mapPoints))
                std::cout << "Saved " << name << " with " << mapPoints.size()
                          << " voxels; tracking failures=" << trackingFailures << '\n';
            else std::cerr << "Failed to save accumulated map.\n";
        } else if (key=='c'||key=='C') {
            voxelMap.clear();
            previousFrame.clear();
            havePrevious = false;
            worldR = cv::Matx33f::eye();
            worldT = Point(0,0,0);
            trackingFailures = 0;
            trackingStatus = "MAP RESET";
            std::cout << "Map cleared; next frame becomes the new origin.\n";
        } else if (key=='q'||key=='Q'||key==27) {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    std::cout << "Finished. Accumulated voxels: " << voxelMap.size() << '\n';
    return 0;
}
