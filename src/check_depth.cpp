
#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <cmath>

using namespace cv;
using namespace std;

constexpr int CAP_W = 2560;
constexpr int CAP_H = 800;

constexpr int CAM_W = CAP_W / 2;
constexpr int CAM_H = CAP_H;

constexpr int SCALE = 2;
constexpr int W = CAM_W / SCALE;
constexpr int H = CAM_H / SCALE;

constexpr int NUM_DISPARITIES = 96;
constexpr int BLOCK_SIZE = 5;

int main(int argc, char** argv)
{
    string device = argc > 1 ? argv[1] : "/dev/video4";
    string calibration = argc > 2
        ? argv[2]
        : "config/ov9281_stereo.yaml";

    // --------------------------------------------------
    // Load stereo calibration
    // --------------------------------------------------

    FileStorage fs(calibration, FileStorage::READ);

    if (!fs.isOpened()) {
        cerr << "Cannot open calibration: " << calibration << endl;
        return 1;
    }

    double fx1, fy1, cx1, cy1;
    double fx2, fy2, cx2, cy2;

    double k1, k2, p1, p2, k3;
    double k4, k5, p3, p4, k6;

    auto read = [&](string key, double& value) {
        if (fs[key].empty()) return false;
        fs[key] >> value;
        return true;
    };

    bool ok =
        read("Camera1.fx", fx1) &&
        read("Camera1.fy", fy1) &&
        read("Camera1.cx", cx1) &&
        read("Camera1.cy", cy1) &&
        read("Camera2.fx", fx2) &&
        read("Camera2.fy", fy2) &&
        read("Camera2.cx", cx2) &&
        read("Camera2.cy", cy2) &&
        read("Camera1.k1", k1) &&
        read("Camera1.k2", k2) &&
        read("Camera1.p1", p1) &&
        read("Camera1.p2", p2) &&
        read("Camera1.k3", k3) &&
        read("Camera2.k1", k4) &&
        read("Camera2.k2", k5) &&
        read("Camera2.p1", p3) &&
        read("Camera2.p2", p4) &&
        read("Camera2.k3", k6);

    Mat T_stereo;
    fs["Stereo.T_c1_c2"] >> T_stereo;

    if (!ok || T_stereo.empty()) {
        cerr << "Invalid calibration YAML." << endl;
        return 1;
    }

    T_stereo.convertTo(T_stereo, CV_64F);

    Mat K1 = (Mat_<double>(3,3) <<
        fx1, 0, cx1,
        0, fy1, cy1,
        0, 0, 1);

    Mat K2 = (Mat_<double>(3,3) <<
        fx2, 0, cx2,
        0, fy2, cy2,
        0, 0, 1);

    Mat D1 = (Mat_<double>(1,5) << k1,k2,p1,p2,k3);
    Mat D2 = (Mat_<double>(1,5) << k4,k5,p3,p4,k6);

    Mat R = T_stereo(Rect(0,0,3,3)).clone();
    Mat T = T_stereo(Rect(3,0,1,3)).clone();

    // Calibration is for original resolution.
    K1.at<double>(0,0) /= SCALE;
    K1.at<double>(1,1) /= SCALE;
    K1.at<double>(0,2) /= SCALE;
    K1.at<double>(1,2) /= SCALE;

    K2.at<double>(0,0) /= SCALE;
    K2.at<double>(1,1) /= SCALE;
    K2.at<double>(0,2) /= SCALE;
    K2.at<double>(1,2) /= SCALE;

    Mat R1, R2, P1, P2, Q;

    stereoRectify(
        K1, D1, K2, D2,
        Size(W,H),
        R,T,
        R1,R2,P1,P2,Q,
        CALIB_ZERO_DISPARITY,
        0.0,
        Size(W,H)
    );

    Mat map1x, map1y, map2x, map2y;

    initUndistortRectifyMap(
        K1,D1,R1,P1,
        Size(W,H),
        CV_32FC1,
        map1x,map1y
    );

    initUndistortRectifyMap(
        K2,D2,R2,P2,
        Size(W,H),
        CV_32FC1,
        map2x,map2y
    );

    float fxRect = static_cast<float>(P1.at<double>(0,0));
    float baseline = static_cast<float>(norm(T));

    cout << fixed << setprecision(4);
    cout << "\nCalibration information\n";
    cout << "Rectified focal length: " << fxRect << " px\n";
    cout << "Baseline: " << baseline << " calibration units\n";
    cout << "Expected disparity at 2.5m (if baseline is metres): "
         << fxRect * baseline / 2.5f << " px\n\n";

    // --------------------------------------------------
    // Stereo matcher
    // --------------------------------------------------

    int p1Cost = 8 * BLOCK_SIZE * BLOCK_SIZE;
    int p2Cost = 32 * BLOCK_SIZE * BLOCK_SIZE;

    auto matcher = StereoSGBM::create(
        0,
        NUM_DISPARITIES,
        BLOCK_SIZE,
        p1Cost,
        p2Cost,
        1,
        31,
        10,
        100,
        2,
        StereoSGBM::MODE_SGBM_3WAY
    );

    auto rightMatcher = StereoSGBM::create(
        -NUM_DISPARITIES,
        NUM_DISPARITIES,
        BLOCK_SIZE,
        p1Cost,
        p2Cost,
        1,
        31,
        10,
        100,
        2,
        StereoSGBM::MODE_SGBM_3WAY
    );

    // --------------------------------------------------
    // Camera
    // --------------------------------------------------

    VideoCapture cap(device, CAP_V4L2);

    if (!cap.isOpened()) {
        cerr << "Cannot open camera " << device << endl;
        return 1;
    }

    cap.set(CAP_PROP_FOURCC,
        VideoWriter::fourcc('M','J','P','G'));

    cap.set(CAP_PROP_FRAME_WIDTH, CAP_W);
    cap.set(CAP_PROP_FRAME_HEIGHT, CAP_H);
    cap.set(CAP_PROP_FPS, 25);
    cap.set(CAP_PROP_BUFFERSIZE, 1);

    if ((int)cap.get(CAP_PROP_FRAME_WIDTH) != CAP_W ||
        (int)cap.get(CAP_PROP_FRAME_HEIGHT) != CAP_H) {
        cerr << "Unexpected camera resolution." << endl;
        return 1;
    }

    // --------------------------------------------------
    // Recording
    // --------------------------------------------------

    VideoWriter writer;

    bool recording = false;

    cout << "Controls:\n";
    cout << "R = start/stop recording\n";
    cout << "Q = quit\n\n";

    Mat raw, left, right;
    Mat rectL, rectR;
    Mat disp16, disp, xyz;
    Mat dispRight16, dispRight;

    vector<float> depths;

    int frameNumber = 0;

    while (true) {

        if (!cap.read(raw) || raw.empty())
            break;

        Mat leftFull = raw(Rect(0,0,CAM_W,CAM_H));
        Mat rightFull = raw(Rect(CAM_W,0,CAM_W,CAM_H));

        Mat grayL, grayR;

        cvtColor(leftFull, grayL, COLOR_BGR2GRAY);
        cvtColor(rightFull, grayR, COLOR_BGR2GRAY);

        resize(grayL,left,Size(W,H),0,0,INTER_AREA);
        resize(grayR,right,Size(W,H),0,0,INTER_AREA);

        remap(left,rectL,map1x,map1y,INTER_LINEAR);
        remap(right,rectR,map2x,map2y,INTER_LINEAR);

        // Calculate disparity in both directions.
        matcher->compute(rectL,rectR,disp16);
        rightMatcher->compute(rectR,rectL,dispRight16);

        disp16.convertTo(disp,CV_32F,1.0/16.0);
        dispRight16.convertTo(dispRight,CV_32F,1.0/16.0);

        reprojectImageTo3D(disp,xyz,Q,false,CV_32F);

        // --------------------------------------------------
        // Central ROI: middle 40% of image
        // --------------------------------------------------

        int x1 = W * 0.30;
        int x2 = W * 0.70;
        int y1 = H * 0.30;
        int y2 = H * 0.70;

        depths.clear();

        vector<float> allValidDepths;

        for (int y = 0; y < H; y += 2) {
            for (int x = 0; x < W; x += 2) {

                float d = disp.at<float>(y,x);

                if (!isfinite(d) ||
                    d <= 0.5f ||
                    d >= NUM_DISPARITIES - 1)
                    continue;

                int xr = cvRound(x-d);

                if (xr < 0 || xr >= W)
                    continue;

                float dr = dispRight.at<float>(y,xr);

                if (!isfinite(dr) ||
                    dr >= -0.5f ||
                    abs(d+dr) > 1.0f)
                    continue;

                Point3f p = xyz.at<Point3f>(y,x);

                if (!isfinite(p.z) ||
                    p.z <= 0 ||
                    p.z > 20)
                    continue;

                allValidDepths.push_back(p.z);

                if (x >= x1 && x <= x2 &&
                    y >= y1 && y <= y2) {
                    depths.push_back(p.z);
                }
            }
        }

        auto printStats = [](vector<float>& v) {
            if (v.empty()) {
                cout << "No valid points";
                return;
            }

            sort(v.begin(),v.end());

            auto percentile = [&](float q) {
                size_t i = static_cast<size_t>(
                    q * (v.size()-1));
                return v[i];
            };

            cout << "N=" << v.size()
                 << " | P10=" << percentile(0.10f)
                 << " | Median=" << percentile(0.50f)
                 << " | P90=" << percentile(0.90f)
                 << " | Min=" << v.front()
                 << " | Max=" << v.back();
        };

        // --------------------------------------------------
        // Print readings every 15 frames
        // --------------------------------------------------

        if (frameNumber % 15 == 0) {

            cout << "\nFrame " << frameNumber
                 << " | CENTRAL ROI: ";

            printStats(depths);

            cout << "\nFull image: ";

            printStats(allValidDepths);

            cout << endl;
        }

        // --------------------------------------------------
        // Display
        // --------------------------------------------------

        Mat depthDisplay;
        disp.convertTo(
            depthDisplay,
            CV_8U,
            255.0 / NUM_DISPARITIES
        );

        applyColorMap(
            depthDisplay,
            depthDisplay,
            COLORMAP_TURBO
        );

        rectangle(
            depthDisplay,
            Point(x1/2,y1/2),
            Point(x2/2,y2/2),
            Scalar(255,255,255),
            2
        );

        putText(
            depthDisplay,
            "Central ROI depth statistics in terminal",
            Point(10,20),
            FONT_HERSHEY_SIMPLEX,
            0.45,
            Scalar(255,255,255),
            1
        );

        imshow("Stereo disparity",depthDisplay);
        imshow("Rectified left",rectL);

        // --------------------------------------------------
        // Video recording
        // --------------------------------------------------

        if (recording && writer.isOpened()) {
            writer.write(raw);
        }

        int key = waitKey(1) & 0xff;

        if (key == 'r' || key == 'R') {

            recording = !recording;

            if (recording) {

                string filename = "depth_test_recording.avi";

                writer.open(
                    filename,
                    VideoWriter::fourcc('M','J','P','G'),
                    25,
                    Size(CAP_W,CAP_H)
                );

                if (!writer.isOpened()) {
                    cerr << "Could not start recording.\n";
                    recording = false;
                } else {
                    cout << "Recording started: "
                         << filename << endl;
                }

            } else {
                writer.release();
                cout << "Recording stopped.\n";
            }
        }

        if (key == 'q' || key == 'Q' || key == 27)
            break;

        frameNumber++;
    }

    writer.release();
    cap.release();
    destroyAllWindows();

    return 0;
}
