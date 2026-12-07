#include <GL/glew.h>
#include <System.h>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>

static volatile std::sig_atomic_t g_running = 1;

static void handleSignal(int) {
    g_running = 0;
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: " << argv[0]
                  << " path_to_ORBvoc.txt path_to_camera.yaml [camera_index]\n";
        return 1;
    }

    const std::string vocabulary = argv[1];
    const std::string settings = argv[2];
    const int cameraIndex = (argc == 4) ? std::stoi(argv[3]) : 0;

    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);

    cv::VideoCapture camera(cameraIndex, cv::CAP_V4L2);
    if (!camera.isOpened()) {
        // Fallback to OpenCV's default backend.
        camera.open(cameraIndex);
    }

    if (!camera.isOpened()) {
        std::cerr << "ERROR: Could not open camera index " << cameraIndex
                  << ". Check /dev/video* and camera permissions.\n";
        return 2;
    }

    // Keep these in sync with Camera.width/height in the YAML.
    const int requestedWidth = 640;
    const int requestedHeight = 480;
    camera.set(cv::CAP_PROP_FRAME_WIDTH, requestedWidth);
    camera.set(cv::CAP_PROP_FRAME_HEIGHT, requestedHeight);
    camera.set(cv::CAP_PROP_BUFFERSIZE, 1);

    cv::Mat frame;
    if (!camera.read(frame) || frame.empty()) {
        std::cerr << "ERROR: Camera opened but returned no frame.\n";
        camera.release();
        return 3;
    }

    std::cout << "Camera frame size: " << frame.cols << "x" << frame.rows << "\n";
    std::cout << "Starting ORB-SLAM3 monocular. Press Ctrl+C to stop.\n";
    std::cout << "Move the camera slowly; avoid pure rotation and motion blur.\n";

    ORB_SLAM3::System slam(
        vocabulary,
        settings,
        ORB_SLAM3::System::MONOCULAR,
        true
    );

    const auto start = std::chrono::steady_clock::now();
    std::uint64_t frameCount = 0;

    while (g_running) {
        if (!camera.read(frame) || frame.empty()) {
            std::cerr << "WARNING: Failed to read camera frame.\n";
            continue;
        }

        // The YAML describes the expected image size. Resize only if the
        // camera driver ignored the requested resolution.
        if (frame.cols != requestedWidth || frame.rows != requestedHeight) {
            cv::resize(frame, frame, cv::Size(requestedWidth, requestedHeight));
        }

        const auto now = std::chrono::steady_clock::now();
        const double timestamp =
            std::chrono::duration<double>(now - start).count();

        cv::imshow("Raw Camera Feed", frame);

        if (cv::waitKey(1) == 27) {
            break;
        }
        cv::Mat gray;
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

        static cv::Ptr<cv::ORB> orb = cv::ORB::create(1500);

        std::vector<cv::KeyPoint> keypoints;
        orb->detect(gray, keypoints);

        if (frameCount % 30 == 0) {
            double minVal, maxVal;
            cv::minMaxLoc(gray, &minVal, &maxVal);

            std::cout << "[VISION] Features: " << keypoints.size()
                    << " | Min: " << minVal
                    << " | Max: " << maxVal
                    << " | Mean: " << cv::mean(gray)[0]
                    << std::endl;
        }


        // OpenCV webcam frames are BGR. Set Camera.RGB: 0 in the YAML.
        slam.TrackMonocular(frame, timestamp);

        const int state = slam.GetTrackingState();

        if (frameCount % 30 == 0) {
            std::cout << "[DEBUG] Tracking state: " << state
                    << " | Frame mean: " << cv::mean(frame)[0]
                    << std::endl;
        }

        ++frameCount;
        if (frameCount % 60 == 0) {
            std::cout << "Processed " << frameCount << " frames\n";
        }
    }

    std::cout << "\nStopping camera and ORB-SLAM3...\n";
    camera.release();

    slam.Shutdown();

// Export all Atlas maps.
slam.SaveAtlasPointCloudPLY("reconstruction");

slam.SaveTrajectoryEuRoC("CameraTrajectory.txt");
slam.SaveKeyFrameTrajectoryEuRoC("KeyFrameTrajectory.txt");

    std::cout << "Saved CameraTrajectory.txt and KeyFrameTrajectory.txt\n";
    return 0;
}
