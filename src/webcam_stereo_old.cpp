
#include <GL/glew.h>
#include <System.h>
#include <opencv2/opencv.hpp>

#include <chrono>
#include <csignal>
#include <iostream>
#include <string>
#include <vector>

// SIGINT/SIGTERM-safe shutdown flag.
volatile std::sig_atomic_t running = 1;

void signalHandler(int signal)
{
    running = 0;
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr
            << "Usage: ./webcam_stereo vocabulary.txt settings.yaml "
            << "[/dev/video4]\n";
        return 1;
    }

    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);

    const std::string vocabulary = argv[1];
    const std::string settings = argv[2];
    const std::string device =
        (argc >= 4) ? argv[3] : "/dev/video4";

    constexpr int WIDTH = 2560;
    constexpr int HEIGHT = 800;
    constexpr int EYE_WIDTH = 1280;
    constexpr int EYE_HEIGHT = 800;

    int frameCount = 0;
    bool slamInitialized = false;

    try
    {
        // ------------------------------------------------
        // Camera initialization
        // ------------------------------------------------

        cv::VideoCapture cap(device, cv::CAP_V4L2);

        if (!cap.isOpened())
        {
            std::cerr << "Cannot open camera: " << device << '\n';
            return 1;
        }

        cap.set(
            cv::CAP_PROP_FOURCC,
            cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
        );

        cap.set(cv::CAP_PROP_FRAME_WIDTH, WIDTH);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, HEIGHT);
        cap.set(cv::CAP_PROP_FPS, 25);
        cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

        std::cout << "Camera opened: " << device << '\n';

        // ------------------------------------------------
        // ORB-SLAM3 initialization
        // ------------------------------------------------

        ORB_SLAM3::System slam(
            vocabulary,
            settings,
            ORB_SLAM3::System::STEREO,
            true
        );

        slamInitialized = true;

        // Independent ORB detector for visualization only.
        cv::Ptr<cv::ORB> orb = cv::ORB::create(2000);

        cv::Mat stereoFrame;
        cv::Mat leftGray, rightGray;
        cv::Mat leftOverlay, rightOverlay;

        const auto startTime = std::chrono::steady_clock::now();

        std::cout << "\nStarting stereo tracking.\n";
        std::cout << "Press Q / ESC or Ctrl+C to stop.\n\n";

        // ------------------------------------------------
        // Main tracking loop
        // ------------------------------------------------

        while (running)
        {
            if (!cap.read(stereoFrame) || stereoFrame.empty())
            {
                if (running)
                    std::cerr << "Camera frame capture failed.\n";

                break;
            }

            if (stereoFrame.cols != WIDTH ||
                stereoFrame.rows != HEIGHT)
            {
                std::cerr
                    << "Unexpected frame size: "
                    << stereoFrame.cols << "x"
                    << stereoFrame.rows << '\n';

                break;
            }

            // Split side-by-side stereo frame.
            cv::Mat leftFrame =
                stereoFrame(cv::Rect(
                    0, 0, EYE_WIDTH, EYE_HEIGHT
                ));

            cv::Mat rightFrame =
                stereoFrame(cv::Rect(
                    EYE_WIDTH, 0, EYE_WIDTH, EYE_HEIGHT
                ));

            // Convert both cameras to grayscale.
            cv::cvtColor(
                leftFrame, leftGray, cv::COLOR_BGR2GRAY
            );

            cv::cvtColor(
                rightFrame, rightGray, cv::COLOR_BGR2GRAY
            );

            const auto now = std::chrono::steady_clock::now();

            const double timestamp =
                std::chrono::duration<double>(
                    now - startTime
                ).count();

            // --------------------------------------------
            // Actual ORB-SLAM3 tracking
            // --------------------------------------------

            auto pose = slam.TrackStereo(
                leftGray,
                rightGray,
                timestamp
            );

            // --------------------------------------------
            // Independent ORB feature detection
            // Visualization only; not used by SLAM.
            // --------------------------------------------

            std::vector<cv::KeyPoint> leftKeypoints;
            std::vector<cv::KeyPoint> rightKeypoints;

            cv::Mat descriptorsLeft;
            cv::Mat descriptorsRight;

            orb->detectAndCompute(
                leftGray,
                cv::noArray(),
                leftKeypoints,
                descriptorsLeft
            );

            orb->detectAndCompute(
                rightGray,
                cv::noArray(),
                rightKeypoints,
                descriptorsRight
            );

            cv::drawKeypoints(
                leftFrame,
                leftKeypoints,
                leftOverlay,
                cv::Scalar(0, 255, 0),
                cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS
            );

            cv::drawKeypoints(
                rightFrame,
                rightKeypoints,
                rightOverlay,
                cv::Scalar(0, 255, 0),
                cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS
            );

            // --------------------------------------------
            // Combine both views
            // --------------------------------------------

            cv::Mat display(HEIGHT, WIDTH, CV_8UC3);

            leftOverlay.copyTo(
                display(cv::Rect(
                    0, 0, EYE_WIDTH, EYE_HEIGHT
                ))
            );

            rightOverlay.copyTo(
                display(cv::Rect(
                    EYE_WIDTH, 0, EYE_WIDTH, EYE_HEIGHT
                ))
            );

            const int state = slam.GetTrackingState();

            const bool poseValid =
                pose.translation().allFinite();

            std::string status =
                "State: " + std::to_string(state) +
                " | Left ORB: " +
                std::to_string(leftKeypoints.size()) +
                " | Right ORB: " +
                std::to_string(rightKeypoints.size());

            cv::putText(
                display,
                status,
                cv::Point(20, 35),
                cv::FONT_HERSHEY_SIMPLEX,
                0.7,
                cv::Scalar(0, 255, 255),
                2
            );

            cv::line(
                display,
                cv::Point(EYE_WIDTH, 0),
                cv::Point(EYE_WIDTH, HEIGHT),
                cv::Scalar(255, 255, 0),
                2
            );

            // --------------------------------------------
            // Logging
            // --------------------------------------------

            if (frameCount % 15 == 0)
            {
                std::cout
                    << "[FRAME " << frameCount << "]"
                    << " State=" << state
                    << " LeftFeatures=" << leftKeypoints.size()
                    << " RightFeatures=" << rightKeypoints.size()
                    << " PoseValid=" << poseValid
                    << '\n';
            }

            cv::imshow("ORB-SLAM3 Stereo", display);

            const int key = cv::waitKey(1);

            if (key == 27 || key == 'q' || key == 'Q')
            {
                std::cout << "\nExit requested from display.\n";
                break;
            }

            frameCount++;
        }

        // ------------------------------------------------
        // Graceful shutdown
        // ------------------------------------------------

        std::cout << "\n====================================\n";
        std::cout << "Stopping stereo tracking...\n";
        std::cout << "Frames processed: " << frameCount << '\n';

        cap.release();
        cv::destroyAllWindows();

        std::cout << "Camera released.\n";

        // Wait for ORB-SLAM3 internal threads to finish.
        std::cout << "Shutting down ORB-SLAM3...\n";

        slam.Shutdown();

        std::cout << "ORB-SLAM3 shutdown complete.\n";

        // ------------------------------------------------
        // Export reconstruction
        // ------------------------------------------------

        std::cout << "\nExporting reconstruction...\n";

        std::cout << "[1/3] Saving point cloud...\n";
        slam.SaveAtlasPointCloudPLY("stereo_reconstruction");

        std::cout << "[2/3] Saving camera trajectory...\n";
        slam.SaveTrajectoryEuRoC("StereoCameraTrajectory.txt");

        std::cout << "[3/3] Saving keyframe trajectory...\n";
        slam.SaveKeyFrameTrajectoryEuRoC(
            "StereoKeyFrameTrajectory.txt"
        );

        std::cout << "\n====================================\n";
        std::cout << "EXPORT COMPLETE\n";
        std::cout << "Expected output files:\n";
        std::cout << "  stereo_reconstruction.ply\n";
        std::cout << "  StereoCameraTrajectory.txt\n";
        std::cout << "  StereoKeyFrameTrajectory.txt\n";
        std::cout << "====================================\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << "\nFatal error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
