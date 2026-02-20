/#include <opencv2/opencv.hpp>
#include "frame_diff.h"
#include <iostream>

int main() {
    cv::VideoCapture cap(0); // CAMARA DEL PORTATIL
    if (!cap.isOpened()) {
        std::cerr << "Error al abrir la cámara\n";
        return -1;
    }

    cv::Mat frame;
    cap >> frame;

    FrameDifferencer fd(30, 1500, 0.01);
    fd.setBackground(frame);

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        cv::Mat mask = fd.process(frame);
        auto regions = fd.getRegions(mask);

        for (const auto& r : regions)
            cv::rectangle(frame, r, { 0,255,0 }, 2);

        fd.updateBackground(frame);

        cv::imshow("Frame", frame);
        cv::imshow("Mask", mask);

        if (cv::waitKey(30) == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}