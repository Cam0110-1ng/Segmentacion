#include <opencv2/opencv.hpp>
#include "gmm_segmenter.h"
#include <iostream>

int main() {
    cv::VideoCapture cap(0); // CAMARA DEL PORTATIL
    if (!cap.isOpened()) {
        std::cerr << "Error al abrir la cámara\n";
        return -1;
    }

    GMMSegmenter segmenter;
    cv::Mat frame;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        cv::Mat mask = segmenter.apply(frame);
        auto regions = segmenter.getRegions(mask);

        for (const auto& r : regions)
            cv::rectangle(frame, r, { 0,255,0 }, 2);

        cv::imshow("Frame", frame);
        cv::imshow("Mask GMM", mask);

        cv::Mat bg = segmenter.getBackground();
        if (!bg.empty())
            cv::imshow("Background", bg);

        if (cv::waitKey(30) == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}