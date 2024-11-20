#pragma once
#include<opencv.hpp>
#include<opencv2/dnn.hpp>
#include <iostream>
#include <assert.h>


using namespace cv;
class Image_Process
{public:
	void img_trans(cv::Mat image);
	cv::Mat gammaCorrection(const cv::Mat& image, float gamma);
	// 分段线性拉伸变换,divided linear strength transformation
	cv::Mat piecewiseLinearStretch(cv::Mat& image, const std::vector<cv::Point2f>& points);
	//直方图均衡化
	cv::Mat equalHist(cv::Mat image);
};

