#pragma once
#ifndef __APPLE__
#  include "HalconCpp.h"
#  include "HDevThread.h"
#else
#  ifndef HC_LARGE_IMAGES
#    include <HALCONCpp/HalconCpp.h>
#    include <HALCONCpp/HDevThread.h>
#  else
#    include <HALCONCppxl/HalconCpp.h>
#    include <HALCONCppxl/HDevThread.h>
#  endif
#endif

#include<opencv.hpp>




using namespace std;
using namespace HalconCpp;



class TimerC
{
public:
	TimerC() : beg_(clock_::now()) {}
	void reset() { beg_ = clock_::now(); }
	double elapsed() const {
		return std::chrono::duration_cast<second_>
			(clock_::now() - beg_).count();
	}
	void out(std::string message = "") {
		double t = elapsed();
		std::cout << message << " cost time:" << t << "s\n" << std::endl;
		reset();
	}
private:
	typedef std::chrono::high_resolution_clock clock_;
	typedef std::chrono::duration<double, std::ratio<1> > second_;
	std::chrono::time_point<clock_> beg_;
};



void drawHalconXLD(const cv::Mat& colorImg, HObject xlds, cv::Scalar scalar);

void DispObjCv(const HObject& ho_Region, cv::Mat& colorImg, cv::Scalar scalar);

void DispObjCV(const HObject& Object, cv::Mat& colorImg);

void DispTextCVImg(const cv::Mat &colorImg, const HTuple& String, const HTuple& CoordSystem, const HTuple& Row, const HTuple& Column, const HTuple& Color, const HTuple& GenParamName, const HTuple& GenParamValue);

void DispTextCVImgSmall(const cv::Mat &colorImg, const HTuple& String, const HTuple& CoordSystem, const HTuple& Row, const HTuple& Column, const HTuple& Color, const HTuple& GenParamName, const HTuple& GenParamValue);

void scale_image_range(HObject& ho_Image, HObject *ho_ImageScaled, HTuple hv_Min,
	HTuple hv_Max);

void SSIM(HObject ho_img1, HObject ho_img2, HTuple* hv_Mean);