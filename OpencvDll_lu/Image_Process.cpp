#include "Image_Process.h"

#include <time.h>
cv::Mat normalizeImage(const cv::Mat& image, const cv::Scalar& mean, const cv::Scalar& std) {
	cv::Mat normalized;
	image.convertTo(normalized, CV_32F);
	cv::subtract(normalized / 255.0, mean, normalized);
	cv::divide(normalized, std, normalized);
	return normalized;
}



cv::Mat Image_Process::gammaCorrection(const cv::Mat& image, float gamma)
{
	// 查找表
	cv::Mat lookupTable(1, 256, CV_8UC1);
	uchar* lut = lookupTable.ptr();
	for (int i = 0; i < 256; i++)
	{
		lut[i] = cv::saturate_cast<uchar>(pow(i / 255.0, gamma) * 255.0);//
	}

	// 查找表
	cv::Mat correctedImage;
	cv::LUT(image, lookupTable, correctedImage);

	return correctedImage;
}

void Image_Process::img_trans(cv::Mat image)
{	//Í¼Ïñ·­×ª

	Mat inverted_image, gamma_image;
	bitwise_not(image, inverted_image);

	return;

}
// 分段线性拉伸变换函数
cv::Mat Image_Process::piecewiseLinearStretch(cv::Mat& image, const std::vector<cv::Point2f>& points)
{
	// 创建查找表
	cv::Mat lut(1, 256, CV_8U);

	// 初始化查找表
	for (int i = 0; i < 256; ++i) {
		lut.at<uchar>(0, i) = static_cast<uchar>(i);
	}

	// 分段线性拉伸变换
	for (int i = 0; i < points.size() - 1; ++i) {
		cv::Point2f p1 = points[i];
		cv::Point2f p2 = points[i + 1];

		// 计算斜率和截距
		float slope = (p2.y - p1.y) / (p2.x - p1.x);
		float intercept = p1.y - slope * p1.x;

		// 对每个像素进行变换
		for (int j = static_cast<int>(p1.x); j <= p2.x; ++j) {
			float value = slope * j + intercept;
			lut.at<uchar>(0, j) = static_cast<uchar>(value);
		}
	}

	// 应用查找表进行像素值映射
	cv::LUT(image, lut, image);
	return image;
}

cv::Mat Image_Process::equalHist(cv::Mat image)
{
	cv::Mat outimage;
	cv::equalizeHist(image, outimage);

	// 定义直方图参数
	int histSize = 256;  // 直方图的大小
	float range[] = { 0, 256 };  // 像素值范围
	const float* histRange = { range };
	bool uniform = true;  // 直方图是否均匀
	bool accumulate = false;  // 直方图是否累积

	// 计算直方图
	cv::Mat hist_ori;
	cv::Mat hist_out;
	cv::calcHist(&image, 1, nullptr, cv::Mat(), hist_ori, 1, &histSize, &histRange, uniform, accumulate);
	cv::calcHist(&outimage, 1, nullptr, cv::Mat(), hist_out, 1, &histSize, &histRange, uniform, accumulate);

	// 显示直方图
	auto Hist=[=](cv::Mat hist){
	int histWidth = 512, histHeight = 400;
	int binWidth = cvRound(static_cast<double>(histWidth) / histSize);
	cv::Mat histImage(histHeight, histWidth, CV_8UC3, cv::Scalar(0, 0, 0));

	// 归一化直方图值
	cv::normalize(hist, hist, 0, histImage.rows, cv::NORM_MINMAX, -1, cv::Mat());

	// 绘制直方图
	for (int i = 0; i < histSize; ++i) {
		int binHeight = cvRound(hist.at<float>(i));
		cv::rectangle(histImage, cv::Point(i * binWidth, histHeight), cv::Point((i + 1) * binWidth, histHeight - binHeight), cv::Scalar(255, 255, 255), -1);
	}

	// 显示结果
	cv::imshow("Histogram", histImage);
	cv::waitKey(0);
	};
	Hist(hist_ori);
	Hist(hist_out);
	return outimage;
}
