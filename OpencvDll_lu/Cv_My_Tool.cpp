#include "Cv_My_Tool.h"

bool Cv_My_Tool::ProcessCalibrationImage(cv::Mat srcImg, cv::Mat& colorImg)
{
	if (srcImg.data == NULL || colorImg.data == NULL)
	{
		return false;
	}
	try
	{

		int nThreshold = 50;
		int nWidthMin = 100;
		int nWidthMax = 400;
		int nHeightMin = 100;
		int nHeightMax = 400;
		int nMinRadius = 45;

		vector<Point2d>vRobotPoints;
		vector<Point2d>vImagePoints;

		//TODO：处理图像，得到四个点胶坐标
		Mat gray;
		cvtColor(srcImg, gray, COLOR_BGR2GRAY);
		cv::Mat meanImg;
		blur(gray, meanImg, cv::Size(3, 3));
		Mat binImg;
		threshold(meanImg, binImg, nThreshold, 255, THRESH_BINARY_INV);//参数50
		Mat s;
		Mat kernel = getStructuringElement(MorphShapes::MORPH_ELLIPSE, Size(7, 7));
		morphologyEx(binImg, s, MORPH_OPEN, kernel);
		cv::Mat labels, stats, centroids;
		int nccomps = cv::connectedComponentsWithStats(s, labels, stats, centroids);//连通域分析
		std::vector<cv::Vec3b> colors(nccomps);
		std::vector<int> selectFlag(nccomps);
		selectFlag.assign(nccomps, 1);
		//colors[0] = cv::Vec3b(0, 0, 0);
		for (int i = 1; i < nccomps; ++i)
		{
			//colors[i] = cv::Vec3b(rand() % 256, rand() % 256, rand() % 256);
			if (stats.at<int>(i, cv::CC_STAT_HEIGHT) < nWidthMin || stats.at<int>(i, cv::CC_STAT_HEIGHT) > nWidthMax || stats.at<int>(i, cv::CC_STAT_WIDTH) < nHeightMin || stats.at<int>(i, cv::CC_STAT_WIDTH) > nHeightMax || stats.at<int>(i, cv::CC_STAT_AREA) < (3.14*nMinRadius *nMinRadius))//参数长宽上下限
			{
				//colors[i] = cv::Vec3b(0, 0, 0);
				selectFlag[i] = 0;
			}
		}
		cv::Mat imgBin(binImg.rows, binImg.cols, CV_8UC1, cv::Scalar(0));
		for (int y = 0; y < imgBin.rows; ++y)
		{
			for (int x = 0; x < imgBin.cols; ++x)
			{
				int label = labels.at<int>(y, x);
				// 如果是背景连通域，或者是未通过长宽筛选的连通域
				if (0 == label || 0 == selectFlag[label])
				{
					imgBin.at<uchar>(y, x) = 0;
					continue;
				}
				CV_Assert(0 <= label && label <= nccomps);
				imgBin.at<uchar>(y, x) = 255;
			}
		}
		vector<vector<cv::Point>> contours; vector<Vec4i> hierarchy;
		cv::findContours(imgBin, contours, RETR_EXTERNAL, CHAIN_APPROX_NONE);
		for (int i = 0; i < contours.size(); i++)
		{
			RotatedRect rc = fitEllipse(contours[i]);
			if (rc.center.x < 300 || rc.center.y>1500 || rc.center.x > 2000)
			{
				continue;
			}
			vImagePoints.push_back(rc.center);
		}
		if (vImagePoints.size() != 4)
		{
			return false;
		}

		for (int i = 0; i < vImagePoints.size(); i++)
		{
			cv::circle(colorImg, vImagePoints[i], 5, Scalar(0, 255, 0), 3);
			cv::circle(colorImg, vImagePoints[i], 80, Scalar(0, 255, 0), 3);
			//drawContours(colorImg, contours, i, Scalar(0, 0, 255), 10, 8, hierarchy, 0);
			cv::putText(colorImg, "Point:" + to_string(i + 1), vImagePoints[i], 20, 0.6, cv::Scalar(255, 0, 0), 2);
		}
		return true;
	}
	catch (...)
	{
		return  false;
	}
}

