// OpencvDll_lu.cpp : 此文件包含 "main" 函数。程序执行将在此处开始并结束。
//

#include <iostream>
#include"cvBlobTool.h"
#include"EdgeRake.h"
#include"Cv_My_Tool.h"
#include "Image_Process.h"

////BLob分析+找边
int test1()
{
	double start = clock();
	Mat srcImage = cv::imread("image/test1.jpg");
	Mat dstImage;
	int id = 0;
	vector<float>data(3);
	data[0] = 0.0; data[1] = 0.0; data[2] = 0.0;
	//Z Y轴校准
	if (true)
	{
		if (srcImage.channels() == 3)
		{
			cvtColor(srcImage, dstImage, COLOR_BGR2GRAY);
		}
		cvBlobTool b;
		std::vector<cvBlobTool::Blob> Blobs; cv::Mat thr_Image, maskImage, ShowImage;
		b._BlobTool(dstImage, maskImage, 180, "DarkBlobs", 100, Blobs, thr_Image, ShowImage, 1); //DarkBlobs
		if (Blobs.size() == 0)
		{
			return false;
		}

		Mat cal_o_L; vector<Point2f> cal_outaddps_L; cal_outaddps_L.clear();
		int cal_L = b.cvFindLineTool(dstImage, Point(Blobs[0].RotCenter.x - Blobs[0].rectWidth / 2 + 20, Blobs[0].RotCenter.y + Blobs[0].rectHeight / 2 - 100), Point(Blobs[0].RotCenter.x - Blobs[0].rectWidth / 2 + 20, Blobs[0].RotCenter.y + Blobs[0].rectHeight / 2 - 60), 90, 10, 5, 5, 5, "outer", "max", "negative", cal_outaddps_L, cal_o_L, 1);
		if (cal_L == -1)
		{
			return false;
		}
		Point2f p1L; Point2f p2L;
		b.cvFitLineTool(cal_outaddps_L, cal_outaddps_L[0], cal_outaddps_L[cal_outaddps_L.size() - 1], 3, 1, p1L, p2L);
		line(srcImage, p1L, p2L, Scalar(0, 0, 255), 2, 8);
		double Y_L = (p1L.y + p2L.y) / 2;
		//右边
		Mat cal_o_R; vector<Point2f> cal_outaddps_R; cal_outaddps_R.clear();
		int cal_R = b.cvFindLineTool(dstImage, Point(Blobs[0].RotCenter.x + Blobs[0].rectWidth / 2 - 40, Blobs[0].RotCenter.y + Blobs[0].rectHeight / 2 - 100), Point(Blobs[0].RotCenter.x + Blobs[0].rectWidth / 2 - 40, Blobs[0].RotCenter.y + Blobs[0].rectHeight / 2 - 60), 90, 10, 5, 5, 5, "inner", "max", "negative", cal_outaddps_R, cal_o_R, 1);
		if (cal_R == -1)
		{
			return false;
		}
		Point2f p1R; Point2f p2R;
		b.cvFitLineTool(cal_outaddps_R, cal_outaddps_R[0], cal_outaddps_R[cal_outaddps_R.size() - 1], 3, 1, p1R, p2R);
		line(srcImage, p1R, p2R, Scalar(0, 0, 255), 2, 8);
		double Y_R = (p1R.y + p2R.y) / 2;
		double DisTanceY = (Y_R + Y_L) / 2;
		double X_L = (p1L.x + p2L.x) / 2;
		double X_R = (p1R.x + p2R.x) / 2;
		double Cal_X = (X_L + X_R) / 2;
		Point Mpoint = Point(Blobs[0].RotCenter.x, Blobs[0].RotCenter.y + Blobs[0].rectHeight / 2);
		//下边
		Mat cal_o; vector<Point2f> cal_outaddps; cal_outaddps.clear();
		//int cal = b.cvFindLineTool(dstImage, Point(Mpoint.x - 80, Mpoint.y), Point(Mpoint.x + 80, Mpoint.y), 50, 10, 20, 5, 5, "outer", "max", "negative", cal_outaddps, cal_o, 1);
		int cal = b.cvFindLineTool(dstImage, Point(Cal_X - 40, Mpoint.y), Point(Cal_X + 40, Mpoint.y), 50, 10, 20, 5, 5, "outer", "max", "negative", cal_outaddps, cal_o, 1);
		if (cal == -1)
		{
			return false;
		}
		float X = 0; float Y = 0;
		Point2f p1; Point2f p2;
		b.cvFitLineTool(cal_outaddps, cal_outaddps[0], cal_outaddps[cal_outaddps.size() - 1], 3, 1, p1, p2);

		line(srcImage, p1, p2, Scalar(0, 0, 255), 2, 8);

		EdgeRake r;
		//左边交点
		cv::Point2f LPoint;
		r.RZ_IntersectionLineLine(p1L, p2L, p1, p2, LPoint);
		circle(srcImage, LPoint, 3, Scalar(0, 255, 0), 2, 8);
		//右边交点
		cv::Point2f RPoint;
		r.RZ_IntersectionLineLine(p1R, p2R, p1, p2, RPoint);
		circle(srcImage, RPoint, 3, Scalar(0, 255, 0), 2, 8);

		double YPozision = (RPoint.x + LPoint.x) / 2;
		Point p3 = Point((p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
		circle(srcImage, p3, 3, Scalar(0, 255, 0), 2, 8);
		//b.cvDrawXLD(srcImage, Blobs, Scalar(255, 0, 0), Point(0, 0), 2);
		data[1] = YPozision;
		data[2] = p3.y;
		/*data[2] = 0.0024*data[2];*/
		//data[2] = round(data[2] * pow(10, 2)) * pow(10, -2);//四舍五入保留两位2位小数
		//data[1] = round(data[1] * pow(10, 2)) * pow(10, -2);//四舍五入保留两位2位小数
		if (id == 3)
		{
			putText(srcImage, to_string(data[1]), Point(500, 500), 2, 2, Scalar(255, 0, 0), 10, 8);
			putText(srcImage, to_string(data[2]), Point(500, 800), 2, 2, Scalar(255, 0, 0), 10, 8);
		}

		//std::memcpy(imgOut, srcImage.data, 3 * srcImage.cols * srcImage.rows * sizeof(char));

	}
	
}
//BLob分析+找圆
int test2()
{
	Mat srcImage = cv::imread("image/test2.jpg");
	Mat dstImage;
	int id = 0;
	vector<float>data(3);
	data[0] = 0.0; data[1] = 0.0; data[2] = 0.0;
	//Z Y轴校准
	//X轴校准
	if (true)
	{
		if (srcImage.channels() == 3)
		{
			cvtColor(srcImage, dstImage, COLOR_BGR2GRAY);
		}
		cvBlobTool b;
		std::vector<cvBlobTool::Blob> Blobs1; cv::Mat thr_Image, maskImage, ShowImage;
		std::vector<cvBlobTool::Blob> Blobs;
		b._BlobTool(dstImage, maskImage, 200, "LightBlobs", 2000, Blobs1, thr_Image, ShowImage, 1); //DarkBlobs
		if (Blobs1.size() == 0)
		{
			return false;
		}
		for (int i = 0; i < Blobs1.size(); i++)
		{
			//判断Blob是否是圆
			if (Blobs1[i].RotWidth / Blobs1[i].RotHeight<1.1&&Blobs1[i].RotWidth / Blobs1[i].RotHeight>0.9&&Blobs1[i].Area < 70000)
			{
				Blobs.push_back(Blobs1[i]);
			}
		}
		if (Blobs.size() == 0)
		{
			return false;
		}
		b.cvDrawXLD(srcImage, Blobs, Scalar(0, 255, 0), Point(0, 0));
		
		float CenterX1 = Blobs[0].RotCenter.x; float CenterY1 = Blobs[0].RotCenter.y; float A = 0;
		
		circle(srcImage, Point(CenterX1, CenterY1), A, Scalar(255, 0, 0), 3, 8);
		int CenterX = CenterX1; int CenterY = CenterY1;
		data[0] = CenterX1;
		data[1] = CenterY1;
		circle(srcImage, Point(CenterX1, CenterY1), 5, Scalar(255, 0, 0), 5, 8);
		
		if (id == 1)
		{
			putText(srcImage, to_string(data[0]), Point(200, 500), 2, 5, Scalar(255, 0, 0), 10, 8);
			putText(srcImage, to_string(data[1]), Point(200, 800), 2, 5, Scalar(255, 0, 0), 10, 8);
		}

		

	}
}
//阴影补正
void test3()
{
 cvBlobTool b;
 cv::Mat image = cv::imread("image/test3.png");

 cv::Rect  Roi(cv::Point(170,156), cv::Point(410,234));
 cv::Mat imageroi = image(Roi);
 if (image.channels() == 3)
 {
	 cvtColor(imageroi, imageroi, COLOR_BGR2GRAY);
 }

 cv::Mat outImg;

 enum CorrectionMethod
 {
	 Correction_MEANVALUE,	//平均值补正
	 Correction_MEDIAN,	    //中间值补正
	 Correction_SHADOW,		//阴影补正
 };
 cvBlobTool::CorrectionMethod method;

 method = cvBlobTool::Correction_MEANVALUE;
 cvBlobTool::ExtractionType type;
 type= cvBlobTool::Extraction_DARK;
 b.cvRealTimeShadeCorrection(imageroi, method, 9, "X", "DarkMark", type, 1, 4, outImg);


}
//连通域分析
void test4() {
	Cv_My_Tool tool;
	cv::Mat image = cv::imread("image/test4.jpg");
	cv::Mat colorImg;
	image.copyTo(colorImg);
	tool.ProcessCalibrationImage(image, colorImg);
}
//图像处理
void test5()
{
	Image_Process imageprocess;
	cv::Mat image = cv::imread("image/图像反转.tif");
	imageprocess.img_trans(image);
	cv::Mat gamma_image = cv::imread("gama.tif");
	float gamma = 0.5;
	cv::Mat correctedImage = imageprocess.gammaCorrection(gamma_image, gamma);

}
// 分段线性拉伸变换函数
void test6()
{
	Image_Process imageprocess;
	cv::Mat gamma_image = cv::imread("image/gama.tif");
	
	// 定义分段线性拉伸变换的控制点
	std::vector<cv::Point2f> points;
	points.push_back(cv::Point2f(0, 0));  // 输入图像的最小灰度值映射到输出的最小灰度值
	points.push_back(cv::Point2f(100, 50));  // 输入图像的灰度值100映射到输出的灰度值50
	points.push_back(cv::Point2f(200, 200));  // 输入图像的灰度值200映射到输出的灰度值200
	points.push_back(cv::Point2f(255, 255));  // 输入图像的最大灰度值映射到输出的最大灰度值
	cv::Mat correctedImage = imageprocess.piecewiseLinearStretch(gamma_image, points);

}
//直方图均衡化
void test7()
{
	Image_Process imageprocess;
    cv::Mat gamma_image = cv::imread("image/equalizeHist.tif");
	cvtColor(gamma_image, gamma_image, COLOR_BGR2GRAY);
	cv::Mat correctedImage = imageprocess.equalHist(gamma_image);
}
int test_Blob()
{
	double start = clock();
	Mat srcImage = cv::imread("image/test1.jpg");
	cvBlobTool b;
	std::vector<cvBlobTool::Blob> Blobs; cv::Mat thr_Image, maskImage, ShowImage;
	b._BlobTool(srcImage, maskImage, 180, "DarkBlobs", 100, Blobs, thr_Image, ShowImage, 1); 
	if (Blobs.size() == 0)
	{
		return false;
	}
}
int testfindline()
{
	double start = clock();
	Mat srcImage = cv::imread("image/test1.jpg");

	cvBlobTool b;
	std::vector<cvBlobTool::Blob> Blobs; cv::Mat thr_Image, maskImage, ShowImage;
	b._BlobTool(srcImage, maskImage, 180, "DarkBlobs", 100, Blobs, thr_Image, ShowImage, 1); //DarkBlobs
	if (Blobs.size() == 0)
	{
		return false;
	}

	Mat cal_o_L; vector<Point2f> cal_outaddps_L; cal_outaddps_L.clear();
	Point A1 = Point(Blobs[0].RotCenter.x - Blobs[0].rectWidth / 2 + 20, Blobs[0].RotCenter.y + Blobs[0].rectHeight / 2 - 100);
	Point A2 = Point(Blobs[0].RotCenter.x - Blobs[0].rectWidth / 2 + 20, Blobs[0].RotCenter.y + Blobs[0].rectHeight / 2 - 60);
	int cal_L = b.cvFindLineTool(srcImage, A1, A2, 90, 10, 5, 5, 5, "outer", "max", "negative", cal_outaddps_L, cal_o_L, 1);
	if (cal_L == -1)
	{
		return false;
	}
	Point2f p1L; Point2f p2L;
	b.cvFitLineTool(cal_outaddps_L, cal_outaddps_L[0], cal_outaddps_L[cal_outaddps_L.size() - 1], 3, 1, p1L, p2L);
	line(srcImage, p1L, p2L, Scalar(0, 0, 255), 2, 8);

}
int test_dyn_threshold()
{
	double start = clock();
	Mat srcImage = cv::imread("image/surface_scratch.png");
	cvBlobTool b;
	std::vector<cvBlobTool::Blob> Blobs; cv::Mat threshold_Image, maskImage, ShowImage;
	cv::cvtColor(srcImage, srcImage, COLOR_BGR2GRAY);
	cv::medianBlur(srcImage, threshold_Image, 7);
	b._dyn_threshold(srcImage, threshold_Image, maskImage, "Dark", 5, Blobs, ShowImage, 100,1);
	return 0;
}
int main()
{
	//test1();
	//test2();
	//test3();
	//test4();
	//test5();
	//test6();
	//test7();
	test_Blob();
	//testfindline();
	//test_dyn_threshold();
}

