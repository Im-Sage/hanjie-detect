
#include<iostream>
#include<string>
#include<math.h>
#include <random>
#include "cvBlobTool.h"
#include <direct.h>


using namespace cv;
using namespace std;

cvBlobTool::cvBlobTool()
{

}
cvBlobTool::~cvBlobTool()
{

}


//卡尺双线性采样
int cvBlobTool::AffineTransformTool(Mat InputImage, OutputArray OutImage, RotatedRect rotRect, int SamplingMode)
{
	double CenterX = rotRect.center.x;
	double CenterY = rotRect.center.y;
	double Length = rotRect.size.width;
	double Height = rotRect.size.height;
	double Angle = rotRect.angle;

	if (InputImage.empty())
		return -1;
	if (InputImage.channels() != 1)
		return -1;

	//角度转弧度                                 
	//弧度 = (角度 * CV_PI) / 180      
	//弧度转角度
	//角度 = (弧度 * 180) / CV_PI
	double angle = (Angle * CV_PI) / 180;

	OutImage.create(Size(Length, Height), CV_32FC1);
	cv::Mat rectangle = OutImage.getMat();
	int rows = rectangle.rows;
	int cols = rectangle.cols;

	for (int j = 0; j < rows; j++)
	{
		float* data = rectangle.ptr<float>(j);
		for (int i = 0; i < cols; i++)
		{
			//根据极坐标计算公式设置展平矩形对应位置的像素值			
			double rho = std::sqrtf(((cols / 2 - i)*(cols / 2 - i)) + ((rows / 2 - j)*(rows / 2 - j)));
			double aa = angle + std::atan2((j - rows / 2), (i - cols / 2));
			if (SamplingMode == 0)
			{
				int x = (float)CenterX + rho * std::cos(aa) + 0.5; //+0.5四舍五入
				int y = (float)CenterY + rho * std::sin(aa) + 0.5; ////+0.5四舍五入
				data[i] = InputImage.at<uchar>(y, x);
			}
			else if (SamplingMode == 1)
			{
				double x0 = (float)CenterX + rho * std::cos(aa); if (x0 <= 0) x0 = 0.1; if (x0 > InputImage.cols - 2)  x0 = InputImage.cols - 2 + 0.1;
				double y0 = (float)CenterY + rho * std::sin(aa); if (y0 <= 0) y0 = 0.1; if (y0 > InputImage.rows - 2)  y0 = InputImage.rows - 2 + 0.1;
				int x1 = cvFloor(x0);//向下取整 
				int x2 = cvCeil(x0);//即向上取整
				int y1 = cvFloor(y0);//向下取整
				int y2 = cvCeil(y0);//即向上取整
				if (x1 == x2 || y1 == y2)
				{
					if (x1 == x2 && y1 == y2)  data[i] = (float)InputImage.at<uchar>(y1, x1);
					else if (x1 == x2 && y1 != y2) data[i] = (float)InputImage.at<uchar>(cvRound(y0), x1);
					else if (x1 != x2 && y1 == y2) data[i] = (float)InputImage.at<uchar>(y1, cvRound(x0));
				}
				else
				{
					uchar* data1 = InputImage.ptr<uchar>(y1);
					uchar* data2 = InputImage.ptr<uchar>(y2);
					int P11 = data1[x1];
					int P12 = data1[x2];
					int P21 = data2[x1];
					int P22 = data2[x2];
					data[i] = (float)(P11 * (x2 - x0) * (y2 - y0) + P12 * (x0 - x1) * (y2 - y0) + P21 * (x2 - x0) * (y0 - y1) + P22 * (x0 - x1) * (y0 - y1));
				}
			}
		}
	}

	return 1;
}

//卡尺工具阈值筛选
void cvBlobTool::FindPeak(cv::Mat filteredMap, float fAmpThreshold, std::vector<int>& peakPos)
{
	std::vector<int> sign;
	float *projectMap = filteredMap.ptr<float>(0);
	for (int i = 1; i < filteredMap.cols; i++)
	{
		auto diff = projectMap[i] - projectMap[i - 1];
		if (diff < 0.0f)
		{
			sign.push_back(-1);
		}
		else if (diff > 0.0f)
		{
			sign.push_back(1);
		}
		else
		{
			sign.push_back(0);
		}
	}

	for (int j = 1; j < sign.size(); j++)
	{
		int diff = sign[j] - sign[j - 1];
		if (diff != 0 && (abs(projectMap[j]) > fAmpThreshold))
		{
			peakPos.push_back(j);
		}
	}
}

//卡尺工具极性判断
void cvBlobTool::PolarityFiter(std::vector<int> peeks, float projectMap[], const char *ccTransition, bool &found, std::vector<float>& dist)
{
	std::vector<float> dist0;
	if (strcmp("all", ccTransition) == 0) //不分极性
	{
		float maxDist = 0;
		int maxPos = 0;
		for (auto&peek : peeks)
		{
			if (projectMap[peek] != 0 && abs(projectMap[peek]) > maxDist)
			{
				maxPos = peek;
				found = true;
				dist0.push_back((float)maxPos);
			}
		}
	}
	else if (strcmp("positive", ccTransition) == 0) //正极性
	{
		float maxDist = 0;
		int maxPos = 0;
		for (auto&peek : peeks)
		{
			if (projectMap[peek] < 0 && abs(projectMap[peek]) > maxDist)
			{
				maxPos = peek;
				found = true;
				dist0.push_back((float)maxPos);
			}

		}

	}
	else if (strcmp("negative", ccTransition) == 0)
	{
		//找最大的负
		float maxDist = 0;
		int maxPos = 0;
		for (auto&peek : peeks)
		{
			if (projectMap[peek] > 0 && projectMap[peek] > maxDist)
			{
				maxPos = peek;
				found = true;
				dist0.push_back((float)maxPos);
			}

		}

	}
	else
	{
		found = false;
	}
	dist = dist0;
}

int filterP(vector<Point2f> InPoints, vector<double> Values, int Num, vector<Point2f> &OutPoints, vector<Point2f> &opts)
{
	if (InPoints.size() != Values.size() || Values.size() < 10)
	{
		OutPoints = InPoints;
		return -1;
	}

	vector <cvBlobTool::sort_st> sort_array(Values.size());
	for (int i = 0; i < Values.size(); ++i) {
		sort_array[i].index = i;
		sort_array[i].value = Values[i];
	}
	sort(sort_array.begin(), sort_array.end(), [](cvBlobTool::sort_st a, cvBlobTool::sort_st b) {return a.value > b.value; });

	vector <cvBlobTool::sort_st> sort_Index(Num);
	for (size_t i = 0; i < Num; i++)
	{
		sort_Index[i] = sort_array[i];
	}
	sort(sort_Index.begin(), sort_Index.end(), [](cvBlobTool::sort_st a, cvBlobTool::sort_st b) {return a.index > b.index; });

	for (size_t i = 0; i < Num; i++)
	{
		vector<Point2f>::iterator  iter = InPoints.begin() + sort_Index[i].index;
		opts.push_back(InPoints[sort_Index[i].index]);
		InPoints.erase(iter);

	}
	OutPoints = InPoints;
}
int filterP(vector<Point> InPoints, vector<double> Values, int Num, vector<Point> &OutPoints, vector<Point> &opts)
{
	if (InPoints.size() != Values.size() || Values.size() < 10)
	{
		OutPoints = InPoints;
		return -1;
	}

	vector <cvBlobTool::sort_st> sort_array(Values.size());
	for (int i = 0; i < Values.size(); ++i) {
		sort_array[i].index = i;
		sort_array[i].value = Values[i];
	}
	sort(sort_array.begin(), sort_array.end(), [](cvBlobTool::sort_st a, cvBlobTool::sort_st b) {return a.value > b.value; });

	vector <cvBlobTool::sort_st> sort_Index(Num);
	for (size_t i = 0; i < Num; i++)
	{
		sort_Index[i] = sort_array[i];
	}
	sort(sort_Index.begin(), sort_Index.end(), [](cvBlobTool::sort_st a, cvBlobTool::sort_st b) {return a.index > b.index; });

	for (size_t i = 0; i < Num; i++)
	{
		vector<Point>::iterator  iter = InPoints.begin() + sort_Index[i].index;
		opts.push_back(InPoints[sort_Index[i].index]);
		InPoints.erase(iter);
	}
	OutPoints = InPoints;
}

//获取旋转矩形的四角点坐标
void cvBlobTool::get_rotate_points(cv::RotatedRect rect, cv::Point2f vetPoints[4])
{
	rect.points(vetPoints);
	cv::Point2f curpoint;
	//按X轴排序
	for (int i = 0; i < 4; ++i) {
		for (int k = i + 1; k < 4; ++k) {
			if (vetPoints[i].x > vetPoints[k].x) {
				curpoint = vetPoints[i];
				vetPoints[i] = vetPoints[k];
				vetPoints[k] = curpoint;
			}
		}
	}


	//判断X坐标前两个定义左上左下角
	if (vetPoints[0].y > vetPoints[1].y) {
		curpoint = vetPoints[0];
		vetPoints[0] = vetPoints[1];
		vetPoints[1] = vetPoints[3];
		vetPoints[3] = curpoint;
	}
	else {
		curpoint = vetPoints[3];
		vetPoints[3] = vetPoints[1];
		vetPoints[1] = curpoint;
	}
	//判断X坐标后两个定义右上右下角
	if (vetPoints[1].y > vetPoints[2].y) {
		curpoint = vetPoints[1];
		vetPoints[1] = vetPoints[2];
		vetPoints[2] = curpoint;
	}

}

//已知旋转矩形中心，长，宽，角度，求4角点坐标
void cvBlobTool::get_rotate_4poinrs(cv::RotatedRect rect, cv::Point2f vetPoints[4])
{
	float cx = rect.center.x;           //@param cx 旋转中心点 x 坐标
	float cy = rect.center.y; 	        //@param cy 旋转中心点 y 坐标
	float arrowAngle = rect.angle;	    //@param arrowAngle 旋转角度
	float scaleW = rect.size.width;	    //@param scaleW 宽
	float scaleH = rect.size.height; 	//@param scaleH 高

	//角度转换
	float X1, Y1, X2, Y2, X3, Y3, X4, Y4;
	float angle = (180 - arrowAngle) * CV_PI / 180;
	cv::Point2f left_up = { cx - scaleW / 2, cy - scaleH / 2 };//左上
	cv::Point2f	left_down = { cx - scaleW / 2,cy + scaleH / 2 };//左下	
	cv::Point2f right_up = { cx + scaleW / 2,cy - scaleH / 2 };//右上
	cv::Point2f right_down = { cx + scaleW / 2,cy + scaleH / 2 };//右下

	//按逆时针或者顺时针旋转角度center.x后的四个点坐标
	X1 = (left_up.x - cx) * std::cos(angle) - (left_up.y - cy) * std::sin(angle) + cx;
	Y1 = (left_up.y - cy) *std::cos(angle) + (left_up.x - cx) * std::sin(angle) + cy;
	X2 = (left_down.x - cx) * std::cos(angle) - (left_down.y - cy) * std::sin(angle) + cx;
	Y2 = (left_down.y - cy) * std::cos(angle) + (left_down.x - cx) * std::sin(angle) + cy;
	X3 = (right_up.x - cx) *std::cos(angle) - (right_up.y - cy) * std::sin(angle) + cx;
	Y3 = (right_up.y - cy) * std::cos(angle) + (right_up.x - cx) * std::sin(angle) + cy;
	X4 = (right_down.x - cx) * std::cos(angle) - (right_down.y - cy) * std::sin(angle) + cx;
	Y4 = (right_down.y - cy) * std::cos(angle) + (right_down.x - cx) * std::sin(angle) + cy;

	vetPoints[0] = cv::Point2f(X1, Y1); vetPoints[1] = cv::Point2f(X2, Y2);
	vetPoints[2] = cv::Point2f(X4, Y4); vetPoints[3] = cv::Point2f(X3, Y3);

	return;

}

//已知4角点坐标，求旋转矩形中心，长，宽，角度
void cvBlobTool::get_rotate_center(cv::Point2f vetPoints[4], cv::RotatedRect &rect)
{
	cv::Point2f left_up = vetPoints[0];//左上
	cv::Point2f	left_down = vetPoints[1];//左下	
	cv::Point2f right_up = vetPoints[3];//右上
	cv::Point2f right_down = vetPoints[2];//右下
	//矩形的高
	float xh = std::abs(left_up.x - left_down.x);
	float yh = std::abs(left_up.y - left_up.y);
	float height = std::sqrt(std::pow(xh, 2) + std::pow(yh, 2));
	//矩形的宽
	float xw = std::abs(left_up.x - right_up.x);
	float yw = std::abs(left_up.y - right_up.y);
	float width = std::sqrt(std::pow(xw, 2) + std::pow(yw, 2));
	//选两个点求旋转角度
	float tana = (right_up.y - left_up.y) / (right_up.x - left_up.x);
	float angle = 180 * std::atan(tana) / CV_PI;
	//求中心点坐标
	cv::Point2f center_d3xy0 = { (left_up.x + right_down.x) / 2,(left_up.y + right_down.y) / 2 };
	cv::Point2f center_d3xy1 = { (left_down.x + right_up.x) / 2, (left_down.y + right_up.y) / 2 };
	cv::Point2f center_d3xy = { (center_d3xy0.x + center_d3xy1.x) / 2, (center_d3xy0.y + center_d3xy1.y) / 2 };

	rect.center = center_d3xy;
	rect.angle = angle;
	rect.size.width = width;
	rect.size.height = height;

	return;
}

//获取线的角度 type = 1 返回弧度；type = 0返回角度；
double cvBlobTool::get_LineAngle(cv::Point2f pt1, cv::Point2f pt2, int type)
{
	//计算pt1与pt2之间的角度
	float radian = atan2((pt2.y - pt1.y), (pt2.x - pt1.x));//弧度   该函数返回值范围是[-pi,pi]	
	float angle = radian * 180 / CV_PI;//角度

	if (type == 1) return radian;
	return angle;
}

//点到直线的距离
double cvBlobTool::get_ppDistance(Point2f point1, Point2f point2)
{
	double distance = sqrtf(powf((point1.x - point2.x), 2) + powf((point1.y - point2.y), 2));
	return distance;
}

////获取亚像素
float cvBlobTool::subPixelValue(cv::Mat &img, float x, float y)
{
	// boundary check
	if (x < 0)
		x = 0;
	if (y < 0)
		y = 0;
	if (x >= img.cols - 1)
		x = img.cols - 1 - 0.001;
	if (y > img.rows - 1)
		y = img.rows - 1 - 0.001;

	uchar *data = &img.data[int(y) * img.step + int(x)]; //行*每行步长+列； 亚像素点最近的左上角
	float xx = x - floor(x);                             //亚像素点到左边整数的距离
	float yy = y - floor(y);                             //亚像素点到上边整数的距离
	return float(
		(1 - xx) * (1 - yy) * data[0] +
		xx * (1 - yy) * data[1] +
		(1 - xx) * yy * data[img.step] +
		xx * yy * data[img.step + 1]);
}

//绘制斑点渲染图
void cvBlobTool::cvDrawXLD(cv::Mat colorImage, std::vector<cvBlobTool::Blob> blobs, cv::Scalar scalar, cv::Point Offset)
{
	std::vector<std::vector<cv::Point>> xld_L;
	for (int m = 0; m < blobs.size(); m++)
	{
		std::vector<cv::Point> points;
		for (int n = 0; n < blobs[m].mPoints.size(); n++)
		{
			cv::Point p = blobs[m].mPoints[n] + Offset;
			points.push_back(p);
		}
		xld_L.push_back(points);
	}
	cv::drawContours(colorImage, xld_L, -1, scalar, -1);

	return;
}

//弧度转角度
int cvBlobTool::cvRadToDeg(float inRad, float & outDeg)
{
	try
	{
		outDeg = (inRad) * 180 / CV_PI;
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}
//角度转弧度
int cvBlobTool::cvDegToRad(float inDeg, float &outRad)
{
	try
	{
		outRad = (inDeg)*CV_PI / 180;
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

//******************************************************************************************************************************************//

//Blob工具
int cvBlobTool::_BlobTool( cv::Mat InputImage, const cv::Mat MaskImage, int threshold, const char* Polarity, double minArea, std::vector<Blob> &OutBlobs, cv::Mat &outImage, cv::Mat &renderImage, int toolModel)
{
	try
	{
		if (InputImage.empty())
		{
			return -1;
		}
		//显示用
		cv::Mat imgShow; cv::Mat temimg;
		// 检查输入图像的通道数
		if (InputImage.channels() == 3)
		{
			imgShow = InputImage.clone(); // 克隆原始图像
			cv::cvtColor(InputImage, InputImage, cv::COLOR_BGR2GRAY); // 转换为灰度图
		}
		else if (InputImage.channels() == 1)
		{
			imgShow = InputImage.clone(); // 克隆灰度图像
			cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR); // 转换为BGR格式
		}

		// 处理工具模式
		if (toolModel == 1&& imgShow.channels() == 1)cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR); // 转换为BGR格式
		

		//掩膜标志
		bool Mask = false;
		if (!MaskImage.empty())Mask = true;

		int polarity = 0;
		if (strcmp("DarkBlobs", Polarity) == 0)  //白底黑点
			polarity = THRESH_BINARY_INV;
		else if (strcmp("LightBlobs", Polarity) == 0)  //黑底白点
			polarity = THRESH_BINARY;
		else
			return 2;
		cv::threshold(InputImage, outImage, threshold, 255, polarity);

		if (Mask)
			cv::bitwise_and(outImage, MaskImage, outImage);

		//形态学变换
		Mat Element1, Element2;
		Element1 = getStructuringElement(MORPH_RECT, Size(1, 1)); //MORPH_RECT--矩形结构   //MORPH_CROSS--十字结构  //MORPH_ELLIPSE--椭圆结构
		//Element2 = getStructuringElement(MORPH_RECT, Size(3, 3)); //MORPH_RECT--矩形结构   //MORPH_CROSS--十字结构  //MORPH_ELLIPSE--椭圆结构
		cv::morphologyEx(outImage, outImage, MORPH_CLOSE, Element1);
		//cv::morphologyEx(outImage, outImage, MORPH_CLOSE, Element2);
		//MORPH_ERODE = 0,       图像腐蚀
		//MORPH_DILATE = 1,      图像膨胀 
		//MORPH_OPEN = 2,        开运算
		//MORPH_CLOSE = 3,       闭运算
		//MORPH_GRADIENT = 4,    形态学梯度
		//MORPH_TOPHAT = 5,      顶帽运算
		//MORPH_BLACKHAT = 6,    黑帽运算
		//MORPH_HITMISS = 7      击中击不中运算

		std::vector<std::vector<Point>> points0;
		std::vector<cv::Vec4i> hierarchy;
		//cv::findContours(outImage, points0, RETR_EXTERNAL, CHAIN_APPROX_NONE);
		//cv::findContours(outImage, points0, RETR_LIST, CHAIN_APPROX_NONE);
		/*
		轮廓检索模式决定了如何检索轮廓。OpenCV提供了以下几种模式：
		cv::RETR_EXTERNAL：只检索最外层的轮廓，忽略轮廓内部的孔洞。
		cv::RETR_LIST：检索所有的轮廓，但不创建任何父子关系。
		cv::RETR_CCOMP：检索所有的轮廓，并将它们组织为两层：外层轮廓和它们的内层轮廓（孔洞）。
		cv::RETR_TREE：检索所有的轮廓，并重新建立完整的轮廓层次结构。
		hierarchy[index] 获取指定轮廓的层次信息，i 是一个包含四个值的向量：
        i[0]：下一个轮廓的索引（Next)
        i[1]：前一个轮廓的索引 (Previous)
        i[2]：第一个子轮廓的索引 (First Child)
        i[3]：父轮廓的索引 (Parent)
		*/
		cv::findContours(outImage, points0, hierarchy, RETR_CCOMP, CHAIN_APPROX_NONE);
		if (points0.size() <= 0) return -1;

		int id = 0;
		std::vector<Blob>myRegions;
		for (int index = points0.size() - 1; index >= 0; index--)
		{
			float radius = 0; Point2f center = Point2f{ 0,0 };
			Blob myregion;
			//面积
			double area = fabs(cv::contourArea(points0[index], true));
			if (points0[index].size() > 3 && area > minArea)
			{
				myregion.Label = id;
				cv::Vec4i i = hierarchy[index];
				if (i[2] == -1 && i[3] != -1)
					myregion.ConnectivityLabel = 0; // 内部没有子轮廓
				else if (i[2] != -1 && i[3] == -1)
					myregion.ConnectivityLabel = 1; // 外部有子轮廓
				else if (i[2] == -1 && i[3] == -1)
					myregion.ConnectivityLabel = 1; // 没有父轮廓和子轮廓
				//面积
				myregion.Area = area;

				//周长
				double l = cv::arcLength(points0[index], true);
				myregion.perimeter = l;

				//近圆度
				double circularity = (4 * CV_PI* (area)) / (l * l);
				myregion.circularity = circularity;

				//外接矩形
				cv::Rect rec = cv::boundingRect(points0[index]);
				myregion.rectOrigin = cv::Point2f(rec.x, rec.y);
				myregion.rectWidth = rec.width;
				myregion.rectHeight = rec.height;

				//外接矩形（角度）
				cv::RotatedRect Rotrec = cv::minAreaRect(points0[index]);
				myregion.RotCenter = Rotrec.center;
				myregion.RotWidth = Rotrec.size.width;
				myregion.RotHeight = Rotrec.size.height;
				myregion.angle = Rotrec.angle;
				//四角点坐标
				cv::Point2f pp2[4];
				get_rotate_points(Rotrec, myregion.RotPoints);

				//轮廓点集
				myregion.mPoints = points0[index];

				if (toolModel == 1)
				{
					std::vector<std::vector<cv::Point>> xld(1); xld[0] = points0[index];
					cv::drawContours(imgShow, xld, -1, cv::Scalar(20, 255, 0));
					//cv::Mat PolyDPresult;
					//cv::approxPolyDP(points0[index], PolyDPresult, 4, true);
					//for (int i = 0; i < PolyDPresult.rows; i++)
					//{
					//	//最后一个坐标和第一个坐标相连
					//	if (i == PolyDPresult.rows - 1)
					//	{
					//		cv::Vec2i point1 = PolyDPresult.at<cv::Vec2i>(i);
					//		cv::Vec2i point2 = PolyDPresult.at<cv::Vec2i>(0);
					//		cv::line(imgShow, point1, point2, cv::Scalar(0, 255, 0), 1, 8, 0);
					//		break;
					//	}
					//	cv::Vec2i point1 = PolyDPresult.at<cv::Vec2i>(i);
					//	cv::Vec2i point2 = PolyDPresult.at<cv::Vec2i>(i + 1);
					//	cv::line(imgShow, point1, point2, cv::Scalar(0, 255, 0), 1, 8, 0);
					//}
					//cv::circle(imgShow, myregion.RotCenter, 2, Scalar(0, 0, 255), 2, 8, 0);
					//cv::putText(imgShow, format("%d", id), myregion.RotCenter, FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 1);
				}
				myRegions.push_back(myregion);
				id++;
			}
		}
		if (myRegions.size() > 0)
		{
			std::sort(myRegions.begin(), myRegions.end(), [](Blob a, Blob b) {return a.Area > b.Area; });
			OutBlobs = myRegions;
		}
		if (toolModel == 1) renderImage = imgShow.clone();
		return 1;
	}
	catch (...)
	{
		return -1;
	}
}

//动态阈值分割
int cvBlobTool::_dyn_threshold(cv::Mat OrigImage, cv::Mat ThresholdImage, cv::Mat MaskImage, const char* LightDark, int offset, std::vector<Blob> &Region, cv::Mat &renderImage, int filternums, int toolModel)
{
	try
	{
		if (OrigImage.empty() || ThresholdImage.empty())
		{
			return -1;
		}
		if (OrigImage.size() != OrigImage.size())
		{
			return -1;
		}
		//灰度图
		int incn = OrigImage.channels();
		if (OrigImage.channels() >= 3 || ThresholdImage.channels() >= 3)
		{
			return -1;
		}
		//显示用
		cv::Mat imgShow;
		if (toolModel == 1)
		{
			imgShow = OrigImage.clone();
			cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR);
		}
		//掩膜标志
		bool Mask = false;
		if (!MaskImage.empty())Mask = true;

		cv::Mat tempImage = cv::Mat::zeros(OrigImage.size(), OrigImage.type());
		tempImage.setTo(0);
		for (int i = 0; i < OrigImage.rows; i++)
		{
			uchar* data_ori = OrigImage.ptr<uchar>(i);
			uchar* data_thr = ThresholdImage.ptr<uchar>(i);
			uchar* data_temp = tempImage.ptr<uchar>(i);
			uchar* data_Mask = MaskImage.ptr<uchar>(i);
			for (int j = 0; j < OrigImage.cols; j++)
			{
				if (Mask == true && data_Mask[j] == 0)
					continue;
				if (strcmp("Light", LightDark) == 0)  //输出：原图 >= 阈值图 + offset
				{
					if (data_ori[j] >= data_thr[j] + offset)
						data_temp[j] = 255;
				}
				else if (strcmp("Dark", LightDark) == 0) //输出：原图 <= 阈值图 - offset
				{
					if (data_ori[j] <= data_thr[j] - offset)
						data_temp[j] = 255;
				}
				else if (strcmp("Equal", LightDark) == 0) //输出：阈值图 - offset <=  原图 <= 阈值图 + offset
				{
					if (data_ori[j] >= data_thr[j] - offset && data_ori[j] <= data_thr[j] + offset)
						data_temp[j] = 255;
				}
				else if (strcmp("not_Equal", LightDark) == 0) //输出：原图 <= 阈值图 - offset 和 原图 >= 阈值图 + offset
				{
					if (data_ori[j] <= data_thr[j] - offset || data_ori[j] >= data_thr[j] + offset)
						data_temp[j] = 255;
				}
				else
				{
					return -1;
				}
			}
		}



		//形态学变换
		Mat Element = getStructuringElement(MORPH_RECT, Size(3, 3)); //MORPH_RECT--矩形结构   //MORPH_CROSS--十字结构  //MORPH_ELLIPSE--椭圆结构 
		cv::morphologyEx(tempImage, tempImage, MORPH_CLOSE, Element);
		//MORPH_ERODE = 0,       图像腐蚀
		//MORPH_DILATE = 1,      图像膨胀 
		//MORPH_OPEN = 2,        开运算
		//MORPH_CLOSE = 3,       闭运算
		//MORPH_GRADIENT = 4,    形态学梯度
		//MORPH_TOPHAT = 5,      顶帽运算
		//MORPH_BLACKHAT = 6,    黑帽运算
		//MORPH_HITMISS = 7      击中击不中运算
		std::vector<std::vector<Point>> points0;
		std::vector<cv::Vec4i> hierarchy;
		//cv::findContours(outImage, points0, RETR_EXTERNAL, CHAIN_APPROX_NONE);
		//cv::findContours(outImage, points0, RETR_LIST, CHAIN_APPROX_NONE);
		cv::findContours(tempImage, points0, hierarchy, RETR_CCOMP, CHAIN_APPROX_NONE);

		if (points0.size() <= 0)
		{
			if (toolModel == 1) renderImage = imgShow.clone();
			return 1;
		}

		int id = 0;
		std::vector<Blob>myRegions;
		for (int index = points0.size() - 1; index >= 0; index--)
		{

			if (points0[index].size() <= filternums)
				continue;
			float radius = 0; Point2f center = Point2f{ 0,0 };
			Blob myregion;
			myregion.Label = id;
			//孔/斑点
			cv::Vec4i i = hierarchy[index];
			if (i[2] == -1 && i[3] != -1)
				myregion.ConnectivityLabel = 0;
			else if (i[2] != -1 && i[3] == -1)
				myregion.ConnectivityLabel = 1;
			else if (i[2] == -1 && i[3] == -1)
				myregion.ConnectivityLabel = 1;

			//面积
			double area = fabs(cv::contourArea(points0[index], true));
			myregion.Area = area;
			//周长
			double l = cv::arcLength(points0[index], true);
			myregion.perimeter = l;
			//近圆度
			double circularity = (4 * CV_PI* (area)) / (l * l);
			myregion.circularity = circularity;
			//外接矩形
			cv::Rect rec = cv::boundingRect(points0[index]);
			myregion.rectOrigin = cv::Point2f(rec.x, rec.y);
			myregion.rectWidth = rec.width;
			myregion.rectHeight = rec.height;
			//外接矩形（角度）
			cv::RotatedRect Rotrec = cv::minAreaRect(points0[index]);
			myregion.RotCenter = Rotrec.center;
			myregion.RotWidth = Rotrec.size.width;
			myregion.RotHeight = Rotrec.size.height;
			myregion.angle = Rotrec.angle;
			//四角点坐标
			cv::Point2f pp2[4];
			get_rotate_points(Rotrec, myregion.RotPoints);
			//轮廓点集
			myregion.mPoints = points0[index];

			if (toolModel == 1)
			{
				std::vector<std::vector<cv::Point>> xld(1); xld[0] = points0[index];
				cv::drawContours(imgShow, xld, -1, cv::Scalar(20, 255, 0));
				//cv::Mat PolyDPresult;
				//cv::approxPolyDP(points0[index], PolyDPresult, 4, true);
				//for (int i = 0; i < PolyDPresult.rows; i++)
				//{
				//	//最后一个坐标和第一个坐标相连
				//	if (i == PolyDPresult.rows - 1)
				//	{
				//		cv::Vec2i point1 = PolyDPresult.at<cv::Vec2i>(i);
				//		cv::Vec2i point2 = PolyDPresult.at<cv::Vec2i>(0);
				//		cv::line(imgShow, point1, point2, cv::Scalar(0, 255, 0), 1, 8, 0);
				//		break;
				//	}
				//	cv::Vec2i point1 = PolyDPresult.at<cv::Vec2i>(i);
				//	cv::Vec2i point2 = PolyDPresult.at<cv::Vec2i>(i + 1);
				//	cv::line(imgShow, point1, point2, cv::Scalar(0, 255, 0), 1, 8, 0);
				//}
				//cv::circle(imgShow, myregion.RotCenter, 2, Scalar(0, 0, 255), 1, 8, 0);
				//cv::putText(imgShow, format("%d", id), myregion.RotCenter, FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 1);
			}
			myRegions.push_back(myregion);
			id++;

		}
		if (myRegions.size() > 0)
		{
			std::sort(myRegions.begin(), myRegions.end(), [](Blob a, Blob b) {return a.Area > b.Area; });
			Region = myRegions;
		}
		if (toolModel == 1) renderImage = imgShow.clone();

		tempImage.release();
		return 1;
	}
	catch (...)
	{
		return -1;
	}

}

//图像仿射变换
int cvBlobTool::AffineTransformTool1(Mat InputImage, OutputArray OutImage, double CenterX, double CenterY, double Length, double Height, double Angle, int SamplingMode)
{
	if (InputImage.empty())
		return -1;
	if (InputImage.channels() != 1)
		return -1;

	//角度转弧度                                 
	//弧度 = (角度 * CV_PI) / 180      
	//弧度转角度
	//角度 = (弧度 * 180) / CV_PI
	double angle = (Angle * CV_PI) / 180;

	OutImage.create(Size(Length, Height), CV_8UC1);
	cv::Mat rectangle = OutImage.getMat();
	int rows = rectangle.rows;
	int cols = rectangle.cols;
	for (int j = 0; j < rows; j++)
	{
		uchar* data = rectangle.ptr<uchar>(j);
		for (int i = 0; i < cols; i++)
		{
			//根据极坐标计算公式设置展平矩形对应位置的像素值			
			double rho = std::sqrtf(((cols / 2 - i)*(cols / 2 - i)) + ((rows / 2 - j)*(rows / 2 - j)));
			double aa = angle + std::atan2((j - rows / 2), (i - cols / 2));
			if (SamplingMode == 0)
			{
				int x = (float)CenterX + rho * std::cos(aa) + 0.5; //+0.5四舍五入
				int y = (float)CenterY + rho * std::sin(aa) + 0.5; ////+0.5四舍五入
				data[i] = InputImage.at<uchar>(y, x);
			}
			else if (SamplingMode == 1)
			{
				double x0 = (float)CenterX + rho * std::cos(aa); if (x0 <= 0) x0 = 0.1; if (x0 > InputImage.cols - 2)  x0 = InputImage.cols - 2 + 0.1;
				double y0 = (float)CenterY + rho * std::sin(aa); if (y0 <= 0) y0 = 0.1; if (y0 > InputImage.rows - 2)  y0 = InputImage.rows - 2 + 0.1;
				int x1 = cvFloor(x0);//向下取整 
				int x2 = cvCeil(x0);//即向上取整
				int y1 = cvFloor(y0);//向下取整
				int y2 = cvCeil(y0);//即向上取整
				//if (x1 >= InputImage.cols)
				//{
				//	x1 = InputImage.cols - 1;
				//	data[i] = InputImage.at<uchar>(y1, x1);
				//	continue;
				//}
				//if (x2 >= InputImage.cols)
				//{
				//	x2 = InputImage.cols - 1;
				//	data[i] = InputImage.at<uchar>(y2, x2);
				//	continue;
				//}
				//if (y1 >= InputImage.rows)
				//{
				//	y1 = InputImage.rows - 1;
				//	data[i] = InputImage.at<uchar>(y1, x1);
				//	continue;
				//}
				//if (y2 >= InputImage.rows)
				//{
				//	y2 = InputImage.rows - 1;
				//	data[i] = InputImage.at<uchar>(y2, x2);
				//	continue;
				//}
				//if (j == rows - 1 && i == cols - 1)
					//cv::waitKey(100);
				uchar* data1 = InputImage.ptr<uchar>(y1);
				uchar* data2 = InputImage.ptr<uchar>(y2);
				int P11 = data1[x1];
				int P12 = data1[x2];
				int P21 = data2[x1];
				int P22 = data2[x2];
				data[i] = cvFloor(P11 * (x2 - x0) * (y2 - y0) + P12 * (x0 - x1) * (y2 - y0) + P21 * (x2 - x0) * (y0 - y1) + P22 * (x0 - x1) * (y0 - y1));
			}
		}
	}

	return 1;
}
int cvBlobTool::AffineTransformTool3(Mat InputImage, OutputArray OutImage, double CenterX, double CenterY, double Length, double Height, double Angle, int SamplingMode)
{
	if (InputImage.empty())
		return -1;
	if (InputImage.channels() != 3)
		return -1;
	SamplingMode = 1;
	//角度转弧度                                 
	//弧度 = (角度 * CV_PI) / 180      
	//弧度转角度
	//角度 = (弧度 * 180) / CV_PI
	double angle = (Angle * CV_PI) / 180;

	OutImage.create(Size(Length, Height), CV_8UC3);
	Mat rectangle = OutImage.getMat();
	int rows = rectangle.rows;
	int cols = rectangle.cols;
	for (int j = 0; j < rows; j++)
	{
		Vec3b* data = rectangle.ptr<Vec3b>(j);
		for (int i = 0; i < cols; i++)
		{
			//根据极坐标计算公式设置展平矩形对应位置的像素值			
			double rho = std::sqrtf(((cols / 2 - i)*(cols / 2 - i)) + ((rows / 2 - j)*(rows / 2 - j)));
			double aa = angle + std::atan2((j - rows / 2), (i - cols / 2));
			if (SamplingMode == 0)
			{
				int x = (float)CenterX + rho * std::cos(aa) + 0.5; //+0.5四舍五入
				int y = (float)CenterY + rho * std::sin(aa) + 0.5; ////+0.5四舍五入
				data[i] = InputImage.at<uchar>(y, x);
			}
			else if (SamplingMode == 1)
			{
				double x0 = (float)CenterX + rho * std::cos(aa); if (x0 <= 0) x0 = 0.1; if (x0 > InputImage.cols - 2)  x0 = InputImage.cols - 2 + 0.1;
				double y0 = (float)CenterY + rho * std::sin(aa); if (y0 <= 0) y0 = 0.1; if (y0 > InputImage.rows - 2)  y0 = InputImage.rows - 2 + 0.1;
				int x1 = cvFloor(x0); //向下取整
				int x2 = cvCeil(x0); //即向上取整
				int y1 = cvFloor(y0);//向下取整
				int y2 = cvCeil(y0);//即向上取整
				Vec3b* data1 = InputImage.ptr<Vec3b>(y1);
				Vec3b* data2 = InputImage.ptr<Vec3b>(y2);
				int P11_1 = data1[x1][0]; int P11_2 = data1[x1][1]; int P11_3 = data1[x1][2];
				int P12_1 = data1[x2][0]; int P12_2 = data1[x2][1]; int P12_3 = data1[x2][2];
				int P21_1 = data2[x1][0]; int P21_2 = data2[x1][1]; int P21_3 = data2[x1][2];
				int P22_1 = data2[x2][0]; int P22_2 = data2[x2][1]; int P22_3 = data2[x2][2];
				data[i][0] = cvFloor(P11_1 * (x2 - x0) * (y2 - y0) + P12_1 * (x0 - x1) * (y2 - y0) + P21_1 * (x2 - x0) * (y0 - y1) + P22_1 * (x0 - x1) * (y0 - y1));
				data[i][1] = cvFloor(P11_2 * (x2 - x0) * (y2 - y0) + P12_2 * (x0 - x1) * (y2 - y0) + P21_2 * (x2 - x0) * (y0 - y1) + P22_2 * (x0 - x1) * (y0 - y1));
				data[i][2] = cvFloor(P11_3 * (x2 - x0) * (y2 - y0) + P12_3 * (x0 - x1) * (y2 - y0) + P21_3 * (x2 - x0) * (y0 - y1) + P22_3 * (x0 - x1) * (y0 - y1));
			}
		}
	}

	return 1;
}

void FindPeak0(int iSize, float projectMap[], float fAmpThreshold, std::vector<int>& peakPos)
{
	std::vector<int> sign;
	for (int i = 1; i < iSize; i++)
	{
		auto diff = projectMap[i] - projectMap[i - 1];
		if (diff < 0.0f)
		{
			sign.push_back(-1);
		}
		else if (diff > 0.0f)
		{
			sign.push_back(1);
		}
		else
		{
			sign.push_back(0);
		}

	}
	for (int j = 1; j < sign.size(); j++)
	{
		int diff = sign[j] - sign[j - 1];
		if (diff != 0 && (abs(projectMap[j]) > fAmpThreshold))
		{
			peakPos.push_back(j);
		}
	}
}
void PolarityFiter(std::vector<int> peeks, float projectMap[], const char *ccTransition, bool &found, std::vector<float>& dist)
{
	std::vector<float> dist0;
	if (strcmp("all", ccTransition) == 0) //不分极性
	{
		float maxDist = 0;
		int maxPos = 0;
		for (auto&peek : peeks)
		{
			if (projectMap[peek] != 0 && abs(projectMap[peek]) > maxDist)
			{
				maxPos = peek;
				found = true;
				dist0.push_back((float)maxPos);
			}
		}
	}
	else if (strcmp("positive", ccTransition) == 0) //正极性
	{
		float maxDist = 0;
		int maxPos = 0;
		for (auto&peek : peeks)
		{
			if (projectMap[peek] < 0 && abs(projectMap[peek]) > maxDist)
			{
				maxPos = peek;
				found = true;
				dist0.push_back((float)maxPos);
			}

		}

	}
	else if (strcmp("negative", ccTransition) == 0)
	{
		//找最大的负
		float maxDist = 0;
		int maxPos = 0;
		for (auto&peek : peeks)
		{
			if (projectMap[peek] > 0 && projectMap[peek] > maxDist)
			{
				maxPos = peek;
				found = true;
				dist0.push_back((float)maxPos);
			}

		}

	}
	else
	{
		found = false;
	}
	dist = dist0;
}
void RotatedRect_to_Points(double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double iCapAngle, std::vector<Point2f>&OutPoints)
{
	//角度转换
	float cx = iCapCenterX; //中心点 x 坐标
	float cy = iCapCenterY; //中心点 y 坐标
	float arrowAngle = iCapAngle; //旋转角度
	float scaleW = iCapLength; //宽
	float scaleH = iCapWidth; //高
	float X1, Y1, X2, Y2, X3, Y3, X4, Y4;
	float angle = arrowAngle * CV_PI / 180;

	Point2f back_left = Point2f(cx - scaleW / 2, cy + scaleH / 2);

	Point2f back_right = Point2f(cx - scaleW / 2, cy - scaleH / 2);

	Point2f front_left = Point2f(cx + scaleW / 2, cy + scaleH / 2);

	Point2f front_right = Point2f(cx + scaleW / 2, cy - scaleH / 2);

	//按逆时针或者顺时针旋转角度center.x后的四个点坐标
	X1 = (back_right.x - cx) * cos(angle) - (back_right.y - cy) * sin(angle) + cx;
	Y1 = (back_right.y - cy) * cos(angle) + (back_right.x - cx) * sin(angle) + cy;
	X2 = (back_left.x - cx) * cos(angle) - (back_left.y - cy) *sin(angle) + cx;
	Y2 = (back_left.y - cy) * cos(angle) + (back_left.x - cx) * sin(angle) + cy;
	X3 = (front_left.x - cx) * cos(angle) - (front_left.y - cy) * sin(angle) + cx;
	Y3 = (front_left.y - cy) * cos(angle) + (front_left.x - cx) * sin(angle) + cy;
	X4 = (front_right.x - cx) * cos(angle) - (front_right.y - cy) * sin(angle) + cx;
	Y4 = (front_right.y - cy) * cos(angle) + (front_right.x - cx) * sin(angle) + cy;

	back_left.x = X1;
	back_left.y = Y1;
	back_right.x = X2;
	back_right.y = Y2;
	front_left.x = X3;
	front_left.y = Y3;
	front_right.x = X4;
	front_right.y = Y4;

	OutPoints.push_back(back_left);
	OutPoints.push_back(back_right);
	OutPoints.push_back(front_left);
	OutPoints.push_back(front_right);
}
int cvBlobTool::cvCaliperTool(Mat InputImage, double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double iCapAngle, int nFilterSize, double dAmpThreshold, const char* ccEdgeMode, double EdgePairWidth, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, int maxResultCount, vector<Point2f> &OutPoints, vector<double> &tEdgeWidth, Mat &OutputImage, int toolMode)
{
	try
	{
		if (InputImage.empty())
		{
			return -1;
		}
		//灰度图
		int incn = InputImage.channels();
		if (incn > 3)
		{
			cv::cvtColor(InputImage, InputImage, cv::COLOR_BGRA2GRAY);
		}
		else if (incn == 3)
		{
			cv::cvtColor(InputImage, InputImage, cv::COLOR_BGR2GRAY);
		}
		cv::Mat imgShow;
		//显示用
		if (toolMode == 1)
		{
			imgShow = InputImage.clone();
			cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR);
		}

		float L = sqrt(powf(cvCeil(iCapLength), 2) + powf(cvCeil(iCapWidth), 2)); //powf(x,y) --- X的Y次幂
		cv::Rect2f ROI0 = Rect2f(iCapCenterX - L / 2, iCapCenterY - L / 2, L, L);
		cv::Mat Roi_Image = InputImage(ROI0).clone();
		cv::Point2f RotCenter = Point2f(L / 2, L / 2); //旋转中心

		Mat dstImage_warp = Mat::zeros(Roi_Image.rows, Roi_Image.cols, Roi_Image.type());
		Mat M = cv::getRotationMatrix2D(RotCenter, iCapAngle, 1.0);
		cv::warpAffine(Roi_Image, dstImage_warp, M, dstImage_warp.size());

		cv::Rect ROI = Rect(RotCenter.x - cvRound(iCapLength) / 2, RotCenter.y - cvRound(iCapWidth) / 2, cvRound(iCapLength), cvRound(iCapWidth));
		cv::Mat outImage = dstImage_warp(ROI).clone();//提取ROI图像
		int rowNumber = outImage.rows;  //行数
		int colNumber = outImage.cols;  //列数 
		cv::Mat projectedMap;
		cv::reduce(outImage, projectedMap, 0, cv::REDUCE_AVG, CV_32F);  //求矩阵每一列的均值
		//默认过滤一半像素
		float *filterK = new float[2 * nFilterSize + 1]();
		for (int n = 0; n < nFilterSize; n++)
		{
			filterK[n] = 1;
			filterK[2 * nFilterSize - n] = -1;
		}
		cv::Mat whalf(cv::Size(2 * nFilterSize + 1, 1), CV_32FC1, filterK);

		float *pFilteredMap = new float[colNumber * sizeof(float_t)];
		cv::Mat filteredMap(cv::Size(colNumber, 1), CV_32FC1, pFilteredMap);
		cv::sepFilter2D(projectedMap, filteredMap, CV_32F, whalf, cv::Mat::ones(1, 1, CV_32F));
		filteredMap = filteredMap / nFilterSize;
		//	cv::Mat nomal = filteredMap;
		//cv:normalize(nomal, filteredMap, 255, -255, NORM_L1);//幅值归一化；

		//投影峰值查找
		std::vector<int> peeks;
		FindPeak0(colNumber, pFilteredMap, (float)dAmpThreshold, peeks);

		//存在满足幅度值的边缘
		if (!peeks.empty())
		{
			//边缘模式
			std::vector<float> outdist;
			if (strcmp("Single", ccEdgeMode) == 0)
			{
				//边缘0
				std::vector<float> dist0;
				bool found0 = false;
				PolarityFiter(peeks, pFilteredMap, ccTransition0, found0, dist0);//极性判断 
				if (found0)
				{
					if (maxResultCount == 1)
					{
						float maxDist = 0;
						int maxPos = 0;
						for (int i = 0; i < dist0.size(); i++)
						{
							int index = dist0[i];
							if (abs(pFilteredMap[index]) > maxDist)
							{
								maxDist = abs(pFilteredMap[index]);
								maxPos = index;
								if (strcmp("max", ccSelectMode) == 0)//用最大值
								{
									continue;
								}
								else if (strcmp("first", ccSelectMode) == 0)//用第一个
								{
									break;
								}
								else//TODO:Last
								{
									return -2;//参数错误
								}
							}
						}
						outdist.push_back((float)maxPos);

					}
					else if (dist0.size() > maxResultCount)
					{
						std::vector <cvBlobTool::sort_st> sort_array(dist0.size());
						for (int i = 0; i < dist0.size(); ++i)
						{
							int index = dist0[i];
							sort_array[i].index = index;
							sort_array[i].value = abs(pFilteredMap[index]);
						}
						sort(sort_array.begin(), sort_array.end(), [](cvBlobTool::sort_st a, cvBlobTool::sort_st b) {return a.value > b.value; });
						std::vector <cvBlobTool::sort_st> sort_Index(maxResultCount);
						for (int i = 0; i < maxResultCount; i++)
							sort_Index[i] = sort_array[i];
						sort(sort_Index.begin(), sort_Index.end(), [](cvBlobTool::sort_st a, cvBlobTool::sort_st b) {return a.index < b.index; });
						for (int i = 0; i < sort_Index.size(); i++)
							outdist.push_back(sort_Index[i].index);

					}
					else if (dist0.size() <= maxResultCount)
					{
						outdist = dist0;
					}
				}
				else
				{
					return -1;
				}
			}
			else if (strcmp("Pair", ccEdgeMode) == 0)
			{
				if (peeks.size() >= 2)
				{
					//边缘0
					std::vector<float> dist0;
					bool found0 = false;
					PolarityFiter(peeks, pFilteredMap, ccTransition0, found0, dist0);
					//边缘1
					std::vector<float> dist1;
					bool found1 = false;
					PolarityFiter(peeks, pFilteredMap, ccTransition1, found1, dist1);//极性判断 

					std::vector<float> Pos;
					if (found0 && found1)
					{
						for (int i = 0; i < dist0.size(); i++)
						{
							for (int j = 0; j < dist1.size(); j++)
							{
								if (dist0[i] < dist1[j])
								{
									double sub = 0;
									sub = dist1[j] - dist0[i];
									if (sub >= EdgePairWidth / 2 && sub <= EdgePairWidth * 2)
									{
										Pos.push_back(dist0[i]);
										Pos.push_back(dist1[j]);
									}
								}
							}
						}
						if (Pos.size() / 2 <= maxResultCount)
							outdist = Pos;
						else
						{
							std::vector <cvBlobTool::sort_st> sort_array;
							for (int i = 0; i < Pos.size(); i = i + 2)
							{
								cvBlobTool::sort_st sort_Pos;
								float sub = Pos[i + 1] - Pos[i];
								sort_Pos.value = abs(sub - EdgePairWidth);
								sort_Pos.index = i;
								sort_array.push_back(sort_Pos);
							}
							std::sort(sort_array.begin(), sort_array.end(), [](cvBlobTool::sort_st a, cvBlobTool::sort_st b) {return a.value < b.value; });
							//std::cout << sort_array[0].index << "---" << sort_array[1].index << "---" << sort_array[2].index << "---" << sort_array[3].index << std::endl;
							for (int i = 0; i < maxResultCount; i++)
							{
								outdist.push_back(Pos[sort_array[i].index]);
								outdist.push_back(Pos[sort_array[i].index + 1]);
							}
						}
					}
					else
					{
						return -1;
					}
				}
				else
				{
					return -1;
				}
			}
			else
			{
				return -2;//参数错误
			}

			//阈值限制,计算亚像素坐标
			if (outdist.size() > 0)
			{
				for (int s = 0; s < outdist.size(); s++)
				{
					int l, m, r; float a, b, c, u;
					m = (int)outdist[s];
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= rowNumber ? m : m + 1;

					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];


					u = 0.5f*(a - c) / (a - b - b + c);
					if ((a - b - b + c) == 0)
						u = 0.5;
					//定位结果
					float dstX, dstY;
					dstX = outdist[s] + u + ROI.x;
					dstY = iCapWidth / 2 + ROI.y;
					//dstY = rowNumber / 2 + ((outdist[i] + u) - colNumber * 0.5f)*(float)cos(iCapAngle * CV_PI / 180) + ROI.y;
					//circle(outputImage, Point(dstX, dstY), 1, Scalar(150), -1);
					cv::Point2f outpoint;
					cv::Mat _matric = getRotationMatrix2D(RotCenter, -iCapAngle, 1.0);
					outpoint.x = (_matric.ptr<double>(0)[0] * dstX + dstY * _matric.ptr<double>(0)[1] + _matric.ptr<double>(0)[2]) + ROI0.x;
					outpoint.y = (_matric.ptr<double>(1)[0] * dstX + dstY * _matric.ptr<double>(1)[1] + _matric.ptr<double>(1)[2]) + ROI0.y;
					OutPoints.push_back(outpoint);
				}
			}
			else
			{
				return -1;
			}
		}
		//画卡尺
		if (toolMode == 1)
		{
			cv::Point2f midLineStart, midLineEnd;
			float angle = iCapAngle * CV_PI / 180;
			midLineStart.x = iCapCenterX - (float)cos(angle) * 0.5f * iCapLength;
			midLineStart.y = iCapCenterY - (float)sin(angle) * 0.5f * iCapLength;
			midLineEnd.x = iCapCenterX + (float)cos(angle) * 0.5f * iCapLength;
			midLineEnd.y = iCapCenterY + (float)sin(angle) * 0.5f * iCapLength;
			cv::arrowedLine(imgShow, midLineStart, midLineEnd, cv::Scalar(0, 255, 0), 1);

			std::vector<cv::Point2f> myPoints;
			RotatedRect_to_Points(iCapCenterX, iCapCenterY, iCapLength, iCapWidth, iCapAngle, myPoints);
			for (int j = 0; j < 4; j++)
			{
				cv::line(imgShow, myPoints[j], myPoints[(j + 1) % 4], cv::Scalar(255, 0, 0), 1);
			}
		}
		std::vector<double>cWidths;
		if (OutPoints.size() > 0)
		{
			for (size_t i = 0; i < OutPoints.size(); i++)
			{
				if (toolMode == 1) circle(imgShow, OutPoints[i], 2, cv::Scalar(0, 0, 255), -1);
				if (strcmp("Pair", ccEdgeMode) == 0)
				{
					double distance = sqrtf(powf((OutPoints[i].x - OutPoints[i + 1].x), 2) + powf((OutPoints[i].y - OutPoints[i + 1].y), 2));
					cWidths.push_back(distance);
					if (toolMode == 1)
					{
						circle(imgShow, OutPoints[i + 1], 2, cv::Scalar(255, 0, 255), -1);
						putText(imgShow, to_string(distance), (OutPoints[i] + OutPoints[i + 1]) / 2, FONT_HERSHEY_COMPLEX, 2, Scalar(255, 255, 0));
					}

					i++;
				}
			}
		}
		tEdgeWidth = cWidths;

		if (toolMode == 1) OutputImage = imgShow.clone();

		delete[] filterK;
		filterK = NULL;
		delete[] pFilteredMap;
		pFilteredMap = NULL;

		if (OutPoints.size() > 0)
			return 1;
		else
			return -1;

	}
	catch (...)
	{
		return 0;
	}


}


//找线
int cvBlobTool::cvFindLineTool(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg, int toolMode)
{
	try
	{
		if (tpImage.empty())
		{
			return -1;
		}
		//显示用
		cv::Mat imgShow; cv::Mat temimg;
		// 检查输入图像的通道数
		if (tpImage.channels() == 3)
		{
			imgShow = tpImage.clone(); // 克隆原始图像
			cv::cvtColor(tpImage, tpImage, cv::COLOR_BGR2GRAY); // 转换为灰度图
		}
		else if (tpImage.channels() == 1)
		{
			imgShow = tpImage.clone(); // 克隆灰度图像
			cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR); // 转换为BGR格式
		}

		// 处理工具模式
		if (toolMode == 1 && imgShow.channels() == 1)cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR); // 转换为BGR格式


		const int nWidth = tpImage.cols;
		const int nHeight = tpImage.rows;
		//判断越界
		auto clampPoint = [](Point2f& p, int width, int height) {
			p.x = (p.x < 0) ? 0 : (p.x > width ? width : p.x);
			p.y = (p.y < 0) ? 0 : (p.y > height ? height : p.y);
		};
		clampPoint(tpLineSt, nWidth, nHeight);
		clampPoint(tpLineEd, nWidth, nHeight);
		

		//参数限制
		iCapWidth = iCapWidth < 2 ? 2 : iCapWidth;
		iCapLength = iCapLength < 5 ? 5 : iCapLength;
		nCalipers = nCalipers < 3 ? 3 : nCalipers;

		//主轴倾角
		double k = atan2(tpLineEd.y - tpLineSt.y, tpLineEd.x - tpLineSt.x);
		//步长
		float L = cv::sqrt(cv::pow((tpLineEd.x - tpLineSt.x), 2) + cv::pow((tpLineEd.y - tpLineSt.y), 2));
		float plusStep = L / nCalipers;

		if (toolMode == 1) //渲染---预设线段
		{
			cv::arrowedLine(imgShow, cv::Point(cvRound(tpLineSt.x), cvRound(tpLineSt.y)), cv::Point(cvRound(tpLineEd.x), cvRound(tpLineEd.y)), cv::Scalar(255, 20, 0), 2);
		}
		//默认过滤一半像素
		float *filterK = new float[2 * nFilterSize + 1]();
		//定义滤波核
		for (int n = 0; n < nFilterSize; n++)
		{
			filterK[n] = 1;
			filterK[2 * nFilterSize - n] = -1;
		}
		cv::Mat whalf(cv::Size(2 * nFilterSize + 1, 1), CV_32FC1, filterK);

		//搜索方向
		int Direction = 1;
		if (strcmp("inner", cSearchDirect) == 0) Direction = 1;
		else if (strcmp("outer", cSearchDirect) == 0) Direction = -1;

		//结果
		std::vector<Point2f> *tpResults = new std::vector<Point2f>();
		for (int n = 0; n < nCalipers; n++)
		{
			float plusX, plusY;
			plusX = tpLineSt.x + (plusStep / 2 + n * plusStep) * std::cos(k);
			plusY = tpLineSt.y + (plusStep / 2 + n * plusStep) * std::sin(k);

			RotatedRect rotRect;
			rotRect.center = cv::Point2f(plusX, plusY);
			rotRect.angle = k * (180 / CV_PI) + 90 * Direction;
			rotRect.size = cv::Size(iCapLength, iCapWidth);
			if (toolMode == 1) //渲染---卡尺框/搜索方向
			{
				cv::Point2f pp4[4]; rotRect.points(pp4);
				cv::line(imgShow, pp4[0], pp4[1], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[1], pp4[2], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[2], pp4[3], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[3], pp4[0], cv::Scalar(255, 255, 0), 1);

				cv::Point2f midLineStart = cv::Point2f(plusX - (iCapLength / 2 * std::cos(k + CV_PI / 2 * Direction)), plusY - (iCapLength / 2 * std::sin(k + CV_PI / 2 * Direction)));
				cv::Point2f midLineEnd = cv::Point2f(plusX + (iCapLength / 2 * std::cos(k + CV_PI / 2 * Direction)), plusY + (iCapLength / 2 * std::sin(k + CV_PI / 2 * Direction)));
				cv::arrowedLine(imgShow, midLineStart, midLineEnd, cv::Scalar(255, 255, 0), 1);
			}
			//采样
			cv::Mat AffineImage, affImg;
			AffineTransformTool(tpImage, AffineImage, rotRect, 1);
			AffineImage.convertTo(affImg, CV_8UC1);	//显示采样图像	
			cv::Mat projectedMap;
			cv::reduce(AffineImage, projectedMap, 0, cv::REDUCE_AVG, CV_32F);//二维数组转为向量（0-一行，1-一列，取所有向量平均值）
			//差分过滤(TODO:加高斯滤波
			Mat filteredMap;
			cv::sepFilter2D(projectedMap, filteredMap, CV_32F, whalf, cv::Mat::ones(1, 1, CV_32F));
			filteredMap = filteredMap / nFilterSize;
			//cv:normalize(filteredMap, filteredMap, 255, -255, NORM_L1);//幅值归一化

			//投影峰值查找
			std::vector<int> peeks;
			FindPeak(filteredMap, dAmpThreshold, peeks);
			float *pFilteredMap = filteredMap.ptr<float>(0);
			//存在满足幅度值的边缘
			if (!peeks.empty())
			{
				float dist = 0;
				bool found = false;
				//判断灰度值过滤类型
				//判断极性和边缘选择
				if (strcmp("all", ccTransition) == 0) //不分极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] != 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist = (float)maxPos;
				}
				else if (strcmp("positive", ccTransition) == 0) //正极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist = (float)maxPos;
				}
				else if (strcmp("negative", ccTransition) == 0)
				{
					//找最大的负
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] > 0 && pFilteredMap[peek] > maxDist)
						{
							maxDist = pFilteredMap[peek];
							maxPos = peek;
							found = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist = (float)maxPos;
				}
				else
				{
					return -1;//参数错误
				}

				//阈值限制,计算亚像素坐标
				if (found)
				{
					int l, m, r; float a, b, c, u;
					m = (int)dist;
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= filteredMap.cols ? m : m + 1;
					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = plusX - ((iCapLength / 2 - (dist + u)) * std::cos(k + CV_PI / 2 * Direction));
					dstY = plusY - ((iCapLength / 2 - (dist + u)) * std::sin(k + CV_PI / 2 * Direction));
					Point2f tpResult;
					tpResult.x = dstX; tpResult.y = dstY;
					tpResults->push_back(tpResult);
				}
			}
			//内存释放			
			pFilteredMap = NULL;
			projectedMap.release();
			filteredMap.release();
			AffineImage.release();
		}

		delete[] filterK;
		filterK = NULL;
		//输出结果
		for (int i = 0; i < tpResults->size(); i++)
		{
			vOutPoints.push_back(Point2f((*tpResults)[i].x, (*tpResults)[i].y));
			if (toolMode == 1) //渲染---结果点位置
			{
				cv::circle(imgShow, Point2f((*tpResults)[i].x, (*tpResults)[i].y), 1, cv::Scalar(255, 0, 255), -1);
			}
		}

		if (toolMode == 1) //渲染图输出
			outImg = imgShow.clone();

		if (vOutPoints.size() >= 3)
		{
			return 1;
		}
		else
		{
			return -1;
		}

	}
	catch (...)
	{
		return -1;
	}
}

//线边缘对
int cvBlobTool::cvFindLineEdgePairTool(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, vector<Point2f>&vOutPoints0, vector<Point2f>&vOutPoints1, vector<double>&vOutEdgePairWidth, Mat&outImg, int toolMode)
{
	try
	{
		if (tpImage.empty() || tpImage.channels() >= 3)
		{
			return -1;
		}
		//渲染图
		cv::Mat imgShow;
		if (toolMode == 1)
		{
			imgShow = tpImage.clone();
			cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR);
		}

		const int nWidth = tpImage.cols;
		const int nHeight = tpImage.rows;
		//判断越界
		if (tpLineSt.x < 0)
		{
			tpLineSt.x = 0;
		}
		if (tpLineSt.y < 0)
		{
			tpLineSt.y = 0;
		}
		if (tpLineEd.x < 0)
		{
			tpLineEd.x = 0;
		}
		if (tpLineEd.y < 0)
		{
			tpLineEd.y = 0;
		}
		if (tpLineSt.x > nWidth)
		{
			tpLineSt.x = nWidth;
		}
		if (tpLineSt.y > nHeight)
		{
			tpLineSt.y = nHeight;
		}
		if (tpLineEd.x > nWidth)
		{
			tpLineEd.x = nWidth;
		}
		if (tpLineEd.y > nHeight)
		{
			tpLineEd.y = nHeight;
		}

		//参数限制
		iCapWidth = iCapWidth < 2 ? 2 : iCapWidth;
		iCapLength = iCapLength < 5 ? 5 : iCapLength;
		nCalipers = nCalipers < 3 ? 3 : nCalipers;

		//主轴倾角
		double k = atan2(tpLineEd.y - tpLineSt.y, tpLineEd.x - tpLineSt.x);
		//步长
		float L = cv::sqrt(cv::pow((tpLineEd.x - tpLineSt.x), 2) + cv::pow((tpLineEd.y - tpLineSt.y), 2));
		float plusStep = L / nCalipers;

		if (toolMode == 1) //渲染---预设线段
		{
			cv::arrowedLine(imgShow, cv::Point(cvRound(tpLineSt.x), cvRound(tpLineSt.y)), cv::Point(cvRound(tpLineEd.x), cvRound(tpLineEd.y)), cv::Scalar(255, 20, 0), 2);
		}
		//默认过滤一半像素
		float *filterK = new float[2 * nFilterSize + 1]();
		//定义滤波核
		for (int n = 0; n < nFilterSize; n++)
		{
			filterK[n] = 1;
			filterK[2 * nFilterSize - n] = -1;
		}
		cv::Mat whalf(cv::Size(2 * nFilterSize + 1, 1), CV_32FC1, filterK);

		//搜索方向
		int Direction = 1;
		if (strcmp("inner", cSearchDirect) == 0) Direction = 1;
		else if (strcmp("outer", cSearchDirect) == 0) Direction = -1;

		//结果
		std::vector<Point2f> *tpResults0 = new std::vector<Point2f>(nCalipers);
		std::vector<Point2f> *tpResults1 = new std::vector<Point2f>(nCalipers);
		std::vector<double> *tpResultsWidth = new std::vector<double>(nCalipers);
		for (int n = 0; n < nCalipers; n++)
		{
			float plusX, plusY;
			plusX = tpLineSt.x + (plusStep / 2 + n * plusStep) * std::cos(k);
			plusY = tpLineSt.y + (plusStep / 2 + n * plusStep) * std::sin(k);

			RotatedRect rotRect;
			rotRect.center = cv::Point2f(plusX, plusY);
			rotRect.angle = k * (180 / CV_PI) + 90 * Direction;
			rotRect.size = cv::Size(iCapLength, iCapWidth);
			if (toolMode == 1) //渲染---卡尺框/搜索方向
			{
				cv::Point2f pp4[4]; rotRect.points(pp4);
				cv::line(imgShow, pp4[0], pp4[1], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[1], pp4[2], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[2], pp4[3], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[3], pp4[0], cv::Scalar(255, 255, 0), 1);

				cv::Point2f midLineStart = cv::Point2f(plusX - (iCapLength / 2 * std::cos(k + CV_PI / 2 * Direction)), plusY - (iCapLength / 2 * std::sin(k + CV_PI / 2 * Direction)));
				cv::Point2f midLineEnd = cv::Point2f(plusX + (iCapLength / 2 * std::cos(k + CV_PI / 2 * Direction)), plusY + (iCapLength / 2 * std::sin(k + CV_PI / 2 * Direction)));
				cv::arrowedLine(imgShow, midLineStart, midLineEnd, cv::Scalar(255, 255, 0), 1);
			}
			cv::Mat AffineImage, affImg;
			AffineTransformTool(tpImage, AffineImage, rotRect, 1);
			AffineImage.convertTo(affImg, CV_8UC1);	//显示采样图像	
			cv::Mat projectedMap;
			cv::reduce(AffineImage, projectedMap, 0, cv::REDUCE_AVG, CV_32F);//二维数组转为向量（0-一行，1-一列，取所有向量平均值）
			//差分过滤(TODO:加高斯滤波
			Mat filteredMap;
			cv::sepFilter2D(projectedMap, filteredMap, CV_32F, whalf, cv::Mat::ones(1, 1, CV_32F));
			filteredMap = filteredMap / nFilterSize;
			//cv:normalize(filteredMap, filteredMap, 255, -255, NORM_L1);//幅值归一化

			//投影峰值查找
			std::vector<int> peeks;
			FindPeak(filteredMap, dAmpThreshold, peeks);
			float *pFilteredMap = filteredMap.ptr<float>(0);
			//存在满足幅度值的边缘
			if (!peeks.empty() && peeks.size() >= 2)
			{
				//边缘0
				float dist0 = 0;
				bool found0 = false;
				Point2f tpPoint0;
				//判断灰度值过滤类型
				//判断极性和边缘选择
				if (strcmp("all", ccTransition0) == 0) //不分极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] != 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found0 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist0 = (float)maxPos;
				}
				else if (strcmp("positive", ccTransition0) == 0) //正极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found0 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist0 = (float)maxPos;
				}
				else if (strcmp("negative", ccTransition0) == 0)
				{
					//找最大的负
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] > 0 && pFilteredMap[peek] > maxDist)
						{
							maxDist = pFilteredMap[peek];
							maxPos = peek;
							found0 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist0 = (float)maxPos;
				}
				else
				{
					return -1;//参数错误
				}
				//阈值限制,计算亚像素坐标
				if (found0)
				{
					int l, m, r; float a, b, c, u;
					m = (int)dist0;
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= filteredMap.cols ? m : m + 1;
					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = plusX - ((iCapLength / 2 - (dist0 + u)) * std::cos(k + CV_PI / 2 * Direction));
					dstY = plusY - ((iCapLength / 2 - (dist0 + u)) * std::sin(k + CV_PI / 2 * Direction));
					tpPoint0.x = dstX; tpPoint0.y = dstY;
					(*tpResults0)[n] = tpPoint0;
				}
				else
				{
					(*tpResults0)[n] = cv::Point2f(0.0, 0.0);
				}


				//边缘1
				float dist1 = 0;
				bool found1 = false;
				Point2f tpPoint1;
				//判断灰度值过滤类型
				//判断极性和边缘选择
				if (strcmp("all", ccTransition1) == 0) //不分极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] != 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found1 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist1 = (float)maxPos;
				}
				else if (strcmp("positive", ccTransition1) == 0) //正极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found1 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist1 = (float)maxPos;
				}
				else if (strcmp("negative", ccTransition1) == 0)
				{
					//找最大的负
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] > 0 && pFilteredMap[peek] > maxDist)
						{
							maxDist = pFilteredMap[peek];
							maxPos = peek;
							found1 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist1 = (float)maxPos;
				}
				else
				{
					return -1;//参数错误
				}
				//阈值限制,计算亚像素坐标
				if (found1)
				{
					int l, m, r; float a, b, c, u;
					m = (int)dist1;
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= filteredMap.cols ? m : m + 1;
					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = plusX - ((iCapLength / 2 - (dist1 + u)) * std::cos(k + CV_PI / 2 * Direction));
					dstY = plusY - ((iCapLength / 2 - (dist1 + u)) * std::sin(k + CV_PI / 2 * Direction));
					tpPoint1.x = dstX; tpPoint1.y = dstY;
					(*tpResults1)[n] = tpPoint1;
				}
				else
				{
					(*tpResults1)[n] = cv::Point2f(0.0, 0.0);
				}

				//边缘对距离
				if (found0 && found1)
				{
					double dis = cv::sqrt(cv::pow((tpPoint1.x - tpPoint0.x), 2) + cv::pow((tpPoint1.y - tpPoint0.y), 2));
					(*tpResultsWidth)[n] = dis;
				}
				else
				{
					(*tpResultsWidth)[n] = 0.0;
				}

			}
			else
			{
				tpResults0->push_back(Point2f(0.0, 0.0));
				tpResults1->push_back(Point2f(0.0, 0.0));
				tpResultsWidth->push_back(0.0);
			}

			//内存释放			
			pFilteredMap = NULL;
			projectedMap.release();
			filteredMap.release();
			AffineImage.release();
		}

		delete[] filterK;
		filterK = NULL;
		//输出结果
		for (int i = 0; i < nCalipers; i++)
		{
			vOutPoints0.push_back(Point2f((*tpResults0)[i].x, (*tpResults0)[i].y));
			vOutPoints1.push_back(Point2f((*tpResults1)[i].x, (*tpResults1)[i].y));
			vOutEdgePairWidth.push_back((*tpResultsWidth)[i]);
			if (toolMode == 1) //渲染---结果点位置
			{
				cv::circle(imgShow, Point2f((*tpResults0)[i].x, (*tpResults0)[i].y), 1, cv::Scalar(255, 0, 255), -1);
				cv::circle(imgShow, Point2f((*tpResults1)[i].x, (*tpResults1)[i].y), 1, cv::Scalar(0, 255, 255), -1);
			}
		}
		if (toolMode == 1) //渲染图输出
			outImg = imgShow.clone();

		return 1;
	}
	catch (...)
	{
		return -1;
	}




}

//找圆
int cvBlobTool::cvFindCircleTool(Mat tpImage, Point2f CircleCenter, double cRadius, double angleStart, double angleSpan, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg, int toolMode)
{
	try
	{
		if (tpImage.empty() || tpImage.channels() >= 3)
		{
			return -1;
		}
		//渲染图
		cv::Mat imgShow;
		if (toolMode == 1)
		{
			imgShow = tpImage.clone();
			cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR);
		}

		const int nWidth = tpImage.cols;
		const int nHeight = tpImage.rows;
		//判断越界
		//if (CircleCenter.x - cRadius < 0)
		//{
		//	CircleCenter.x = cRadius;
		//}


		//圆弧起点
		Point2f circleArcSt;
		circleArcSt.x = CircleCenter.x + cRadius * cos(angleStart * CV_PI / 180);
		circleArcSt.y = CircleCenter.y + cRadius * sin(angleStart * CV_PI / 180);

		//圆弧终点
		Point2f circleArcEd;
		circleArcEd.x = CircleCenter.x + cRadius * cos((angleStart + angleSpan) * CV_PI / 180);
		circleArcEd.y = CircleCenter.y + cRadius * sin((angleStart + angleSpan) * CV_PI / 180);

		// 画圆弧 / 起始点位
		if (toolMode == 1)
		{
			cv::ellipse(imgShow, CircleCenter, Size(cRadius, cRadius), 0, angleStart, angleSpan + angleStart, Scalar(255, 20, 0), 2);
			cv::circle(imgShow, circleArcSt, 2, cv::Scalar(0, 0, 255), -1);
			cv::circle(imgShow, circleArcEd, 2, cv::Scalar(0, 255, 255), -1);
		}

		//参数限制
		iCapWidth = iCapWidth < 2 ? 2 : iCapWidth;
		iCapLength = iCapLength < 5 ? 5 : iCapLength;
		nCalipers = nCalipers < 3 ? 3 : nCalipers;

		//搜索方向
		int Direction = 1;
		if (strcmp("inner", cSearchDirect) == 0) Direction = 1;
		else if (strcmp("outer", cSearchDirect) == 0) Direction = 0;

		if (angleStart < 0) angleStart = 360 + angleStart;
		if (angleStart == 0) angleStart = 360;

		//角度步长				
		float plusStep = angleSpan / nCalipers;
		//默认过滤一半像素
		float *filterK = new float[2 * nFilterSize + 1]();
		//定义滤波核
		for (int n = 0; n < nFilterSize; n++)
		{
			filterK[n] = 1;
			filterK[2 * nFilterSize - n] = -1;
		}
		cv::Mat whalf(cv::Size(2 * nFilterSize + 1, 1), CV_32FC1, filterK);
		//结果
		std::vector<Point2f> *tpResults = new std::vector<Point2f>(nCalipers);
		for (int n = 0; n < nCalipers; n++)
		{
			float plusX, plusY;
			plusX = CircleCenter.x + cRadius * cos((angleStart + (plusStep / 2 + n * plusStep)) * CV_PI / 180);
			plusY = CircleCenter.y + cRadius * sin((angleStart + (plusStep / 2 + n * plusStep)) * CV_PI / 180);
			//cv::circle(imgShow, Point2f(plusX, plusY), 5, cv::Scalar(0, 255, 255), -1);
			//cv::line(imgShow, Point2f(plusX, plusY), CircleCenter, cv::Scalar(255, 0, 255), 2);
			double k = atan2(plusY - CircleCenter.y, plusX - CircleCenter.x) * (180 / CV_PI);
			RotatedRect rotRect;
			rotRect.center = cv::Point2f(plusX, plusY);
			rotRect.angle = k + 180 * Direction;
			rotRect.size = cv::Size(iCapLength, iCapWidth);

			// 画卡尺 / 搜索方向
			if (toolMode == 1)
			{
				//卡尺框
				cv::Point2f pp4[4]; rotRect.points(pp4);
				cv::line(imgShow, pp4[0], pp4[1], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[1], pp4[2], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[2], pp4[3], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[3], pp4[0], cv::Scalar(255, 255, 0), 1);
				//搜索方向
				cv::Point2f midLineStart = cv::Point2f(plusX - (iCapLength / 2) * cos((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180),
					plusY - (iCapLength / 2) * sin((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
				cv::Point2f midLineEnd = cv::Point2f(plusX + (iCapLength / 2) * cos((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180),
					plusY + (iCapLength / 2) * sin((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
				cv::arrowedLine(imgShow, midLineStart, midLineEnd, cv::Scalar(255, 255, 0), 1);

			}
			//卡尺区域采样
			cv::Mat AffineImage, affImg;
			AffineTransformTool(tpImage, AffineImage, rotRect, 1);
			AffineImage.convertTo(affImg, CV_8UC1);	//显示采样图像				
			cv::Mat projectedMap;
			cv::reduce(AffineImage, projectedMap, 0, cv::REDUCE_AVG, CV_32F);//二维数组转为向量（0-一行，1-一列，取所有向量平均值）

			//自定义滤波
			Mat filteredMap;
			cv::sepFilter2D(projectedMap, filteredMap, CV_32F, whalf, cv::Mat::ones(1, 1, CV_32F)); //
			filteredMap = filteredMap / nFilterSize;
			//cv:normalize(filteredMap, filteredMap, 255, -255, NORM_L1);//幅值归一化

			//投影峰值查找
			std::vector<int> peeks;
			FindPeak(filteredMap, dAmpThreshold, peeks);
			float *pFilteredMap = filteredMap.ptr<float>(0);
			//存在满足幅度值的边缘
			if (!peeks.empty())
			{
				//边缘0
				float dist = 0;
				bool found = false;
				Point2f tpPoint;
				//判断灰度值过滤类型
				//判断极性和边缘选择
				if (strcmp("all", ccTransition) == 0) //不分极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] != 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist = (float)maxPos;
				}
				else if (strcmp("positive", ccTransition) == 0) //正极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist = (float)maxPos;
				}
				else if (strcmp("negative", ccTransition) == 0)
				{
					//找最大的负
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] > 0 && pFilteredMap[peek] > maxDist)
						{
							maxDist = pFilteredMap[peek];
							maxPos = peek;
							found = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist = (float)maxPos;
				}
				else
				{
					return -1;//参数错误
				}
				//阈值限制,计算亚像素坐标
				if (found)
				{
					int l, m, r; float a, b, c, u;
					m = (int)dist;
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= filteredMap.cols ? m : m + 1;
					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = plusX - ((iCapLength / 2 - (dist + u))* std::cos((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
					dstY = plusY - ((iCapLength / 2 - (dist + u))* std::sin((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
					tpPoint.x = dstX; tpPoint.y = dstY;
					(*tpResults)[n] = tpPoint;
				}

				//内存释放
				pFilteredMap = NULL;
				projectedMap.release();
				filteredMap.release();
				AffineImage.release();
			}
		}
		delete[] filterK;
		filterK = NULL;
		//输出结果
		for (int i = 0; i < tpResults->size(); i++)
		{
			vOutPoints.push_back(Point2f((*tpResults)[i].x, (*tpResults)[i].y));
			if (toolMode == 1) //渲染---结果点位置
			{
				cv::circle(imgShow, Point2f((*tpResults)[i].x, (*tpResults)[i].y), 1, cv::Scalar(255, 0, 255), -1);
			}
		}

		if (toolMode == 1) //渲染图输出
			outImg = imgShow.clone();

		if (vOutPoints.size() >= 3)
		{
			return 1;
		}
		else
		{
			return -1;
		}

	}
	catch (...)
	{
		return -1;
	}

}

//圆边缘对
int cvBlobTool::cvFindCircleEdgePairTool(Mat tpImage, Point2f CircleCenter, double cRadius, double angleStart, double angleSpan, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, vector<Point2f>&vOutPoints0, vector<Point2f>&vOutPoints1, vector<double>&vOutEdgePairWidth, Mat&outImg, int toolMode)
{

	try
	{
		if (tpImage.empty() || tpImage.channels() >= 3)
		{
			return -1;
		}
		//渲染图
		cv::Mat imgShow;
		if (toolMode == 1)
		{
			imgShow = tpImage.clone();
			cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR);
		}

		const int nWidth = tpImage.cols;
		const int nHeight = tpImage.rows;
		//判断越界
		//if (CircleCenter.x - cRadius < 0)
		//{
		//	CircleCenter.x = cRadius;
		//}


		//圆弧起点
		Point2f circleArcSt;
		circleArcSt.x = CircleCenter.x + cRadius * cos(angleStart * CV_PI / 180);
		circleArcSt.y = CircleCenter.y + cRadius * sin(angleStart * CV_PI / 180);

		//圆弧终点
		Point2f circleArcEd;
		circleArcEd.x = CircleCenter.x + cRadius * cos((angleStart + angleSpan) * CV_PI / 180);
		circleArcEd.y = CircleCenter.y + cRadius * sin((angleStart + angleSpan) * CV_PI / 180);

		// 画圆弧 / 起始点位
		if (toolMode == 1)
		{
			cv::ellipse(imgShow, CircleCenter, Size(cRadius, cRadius), 0, angleStart, angleSpan + angleStart, Scalar(255, 20, 0), 2);
			cv::circle(imgShow, circleArcSt, 2, cv::Scalar(0, 0, 255), -1);
			cv::circle(imgShow, circleArcEd, 2, cv::Scalar(0, 255, 255), -1);
		}

		//参数限制
		iCapWidth = iCapWidth < 2 ? 2 : iCapWidth;
		iCapLength = iCapLength < 5 ? 5 : iCapLength;
		nCalipers = nCalipers < 3 ? 3 : nCalipers;

		//搜索方向
		int Direction = 1;
		if (strcmp("inner", cSearchDirect) == 0) Direction = 1;
		else if (strcmp("outer", cSearchDirect) == 0) Direction = 0;

		if (angleStart < 0) angleStart = 360 + angleStart;
		if (angleStart == 0) angleStart = 360;

		//角度步长				
		float plusStep = angleSpan / nCalipers;
		//默认过滤一半像素
		float *filterK = new float[2 * nFilterSize + 1]();
		//定义滤波核
		for (int n = 0; n < nFilterSize; n++)
		{
			filterK[n] = 1;
			filterK[2 * nFilterSize - n] = -1;
		}
		cv::Mat whalf(cv::Size(2 * nFilterSize + 1, 1), CV_32FC1, filterK);
		//结果实例化
		std::vector<Point2f> *tpResults0 = new std::vector<Point2f>(nCalipers);
		std::vector<Point2f> *tpResults1 = new std::vector<Point2f>(nCalipers);
		std::vector<double> *tpResultsWidth = new std::vector<double>(nCalipers);
		for (int n = 0; n < nCalipers; n++)
		{
			float plusX, plusY;
			plusX = CircleCenter.x + cRadius * cos((angleStart + (plusStep / 2 + n * plusStep)) * CV_PI / 180);
			plusY = CircleCenter.y + cRadius * sin((angleStart + (plusStep / 2 + n * plusStep)) * CV_PI / 180);
			//cv::circle(imgShow, Point2f(plusX, plusY), 5, cv::Scalar(0, 255, 255), -1);
			//cv::line(imgShow, Point2f(plusX, plusY), CircleCenter, cv::Scalar(255, 0, 255), 2);
			double k = atan2(plusY - CircleCenter.y, plusX - CircleCenter.x) * (180 / CV_PI);
			RotatedRect rotRect;
			rotRect.center = cv::Point2f(plusX, plusY);
			rotRect.angle = k + 180 * Direction;
			rotRect.size = cv::Size(iCapLength, iCapWidth);

			// 画卡尺 / 搜索方向
			if (toolMode == 1)
			{
				//卡尺框
				cv::Point2f pp4[4]; rotRect.points(pp4);
				cv::line(imgShow, pp4[0], pp4[1], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[1], pp4[2], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[2], pp4[3], cv::Scalar(255, 255, 0), 1);
				cv::line(imgShow, pp4[3], pp4[0], cv::Scalar(255, 255, 0), 1);
				//搜索方向
				cv::Point2f midLineStart = cv::Point2f(plusX - (iCapLength / 2) * cos((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180),
					plusY - (iCapLength / 2) * sin((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
				cv::Point2f midLineEnd = cv::Point2f(plusX + (iCapLength / 2) * cos((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180),
					plusY + (iCapLength / 2) * sin((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
				cv::arrowedLine(imgShow, midLineStart, midLineEnd, cv::Scalar(255, 255, 0), 1);

			}
			//卡尺区域采样
			cv::Mat AffineImage, affImg;
			AffineTransformTool(tpImage, AffineImage, rotRect, 1);
			AffineImage.convertTo(affImg, CV_8UC1);	//显示采样图像				
			cv::Mat projectedMap;
			cv::reduce(AffineImage, projectedMap, 0, cv::REDUCE_AVG, CV_32F);//二维数组转为向量（0-一行，1-一列，取所有向量平均值）

			//自定义滤波
			Mat filteredMap;
			cv::sepFilter2D(projectedMap, filteredMap, CV_32F, whalf, cv::Mat::ones(1, 1, CV_32F)); //
			filteredMap = filteredMap / nFilterSize;
			//cv:normalize(filteredMap, filteredMap, 255, -255, NORM_L1);//幅值归一化

			//投影峰值查找
			std::vector<int> peeks;
			FindPeak(filteredMap, dAmpThreshold, peeks);
			float *pFilteredMap = filteredMap.ptr<float>(0);
			//存在满足幅度值的边缘
			if (!peeks.empty() && peeks.size() >= 2)
			{
				//边缘0
				float dist0 = 0;
				bool found0 = false;
				Point2f tpPoint0;
				//判断灰度值过滤类型
				//判断极性和边缘选择
				if (strcmp("all", ccTransition0) == 0) //不分极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] != 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found0 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist0 = (float)maxPos;
				}
				else if (strcmp("positive", ccTransition0) == 0) //正极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found0 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist0 = (float)maxPos;
				}
				else if (strcmp("negative", ccTransition0) == 0)
				{
					//找最大的负
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] > 0 && pFilteredMap[peek] > maxDist)
						{
							maxDist = pFilteredMap[peek];
							maxPos = peek;
							found0 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist0 = (float)maxPos;
				}
				else
				{
					return -1;//参数错误
				}
				//阈值限制,计算亚像素坐标
				if (found0)
				{
					int l, m, r; float a, b, c, u;
					m = (int)dist0;
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= filteredMap.cols ? m : m + 1;
					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = plusX - ((iCapLength / 2 - (dist0 + u))* std::cos((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
					dstY = plusY - ((iCapLength / 2 - (dist0 + u))* std::sin((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
					tpPoint0.x = dstX; tpPoint0.y = dstY;
					(*tpResults0)[n] = tpPoint0;
				}
				else
				{
					(*tpResults0)[n] = cv::Point2f(0.0, 0.0);
				}


				//边缘1
				float dist1 = 0;
				bool found1 = false;
				Point2f tpPoint1;
				//判断灰度值过滤类型
				//判断极性和边缘选择
				if (strcmp("all", ccTransition1) == 0) //不分极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] != 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found1 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist1 = (float)maxPos;
				}
				else if (strcmp("positive", ccTransition1) == 0) //正极性
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
							found1 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist1 = (float)maxPos;
				}
				else if (strcmp("negative", ccTransition1) == 0)
				{
					//找最大的负
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (pFilteredMap[peek] > 0 && pFilteredMap[peek] > maxDist)
						{
							maxDist = pFilteredMap[peek];
							maxPos = peek;
							found1 = true;
							if (strcmp("max", ccSelectMode) == 0)//用最大值
							{
								continue;
							}
							else if (strcmp("first", ccSelectMode) == 0)//用第一个
							{
								break;
							}
							else//TODO:Last
							{
								return -1;//参数错误
							}
						}
					}
					dist1 = (float)maxPos;
				}
				else
				{
					return -1;//参数错误
				}
				//阈值限制,计算亚像素坐标
				if (found1)
				{
					int l, m, r; float a, b, c, u;
					m = (int)dist1;
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= filteredMap.cols ? m : m + 1;
					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = plusX - ((iCapLength / 2 - (dist1 + u))* std::cos((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
					dstY = plusY - ((iCapLength / 2 - (dist1 + u))* std::sin((angleStart + (plusStep / 2 + n * plusStep) + 180 * Direction) * CV_PI / 180));
					tpPoint1.x = dstX; tpPoint1.y = dstY;
					(*tpResults1)[n] = tpPoint1;
				}
				else
				{
					(*tpResults1)[n] = cv::Point2f(0.0, 0.0);
				}

				//边缘对距离
				if (found0 && found1)
				{
					double dis = cv::sqrt(cv::pow((tpPoint1.x - tpPoint0.x), 2) + cv::pow((tpPoint1.y - tpPoint0.y), 2));
					(*tpResultsWidth)[n] = dis;
				}
				else
				{
					(*tpResultsWidth)[n] = 0.0;
				}

			}
			else
			{
				tpResults0->push_back(Point2f(0.0, 0.0));
				tpResults1->push_back(Point2f(0.0, 0.0));
				tpResultsWidth->push_back(0.0);
			}

			//内存释放
			pFilteredMap = NULL;
			projectedMap.release();
			filteredMap.release();
			AffineImage.release();
		}
		delete[] filterK;
		filterK = NULL;
		//输出结果
		for (int i = 0; i < nCalipers; i++)
		{
			vOutPoints0.push_back(Point2f((*tpResults0)[i].x, (*tpResults0)[i].y));
			vOutPoints1.push_back(Point2f((*tpResults1)[i].x, (*tpResults1)[i].y));
			vOutEdgePairWidth.push_back((*tpResultsWidth)[i]);
			if (toolMode == 1) //渲染---结果点位置
			{
				cv::circle(imgShow, Point2f((*tpResults0)[i].x, (*tpResults0)[i].y), 1, cv::Scalar(255, 0, 255), -1);
				cv::circle(imgShow, Point2f((*tpResults1)[i].x, (*tpResults1)[i].y), 1, cv::Scalar(0, 255, 255), -1);
			}
		}

		if (toolMode == 1) //渲染图输出
			outImg = imgShow.clone();
		return 1;

	}
	catch (...)
	{
		return -1;
	}
}

//实时浓淡补正
int cvBlobTool::cvRealTimeShadeCorrection(cv::Mat tpImage, cvBlobTool::CorrectionMethod method, int ExtractSize, const char *ExtractDirection, const char *DefectPolarity, cvBlobTool::ExtractionType type, double Gain, int NoiseCut, cv::Mat&outImg)
{
	try
	{
		if (tpImage.empty() || tpImage.channels() >= 3)
		{
			outImg = tpImage.clone();
			return -1;
		}
		if (Gain < 1 || Gain > 10 || NoiseCut < 0)
		{
			outImg = tpImage.clone();
			return -1;
		}

		cv::Mat tempImg = cv::Mat::zeros(tpImage.size(), CV_8UC1);
		int StandardValue = 0;

		if (method == Correction_MEANVALUE) //平均值补正
		{
			StandardValue = cv::mean(tpImage)[0]; //平均值
		}
		else if (method == Correction_MEDIAN) //中间值补正
		{
			cv::Mat tmp = tpImage.reshape(0, 1);  //将图像数据转置到一行
			std::vector<double> vecFromMat;
			tmp.copyTo(vecFromMat);
			std::nth_element(vecFromMat.begin(), vecFromMat.begin() + vecFromMat.size() / 2, vecFromMat.end());
			StandardValue = vecFromMat[vecFromMat.size() / 2];
		}
		else if (method == Correction_SHADOW)
		{
			cv::Size size;
			if (strcmp("X", ExtractDirection) == 0)
				size = cv::Size(ExtractSize, 1);
			else if (strcmp("Y", ExtractDirection) == 0)
				size = cv::Size(1, ExtractSize);
			else if (strcmp("XY", ExtractDirection) == 0)
				size = cv::Size(ExtractSize, ExtractSize);
			cv::Mat Element = cv::getStructuringElement(MORPH_RECT, size, cv::Point(-1, -1));

			cv::Mat DilateImg, ErodeImg, SubImage;
			if (strcmp("BrightMark", DefectPolarity) == 0) //亮痕
			{
				cv::morphologyEx(tpImage, ErodeImg, MORPH_ERODE, Element);
				cv::morphologyEx(ErodeImg, DilateImg, MORPH_DILATE, Element);
				SubImage = tpImage - DilateImg;
			}
			else if (strcmp("DarkMark", DefectPolarity) == 0) //暗痕
			{
				cv::morphologyEx(tpImage, DilateImg, MORPH_DILATE, Element);
				cv::morphologyEx(DilateImg, ErodeImg, MORPH_ERODE, Element);
				SubImage = ErodeImg - tpImage;
			}
			else return -1;
			for (int m = 0; m < tpImage.rows; m++)
			{
				char* data0 = SubImage.ptr<char>(m);
				char* data1 = tempImg.ptr<char>(m);
				for (int n = 0; n < tpImage.cols; n++)
				{
					if (type == Extraction_LIGHT) //明暗抽取 ---明
					{
						if (data0[n] < 0 || data0[n] <= NoiseCut) continue;
						int value = 0 + (data0[n] - NoiseCut) * Gain;
						if (value > 255) data1[n] = 255;
						else data1[n] = value;
					}
					else if (type == Extraction_DARK) //明暗抽取 ---暗
					{
						if (data0[n] > 0 || (-1) * data0[n] <= NoiseCut) { data1[n] = 255; continue; }
						int value = 255 - ((-1) * data0[n] - NoiseCut)* Gain;
						if (value < 0)  data1[n] = 0;
						else data1[n] = value;
					}
					else if (type == Extraction_ALL) //明暗抽取 ---明暗
					{
						if (std::abs(data0[n]) <= NoiseCut)
						{
							data1[n] = 128;
							continue;
						}
						if (data0[n] > NoiseCut)
						{
							int value = 128 + (data0[n] - NoiseCut) * Gain;
							if (value > 255) data1[n] = 255;
							else data1[n] = value;
						}
						else if (data0[n] < NoiseCut)
						{
							int value = 128 - (NoiseCut - data0[n]) * Gain;
							if (value < 0)  data1[n] = 0;
							else data1[n] = value;
						}
					}
					else if (type == Extraction_ALL) //明暗抽取 ---明暗
					{
					}
				}
			}
			outImg = tempImg.clone();
			return 1;
		}



		for (int m = 0; m < tpImage.rows; m++)
		{
			unsigned char* data0 = tpImage.ptr<unsigned char>(m);
			char* data1 = tempImg.ptr<char>(m);
			for (int n = 0; n < tpImage.cols; n++)
			{
				if (type == Extraction_LIGHT) //明暗抽取 ---明
				{
					if (data0[n] - StandardValue < NoiseCut)
						continue;
					int value = 0 + ((data0[n] - StandardValue) - NoiseCut) * Gain;
					if (value > 255) data1[n] = 255;
					else data1[n] = value;
				}
				else if (type == Extraction_DARK) //明暗抽取 ---暗
				{
					if (StandardValue - data0[n] < NoiseCut)
					{
						data1[n] = 255;
						continue;
					}
					int value = 255 - ((StandardValue - data0[n]) - NoiseCut) * Gain;
					if (value < 0) data1[n] = 0;
					else data1[n] = value;
				}
				else if (type == Extraction_ALL) //明暗抽取 ---明暗
				{
					if (std::abs(StandardValue - data0[n]) <= NoiseCut)
					{
						data1[n] = 128;
						continue;
					}
					if (data0[n] > StandardValue)
					{
						int value = 128 + ((data0[n] - StandardValue) - NoiseCut) * Gain;
						if (value > 255) data1[n] = 255;
						else data1[n] = value;
					}
					else if (data0[n] < StandardValue)
					{
						int value = 128 - ((StandardValue - data0[n]) - NoiseCut) * Gain;
						if (value < 0) data1[n] = 0;
						else data1[n] = value;
					}
				}
				else if (type == Extraction_ALL) //明暗抽取 ---明暗
				{
				}
			}
		}
		outImg = tempImg.clone();
		return 1;
	}
	catch (...)
	{
		return -1;
	}


}

//孔穴填充
void cvBlobTool::cvfill_up(const cv::Mat InputImage, cv::Mat &OutputImage)
{

	Size m_Size = InputImage.size();
	Mat Temp = Mat::zeros(m_Size.height + 2, m_Size.width + 2, InputImage.type());//延展图像
	InputImage.copyTo(Temp(Range(1, m_Size.height + 1), Range(1, m_Size.width + 1)));


	// Floodfill from point (0, 0) 以点(0,0)为种子点，进行漫水填充
	floodFill(Temp, cv::Point(0, 0), Scalar(255));



	// Invert floodfilled image 反转图像
	Mat im_floodfill_inv;
	bitwise_not(Temp, im_floodfill_inv);

	Mat cutImg;//裁剪延展的图像
	im_floodfill_inv(Range(1, m_Size.height + 1), Range(1, m_Size.width + 1)).copyTo(cutImg);

	// Combine the two images to get the foreground. 获得前景
	Mat im_out = (InputImage | cutImg);
	OutputImage = im_out.clone();
}



//CString GetCurrentPath(void)
//{
//	TCHAR path[MAX_PATH] = { 0 };
//	memset(path, 0, sizeof(path));
//	GetModuleFileName(GetSelfModuleHandle(), path, sizeof(path));
//	int l = _tcslen(path);
//	TCHAR ch = 0;
//	while ('\\' != (ch = *(path + --l)));
//	*(path + l + 1) = 0;
//	return CString(path);
//}
//轮廓内接圆

// int getNonzeroPoints(vector<Point2f>Inpoints, vector<Point2f> &Outpoints)
//{
//	if (Inpoints.size() < 1) return -1;
//	std::vector<cv::Point2f> out;
//	for (int i = 0; i < Inpoints.size(); i++)
//	{
//		if (Inpoints[i].x == 0 && Inpoints[i].y == 0) continue;
//		out.push_back(Inpoints[i]);
//	}
//	Outpoints = out;
//	return 1;
//}

//过滤点拟合圆(最小二乘法)
int cvBlobTool::FittingCircle(vector<Point2f> contours, int Num, float &centerX, float &centerY, float &R)
{
	try
	{
		int mark = 0;
		do
		{
			mark++;
			if (contours.size() < 5)
				return -1;

			if (contours.size() < Num + 10)
			{
				Num = cvRound(contours.size()*0.25);
			}
			double X1 = 0, Y1 = 0, X2 = 0, Y2 = 0, X3 = 0, Y3 = 0;
			double X1Y1 = 0, X1Y2 = 0, X2Y1 = 0;
			int N = contours.size();

			for (int i = 0; i < contours.size(); i++)
			{
				double x = contours.at(i).x;
				double y = contours.at(i).y;
				double x2 = x * x, y2 = y * y;
				X1 += x;
				Y1 += y;
				X2 += x2;
				Y2 += y2;
				X3 += x * x2;
				Y3 += y * y2;
				X1Y1 += x * y;
				X1Y2 += x * y2;
				X2Y1 += x2 * y;
			}

			double a = 0, b = 0, c = 0;
			double C1 = 0, D1 = 0, E1 = 0, G1 = 0, H1 = 0;

			C1 = N * X2 - X1 * X1;
			D1 = N * X1Y1 - X1 * Y1;
			E1 = N * X3 + N * X1Y2 - (X2 + Y2)*X1;
			G1 = N * Y2 - Y1 * Y1;
			H1 = N * X2Y1 + N * Y3 - (X2 + Y2)*Y1;

			a = (H1*D1 - E1 * G1) / (C1*G1 - D1 * D1);
			b = (H1*C1 - E1 * D1) / (D1*D1 - G1 * C1);
			c = -(a*X1 + b * Y1 + X2 + Y2) / N;

			centerX = a / (-2);
			centerY = b / (-2);
			R = (sqrt(a*a + b * b - 4 * c)) / 2;

			if (mark < 2)
			{
				vector<double> ppd;
				Point2f center = Point2f(centerX, centerY);
				for (int i = 0; i < contours.size(); i++)
				{
					double distance = abs(sqrtf(powf((contours[i].x - center.x), 2) + powf((contours[i].y - center.y), 2)) - R);

					ppd.push_back(distance);
				}
				vector<Point2f> OutPoints, opts;
				int n = filterP(contours, ppd, Num, OutPoints, opts);
				contours = OutPoints;
			}

		} while (mark < 2);

		return 1;
	}
	catch (...)
	{
		return -1;
	}

}
int cvBlobTool::FittingCircle(vector<Point> contours, int Num, float &centerX, float &centerY, float &R)
{
	try
	{
		int mark = 0;
		do
		{
			mark++;
			if (contours.size() < 5)
				return -1;
			if (contours.size() < Num + 10)
			{
				Num = cvRound(contours.size()*0.25);
			}
			double X1 = 0, Y1 = 0, X2 = 0, Y2 = 0, X3 = 0, Y3 = 0;
			double X1Y1 = 0, X1Y2 = 0, X2Y1 = 0;
			int N = contours.size();

			for (int i = 0; i < contours.size(); i++)
			{
				double x = contours.at(i).x;
				double y = contours.at(i).y;
				double x2 = x * x, y2 = y * y;
				X1 += x;
				Y1 += y;
				X2 += x2;
				Y2 += y2;
				X3 += x * x2;
				Y3 += y * y2;
				X1Y1 += x * y;
				X1Y2 += x * y2;
				X2Y1 += x2 * y;
			}

			double a = 0, b = 0, c = 0;
			double C1 = 0, D1 = 0, E1 = 0, G1 = 0, H1 = 0;

			C1 = N * X2 - X1 * X1;
			D1 = N * X1Y1 - X1 * Y1;
			E1 = N * X3 + N * X1Y2 - (X2 + Y2)*X1;
			G1 = N * Y2 - Y1 * Y1;
			H1 = N * X2Y1 + N * Y3 - (X2 + Y2)*Y1;

			a = (H1*D1 - E1 * G1) / (C1*G1 - D1 * D1);
			b = (H1*C1 - E1 * D1) / (D1*D1 - G1 * C1);
			c = -(a*X1 + b * Y1 + X2 + Y2) / N;

			centerX = a / (-2);
			centerY = b / (-2);
			R = (sqrt(a*a + b * b - 4 * c)) / 2;

			if (mark < 2)
			{
				vector<double> ppd;
				Point2f center = Point2f(centerX, centerY);
				for (int i = 0; i < contours.size(); i++)
				{
					double distance = sqrtf(powf((contours[i].x - center.x), 2) + powf((contours[i].y - center.y), 2));
					ppd.push_back(distance);
				}
				vector<Point> OutPoints, opts;
				int n = filterP(contours, ppd, Num, OutPoints, opts);
				contours = OutPoints;
			}

		} while (mark < 2);

		return 1;
	}
	catch (...)
	{
		return -1;
	}


}

//最小二乘法拟合圆
int cvBlobTool::FitCircle(vector<cv::Point2f> contours, float &centerX, float &centerY, float &R)
{

	double X1 = 0, Y1 = 0, X2 = 0, Y2 = 0, X3 = 0, Y3 = 0;
	double X1Y1 = 0, X1Y2 = 0, X2Y1 = 0;
	int N = contours.size();

	for (int i = 0; i < contours.size(); i++)
	{
		double x = contours.at(i).x;
		double y = contours.at(i).y;
		double x2 = x * x, y2 = y * y;
		X1 += x;
		Y1 += y;
		X2 += x2;
		Y2 += y2;
		X3 += x * x2;
		Y3 += y * y2;
		X1Y1 += x * y;
		X1Y2 += x * y2;
		X2Y1 += x2 * y;
	}

	double a = 0, b = 0, c = 0;
	double C1 = 0, D1 = 0, E1 = 0, G1 = 0, H1 = 0;

	C1 = N * X2 - X1 * X1;
	D1 = N * X1Y1 - X1 * Y1;
	E1 = N * X3 + N * X1Y2 - (X2 + Y2)*X1;
	G1 = N * Y2 - Y1 * Y1;
	H1 = N * X2Y1 + N * Y3 - (X2 + Y2)*Y1;

	a = (H1*D1 - E1 * G1) / (C1*G1 - D1 * D1);
	b = (H1*C1 - E1 * D1) / (D1*D1 - G1 * C1);
	c = -(a*X1 + b * Y1 + X2 + Y2) / N;

	centerX = a / (-2);
	centerY = b / (-2);
	R = (sqrt(a*a + b * b - 4 * c)) / 2;

	return 1;
}
int cvBlobTool::FitCircle(vector<cv::Point> contours, float &centerX, float &centerY, float &R)
{

	double X1 = 0, Y1 = 0, X2 = 0, Y2 = 0, X3 = 0, Y3 = 0;
	double X1Y1 = 0, X1Y2 = 0, X2Y1 = 0;
	int N = contours.size();

	for (int i = 0; i < contours.size(); i++)
	{
		double x = contours.at(i).x;
		double y = contours.at(i).y;
		double x2 = x * x, y2 = y * y;
		X1 += x;
		Y1 += y;
		X2 += x2;
		Y2 += y2;
		X3 += x * x2;
		Y3 += y * y2;
		X1Y1 += x * y;
		X1Y2 += x * y2;
		X2Y1 += x2 * y;
	}

	double a = 0, b = 0, c = 0;
	double C1 = 0, D1 = 0, E1 = 0, G1 = 0, H1 = 0;

	C1 = N * X2 - X1 * X1;
	D1 = N * X1Y1 - X1 * Y1;
	E1 = N * X3 + N * X1Y2 - (X2 + Y2)*X1;
	G1 = N * Y2 - Y1 * Y1;
	H1 = N * X2Y1 + N * Y3 - (X2 + Y2)*Y1;

	a = (H1*D1 - E1 * G1) / (C1*G1 - D1 * D1);
	b = (H1*C1 - E1 * D1) / (D1*D1 - G1 * C1);
	c = -(a*X1 + b * Y1 + X2 + Y2) / N;

	centerX = a / (-2);
	centerY = b / (-2);
	R = (sqrt(a*a + b * b - 4 * c)) / 2;

	return 1;
}



//求点到直线的垂足 
cv::Point2f cvBlobTool::getFootOfPerpendicular(cv::Point inPoint, vector<Point2f> Points) {
	//求解两个方程：（a）、Ax + By + C = 0;（b）、(y - y0) / (x - x0) = B / A;
	Point2f outPoint;
	float A = Points[1].y - Points[0].y;
	float B = Points[0].x - Points[1].x;
	float C = Points[1].x * Points[0].y - Points[0].x * Points[1].y;

	if (A * A + B * B < 1e-13)
		return cv::Point2f(0, 0);

	if (cv::abs(A * inPoint.x + B * inPoint.y + C) < 1e-13) {
		outPoint.x = inPoint.x; outPoint.y = inPoint.y;
		return outPoint;
	}
	else {
		outPoint.x = (B * B * inPoint.x - A * B * inPoint.y - A * C) / (A * A + B * B);
		outPoint.y = (-A * B * inPoint.x + A * A * inPoint.y - B * C) / (A * A + B * B);
		return  outPoint;
	}
}

cv::Point2f cvBlobTool::getFootOfPerpendicular(cv::Point2f inPoint, float a, float b, float c) {
	//求解两个方程：（a）、Ax + By + C = 0;（b）、(y - y0) / (x - x0) = B / A;
	Point2f outPoint;
	//float A = Points[1].y - Points[0].y;
	//float B = Points[0].x - Points[1].x;
	//float C = Points[1].x * Points[0].y - Points[0].x * Points[1].y;
	float A = a;
	float B = b;
	float C = c;

	if (A * A + B * B < 1e-13)
		return cv::Point2f(0, 0);

	if (cv::abs(A * inPoint.x + B * inPoint.y + C) < 1e-13) {
		outPoint.x = inPoint.x; outPoint.y = inPoint.y;
		return outPoint;
	}
	else {
		outPoint.x = (B * B * inPoint.x - A * B * inPoint.y - A * C) / (A * A + B * B);
		outPoint.y = (-A * B * inPoint.x + A * A * inPoint.y - B * C) / (A * A + B * B);
		return  outPoint;
	}
}
//点再直线的投影
int cvBlobTool::cvProjectionPointLine(Point2f pnt, Point2f p1, Point2f p2, Point2f & outP)
{
	try
	{
		if (p1.x == p2.x)
		{
			outP.x = p1.x;
			outP.y = pnt.y;
		}
		else if (p2.y == p1.y)
		{
			outP.x = pnt.x;
			outP.y = p1.y;
		}
		else
		{
			float k = (p2.y - p1.y) / (p2.x - p1.x);
			outP.x = (float)((k * p1.x + pnt.x / k + pnt.y - p1.y) / (1 / k + k));
			outP.y = (float)(-1 / k * (outP.x - pnt.x) + pnt.y);
		}
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

//拟合直线
int cvBlobTool::FittingLine(vector<Point2f>points, Point2f ip1, Point2f ip2, Point2f &p1, Point2f &p2)
{
	float b = 0.0f, k = 0.0f;
	int n = points.size();
	double xx_sum = 0;
	double x_sum = 0;
	double y_sum = 0;
	double xy_sum = 0;
	for (int i = 0; i < n; i++)
	{
		x_sum += points[i].x; //x的累加和
		y_sum += points[i].y; //y的累加和
		xx_sum += points[i].x * points[i].x; //x的平方累加和
		xy_sum += points[i].x * points[i].y; //x，y的累加和
	}
	k = (n*xy_sum - x_sum * y_sum) / (n*xx_sum - x_sum * x_sum); //根据公式求解k
	b = (-x_sum * xy_sum + xx_sum * y_sum) / (n*xx_sum - x_sum * x_sum);//根据公式求解b
	//printf("k = %f, b = %f\n", k, b); //k = 1.555569, b = -4.867031
	cv::Point2f first = { 0,  b }, second = { (-b / k),0 };
	vector<Point2f> linePoints; linePoints.push_back(first); linePoints.push_back(second);
	p1 = getFootOfPerpendicular(ip1, linePoints);
	p2 = getFootOfPerpendicular(ip2, linePoints);

	//Mat src = Mat::zeros(3036, 4024, CV_8UC3);
	//for (int i = 0; i < points.size(); i++)
	//{
	//	//在原图上画出点
	//	circle(src, points[i], 3, Scalar(0, 255, 0), 1, 8);
	//}
	//cv::line(src, first, second, cv::Scalar(0, 0, 255), 2);
	//cv::line(src, p1, p2, cv::Scalar(255, 0, 255), 1);

	return 1;
}
int cvBlobTool::FittingLineABC(vector<Point2f>points, Point2f ip1, Point2f ip2, Point2f &p1, Point2f &p2)
{
	float a = 0.0f, b = 0.0f, c = 0.0f;

	int size = points.size();
	double x_mean = 0;
	double y_mean = 0;
	for (int i = 0; i < size; i++)
	{
		x_mean += points[i].x;
		y_mean += points[i].y;
	}
	x_mean /= size;
	y_mean /= size; //至此，计算出了 x y 的均值

	double Dxx = 0, Dxy = 0, Dyy = 0;

	for (int i = 0; i < size; i++)
	{
		Dxx += (points[i].x - x_mean) * (points[i].x - x_mean);
		Dxy += (points[i].x - x_mean) * (points[i].y - y_mean);
		Dyy += (points[i].y - y_mean) * (points[i].y - y_mean);
	}
	double lambda = ((Dxx + Dyy) - sqrt((Dxx - Dyy) * (Dxx - Dyy) + 4 * Dxy * Dxy)) / 2.0;
	double den = sqrt(Dxy * Dxy + (lambda - Dxx) * (lambda - Dxx));
	a = Dxy / den;
	b = (lambda - Dxx) / den;
	c = -a * x_mean - b * y_mean;
	printf("a = %f, b = %f, c = %f\n", a, b, c);
	printf("k = %f, b = %f\n", -a / b, -c / b); //k = 1.593043, b = -5.856340
	float k = -a / b;
	b = -c / b;

	cv::Point2f first = { 0,b }, second = { (-b / k),0 };
	vector<Point2f> linePoints; linePoints.push_back(first); linePoints.push_back(second);
	p1 = getFootOfPerpendicular(ip1, linePoints);
	p2 = getFootOfPerpendicular(ip2, linePoints);

	Mat src = Mat::zeros(3036, 4024, CV_8UC3);
	for (int i = 0; i < points.size(); i++)
	{
		//在原图上画出点
		circle(src, points[i], 3, Scalar(0, 255, 0), 1, 8);
	}
	cv::line(src, first, second, cv::Scalar(0, 0, 255), 2);
	cv::line(src, p1, p2, cv::Scalar(255, 0, 255), 1);

	return 1;
}

//拟合直线


///加权最小二乘
inline void mean_xy(const vector<cv::Point2f> &line, double &mean_x, double &mean_y)
{
	int size = line.size();
	mean_x = 0.0;
	mean_y = 0.0;
	for (int i = 0; i < size; i++)
	{
		mean_x += line[i].x;
		mean_y += line[i].y;
	}
	mean_x /= size;
	mean_y /= size; //至此，计算出了 x y 的均值
}

inline void weightedMean_xy(const vector<cv::Point2f> &line, double &mean_x, double &mean_y, double tau, double a, double b, double c)
{
	int size = line.size();
	mean_x = 0.0;
	mean_y = 0.0;
	double sum_wx = 0, sum_wy = 0, sum_w = 0;
	for (int i = 0; i < size; i++)
	{
		double x = line[i].x, y = line[i].y;
		double d = abs(a * x + b * y + c);
		double w = d < tau ? 1 : tau / d;
		sum_wx += w * w * x;
		sum_wy += w * w * y;
		sum_w += w * w;
	}
	mean_x = sum_wx / sum_w;
	mean_y = sum_wy / sum_w; //至此，计算出了 x y 的均值
}

inline void Dxxyyxy(const vector<cv::Point2f> &line, double mx, double my, double &Dxx, double &Dxy, double &Dyy)
{
	int size = line.size();
	for (int i = 0; i < size; i++)
	{
		double x = line[i].x;
		double y = line[i].y;
		Dxx += (x - mx) * (x - mx);
		Dxy += (x - mx) * (y - my);
		Dyy += (y - my) * (y - my);
	}
}

inline void weightedDxxxyyy(const vector<cv::Point2f> &line, double mx, double my, double &Dxx, double &Dxy, double &Dyy, double tau, double a, double b, double c)
{
	int size = line.size();
	for (int i = 0; i < size; i++)
	{
		double x = line[i].x, y = line[i].y;
		double d = abs(a * x + b * y + c);
		double w = d < tau ? 1 : tau / d;
		w = w * w;
		Dxx += w * (x - mx) * (x - mx);
		Dxy += w * (x - mx) * (y - my);
		Dyy += w * (y - my) * (y - my);
	}
}

/**
 * @brief lineFit 最小二乘法拟合 ax + by + c = 0 型直线.
 *  参数 a 和 b 满足 a^2 + b^2 = 1。拟合的判据是点到直线的垂直距离平方和最小。不是通常意义下的一元线性回归。
 * @param points 点的坐标
 * @param [out] a 输出拟合系数
 * @param [out] b 输出拟合系数
 * @param [out] c 输出拟合系数
 */
bool lineFit(const vector<cv::Point2f> &points, double &a, double &b, double &c)
{
	int size = points.size();
	if (size == 0)
	{
		a = 0;
		b = 0;
		c = 0;
		return false;
	}
	double x_mean = 0;
	double y_mean = 0;
	mean_xy(points, x_mean, y_mean);

	double Dxx = 0, Dxy = 0, Dyy = 0;
	Dxxyyxy(points, x_mean, y_mean, Dxx, Dxy, Dyy);

	double lambda = ((Dxx + Dyy) - sqrt((Dxx - Dyy) * (Dxx - Dyy) + 4 * Dxy * Dxy)) / 2.0;
	double den = sqrt(Dxy * Dxy + (lambda - Dxx) * (lambda - Dxx));

	if (fabs(den) < 1e-5)
	{
		if (fabs(Dxx / Dyy - 1) < 1e-5) //这时没有一个特殊的直线方向，无法拟合
		{
			return false;
		}
		else
		{
			a = 1;
			b = 0;
			c = -x_mean;
		}
	}
	else
	{
		a = Dxy / den;
		b = (lambda - Dxx) / den;
		c = -a * x_mean - b * y_mean;
	}
	return true;
}

bool weightedLineFitOneStep(const vector<cv::Point2f> &line, double &a, double &b, double &c, double tau)
{
	int size = line.size();
	if (size == 0)
	{
		a = 0;
		b = 0;
		c = 0;
		return false;
	}
	double x_mean = 0;
	double y_mean = 0;
	weightedMean_xy(line, x_mean, y_mean, tau, a, b, c);
	double Dxx = 0, Dxy = 0, Dyy = 0;
	weightedDxxxyyy(line, x_mean, y_mean, Dxx, Dxy, Dyy, tau, a, b, c);

	double lambda = ((Dxx + Dyy) - sqrt((Dxx - Dyy) * (Dxx - Dyy) + 4 * Dxy * Dxy)) / 2.0;
	double den = sqrt(Dxy * Dxy + (lambda - Dxx) * (lambda - Dxx));

	if (fabs(den) < 1e-5)
	{
		if (fabs(Dxx / Dyy - 1) < 1e-5) //这时没有一个特殊的直线方向，无法拟合
		{
			return false;
		}
		else
		{
			a = 1;
			b = 0;
			c = -a * x_mean - b * y_mean;
		}
	}
	else
	{
		a = Dxy / den;
		b = (lambda - Dxx) / den;
		c = -a * x_mean - b * y_mean;
	}
	return true;
}

bool weightedLineFit(const vector<cv::Point2f> &line, double &a, double &b, double &c, double tau, int N)
{
	bool ret;
	ret = lineFit(line, a, b, c);
	if (!ret) return false;
	for (int i = 0; i < N; i++)
	{
		ret = weightedLineFitOneStep(line, a, b, c, tau);//加权拟合，剔除离群点的影响
		if (!ret) return false;
	}
	return true;
}

void cvBlobTool::drawCorss(Mat &src, Point2f center, int size)
{
	cv::line(src, center, Point2f(center.x + size, center.y), Scalar(0, 0, 255), 1, 8);
	cv::line(src, center, Point2f(center.x - size, center.y), Scalar(0, 0, 255), 1, 8);
	cv::line(src, center, Point2f(center.x, center.y + size), Scalar(0, 0, 255), 1, 8);
	cv::line(src, center, Point2f(center.x, center.y - size), Scalar(0, 0, 255), 1, 8);
}

int cvBlobTool::cvFitLineTool(const vector<Point2f>Inpoints, Point2f p1, Point2f p2, double tau, int N, Point2f& outp1, Point2f& outp2)
{
	double a, b, c, err = 0;
	if (weightedLineFit(Inpoints, a, b, c, tau, N))
	{
		Point2f pp1, pp2;
		if (fabs(b) < 1e-8)
		{
			pp1.x = p1.x;
			pp1.y = p1.y;
			pp2.x = p2.x;
			pp2.y = p2.y;
			outp1 = pp1;
			outp2 = pp2;
		}
		else
		{
			pp1.x = p1.x;
			pp1.y = -(a * p1.x + c) / b;
			pp2.x = p2.x;
			pp2.y = -(a * p2.x + c) / b;
			cv::Point2f p11, p12;

			std::vector<cv::Point2f> Points(2); Points[0] = pp1; Points[1] = pp2;
			p11 = cvBlobTool::getFootOfPerpendicular(p1, a, b, c);
			p12 = cvBlobTool::getFootOfPerpendicular(p2, a, b, c);
			outp1 = p11;
			outp2 = p12;
		}
		return 1;
	}
	else
		return -1;
}

int cvBlobTool::cvCaliperToolcontrast(Mat InputImage, const char* Polarity, Point start, Point end, double dAmpThreshold, Point2f &OutPoints, Mat &OutputImage)
{
	OutputImage = InputImage.clone();
	Mat ImageGray;
	cv::cvtColor(InputImage, ImageGray, COLOR_BGR2GRAY);
	arrowedLine(OutputImage, start, end, Scalar(0, 0, 255), 1, 8);
	vector<int> OutPoint;
	vector<int> OutPoint1;
	vector<int> OutPoint2;
	vector<int> OutPoint3;
	vector<int> OutPoint4;
	vector<int> OutPoint5;
	vector<int> OutPoint6;
	vector<int> SubtractPoint;
	if (start.y == end.y)
	{
		if (end.x>start.x)
		{
			for (int i = 0; i < end.x - start.x; i++)
			{
				OutPoint.push_back(ImageGray.at<uchar>(start.y, start.x + i));
				OutPoint1.push_back(ImageGray.at<uchar>(start.y + 2, start.x + i));
				OutPoint2.push_back(ImageGray.at<uchar>(start.y - 2, start.x + i));
				OutPoint3.push_back(ImageGray.at<uchar>(start.y + 4, start.x + i));
				OutPoint4.push_back(ImageGray.at<uchar>(start.y - 4, start.x + i));
				OutPoint5.push_back(ImageGray.at<uchar>(start.y + 6, start.x + i));
				OutPoint6.push_back(ImageGray.at<uchar>(start.y - 6, start.x + i));
			}
		}
		else
		{
			for (int i = 0; i < start.x - end.x; i++)
			{
				OutPoint.push_back(ImageGray.at<uchar>(start.y, start.x - i));
				OutPoint1.push_back(ImageGray.at<uchar>(start.y + 2, start.x - i));
				OutPoint2.push_back(ImageGray.at<uchar>(start.y - 2, start.x - i));
				OutPoint3.push_back(ImageGray.at<uchar>(start.y + 4, start.x - i));
				OutPoint4.push_back(ImageGray.at<uchar>(start.y - 4, start.x - i));
				OutPoint5.push_back(ImageGray.at<uchar>(start.y + 6, start.x - i));
				OutPoint6.push_back(ImageGray.at<uchar>(start.y - 6, start.x - i));
			}
		}
	}
	if (start.x == end.x)
	{
		if (end.y > start.y)
		{
			for (int i = 0; i < end.y - start.y; i++)
			{
				OutPoint.push_back(ImageGray.at<uchar>(start.y + i, start.x));
				OutPoint1.push_back(ImageGray.at<uchar>(start.y + i, start.x + 2));
				OutPoint2.push_back(ImageGray.at<uchar>(start.y + i, start.x - 2));
				OutPoint3.push_back(ImageGray.at<uchar>(start.y + i, start.x + 4));
				OutPoint4.push_back(ImageGray.at<uchar>(start.y + i, start.x - 4));
				OutPoint5.push_back(ImageGray.at<uchar>(start.y + i, start.x + 6));
				OutPoint6.push_back(ImageGray.at<uchar>(start.y + i, start.x - 6));
			}
		}
		else
		{
			for (int i = 0; i < start.y - end.y; i++)
			{
				OutPoint.push_back(ImageGray.at<uchar>(start.y - i, start.x));
				OutPoint1.push_back(ImageGray.at<uchar>(start.y - i, start.x + 2));
				OutPoint2.push_back(ImageGray.at<uchar>(start.y - i, start.x - 2));
				OutPoint3.push_back(ImageGray.at<uchar>(start.y - i, start.x + 4));
				OutPoint4.push_back(ImageGray.at<uchar>(start.y - i, start.x - 4));
				OutPoint5.push_back(ImageGray.at<uchar>(start.y - i, start.x + 6));
				OutPoint6.push_back(ImageGray.at<uchar>(start.y - i, start.x - 6));
			}
		}
	}
	for (int i = 0; i < OutPoint.size() - 1; i++)
	{
		int n3 = OutPoint[i + 1] - OutPoint[i];
		int n1 = OutPoint1[i + 1] - OutPoint1[i];
		int n2 = OutPoint2[i + 1] - OutPoint2[i];
		int n4 = OutPoint3[i + 1] - OutPoint3[i];
		int n5 = OutPoint4[i + 1] - OutPoint4[i];
		int n6 = OutPoint5[i + 1] - OutPoint5[i];
		int n7 = OutPoint6[i + 1] - OutPoint6[i];
		int n = (n1 + n2 + n3+n4+n5+n6+n7) / 7;
		if (strcmp("Dark", Polarity) == 0)  //明到暗
		{
			if (n < 0)
			{
				SubtractPoint.push_back(n);
			}
			else
			{
				SubtractPoint.push_back(dAmpThreshold + 999);
			}
		}
		if (strcmp("Light", Polarity) == 0)  //暗到明
		{
			if (n > 0)
			{
				SubtractPoint.push_back(n);
			}
			else
			{
				SubtractPoint.push_back(dAmpThreshold + 999);
			}
		}
	}
	int index = 0;
	int data = 255;
	for (int i = 0; i < SubtractPoint.size(); i++)
	{
		if (abs(abs(SubtractPoint[i]) - dAmpThreshold) < data)
		{
			data = abs(abs(SubtractPoint[i]) - dAmpThreshold);
			index = i+2;
		}
	}
	if (start.y == end.y)
	{
		if (end.x>start.x)
		{
			circle(OutputImage, Point(start.x + index, start.y), 2, Scalar(0, 255, 0), 1, 8);
		}
		else
		{
			circle(OutputImage, Point(start.x - index, start.y), 2, Scalar(0, 255, 0), 1, 8);
		}
	}
	if (start.x == end.x)
	{
		if (end.y > start.y)
		{
			circle(OutputImage, Point(start.x, start.y + index), 2, Scalar(0, 255, 0), 1, 8);
		}
		else
		{
			circle(OutputImage, Point(start.x, start.y - index), 2, Scalar(0, 255, 0), 1, 8);
		}
	}
	return 1;
}
