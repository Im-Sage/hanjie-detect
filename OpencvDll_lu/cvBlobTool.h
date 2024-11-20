#pragma once

#include<iostream>
#include <opencv2/opencv.hpp>
#include<opencv2/imgproc/imgproc.hpp>
#include<opencv2/highgui/highgui.hpp>
#include<opencv2/calib3d.hpp>
using namespace cv;
using namespace std;



class  _declspec(dllexport) cvBlobTool
{

public:
	cvBlobTool();
	~cvBlobTool();

	typedef struct
	{
		int Label = 0;  //区域标记标签
		int ConnectivityLabel = 0;  //斑点1或者孔0---[下一个 ,前一个,第一个,父轮廓的索引]
		std::vector<Point> mPoints; //区域点集
		double Area = 0; //区域面积
		double perimeter = 0; //周长

		cv::Point Centroid; //质心
		cv::Point2f rectOrigin; //区域最小矩形的原点坐标
		int rectWidth = 0; //区域最小矩形的宽
		int rectHeight = 0; //区域最小矩形的高

		cv::Point2f RotCenter; //旋转矩形的中心坐标
		float RotWidth = 0;    //旋转矩形的宽
		float RotHeight = 0;   //旋转矩形的高
		float angle = 0;       //旋转矩形的角度
		cv::Point2f RotPoints[4]; //四个顶点坐标

		double circularity = 0;  //近圆度

		cv::Point2f circleCenter; //最小外接圆圆心
		float radius = 0; //最小外接圆半径

	}Blob;

	typedef struct
	{
		int index;
		float value;
	}sort_st;


public:

	// BlobTool  Blob工具


	//拟合直线
	int cvFitLineTool(const vector<Point2f>Inpoints, Point2f p1, Point2f p2, double tau, int N, Point2f& outp1, Point2f& outp2);


///
//  输入参数
// "InputImage">输入图像(Mat)
// "MaskImage">掩膜图像(Mat)
// "threshold">Blob阈值
// "Polarity">Blob极性（"DarkBlobs"-白底黑点； "LightBlobs" -黑底白点）
// "minArea">Blob最小面积

	// 输出参数
// "OutBlobs">输出Blob
// "outImage">输出二值化图像
// "renderImage">输出渲染图像
// "toolMode"> 卡尺模式： 1调试，输出渲染图；0运行，不输出渲染图
//返回值 1-OK ,-1-NG ,-2-参数异常 

	int _BlobTool(const cv::Mat InputImage,const cv::Mat MaskImage, int threshold, const char* Polarity, double minArea, std::vector<Blob> &OutBlobs, cv::Mat &outImage, cv::Mat &renderImage, int toolModel);

	//动态阈值分割
	// "OrigImage">输入图像(Mat)
    // "ThresholdImage">阈值图像（通常经过滤波平滑之后的图）
	// "MaskImage"> 掩膜图像
	// "Region">输出分割后的区域
	// "offset">动态分割阈值
	// "LightDark">动态分割选择提取模式
	// "renderImage">输出渲染图
	// "renderImage">输出渲染图
	// "toolMode"> 工具模式： 1调试，输出渲染图；0运行，不输出渲染图
	int _dyn_threshold(cv::Mat OrigImage, cv::Mat ThresholdImage, cv::Mat MaskImage, const char* LightDark, int offset, std::vector<Blob> &Region, cv::Mat &renderImage, int toolModel);

	///仿射变换
	///参数说明
	//输入图像；输出图像，旋转矩形中心X，Y，长，宽，角度，插值方式
	int AffineTransformTool1(Mat InputImage, OutputArray OutImage, double CenterX, double CenterY, double Length, double Height, double Angle, int SamplingMode);
	int AffineTransformTool3(Mat InputImage, OutputArray OutImage, double CenterX, double CenterY, double Length, double Height, double Angle, int SamplingMode);
	
	// CaliperTool  卡尺工具
///
	//  输入参数
// "InputImage">输入图像(Mat)
// "iCapCenterX">卡尺中心X
// "iCapCenterY">卡尺中心Y
// "iCapLength">卡尺搜索长度
// "iCapWidth">卡尺搜索宽度
// "nCalipers">卡尺搜索角度
// "nFilterSize">滤波尺寸(默认为2,如果边缘较窄可以设置为1，建议范围[1，5])
// "dAmpThreshold">边缘筛选阈值(0-255)
// "ccEdgeMode"> 边缘模式（"Single","Pair"）单个边缘/边缘对
// "EdgePairWidth"> 边缘对宽度---边缘对有效
// "ccSelectMode"> 边缘选择（"first","max"）单个边缘有效
// "ccTransition0">边缘提取模式("all","positive","negative")
// "ccTransition1">边缘提取模式("all","positive","negative") ---边缘对有效
// "maxResultCount"> 最大结果数
// 输出参数
// "OutPoints>边缘对结果点坐标
// "tEdgeWidth>边缘对宽度
// "OutputImage">输出的渲染图
// "toolMode"> 卡尺模式： 1调试，输出渲染图；0运行，不输出渲染图
//返回值 1-OK ,-1-NG ,-2-参数异常 ,0-异常
	int cvCaliperTool(Mat InputImage, double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double iCapAngle, int nFilterSize, double dAmpThreshold, const char* ccEdgeMode, double EdgePairWidth, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, int maxResultCount, vector<Point2f> &OutPoints, vector<double> &tEdgeWidth, Mat &OutputImage, int toolMode);
	//////
	int cvCaliperToolcontrast(Mat InputImage, const char* Polarity, Point start, Point end, double dAmpThreshold, Point2f &OutPoints, Mat &OutputImage);

	// cvFindLineTool 直线边缘查找工具	
	//  输入参数
	// "tpImage">输入图像(Mat)
	// "tpLineSt">卡尺起点(Point)
	// "tpLineEd">卡尺终点(Point)
	// "iCapLength">卡尺搜索长度
	// "iCapWidth">卡尺搜索宽度
	// "nCalipers">卡尺数量
	// "nFilterSize">滤波尺寸(默认为2,如果边缘较窄可以设置为1，建议范围[1，5])
	// "dAmpThreshold">边缘筛选阈值(0-255)
	// "cSearchDirect>搜索方向（"inner","outer"）
	// "ccSelectMode"> 边缘选择（"first","max"）
	// "ccTransition">边缘提取模式("all","positive","negative")
	
	// 输出参数
	// "vOutPoints>"结果点坐标
	// "outImg">输出的渲染图
	// "toolMode"> 卡尺模式： 1调试，输出渲染图；0运行，不输出渲染图

	//返回值 1-OK ,-1-NG ,0-异常
	int  cvFindLineTool(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg, int toolMode);

	int cvFindLineEdgePairTool(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, vector<Point2f>&vOutPoints0, vector<Point2f>&vOutPoints1, vector<double>&vOutEdgePairWidth, Mat&outImg, int toolMode);


	// cvFindCircleTool 直线边缘查找工具
	///
	//  输入参数
	// "tpImage">输入图像(Mat)
	// "CircleCenter">预设圆心(Point)
	// "cRadius">半径(double)
	// "angleStart">起始角度(double) ( -180~180 )
	// "angleSpan">角度范围(double) //顺时针为正，逆时针为负
	// "iCapLength">卡尺搜索长度
	// "iCapWidth">卡尺搜索宽度
	// "nCalipers">卡尺数量
	// "nFilterSize">滤波尺寸(默认为2,如果边缘较窄可以设置为1，建议范围[1，5])
	// "dAmpThreshold">边缘筛选阈值(0-255)
	// "cSearchDirect>搜索方向（"inner","outer"） 
	// "ccSelectMode"> 边缘选择（"first","max"）
	// "ccTransition">边缘提取模式("all","positive","negative")

	// 输出参数
	// "vOutPoints>"结果点坐标
	// "outImg">输出的渲染图
	// "toolMode"> 卡尺模式： 1调试，输出渲染图；0运行，不输出渲染图

	//返回值 1-OK ,-1-NG ,0-异常
	int cvFindCircleTool(Mat tpImage, Point2f CircleCenter, double cRadius, double angleStart, double angleSpan, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg, int toolMode);

	int cvFindCircleEdgePairTool(Mat tpImage, Point2f CircleCenter, double cRadius, double angleStart, double angleSpan, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, vector<Point2f>&vOutPoints0, vector<Point2f>&vOutPoints1, vector<double>&vOutEdgePairWidth, Mat&outImg, int toolMode);


	

	//明暗抽取模式
	enum ExtractionType
	{
		Extraction_LIGHT,	//明
		Extraction_DARK,	//暗
		Extraction_ALL,		//明暗
		Extraction_ALONE	//明暗_单独
	};

	//阴影补正方法
	enum CorrectionMethod
	{
		Correction_MEANVALUE,	//平均值补正
		Correction_MEDIAN,	    //中间值补正
		Correction_SHADOW,		//阴影补正
	};

	//实时浓淡补正
	///
	//  输入参数
	// "tpImage">输入图像(Mat) 8位
	// "method">阴影补正方法 ---平均值补正，中间值补正，阴影补正
	// "ExtractSize">抽取大小 ---最小为3， 依次增加
	// "ExtractDirection">抽取方向 ("X","Y","XY")
	// "type">明暗抽取模式
	// "Gain">增益1 - 10  ---- 参考值 2
	// "NoiseCut">去除干扰 0 - 255  ----参考值 16
	// "DefectPolarity"缺陷极性 ---- "BrightMark"亮痕，"DarkMark"暗痕

	// 输出参数
	// "outImg">输出图像

	//返回值 1-OK ,-1-NG ,0-异常
	int cvRealTimeShadeCorrection(cv::Mat tpImage, CorrectionMethod method, int ExtractSize, const char *ExtractDirection, const char *DefectPolarity, ExtractionType type, double Gain, int NoiseCut, cv::Mat&outImg);





	//过滤点拟合圆(最小二乘法)
	int FittingCircle(vector<Point2f> contours, int Num, float &centerX, float &centerY, float &R);
	int FittingCircle(vector<Point> contours, int Num, float &centerX, float &centerY, float &R);

	int FitCircle(vector<cv::Point2f> contours, float &centerX, float &centerY, float &R);
	int FitCircle(vector<cv::Point> contours, float &centerX, float &centerY, float &R);

	//拟合直线
	int FittingLine(vector<Point2f>points, Point2f ip1, Point2f ip2, Point2f &p1, Point2f &p2);
	int FittingLineABC(vector<Point2f>points, Point2f ip1, Point2f ip2, Point2f &p1, Point2f &p2);

	// 求点到直线的垂足
	cv::Point2f getFootOfPerpendicular(cv::Point inPoint, vector<Point2f> Points);
	cv::Point2f getFootOfPerpendicular(cv::Point2f inPoint, float a, float b, float c);
	int cvProjectionPointLine(cv::Point2f pnt, cv::Point2f p1, cv::Point2f p2, cv::Point2f & outP);

	//获取旋转矩形的四角点坐标
	void get_rotate_points(cv::RotatedRect rect, cv::Point2f vetPoints[4]);
	//已知旋转矩形中心，长，宽，角度，求4角点坐标
	void get_rotate_4poinrs(cv::RotatedRect rect, cv::Point2f vetPoints[4]);
	//已知4角点坐标，求旋转矩形中心，长，宽，角度
	void get_rotate_center(cv::Point2f vetPoints[4], cv::RotatedRect &rect);

	//获取线的角度 type = 1 返回弧度；type = 0返回角度；
	double get_LineAngle(cv::Point2f pt1, cv::Point2f pt2, int type);

	//点点距离
	double get_ppDistance(Point2f point1, Point2f point2);

	//获取亚像素
	float subPixelValue(cv::Mat &img, float x, float y);

	//绘制斑点渲染图
	void cvDrawXLD(cv::Mat colorImage, std::vector<cvBlobTool::Blob> blobs, cv::Scalar scalar, cv::Point Offset);

	//孔穴填充
	void cvfill_up(const cv::Mat InputImage, cv::Mat &OutputImage);

	//弧度转角度
	int cvRadToDeg(float inRad, float & outDeg);
	//角度转弧度
	int cvDegToRad(float inDeg, float &outRad);


private:

	///画十字
	void drawCorss(Mat &src, Point2f center,  int size);

	//卡尺双线性采样
	int AffineTransformTool(Mat InputImage, OutputArray OutImage, RotatedRect rotRect, int SamplingMode);

	void FindPeak(cv::Mat filteredMap, float fAmpThreshold, std::vector<int>& peakPos);

	//获取大于阈值的投影峰值和位置
	void  PolarityFiter(std::vector<int> peakPos, float projectMap[], const char *ccTransition, bool &found, std::vector<float>& dist);

};