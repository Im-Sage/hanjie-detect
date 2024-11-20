#pragma once

#include<iostream>
#include<opencv.hpp>
#include<opencv2/imgproc/imgproc.hpp>
#include<opencv2/highgui/highgui.hpp>
#include<opencv2/calib3d.hpp>
using namespace cv;
using namespace std;


class  _declspec(dllexport) EdgeRake
{
public:
	EdgeRake();
	~EdgeRake();
	typedef struct
	{
		int index;
		float value;
	}sort_st;
public:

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
//返回值 1-OK ,-1-NG ,-2-参数异常 ,0-异常
	int  RZ_CaliperTool(Mat InputImage, double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double iCapAngle, int nFilterSize, double dAmpThreshold,const char* ccEdgeMode, double EdgePairWidth, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1,int maxResultCount, vector<Point2f> &OutPoints, vector<double> &tEdgeWidth ,Mat &OutputImage);


	// EdgeRakeLinePoint 直线边缘查找工具
	///
	//  输入参数
	// "tpImage">输入图像(Mat)
	// "tpLineSt">卡尺起点(Point)
	// "tpLineEd">卡尺终点(Point)
	// "iCapLength">卡尺搜索长度
	// "iCapWidth">卡尺搜索宽度
	// "nCalipers">卡尺数量
	// "nFilterSize">滤波尺寸(默认为2,如果边缘较窄可以设置为1，建议范围[1，5])
	// "dAmpThreshold">边缘筛选阈值(0-255)
	// "ccSelectMode"> 边缘选择（"first","max"）
	// "ccTransition">边缘提取模式("all","positive","negative")
	// 输出参数
	// "vOutPoints>"结果点坐标
	// "outImg">输出的渲染图
	//返回值 1-OK ,-1-NG ,0-异常
	int   RZ_EdgeRakeLinePoint(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, double dAmpThreshold, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg);




	// EdgeRakeCirclePoint 圆边缘查找工具
	///
	//  输入参数
	// "tpImage">输入图像(Mat)
	// "tpPoint">卡尺圆心起点(Point)
	// "iRadius">卡尺半径(int)
	// "iCapLength">卡尺索长度
	// "iCapWidth">卡尺搜索宽度
	// "nCalipers">卡尺数量
	// "nFilterSize">滤波尺寸(默认为2,如果边缘较窄可以设置为1，建议范围[1，5])
	// "dAmpThreshold">边缘阈值(0-255)
	//  cSearchDirect>搜索方向（"inner","outer"）
	// "iSearchDirec"> 边缘选择（"first","max"）
	// "ccTransition">提取模式("all","positive","negative")
	// 输出参数
	// "vOutPoints>"结果点坐标
	// "outImg">输出的渲染图
	//返回值 1-OK ,-1-NG ,0-异常
	int   RZ_EdgeRakeCirclePoint(Mat tpImage, Point2f tpPoint, int iRadius, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, double dAmpThreshold, const char *cSearchDirect, const char * ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg);



	//RZ_FitLine 直线拟合 输出一般式
	//输入参数：
	//pstData:输入点集
	//minCnt:最少点数
	//maxIterCnt：最大迭代次数
	//consensusCntThreshold:一致性点个数阈值
	//maxErrorThreshod：最大拟合误差阈值
	//
	//输出参数：
	//A:输出直线参数A
	//B:输出直线参数B
	//C:输出直线参数C
	//modelMeanError:输出直线拟合平均误差值
	//返回值：
	//0-NG，1-OK ,-1-出错
	int    RZ_FitLine(vector<Point2f> pstData, int minCnt, double maxIterCnt, int consensusCntThreshold, double maxErrorThreshod, double& A, double& B, double& C, double& modelMeanError);



	//RZ_FitLine 直线拟合 输出2个点
	//输入参数：
	//vPoints:输入点集
	//p1:显示点1
	//p2：显示点2
	//输出参数：
	//outP1:输出直线点1
	//outP2:输出直线点2
	//返回值：
	//0-NG，1-OK ,-1-出错
	int    RZ_FitLine(vector<Point2f>vPoints, Point2f p1, Point2f p2, Point2f &outP1, Point2f &outP2);



	//RZ_FitCircle 圆拟合
	//输入参数：
	//vPoints:输入点集
	//fErr:拟合误差阈值
	//输出参数：
	//centerPoint:输出圆点
	//fR:输出半径
	//返回值：
	//0-NG，1-OK ,-1-出错
	int    RZ_FitCircle(vector<Point2f> vPoints, cv::Point2f& centerPoint, float& fR, float fErr);



	//RZ_FitCircle 圆拟合
	//输入参数：
	//vPoints:输入点集
	//输出参数：
	//centerPoint:输出圆点
	//fR:输出半径
	//返回值：
	//0-NG，1-OK ,-1-出错
	int    RZ_FitCircle(vector<Point2f> vPoints, cv::Point2f& centerPoint, float& fR);




	//RZ_IntersectionLineLine 计算两直线交点
	//输入参数：
	//Line1Start:输入直线1起点
	//Line1End:输入直线1终点
	//Line2Start:输入直线2起点
	//Line2End:输入直线2终点
	//输出参数：
	//crossPoint:输出交点
	//返回值：
	//0-NG，1-OK ,-1-出错
	int    RZ_IntersectionLineLine(const Point2f Line1Start, const Point2f Line1End, const Point2f Line2Start, const Point2f Line2End, Point2f&crossPoint);



	//RZ_GenParallelLine 创建平行直线
	//输入参数：
	//p1:输入直线起点
	//p2:输入直线终点
	//distance:平移距离
	//nDitection：平移方向（0-x方向，1-y方向）
	//输出参数：
	//outP1:输出直线起点
	//outP2:输出直线终点
	//返回值：
	//0-NG，1-OK ,-1-出错
	int    RZ_GenParallelLine(Point2f p1, Point2f p2, float distance, int nDitection, Point2f &outP1, Point2f &outP2);



	//RZ_DistancePointLine 点到直线距离
	//输入参数：
	//pnt:输入点
	//p1:直线起始点
	//p2:直线终点
	//输出参数：
	//Distance:输出距离值
	//返回值：
	//0-NG，1-OK ,-1-出错
	int    RZ_DistancePointLine(Point2f pnt, Point2f p1, Point2f p2, float&Distance);




	//RZ_ProjectionPointLine 求点在线上的投影
	//输入参数：
	//pnt:输入点
	//p1:直线起始点
	//p2:直线终点
	//输出参数：
	//outP:输出点
	//返回值：
	//0-NG，1-OK ,-1-出错
	int   RZ_ProjectionPointLine(Point2f pnt, Point2f p1, Point2f p2, Point2f &outP);



	//RZ_DistancePointPoint 求两点间距离
	//输入参数：
	//p1:点1
	//p2:点2
	//输出参数：
	//distance:输出2点间距离
	//返回值：
	//0-NG，1-OK ,-1-出错
	int   RZ_DistancePointPoint(Point2f p1, Point2f p2, float &distance);


	//RZ_DistancePointPoint 求两点间距离
	//输入参数：
	//Line1Start:直线1起始点
	//Line1End:直线1终点
	//Line2Start:直线2起点
	//Line2End:直线2终点
	//输出参数：
	//distance:输出2直线间距离
	//返回值：
	//0-NG，1-OK ,-1-出错
	int   RZ_DistanceLineLine(const Point2f Line1Start, const Point2f Line1End, const Point2f Line2Start, const Point2f Line2End, float &distance);


	//RZ_AngleLineLX 求直线相对于水平方向角度  
	//输入参数：
	//pointStart:直线起始点
	//pointEnd:直线终点
	//输出参数：
	//angle:计算得到的角度（弧度制）
	//返回值：
	//0-NG，1-OK ,-1-出错
	int    RZ_AngleLineLX(Point2f pointStart, Point2f pointEnd, float &angle);



	//RZ_AngleLineLine 求两条直线角度  
	//输入参数：
	//pointStart1:直线1起始点
	//pointEnd1:直线1终点
	//pointStart2:直线2起始点
	//pointEnd2:直线2终点
	//输出参数：
	//angle:计算得到的角度（弧度制）
	//返回值：
	//0-NG，1-OK ,-1-出错
	int   RZ_AngleLineLine(Point2f pointStart1, Point2f pointEnd1, Point2f pointStart2, Point2f pointEnd2, float &angle);



	//RZ_RigidAnglePoint 根据角度和点计算刚体变换  
	//输入参数：
	//point1:起始点
	//angle1:起始角度(角度制)
	//point2:结束点
	//angle2:结束角度(角度制)
	//输出参数：
	//matrix:3*3变换矩阵
	//返回值：
	//0-NG，1-OK
	int    RZ_RigidAnglePoint(Point2f point1, float angle1, Point2f point2, float angle2, Mat& matrix);



	//RZ_RadToDeg 弧度转角度
	//输入参数：
	//inDeg：输入弧度
	//输出参数：
	//outRad：输出角度
	//返回值
	//0-NG，1-OK
	//弧度转角度 
	//0-NG，1-OK
	int   RZ_RadToDeg(float inRad, float &outDeg);



	//RZ_DegToRad 角度转弧度
	//输入参数：
	// inDeg：输入角度
	//输出参数：
	//outRad：输出弧度
	//返回值
	//0-NG，1-OK
	int   RZ_DegToRad(float inDeg, float &outRad);



	// RZ_CheckPointInPologon 判断点是否在多边形内 
	//输入参数：
	//Point2f pnt ：输入待判断的点
	//vector<Point2f>vPoints ：多边形点集
	//返回值
	//0-不在，1-在，-1-出错
	int   RZ_CheckPointInPologon(Point2f pnt, vector<Point2f>vPoints);



private:
	//获取大于阈值的投影峰值和位置
	void  FindPeak(int iSize, float projectMap[], float fAmpThreshold, std::vector<int>& peakPos);
	//获取大于阈值的投影峰值和位置
	void  PolarityFiter(std::vector<int> peakPos, float projectMap[], const char *ccTransition, bool &found, std::vector<float>& dist);
	//直线2点式转一般式
	void  LinePoint2ABC(Point2f p1, Point2f p2, float& A, float& B, float& C);
	//直线一般式转2点式
	void  LineABC2Point(float A, float B, float C, Point2f&p1, Point2f& p2);
	//已知旋转矩形求四个角点的坐标
	//cv::Point2f pts[4];
	//RotRect.points(pts);
	void RotatedRect_to_Points(double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double nCapAngle, std::vector<Point2f>&OutPoints);

};