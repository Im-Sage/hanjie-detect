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
		int index;     ///< 索引
		float value;   ///< 值
	} sort_st;
public:

	/**
	 * @brief 卡尺工具
	 *
	 * @param InputImage 输入图像 (Mat)
	 * @param iCapCenterX 卡尺中心 X 坐标
	 * @param iCapCenterY 卡尺中心 Y 坐标
	 * @param iCapLength 卡尺搜索长度
	 * @param iCapWidth 卡尺搜索宽度
	 * @param nCalipers 卡尺搜索角度
	 * @param nFilterSize 滤波尺寸 (默认为 2, 如果边缘较窄可以设置为 1，建议范围 [1，5])
	 * @param dAmpThreshold 边缘筛选阈值 (0-255)
	 * @param ccEdgeMode 边缘模式 ("Single", "Pair") 单个边缘/边缘对
	 * @param EdgePairWidth 边缘对宽度 (有效)
	 * @param ccSelectMode 边缘选择 ("first", "max") 单个边缘有效
	 * @param ccTransition0 边缘提取模式 ("all", "positive", "negative")
	 * @param ccTransition1 边缘提取模式 ("all", "positive", "negative") (有效边缘对)
	 * @param maxResultCount 最大结果数
	 * @param OutPoints 边缘对结果点坐标
	 * @param tEdgeWidth 边缘对宽度
	 * @param OutputImage 输出的渲染图
	 * @return 1-OK, -1-NG, -2-参数异常, 0-异常
	 */
	int  RZ_CaliperTool(Mat InputImage, double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double iCapAngle, int nFilterSize, double dAmpThreshold,const char* ccEdgeMode, double EdgePairWidth, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1,int maxResultCount, vector<Point2f> &OutPoints, vector<double> &tEdgeWidth ,Mat &OutputImage);


	/**
	* @brief 直线边缘查找工具
	*
	* @param tpImage 输入图像 (Mat)
	* @param tpLineSt 卡尺起点 (Point)
	* @param tpLineEd 卡尺终点 (Point)
	* @param iCapLength 卡尺搜索长度
	* @param iCapWidth 卡尺搜索宽度
	* @param nCalipers 卡尺数量
	* @param nFilterSize 滤波尺寸 (默认为 2, 如果边缘较窄可以设置为 1，建议范围 [1，5])
	* @param dAmpThreshold 边缘筛选阈值 (0-255)
	* @param ccSelectMode 边缘选择 ("first", "max")
	* @param ccTransition 边缘提取模式 ("all", "positive", "negative")
	* @param vOutPoints 结果点坐标
	* @param outImg 输出的渲染图
	* @return 1-OK, -1-NG, 0-异常
	*/
	int   RZ_EdgeRakeLinePoint(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, double dAmpThreshold, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg);




	/**
  * @brief 圆边缘查找工具
  *
  * @param tpImage 输入图像 (Mat)
  * @param tpPoint 卡尺圆心起点 (Point)
  * @param iRadius 卡尺半径 (int)
  * @param iCapLength 卡尺索长度
  * @param iCapWidth 卡尺搜索宽度
  * @param nCalipers 卡尺数量
  * @param nFilterSize 滤波尺寸 (默认为 2, 如果边缘较窄可以设置为 1，建议范围 [1，5])
  * @param dAmpThreshold 边缘阈值 (0-255)
  * @param cSearchDirect 搜索方向 ("inner", "outer")
  * @param ccSelectMode 边缘选择 ("first", "max")
  * @param ccTransition 提取模式 ("all", "positive", "negative")
  * @param vOutPoints 结果点坐标
  * @param outImg 输出的渲染图
  * @return 1-OK, -1-NG, 0-异常
  */
	int   RZ_EdgeRakeCirclePoint(Mat tpImage, Point2f tpPoint, int iRadius, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, double dAmpThreshold, const char *cSearchDirect, const char * ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg);



	/**
 * @brief 直线拟合 输出一般式
 *
 * @param pstData 输入点集
 * @param minCnt 最少点数
 * @param maxIterCnt 最大迭代次数
 * @param consensusCntThreshold 一致性点个数阈值
 * @param maxErrorThreshod 最大拟合误差阈值
 * @param A 输出直线参数 A
 * @param B 输出直线参数 B
 * @param C 输出直线参数 C
 * @param modelMeanError 输出直线拟合平均误差值
 * @return 0-NG, 1-OK, -1-出错
 */
	int    RZ_FitLine(vector<Point2f> pstData, int minCnt, double maxIterCnt, int consensusCntThreshold, double maxErrorThreshod, double& A, double& B, double& C, double& modelMeanError);




	/**
	 * @brief 直线拟合 输出2个点
	 *
	 * @param vPoints 输入点集
	 * @param p1 显示点1
	 * @param p2 显示点2
	 * @param outP1 输出直线点1
	 * @param outP2 输出直线点2
	 * @return 0-NG, 1-OK, -1-出错
	 */
	int    RZ_FitLine(vector<Point2f>vPoints, Point2f p1, Point2f p2, Point2f &outP1, Point2f &outP2);



	/**
	 * @brief 圆拟合
	 *
	 * @param vPoints 输入点集
	 * @param fErr 拟合误差阈值
	 * @param centerPoint 输出圆心
	 * @param fR 输出半径
	 * @return 0-NG, 1-OK, -1-出错
	 */
	int    RZ_FitCircle(vector<Point2f> vPoints, cv::Point2f& centerPoint, float& fR, float fErr);



	/**
	 * @brief 圆拟合
	 *
	 * @param vPoints 输入点集
	 * @param centerPoint 输出圆心
	 * @param fR 输出半径
	 * @return 0-NG, 1-OK, -1-出错
	 */
	int    RZ_FitCircle(vector<Point2f> vPoints, cv::Point2f& centerPoint, float& fR);




	/**
	 * @brief 计算两直线交点
	 *
	 * @param Line1Start 输入直线1起点
	 * @param Line1End 输入直线1终点
	 * @param Line2Start 输入直线2起点
	 * @param Line2End 输入直线2终点
	 * @param crossPoint 输出交点
	 * @return 0-NG, 1-OK, -1-出错
	 */
	int    RZ_IntersectionLineLine(const Point2f Line1Start, const Point2f Line1End, const Point2f Line2Start, const Point2f Line2End, Point2f&crossPoint);



	/**
	 * @brief 创建平行直线
	 *
	 * @param p1 输入直线起点
	 * @param p2 输入直线终点
	 * @param distance 平移距离
	 * @param nDitection 平移方向 (0-x方向, 1-y方向)
	 * @param outP1 输出直线起点
	 * @param outP2 输出直线终点
	 * @return 0-NG, 1-OK, -1-出错
	 */
	int    RZ_GenParallelLine(Point2f p1, Point2f p2, float distance, int nDitection, Point2f &outP1, Point2f &outP2);



	/**
	  * @brief 点到直线距离
	  *
	  * @param pnt 输入点
	  * @param p1 直线起始点
	  * @param p2 直线终点
	  * @param Distance 输出距离值
	  * @return 0-NG, 1-OK, -1-出错
	  */
	int    RZ_DistancePointLine(Point2f pnt, Point2f p1, Point2f p2, float&Distance);




	/**
	   * @brief 求点在线上的投影
	   *
	   * @param pnt 输入点
	   * @param p1 直线起始点
	   * @param p2 直线终点
	   * @param outP 输出投影点
	   * @return 0-NG, 1-OK, -1-出错
	   */
	int   RZ_ProjectionPointLine(Point2f pnt, Point2f p1, Point2f p2, Point2f &outP);



	/**
	  * @brief 求两点间距离
	  *
	  * @param p1 点1
	  * @param p2 点2
	  * @param distance 输出两点间距离
	  * @return 0-NG, 1-OK, -1-出错
	  */
	int   RZ_DistancePointPoint(Point2f p1, Point2f p2, float &distance);


	/**
	  * @brief 求两条直线间距离
	  *
	  * @param Line1Start 直线1起始点
	  * @param Line1End 直线1终点
	  * @param Line2Start 直线2起点
	  * @param Line2End 直线2终点
	  * @param distance 输出两条直线间距离
	  * @return 0-NG, 1-OK, -1-出错
	  */
	int   RZ_DistanceLineLine(const Point2f Line1Start, const Point2f Line1End, const Point2f Line2Start, const Point2f Line2End, float &distance);


	/**
	 * @brief 求直线相对于水平方向的角度
	 *
	 * @param pointStart 直线起始点
	 * @param pointEnd 直线终点
	 * @param angle 计算得到的角度（弧度制）
	 * @return 0-NG, 1-OK, -1-出错
	 */
	int    RZ_AngleLineLX(Point2f pointStart, Point2f pointEnd, float &angle);



	/**
	 * @brief 求两条直线的夹角
	 *
	 * @param pointStart1 直线1起始点
	 * @param pointEnd1 直线1终点
	 * @param pointStart2 直线2起始点
	 * @param pointEnd2 直线2终点
	 * @param angle 计算得到的角度（弧度制）
	 * @return 0-NG, 1-OK, -1-出错
	 */
	int   RZ_AngleLineLine(Point2f pointStart1, Point2f pointEnd1, Point2f pointStart2, Point2f pointEnd2, float &angle);



	/**
	 * @brief 根据角度和点计算刚体变换
	 *
	 * @param point1 起始点
	 * @param angle1 起始角度（角度制）
	 * @param point2 结束点
	 * @param angle2 结束角度（角度制）
	 * @param matrix 输出的3x3变换矩阵
	 * @return 0-NG, 1-OK
	 */
	int    RZ_RigidAnglePoint(Point2f point1, float angle1, Point2f point2, float angle2, Mat& matrix);



	/**
	 * @brief 弧度转角度
	 *
	 * @param inRad 输入弧度
	 * @param outDeg 输出角度
	 * @return 0-NG, 1-OK
	 */
	int   RZ_RadToDeg(float inRad, float &outDeg);



	/**
	 * @brief 角度转弧度
	 *
	 * @param inDeg 输入角度
	 * @param outRad 输出弧度
	 * @return 0-NG, 1-OK
	 */
	int   RZ_DegToRad(float inDeg, float &outRad);



	/**
	 * @brief 判断点是否在多边形内
	 *
	 * @param pnt 输入待判断的点
	 * @param vPoints 多边形点集
	 * @return 0-不在, 1-在, -1-出错
	 */
	int   RZ_CheckPointInPologon(Point2f pnt, vector<Point2f>vPoints);



private:
	/**
 * @brief 获取大于阈值的投影峰值和位置
 *
 * @param iSize 投影图大小
 * @param projectMap 投影图数据
 * @param fAmpThreshold 峰值阈值
 * @param peakPos 输出的峰值位置
 */
	void  FindPeak(int iSize, float projectMap[], float fAmpThreshold, std::vector<int>& peakPos);
	/**
 * @brief 获取大于阈值的投影峰值和位置（极性过滤）
 *
 * @param peakPos 峰值位置
 * @param projectMap 投影图数据
 * @param ccTransition 极性模式
 * @param found 是否找到标志
 * @param dist 输出的距离
 */
	void  PolarityFiter(std::vector<int> peakPos, float projectMap[], const char *ccTransition, bool &found, std::vector<float>& dist);
	/**
 * @brief 直线2点式转一般式
 *
 * @param p1 直线起始点
 * @param p2 直线终点
 * @param A 输出直线参数A
 * @param B 输出直线参数B
 * @param C 输出直线参数C
 */
	void  LinePoint2ABC(Point2f p1, Point2f p2, float& A, float& B, float& C);

	/**
	 * @brief 直线一般式转2点式
	 *
	 * @param A 直线参数A
	 * @param B 直线参数B
	 * @param C 直线参数C
	 * @param p1 输出直线起始点
	 * @param p2 输出直线终点
	 */
	void  LineABC2Point(float A, float B, float C, Point2f&p1, Point2f& p2);
	/**
 * @brief 已知旋转矩形求四个角点的坐标
 *
 * @param iCapCenterX 旋转矩形中心X坐标
 * @param iCapCenterY 旋转矩形中心Y坐标
 * @param iCapLength 旋转矩形长度
 * @param iCapWidth 旋转矩形宽度
 * @param nCapAngle 旋转矩形角度
 * @param OutPoints 输出的四个角点坐标
 */
	void RotatedRect_to_Points(double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double nCapAngle, std::vector<Point2f>&OutPoints);

};