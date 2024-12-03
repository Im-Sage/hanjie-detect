#pragma once

#include<iostream>
#include <opencv2/opencv.hpp>
#include<opencv2/imgproc/imgproc.hpp>
#include<opencv2/highgui/highgui.hpp>
#include<opencv2/calib3d.hpp>
using namespace cv;
using namespace std;


/**
 * @class cvBlobTool
 * @brief 各种图像处理功能的工具类。
 */
class  _declspec(dllexport) cvBlobTool
{

public:
	/**
	 * @brief 构造函数。
	 */
	cvBlobTool();

	/**
	 * @brief 析构函数。
	 */
	~cvBlobTool();
	/**
	 * @struct Blob
	 * @brief 描述检测到的斑点信息的结构体。
	 */
	typedef struct
	{
		int Label = 0;                ///< 区域标记标签
		int ConnectivityLabel = 0;    ///< 斑点1或者孔0
		std::vector<cv::Point> mPoints; ///< 区域点集
		double Area = 0;              ///< 区域面积
		double perimeter = 0;         ///< 周长

		cv::Point Centroid;           ///< 质心
		cv::Point2f rectOrigin;       ///< 区域最小矩形的原点坐标
		int rectWidth = 0;            ///< 区域最小矩形的宽
		int rectHeight = 0;           ///< 区域最小矩形的高

		cv::Point2f RotCenter;        ///< 旋转矩形的中心坐标
		float RotWidth = 0;           ///< 旋转矩形的宽
		float RotHeight = 0;          ///< 旋转矩形的高
		float angle = 0;              ///< 旋转矩形的角度
		cv::Point2f RotPoints[4];     ///< 四个顶点坐标

		double circularity = 0;       ///< 近圆度

		cv::Point2f circleCenter;      ///< 最小外接圆圆心
		float radius = 0;              ///< 最小外接圆半径

	}Blob;
	/**
	* @struct sort_st
	* @brief 用于按索引和值进行排序的结构体。
	*/
	typedef struct
	{
		int index;
		float value;
	}sort_st;


public:

	/**
	* @brief 拟合直线。
	* @param Inpoints 输入的点集。
	* @param p1 输出直线的第一个点。
	* @param p2 输出直线的第二个点。
	* @param tau 拟合容差。
	* @param N 最大迭代次数。
	* @param outp1 输出的拟合直线的第一个点。
	* @param outp2 输出的拟合直线的第二个点。
	* @return 状态码。
	*/
	int cvFitLineTool(const vector<Point2f>Inpoints, Point2f p1, Point2f p2, double tau, int N, Point2f& outp1, Point2f& outp2);



	/**
  * @brief 处理图像中的斑点。
  * @param InputImage 输入图像。
  * @param MaskImage 掩膜图像。
  * @param threshold Blob检测的阈值。
  * @param Polarity Blob极性（"DarkBlobs" 表示白底黑点；"LightBlobs" 表示黑底白点）。
  * @param minArea 最小Blob面积。
  * @param OutBlobs 输出Blob的集合。
  * @param outImage 输出的二值化图像。
  * @param renderImage 输出的渲染图像。
  * @param toolModel 工具模式：1 表示调试模式（输出渲染图像），0 表示运行模式（不输出渲染图像）。
  * @return 状态码：1 表示成功，-1 表示失败，-2 表示参数异常。
  */
	int _BlobTool(cv::Mat InputImage,const cv::Mat MaskImage, int threshold, const char* Polarity, double minArea, std::vector<Blob> &OutBlobs, cv::Mat &outImage, cv::Mat &renderImage, int toolModel);

	/**
* @brief 动态阈值分割。
* @param OrigImage 输入原始图像。
* @param ThresholdImage 阈值图像（通常经过滤波或平滑处理）。
* @param MaskImage 掩膜图像。
* @param Region 输出分割后的区域。
* @param offset 动态阈值的偏移量。
* @param LightDark 动态分割的模式。
* @param renderImage 输出渲染图像。
* @param filternums 区域滤波像素数量。
* @param toolModel 工具模式：1 表示调试模式（输出渲染图像），0 表示运行模式（不输出渲染图像）。
* @return 状态码。
*/
	int _dyn_threshold(cv::Mat OrigImage, cv::Mat ThresholdImage, cv::Mat MaskImage, const char* LightDark, int offset, std::vector<Blob> &Region, cv::Mat &renderImage, int filternums,int toolModel);


	/**
	 * @brief 仿射变换工具。
	 * @param InputImage 输入图像。
	 * @param OutImage 输出图像。
	 * @param CenterX 旋转矩形的中心 X 坐标。
	 * @param CenterY 旋转矩形的中心 Y 坐标。
	 * @param Length 旋转矩形的长度。
	 * @param Height 旋转矩形的高度。
	 * @param Angle 旋转角度。
	 * @param SamplingMode 采样模式。
	 * @return 状态码。
	 */
	int AffineTransformTool1(Mat InputImage, OutputArray OutImage, double CenterX, double CenterY, double Length, double Height, double Angle, int SamplingMode);

	int AffineTransformTool3(Mat InputImage, OutputArray OutImage, double CenterX, double CenterY, double Length, double Height, double Angle, int SamplingMode);
	
/**
 * @brief 卡尺工具，用于边缘检测。
 * @param InputImage 输入图像。
 * @param iCapCenterX 卡尺的中心 X 坐标。
 * @param iCapCenterY 卡尺的中心 Y 坐标。
 * @param iCapLength 卡尺的搜索长度。
 * @param iCapWidth 卡尺的搜索宽度。
 * @param iCapAngle 卡尺的搜索角度。
 * @param nFilterSize 滤波尺寸（默认值为 2，范围 [1, 5]）。
 * @param dAmpThreshold 边缘筛选的阈值（范围 0-255）。
 * @param ccEdgeMode 边缘模式（"Single" 表示单个边缘，"Pair" 表示边缘对）。
 * @param EdgePairWidth 边缘对宽度（仅在边缘对模式下有效）。
 * @param ccSelectMode 边缘选择模式（"first" 表示第一个边缘，"max" 表示最大边缘）。
 * @param ccTransition0 边缘提取模式（"all"、"positive"、"negative"）。
 * @param ccTransition1 边缘对提取模式（"all"、"positive"、"negative"）。
 * @param maxResultCount 最大结果数量。
 * @param OutPoints 输出的边缘点坐标。
 * @param tEdgeWidth 输出的边缘对宽度。
 * @param OutputImage 输出的渲染图像。
 * @param toolMode 工具模式：1 表示调试模式（输出渲染图像），0 表示运行模式（不输出渲染图像）。
 * @return 状态码：1 表示成功，-1 表示失败，-2 表示参数异常，0 表示异常。
 */
	int cvCaliperTool(Mat InputImage, double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double iCapAngle, int nFilterSize, double dAmpThreshold, const char* ccEdgeMode, double EdgePairWidth, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, int maxResultCount, vector<Point2f> &OutPoints, vector<double> &tEdgeWidth, Mat &OutputImage, int toolMode);
	//////
	int cvCaliperToolcontrast(Mat InputImage, const char* Polarity, Point start, Point end, double dAmpThreshold, Point2f &OutPoints, Mat &OutputImage);

	/**
	 * @brief 直线边缘检测工具。
	 * @param tpImage 输入图像。
	 * @param tpLineSt 直线起点坐标。
	 * @param tpLineEd 直线终点坐标。
	 * @param iCapLength 卡尺搜索长度。
	 * @param iCapWidth 卡尺搜索宽度。
	 * @param nCalipers 卡尺数量。
	 * @param nFilterSize 滤波尺寸（建议范围 [1, 5]）。
	 * @param dAmpThreshold 边缘筛选的阈值（范围 0-255）。
	 * @param cSearchDirect 搜索方向（"inner" 表示内侧搜索，"outer" 表示外侧搜索）。
	 * @param ccSelectMode 边缘选择模式（"first" 表示第一个边缘，"max" 表示最大边缘）。
	 * @param ccTransition 边缘提取模式（"all"、"positive"、"negative"）。
	 * @param vOutPoints 输出的边缘点坐标。
	 * @param outImg 输出渲染图像。
	 * @param toolMode 工具模式：1 表示调试模式（输出渲染图像），0 表示运行模式（不输出渲染图像）。
	 * @return 状态码：1 表示成功，-1 表示失败，0 表示异常。
	 */
	int  cvFindLineTool(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg, int toolMode);

	int cvFindLineEdgePairTool(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, vector<Point2f>&vOutPoints0, vector<Point2f>&vOutPoints1, vector<double>&vOutEdgePairWidth, Mat&outImg, int toolMode);


	/**
	 * @brief 使用卡尺工具进行圆形边缘查找。
	 * @param tpImage 输入图像 (Mat)。
	 * @param CircleCenter 圆心坐标 (Point2f)。
	 * @param cRadius 圆的半径 (double)。
	 * @param angleStart 起始角度 (double)，范围为 -180 至 180。
	 * @param angleSpan 角度范围 (double)，顺时针为正，逆时针为负。
	 * @param iCapLength 卡尺搜索长度。
	 * @param iCapWidth 卡尺搜索宽度。
	 * @param nCalipers 卡尺数量。
	 * @param nFilterSize 滤波尺寸，默认值为 2，建议范围为 [1, 5]。
	 * @param dAmpThreshold 边缘筛选阈值，范围为 0 至 255。
	 * @param cSearchDirect 搜索方向 ("inner" 表示内侧，"outer" 表示外侧)。
	 * @param ccSelectMode 边缘选择模式 ("first" 表示第一个边缘，"max" 表示最大边缘)。
	 * @param ccTransition 边缘提取模式 ("all" 表示所有边缘，"positive" 表示正边缘，"negative" 表示负边缘)。
	 * @param vOutPoints 输出的边缘点集合。
	 * @param outImg 输出渲染图像。
	 * @param toolMode 工具模式，1 表示调试模式（输出渲染图像），0 表示运行模式（不输出渲染图像）。
	 * @return 返回值：1 表示成功，-1 表示失败，0 表示异常。
	 */
	int cvFindCircleTool(Mat tpImage, Point2f CircleCenter, double cRadius, double angleStart, double angleSpan, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg, int toolMode);
	/**
 * @brief 使用卡尺工具检测圆形边缘对。
 * @param tpImage 输入图像 (Mat)。
 * @param CircleCenter 圆心坐标 (Point2f)。
 * @param cRadius 圆的半径 (double)。
 * @param angleStart 起始角度 (double)，范围为 -180 至 180。
 * @param angleSpan 角度范围 (double)，顺时针为正，逆时针为负。
 * @param iCapLength 卡尺搜索长度。
 * @param iCapWidth 卡尺搜索宽度。
 * @param nCalipers 卡尺数量。
 * @param nFilterSize 滤波尺寸，默认值为 2，建议范围为 [1, 5]。
 * @param dAmpThreshold 边缘筛选阈值，范围为 0 至 255。
 * @param cSearchDirect 搜索方向 ("inner" 表示内侧，"outer" 表示外侧)。
 * @param ccSelectMode 边缘选择模式 ("first" 表示第一个边缘，"max" 表示最大边缘)。
 * @param ccTransition0 第一个边缘对的提取模式 ("all", "positive", "negative")。
 * @param ccTransition1 第二个边缘对的提取模式 ("all", "positive", "negative")。
 * @param vOutPoints0 输出的第一个边缘点集合。
 * @param vOutPoints1 输出的第二个边缘点集合。
 * @param vOutEdgePairWidth 输出的边缘对宽度集合。
 * @param outImg 输出渲染图像。
 * @param toolMode 工具模式，1 表示调试模式（输出渲染图像），0 表示运行模式（不输出渲染图像）。
 * @return 返回值：1 表示成功，-1 表示失败，0 表示异常。
 */
	int cvFindCircleEdgePairTool(Mat tpImage, Point2f CircleCenter, double cRadius, double angleStart, double angleSpan, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, float dAmpThreshold, const char *cSearchDirect, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, vector<Point2f>&vOutPoints0, vector<Point2f>&vOutPoints1, vector<double>&vOutEdgePairWidth, Mat&outImg, int toolMode);


	/**
	 * @enum ExtractionType
	 * @brief 明暗抽取模式。
	 */
	enum ExtractionType {
		Extraction_LIGHT,   ///< 明区域。
		Extraction_DARK,    ///< 暗区域。
		Extraction_ALL,     ///< 明暗区域。
		Extraction_ALONE    ///< 明暗区域单独处理。
	};

	/**
	 * @enum CorrectionMethod
	 * @brief 阴影补正方法。
	 */
	enum CorrectionMethod {
		Correction_MEANVALUE, ///< 平均值补正。
		Correction_MEDIAN,    ///< 中间值补正。
		Correction_SHADOW     ///< 阴影补正。
	};

 /**
  * @brief 实时浓淡补正。
  * @param tpImage 输入图像 (Mat)，8 位。
  * @param method 补正方法，包括平均值补正、中间值补正、阴影补正。
  * @param ExtractSize 抽取大小，最小为 3，依次递增。
  * @param ExtractDirection 抽取方向 ("X", "Y", "XY")。
  * @param DefectPolarity 缺陷极性 ("BrightMark" 表示亮痕，"DarkMark" 表示暗痕)。
  * @param type 明暗抽取模式。
  * @param Gain 增益值，范围为 1 至 10，参考值为 2。
  * @param NoiseCut 去除干扰值，范围为 0 至 255，参考值为 16。
  * @param outImg 输出图像。
  * @return 返回值：1 表示成功，-1 表示失败，0 表示异常。
  */
	int cvRealTimeShadeCorrection(cv::Mat tpImage, CorrectionMethod method, int ExtractSize, const char *ExtractDirection, const char *DefectPolarity, ExtractionType type, double Gain, int NoiseCut, cv::Mat&outImg);



	/**
 * @brief 使用最小二乘法拟合圆。
 * @param contours 输入的点集 (vector<Point2f>)。
 * @param Num 点的数量。
 * @param centerX 拟合圆的圆心 X 坐标。
 * @param centerY 拟合圆的圆心 Y 坐标。
 * @param R 拟合圆的半径。
 * @return 返回值：1 表示成功，-1 表示失败。
 */
	int FittingCircle(vector<Point2f> contours, int Num, float &centerX, float &centerY, float &R);
	int FittingCircle(vector<Point> contours, int Num, float &centerX, float &centerY, float &R);

	int FitCircle(vector<cv::Point2f> contours, float &centerX, float &centerY, float &R);
	int FitCircle(vector<cv::Point> contours, float &centerX, float &centerY, float &R);

/**
 * @brief 使用最小二乘法拟合直线。
 * @param points 输入的点集合 (vector<Point2f>)。
 * @param ip1 输入的直线起点。
 * @param ip2 输入的直线终点。
 * @param p1 输出的拟合直线起点。
 * @param p2 输出的拟合直线终点。
 * @return 返回值：1 表示成功，-1 表示失败。
 */
	int FittingLine(vector<Point2f>points, Point2f ip1, Point2f ip2, Point2f &p1, Point2f &p2);
	int FittingLineABC(vector<Point2f>points, Point2f ip1, Point2f ip2, Point2f &p1, Point2f &p2);

	/**
 * @brief 获取点到直线的垂足。
 * @param inPoint 输入的点。
 * @param Points 输入的直线点集合。
 * @return 返回垂足的坐标。
 */
	cv::Point2f getFootOfPerpendicular(cv::Point inPoint, vector<Point2f> Points);
	cv::Point2f getFootOfPerpendicular(cv::Point2f inPoint, float a, float b, float c);
	int cvProjectionPointLine(cv::Point2f pnt, cv::Point2f p1, cv::Point2f p2, cv::Point2f & outP);

  /**
  * @brief 获取旋转矩形的四角点坐标。
  * @param rect 输入的旋转矩形。
  * @param vetPoints 输出的四角点数组。
  */
	void get_rotate_points(cv::RotatedRect rect, cv::Point2f vetPoints[4]);
	//已知旋转矩形中心，长，宽，角度，求4角点坐标
	void get_rotate_4poinrs(cv::RotatedRect rect, cv::Point2f vetPoints[4]);
	//已知4角点坐标，求旋转矩形中心，长，宽，角度
	void get_rotate_center(cv::Point2f vetPoints[4], cv::RotatedRect &rect);

	//获取线的角度 type = 1 返回弧度；type = 0返回角度；
	double get_LineAngle(cv::Point2f pt1, cv::Point2f pt2, int type);

	/**
	* @brief 获取两点之间的距离。
	* @param point1 输入的第一个点。
	* @param point2 输入的第二个点。
	* @return 返回两点之间的距离。
	*/
	double get_ppDistance(Point2f point1, Point2f point2);

	//获取亚像素
	float subPixelValue(cv::Mat &img, float x, float y);

	/**
	 * @brief 绘制斑点的渲染图。
	 * @param colorImage 输入的彩色图像。
	 * @param blobs 输入的斑点集合。
	 * @param scalar 绘制的颜色。
	 * @param Offset 偏移量。
	 */
	void cvDrawXLD(cv::Mat colorImage, std::vector<cvBlobTool::Blob> blobs, cv::Scalar scalar, cv::Point Offset);

	/**
 * @brief 填充孔洞。
 * @param InputImage 输入图像。
 * @param OutputImage 输出的填充图像。
 */
	void cvfill_up(const cv::Mat InputImage, cv::Mat &OutputImage);

	/**
	 * @brief 弧度转角度。
	 * @param inRad 输入的弧度值。
	 * @param outDeg 输出的角度值。
	 * @return 返回值：1 表示成功。
	 */
	int cvRadToDeg(float inRad, float & outDeg);
	/**
	* @brief 角度转弧度。
	* @param inDeg 输入的角度值。
	* @param outRad 输出的弧度值。
	* @return 返回值：1 表示成功。
	*/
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