
#include<iostream>
#include<string>
#include<math.h>
#include <random>
#include "EdgeRake.h"

using namespace cv;
using namespace std;
EdgeRake::EdgeRake()
{

}

EdgeRake::~EdgeRake()
{

}

void EdgeRake::FindPeak(int iSize, float projectMap[], float fAmpThreshold, std::vector<int>& peakPos)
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
void EdgeRake::LinePoint2ABC(Point2f p1, Point2f p2, float & A, float & B, float & C)
{
	A = p2.y - p1.y;
	B = p1.x - p2.x;
	C = p2.x*p1.y - p1.x*p2.y;
}
void EdgeRake::LineABC2Point(float A, float B, float C, Point2f & p1, Point2f & p2)
{

}
void EdgeRake::RotatedRect_to_Points(double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double iCapAngle, std::vector<Point2f>&OutPoints)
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

void EdgeRake::PolarityFiter(std::vector<int> peeks, float projectMap[], const char *ccTransition, bool &found, std::vector<float>& dist)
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


int EdgeRake::RZ_CaliperTool(Mat InputImage, double iCapCenterX, double iCapCenterY, double iCapLength, double iCapWidth, double iCapAngle, int nFilterSize, double dAmpThreshold, const char* ccEdgeMode, double EdgePairWidth, const char* ccSelectMode, const char *ccTransition0, const char *ccTransition1, int maxResultCount, vector<Point2f> &OutPoints, vector<double> &tEdgeWidth, Mat &OutputImage)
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

		//显示用
		cv::Mat imgShow = InputImage.clone();
		cv::cvtColor(imgShow, imgShow, cv::COLOR_GRAY2BGR);

		//cvFloor() : 向下取整，即返回不大于参数的最大整数值；
		//cvCeil() : 向上取整，即返回不小于参数的最小整数值；
		//cvRound() : 四舍五入，即返回跟参数最接近的整数值。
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

		//	cv::Mat nomal = filteredMap;
		//cv:normalize(nomal, filteredMap, 255, -255, NORM_L1);//幅值归一化；

		//投影峰值查找
		std::vector<int> peeks;
		FindPeak(colNumber, pFilteredMap, (float)dAmpThreshold, peeks);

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
						std::vector <EdgeRake::sort_st> sort_array(dist0.size());
						for (int i = 0; i < dist0.size(); ++i)
						{
							int index = dist0[i];
							sort_array[i].index = index;
							sort_array[i].value = abs(pFilteredMap[index]);
						}
						sort(sort_array.begin(), sort_array.end(), [](EdgeRake::sort_st a, EdgeRake::sort_st b) {return a.value > b.value; });
						std::vector <EdgeRake::sort_st> sort_Index(maxResultCount);
						for (int i = 0; i < maxResultCount; i++)
							sort_Index[i] = sort_array[i];
						sort(sort_Index.begin(), sort_Index.end(), [](EdgeRake::sort_st a, EdgeRake::sort_st b) {return a.index < b.index; });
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
							std::vector <EdgeRake::sort_st> sort_array;
							for (int i = 0; i < Pos.size(); i = i + 2)
							{
								EdgeRake::sort_st sort_Pos;
								float sub = Pos[i + 1] - Pos[i];
								sort_Pos.value = abs(sub - EdgePairWidth);
								sort_Pos.index = i;
								sort_array.push_back(sort_Pos);
							}							
							std::sort(sort_array.begin(), sort_array.end(), [](EdgeRake::sort_st a, EdgeRake::sort_st b) {return a.value < b.value; });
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
				for (int i = 0; i < outdist.size(); i++)
				{
					int l, m, r; float a, b, c, u;
					m = (int)outdist[i];
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= rowNumber ? m : m + 1;

					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = outdist[i] + u + ROI.x;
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

		//存在满足幅度值的边缘
		/*
		if (!peeks.empty() && peeks.size() >= 2)
		{
			//边缘0
			std::vector<float> dist0;
			bool found0 = false;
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
						//if (strcmp("max", ccSelectMode) == 0)//用最大值
						//{
						//	continue;
						//}
						//else if (strcmp("first", ccSelectMode) == 0)//用第一个
						//{
						//	break;
						//}
						//else//TODO:Last
						//{
						//	return -1;//参数错误
						//}

						dist0.push_back((float)maxPos);
					}
				}
			}
			else if (strcmp("positive", ccTransition0) == 0) //正极性
			{
				float maxDist = 0;
				int maxPos = 0;
				for (auto&peek : peeks)
				{
					if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
					{
						//maxDist = abs(pFilteredMap[peek]);
						maxPos = peek;
						found0 = true;
						//if (strcmp("max", ccSelectMode) == 0)//用最大值
						//{
						//	continue;
						//}
						//else if (strcmp("first", ccSelectMode) == 0)//用第一个
						//{
						//	break;
						//}
						//else//TODO:Last
						//{
						//	return -1;//参数错误
						//}
						dist0.push_back((float)maxPos);
					}

				}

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
						//maxDist = pFilteredMap[peek];
						maxPos = peek;
						found0 = true;
						//if (strcmp("max", ccSelectMode) == 0)//用最大值
						//{
						//	continue;
						//}
						//else if (strcmp("first", ccSelectMode) == 0)//用第一个
						//{
						//	break;
						//}
						//else//TODO:Last
						//{
						//	//return -1;//参数错误
						//}
						dist0.push_back((float)maxPos);
					}

				}

			}
			else
			{
				return -1;//参数错误
			}

			//边缘1
			std::vector<float> dist1;
			bool found1 = false;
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
						//if (strcmp("max", ccSelectMode) == 0)//用最大值
						//{
						//	continue;
						//}
						//else if (strcmp("first", ccSelectMode) == 0)//用第一个
						//{
						//	break;
						//}
						//else//TODO:Last
						//{
						//	return -1;//参数错误
						//}
						dist1.push_back((float)maxPos);
					}

				}
			}
			else if (strcmp("positive", ccTransition1) == 0) //正极性
			{
				float maxDist = 0;
				int maxPos = 0;
				for (auto&peek : peeks)
				{
					if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
					{
						//maxDist = abs(pFilteredMap[peek]);
						maxPos = peek;
						found1 = true;
						//if (strcmp("max", ccSelectMode) == 0)//用最大值
						//{
						//	continue;
						//}
						//else if (strcmp("first", ccSelectMode) == 0)//用第一个
						//{
						//	break;
						//}
						//else//TODO:Last
						//{
						//	return -1;//参数错误
						//}
						dist1.push_back((float)maxPos);
					}

				}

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
						//maxDist = pFilteredMap[peek];
						maxPos = peek;
						found1 = true;
						//if (strcmp("max", ccSelectMode) == 0)//用最大值
						//{
						//	continue;
						//}
						//else if (strcmp("first", ccSelectMode) == 0)//用第一个
						//{
						//	break;
						//}
						//else//TODO:Last
						//{
						//	//return -1;//参数错误
						//}
						dist1.push_back((float)maxPos);
					}

				}

			}
			else
			{
				return -1;//参数错误
			}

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
			}
			else
			{
				return -1;
			}

			//阈值限制,计算亚像素坐标
			if (Pos.size() > 0)
			{
				for (int i = 0; i < Pos.size(); i++)
				{
					int l, m, r; float a, b, c, u;
					m = (int)Pos[i];
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= rowNumber ? m : m + 1;

					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = Pos[i] + u + ROI.x;
					dstY = rowNumber / 2 + ROI.y;
					//circle(outputImage, Point(dstX, dstY), 1, Scalar(150), -1);

					cv::Point2f outpoint;
					cv::Mat _matric = getRotationMatrix2D(RotCenter, -iCapAngle, 1.0);
					outpoint.x = (_matric.ptr<double>(0)[0] * dstX + dstY * _matric.ptr<double>(0)[1] + _matric.ptr<double>(0)[2]) + ROI0.x;
					outpoint.y = (_matric.ptr<double>(1)[0] * dstX + dstY * _matric.ptr<double>(1)[1] + _matric.ptr<double>(1)[2]) + ROI0.y;
					OutPoints.push_back(outpoint);
				}
			}
		}

		*/

		//画卡尺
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
		std::vector<double>cWidths;
		if (OutPoints.size() > 0)
		{
			for (size_t i = 0; i < OutPoints.size(); i++)
			{
				circle(imgShow, OutPoints[i], 2, cv::Scalar(0, 0, 255), -1);
				if (strcmp("Pair", ccEdgeMode) == 0)
				{
					circle(imgShow, OutPoints[i + 1], 2, cv::Scalar(255, 0, 255), -1);
					double distance = sqrtf(powf((OutPoints[i].x - OutPoints[i + 1].x), 2) + powf((OutPoints[i].y - OutPoints[i + 1].y), 2));
					putText(imgShow, to_string(distance), (OutPoints[i] + OutPoints[i + 1]) / 2, FONT_HERSHEY_COMPLEX, 2, Scalar(255, 255, 0));
					cWidths.push_back(distance);

					i++;
				}
			}
		}
		tEdgeWidth = cWidths;
		OutputImage = imgShow.clone();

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

int EdgeRake::RZ_EdgeRakeLinePoint(Mat tpImage, Point2f tpLineSt, Point2f tpLineEd, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, double dAmpThreshold, const char* ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg)
{
	try
	{
		cv::Mat image = tpImage.clone();
		cv::Mat imgShow = tpImage.clone();
		if (image.empty())
		{
			return -1;
		}
		//灰度图
		int incn = image.channels();
		if (incn > 3)
		{
			cv::cvtColor(image, image, cv::COLOR_BGRA2GRAY);
		}
		else if (incn == 3)
		{
			cv::cvtColor(image, image, cv::COLOR_BGR2GRAY);
		}
		const int nWidth = image.cols;
		const int nHeight = image.rows;
		//显示用
		cv::cvtColor(image, imgShow, cv::COLOR_GRAY2BGR);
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
		//主轴倾角
		double k = atan2(tpLineEd.y - tpLineSt.y, tpLineEd.x - tpLineSt.x);
		//参数限制
		iCapWidth = iCapWidth <= 0 ? iCapWidth = 0 : iCapWidth - 1;
		iCapLength = iCapLength <= 0 ? 5 : iCapLength;
		nCalipers = nCalipers <= 0 ? 3 : nCalipers;
		//直线上的坐标
		float L = (float)cv::norm(cv::Point2d(tpLineSt.x, tpLineSt.y) - cv::Point2d(tpLineEd.x, tpLineEd.y));
		//步长
		float plusStep = (L - (float)nCalipers*(float)iCapWidth) / ((float)nCalipers + 1.0f);
		//绘制profileLine
		cv::arrowedLine(imgShow, cv::Point(cvRound(tpLineSt.x), cvRound(tpLineSt.y)), cv::Point(cvRound(tpLineEd.x), cvRound(tpLineEd.y)), cv::Scalar(255, 153, 0), 1);
		//默认过滤一半像素
		float *filterK = new float[2 * nFilterSize + 1]();
		//定义滤波核
		for (int n = 0; n < nFilterSize; n++)
		{
			filterK[n] = 1;
			filterK[2 * nFilterSize - n] = -1;
		}
		cv::Mat whalf(cv::Size(2 * nFilterSize + 1, 1), CV_32FC1, filterK);
		//线采样,采用双三次插值
		cv::Size szMap(2 * iCapLength + 1, iCapWidth + 1);
		//结果
		std::vector<Point2f> *tpResults = new std::vector<Point2f>();
		for (int n = 1; n <= nCalipers; n++)
		{
			float *pMag = new float[szMap.width*szMap.height * sizeof(float_t)];
			for (int m = 0; m <= iCapWidth; m++)
			{
				float plusX, plusY;
				plusX = ((float)n*(plusStep + (float)iCapWidth) - (float)iCapWidth + m) * (float)cos(k);
				plusY = ((float)n*(plusStep + (float)iCapWidth) - (float)iCapWidth + m) * (float)sin(k);
				cv::Point2f pLine((float)tpLineSt.x + plusX, (float)tpLineSt.y + plusY);
				for (int iR = -iCapLength; iR <= iCapLength; iR++)
				{
					//待插值坐标
					float _plusX, _plusY;
					_plusX = (float)iR*(float)cos(k + 3 * CV_PI / 2.0) + pLine.x;
					_plusY = (float)iR*(float)sin(k + 3 * CV_PI / 2.0) + pLine.y;
					//防止越界
					if (_plusX < 1 || _plusX >= nWidth - 2 || _plusY < 1 || _plusY >= nHeight - 2)
					{
						pMag[(iCapLength + iR) + m * szMap.width] = -1;
						continue;
					}
					//#ifdef _DEBUG
									//drawPoint("", cv::Point2f(_plusX, _plusY), cv::Scalar(36, 127, 255), 1);
									//画像素
					float bb = (float)cos(k)*0.5f;
					float aa = (float)sin(k)*0.5f;
					cv::Point2f pt(_plusX, _plusY);
					cv::Point2f pts[4];
					pts[0].x = (float)(pt.x - aa - bb);
					pts[0].y = (float)(pt.y + bb - aa);
					pts[1].x = (float)(pt.x + aa - bb);
					pts[1].y = (float)(pt.y - bb - aa);
					pts[2].x = (float)(2 * pt.x - pts[0].x);
					pts[2].y = (float)(2 * pt.y - pts[0].y);
					pts[3].x = (float)(2 * pt.x - pts[1].x);
					pts[3].y = (float)(2 * pt.y - pts[1].y);
					for (int j = 0; j < 4; j++)
					{
						//drawLine("", pts[j], pts[(j + 1) % 4], cv::Scalar(255, 153, 0));
					}
					//#endif
									//整数部分
					int x = cvRound(_plusX);
					int y = cvRound(_plusY);
					//小数部分
					float u = abs(_plusX - ((float)x + 0.5f));
					float v = abs(_plusY - ((float)y - 1.0f + 0.5f));
					float gv = (1.0f - v)*(image.ptr<uint8_t>(y - 1)[x] * (1.0f - u) + image.ptr<uint8_t>(y - 1)[x - 1] * u) + v * (image.ptr<uint8_t>(y)[x] * (1.0f - u) + image.ptr<uint8_t>(y)[x - 1] * u);
					//填入灰度值
					pMag[(iCapLength + iR) + m * szMap.width] = gv;
				}
			}
			//采样位置
			cv::Point2f midLine((float)tpLineSt.x + ((float)n*(plusStep + (float)iCapWidth) - (float)iCapWidth + (float)iCapWidth / 2.0f) * (float)cos(k), (float)tpLineSt.y + ((float)n*(plusStep + (float)iCapWidth) - (float)iCapWidth + (float)iCapWidth / 2.0f) * (float)sin(k));
			//各位置采样路径
			cv::Point2f midLineStart, midLineEnd;
			midLineStart = cv::Point2f(-iCapLength * (float)cos(k + 3 * CV_PI / 2.0) + midLine.x, -iCapLength * (float)sin(k + 3 * CV_PI / 2.0) + midLine.y);
			midLineEnd = cv::Point2f(iCapLength*(float)cos(k + 3 * CV_PI / 2) + midLine.x, iCapLength*(float)sin(k + 3 * CV_PI / 2.0) + midLine.y);
			//采样图像
			cv::Mat interMap(szMap, CV_32FC1, pMag);
			cv::Mat projectedMap;
			cv::reduce(interMap, projectedMap, 0, cv::REDUCE_AVG, CV_32F);//二维数组转为向量（0-一行，1-一列，取所有向量平均值）
			//差分过滤(TODO:加高斯滤波)
			float *pFilteredMap = new float[szMap.width * sizeof(float_t)];
			cv::Mat filteredMap(cv::Size(szMap.width, 1), CV_32FC1, pFilteredMap);
			cv::sepFilter2D(projectedMap, filteredMap, CV_32F, whalf, cv::Mat::ones(1, 1, CV_32F));
			Mat nomal = filteredMap;
		cv:normalize(nomal, filteredMap, 255, -255, NORM_L1);//幅值归一化；
		//投影峰值查找
			std::vector<int> peeks;
			FindPeak(szMap.width, pFilteredMap, (float)dAmpThreshold, peeks);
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
					r = m + 1 >= szMap.width ? m : m + 1;

					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);
					//定位结果
					float dstX, dstY;
					dstX = midLineStart.x + (dist + u)*(float)cos(k + 3 * CV_PI / 2.0);
					dstY = midLineStart.y + (dist + u)*(float)sin(k + 3 * CV_PI / 2.0);
					Point2f tpResult;
					tpResult.x = dstX; tpResult.y = dstY;
					tpResults->push_back(tpResult);
				}
			}
			//#ifdef _DEBUG
			cv::arrowedLine(imgShow, midLineStart, midLineEnd, cv::Scalar(0, 255, 0), 1);
			//画卡尺
			float bb = (float)cos(k)*0.5f;
			float aa = (float)sin(k)*0.5f;
			cv::Point2f pt(midLine.x, midLine.y);
			cv::Point2f pts[4];
			pts[0].x = (float)(pt.x - aa * szMap.width - bb * szMap.height);
			pts[0].y = (float)(pt.y + bb * szMap.width - aa * szMap.height);
			pts[1].x = (float)(pt.x + aa * szMap.width - bb * szMap.height);
			pts[1].y = (float)(pt.y - bb * szMap.width - aa * szMap.height);
			pts[2].x = (float)(2 * pt.x - pts[0].x);
			pts[2].y = (float)(2 * pt.y - pts[0].y);
			pts[3].x = (float)(2 * pt.x - pts[1].x);
			pts[3].y = (float)(2 * pt.y - pts[1].y);
			for (int j = 0; j < 4; j++)
			{
				//drawLine("", pts[j], pts[(j + 1) % 4], cv::Scalar(255, 153, 0), 2);
				cv::line(imgShow, pts[j], pts[(j + 1) % 4], cv::Scalar(255, 153, 1));
			}
			//#endif
					//释放资源
			delete[] pMag;
			pMag = NULL;
		}
		//释放资源(Tips:当存在越界时候在用free释放时会报错)
		delete[] filterK;
		filterK = NULL;
		//输出结果
		for (int i = 0; i < tpResults->size(); i++)
		{
			vOutPoints.push_back(Point2f((*tpResults)[i].x, (*tpResults)[i].y));
			cv::circle(imgShow, Point2f((*tpResults)[i].x, (*tpResults)[i].y), 1, cv::Scalar(0, 0, 255));
		}
		outImg = imgShow.clone();
		if (vOutPoints.size() > 2)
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
		return 0;
	}
}

int EdgeRake::RZ_EdgeRakeCirclePoint(Mat tpImage, Point2f tpPoint, int iRadius, int iCapLength, int iCapWidth, int nCalipers, int nFilterSize, double dAmpThreshold, const char *cSearchDirect, const char * ccSelectMode, const char *ccTransition, vector<Point2f>&vOutPoints, Mat&outImg)
{
	try
	{
		cv::Mat image = tpImage.clone();//待处理的图像
		cv::Mat imgShow = tpImage.clone();//用于绘制与显示
		if (image.empty())
		{
			return -1;
		}
		//转为灰度图处理
		int incn = image.channels();
		if (incn > 3)
		{
			cv::cvtColor(image, image, cv::COLOR_BGRA2GRAY);
		}
		else if (incn == 3)
		{
			cv::cvtColor(image, image, cv::COLOR_BGR2GRAY);
		}
		//显示用
		cv::cvtColor(image, imgShow, cv::COLOR_GRAY2BGR);
		const int nWidth = image.cols;
		const int nHeight = image.rows;
		//判断圆心越界
		if (tpPoint.x < 0 || tpPoint.y < 0 || tpPoint.x>nWidth || tpPoint.y>nHeight)
		{
			return -1;
		}
		//绘制profileLine
		cv::circle(imgShow, cv::Point(cvRound(tpPoint.x), cvRound(tpPoint.y)), iRadius, cv::Scalar(), 1);
		//判断极性
		//默认过滤一半像素
		float *filterK = new float[2 * nFilterSize + 1]();
		for (int n = 0; n < nFilterSize; n++)
		{
			filterK[n] = 1;
			filterK[2 * nFilterSize - n] = -1;
		}
		cv::Mat whalf(cv::Size(2 * nFilterSize + 1, 1), CV_32FC1, filterK);
		//参数限制
		iCapWidth = iCapWidth <= 0 ? 3 : iCapWidth - 1;
		iCapLength = iCapLength <= 0 ? 12 : iCapLength;
		nCalipers = nCalipers <= 0 ? 10 : nCalipers;
		//线采样
		cv::Size szMap(2 * iCapLength + 1, iCapWidth + 1);
		//结果
		std::vector<Point2f> *tpResults = new std::vector<Point2f>();
		float plusStep = float(CV_PI * 2 / (float)nCalipers);
		for (float t = -(float)CV_PI; t < CV_PI; t += plusStep)
		{
			int m = 0;
			//路径上的点
			float x = float(tpPoint.x + (float)iRadius*cos(t));
			float y = float(tpPoint.y + (float)iRadius*sin(t));
			//采样图像
			float *pMag = new float[szMap.width*szMap.height * sizeof(float_t)];
			for (float n = -(float)iCapWidth / 2.0f; n <= (float)iCapWidth / 2.0f; n += 1.0f, m++)
			{
				for (int iR = -iCapLength; iR <= iCapLength; iR++)
				{
					//待插值坐标
					float _plusX, _plusY;
					_plusX = (float)iR*/*iSearchDirec**/(float)cos(t) + x + n * (float)cos(t + CV_PI / 2);
					_plusY = (float)iR/**iSearchDirec*/*(float)sin(t) + y + n * (float)sin(t + CV_PI / 2);
					//防止越界
					if (_plusX < 1 || _plusX >= nWidth - 2 || _plusY < 1 || _plusY >= nHeight - 2)
					{
						continue;
					}
					//drawPoint("", cv::Point2f(_plusX, _plusY), cv::Scalar(36, 127, 255), 1);
					//整数部分
					int x = cvRound(_plusX), y = cvRound(_plusY);
					//小数部分
					float u = abs(_plusX - ((float)x + 0.5f));
					float v = abs(_plusY - ((float)y - 1.0f + 0.5f));
					//插值计算灰度值
					float gv = (1.0f - v)*(image.ptr<uint8_t>(y - 1)[x] * (1.0f - u) + image.ptr<uint8_t>(y - 1)[x - 1] * u) + v * (image.ptr<uint8_t>(y)[x] * (1.0f - u) + image.ptr<uint8_t>(y)[x - 1] * u);
					//填入灰度值
					pMag[(iCapLength + iR) + m * szMap.width] = gv;
				}
			}
			//采样位置中线
			cv::Point2f midLineStart, midLineEnd;
			if (strcmp("inner", cSearchDirect) == 0)
			{
				midLineEnd = cv::Point2f(-iCapLength /** iSearchDirec*/ * (float)cos(t) + x, -iCapLength /** iSearchDirec*/ * (float)sin(t) + y);
				midLineStart = cv::Point2f(iCapLength/**iSearchDirec*/*(float)cos(t) + x, iCapLength/**iSearchDirec*/*(float)sin(t) + y);
			}
			else if (strcmp("outer", cSearchDirect) == 0)
			{
				midLineStart = cv::Point2f(-iCapLength /** iSearchDirec*/ * (float)cos(t) + x, -iCapLength /** iSearchDirec*/ * (float)sin(t) + y);
				midLineEnd = cv::Point2f(iCapLength/**iSearchDirec*/*(float)cos(t) + x, iCapLength/**iSearchDirec*/*(float)sin(t) + y);
			}
			else
			{
				return -1;
			}

			cv::arrowedLine(imgShow, midLineStart, midLineEnd, cv::Scalar(0, 0, 255), 1);
			cv::Mat interMap(szMap, CV_32FC1, pMag);
			cv::Mat projectedMap;
			cv::reduce(interMap, projectedMap, 0, cv::REDUCE_AVG, CV_32F);

			float *pFilteredMap = new float[szMap.width * sizeof(float_t)];
			cv::Mat filteredMap(cv::Size(szMap.width, 1), CV_32FC1, pFilteredMap);

			cv::sepFilter2D(projectedMap, filteredMap, CV_32F, whalf, cv::Mat::ones(1, 1, CV_32F));
			Mat nomal = filteredMap;
		cv:normalize(nomal, filteredMap, 255, -255, NORM_L1);//幅值归一化；
		//投影峰值查找
			std::vector<int> peeks;
			std::vector<float> peeksValue;
			FindPeak(szMap.width, pFilteredMap, (float)dAmpThreshold, peeks);
			if (!peeks.empty())
			{
				float dist = 0;
				bool found = false;
				//判断灰度值过滤类型
				if (strcmp("all", ccTransition) == 0) //不分极性
				{
					//不分极性
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (abs(pFilteredMap[peek]) > maxDist && (abs(pFilteredMap[peek])) != 0)
						{
							maxDist = abs(pFilteredMap[peek]);
							maxPos = peek;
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
					found = true;
					dist = (float)maxPos;
				}
				else if (strcmp("positive", ccTransition) == 0)
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (strcmp("inner", cSearchDirect) == 0)
						{
							if (pFilteredMap[peek] > 0 && abs(pFilteredMap[peek]) > maxDist)
							{
								maxPos = peek;
								maxDist = abs(pFilteredMap[peek]);
								found = true;
								if (strcmp("max", ccSelectMode) == 0)//用最大值
								{
									break;
								}
								else if (strcmp("first", ccSelectMode) == 0)//用第一个
								{
									continue;

								}
								else//TODO:Last
								{
									return -1;//参数错误
								}
							}
						}
						else if (strcmp("outer", cSearchDirect) == 0)//从里往外，要给反 
						{
							if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek]) > maxDist)
							{
								maxPos = peek;
								maxDist = abs(pFilteredMap[peek]);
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
						else
						{
							return -1;
						}

					}
					dist = (float)maxPos;
				}
				else if (strcmp("negative", ccTransition) == 0)
				{
					float maxDist = 0;
					int maxPos = 0;
					for (auto&peek : peeks)
					{
						if (strcmp("inner", cSearchDirect) == 0)
						{
							if (pFilteredMap[peek] < 0 && abs(pFilteredMap[peek])> maxDist)
							{
								maxPos = peek;
								maxDist = abs(pFilteredMap[peek]);
								found = true;
								if (strcmp("max", ccSelectMode) == 0)//用最大值
								{
									break;

								}
								else if (strcmp("first", ccSelectMode) == 0)//用第一个
								{
									continue;
								}
								else//TODO:Last
								{
									return -1;//参数错误
								}
							}
						}
						else if (strcmp("outer", cSearchDirect) == 0)//从里往外，要给反
						{
							if (pFilteredMap[peek] > 0 && abs(pFilteredMap[peek]) > maxDist)
							{
								maxPos = peek;
								maxDist = abs(pFilteredMap[peek]);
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
						else
						{
							return -1;
						}
					}
					dist = (float)maxPos;
				}
				else//参数错误
				{
					return -1;
				}
				//阈值限制,计算亚像素坐标
				if (found)
				{
					int l, m, r; float a, b, c, u;
					m = (int)dist;
					l = m - 1 < 0 ? m : m - 1;
					r = m + 1 >= szMap.width ? m : m + 1;

					a = pFilteredMap[l]; b = pFilteredMap[m];
					c = pFilteredMap[r];
					u = 0.5f*(a - c) / (a - b - b + c);

					//定位结果
					float dstX, dstY;
					//从外往里
					if (strcmp("inner", cSearchDirect) == 0)
					{
						dstX = midLineEnd.x + /*iSearchDirec **/ (dist + u)*(float)cos(t);
						dstY = midLineEnd.y + /*iSearchDirec **/ (dist + u)*(float)sin(t);
					}
					else if (strcmp("outer", cSearchDirect) == 0)
					{
						//从里往外
						dstX = midLineStart.x + /*iSearchDirec **/ (dist + u)*(float)cos(t);
						dstY = midLineStart.y +/* iSearchDirec **/ (dist + u)*(float)sin(t);
					}
					else
					{
						return -1;
					}
					Point2f tpResult;
					tpResult.x = dstX;
					tpResult.y = dstY;
					tpResults->push_back(tpResult);
				}
			}
			//#ifdef _DEBUG
						//画卡尺
			float bb = (float)cos(t + CV_PI / 2)*0.5f;
			float aa = (float)sin(t + CV_PI / 2)*0.5f;
			cv::Point2f pt(x, y);
			cv::Point2f pts[4];
			pts[0].x = (float)(pt.x - aa * szMap.width - bb * szMap.height);
			pts[0].y = (float)(pt.y + bb * szMap.width - aa * szMap.height);
			pts[1].x = (float)(pt.x + aa * szMap.width - bb * szMap.height);
			pts[1].y = (float)(pt.y - bb * szMap.width - aa * szMap.height);
			pts[2].x = (float)(2 * pt.x - pts[0].x);
			pts[2].y = (float)(2 * pt.y - pts[0].y);
			pts[3].x = (float)(2 * pt.x - pts[1].x);
			pts[3].y = (float)(2 * pt.y - pts[1].y);

			for (int j = 0; j < 4; j++)
			{
				cv::line(imgShow, pts[j], pts[(j + 1) % 4], cv::Scalar(255, 153, 0));
			}
			//#endif
						//释放资源
			delete[] pMag;
			pMag = NULL;
		}
		//释放资源
		delete[] filterK;
		filterK = NULL;
		//输出结果
		for (int i = 0; i < tpResults->size(); i++)
		{
			vOutPoints.push_back(Point2f((*tpResults)[i].x, (*tpResults)[i].y));
			cv::circle(imgShow, Point2f((*tpResults)[i].x, (*tpResults)[i].y), 3, cv::Scalar(0, 255, 0));
		}
		imgShow.copyTo(outImg);
		if (vOutPoints.size() > 2)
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
		return 0;
	}
}

int EdgeRake::RZ_IntersectionLineLine(const Point2f Line1Start, const Point2f Line1End, const Point2f Line2Start, const Point2f Line2End, Point2f & crossPoint)
{
	{
		float y1 = Line1Start.y;
		float y2 = Line1End.y;
		float x1 = Line1Start.x;
		float x2 = Line1End.x;

		float y3 = Line2Start.y;
		float y4 = Line2End.y;
		float x3 = Line2Start.x;
		float x4 = Line2End.x;

		float a1 = y1 - y2;
		float b1 = x2 - x1;
		float c1 = x1 * y2 - x2 * y1;
		float a2 = y3 - y4;
		float b2 = x4 - x3;
		float c2 = x3 * y4 - x4 * y3;
		float d = a1 * b2 - a2 * b1;
		try
		{
			crossPoint.x = (b1 * c2 - b2 * c1) / d;
			crossPoint.y = (a2 * c1 - a1 * c2) / d;
		}
		catch (...)
		{
			crossPoint.x = -1.0f;
			crossPoint.y = -1.0f;;
			return -1;
		}
		return 0;
	}
}

int EdgeRake::RZ_FitLine(vector<Point2f> pstData, int minCnt, double maxIterCnt, int consensusCntThreshold, double maxErrorThreshod, double & A, double & B, double & C, double & modelMeanError)
{
	int isFind = -1;
	int dataCnt = pstData.size();
	if (dataCnt < minCnt)
	{
		return isFind;

	}
	default_random_engine rng;
	uniform_int_distribution<unsigned> uniform(0, dataCnt - 1);
	rng.seed(10); // 固定随机数种子
	set<unsigned int> selectIndexs;     // 选择的点的索引
	vector<Point2f> selectPoints;      // 选择的点
	set<unsigned int> consensusIndexs;  // 满足一致性的点的索引
	double line_A = 0;
	double line_B = 0;
	double line_C = 0;
	modelMeanError = 0;

	unsigned int      bestConsensusCnt = 0; // 满足一致性估计的点的个数
	int iter = 0;
	while (iter < maxIterCnt)
	{
		selectIndexs.clear();
		selectPoints.clear();

		// Step1: 随机选择minCnt个点
		while (1)
		{
			unsigned int index = uniform(rng);
			selectIndexs.insert(index);
			if (selectIndexs.size() == minCnt)
			{
				break;
			}
		}

		// Step2: 进行模型参数估计 (y2 - y1)*x - (x2 - x1)*y + (y2 - y1)x2 - (x2 - x1)y2= 0
		set<unsigned int>::iterator selectIter = selectIndexs.begin();
		while (selectIter != selectIndexs.end())
		{
			unsigned int index = *selectIter;
			selectPoints.push_back(pstData[index]);
			selectIter++;
		}
		double deltaY = (selectPoints[1]).y - (selectPoints[0]).y;
		double deltaX = (selectPoints[1]).x - (selectPoints[0]).x;
		line_A = deltaY;
		line_B = -deltaX;
		line_C = -deltaY * (selectPoints[0]).x + deltaX * (selectPoints[0]).y;

		// Step3: 进行模型评估: 点到直线的距离
		int dataIter = 0;
		double meanError = 0;
		set<unsigned int> tmpConsensusIndexs;
		while (dataIter < dataCnt)
		{
			double distance = (line_A * pstData[dataIter].x + line_B * pstData[dataIter].y + line_C) / sqrt(line_A * line_A + line_B * line_B);
			distance = distance > 0 ? distance : -distance;
			if (distance < maxErrorThreshod)
			{
				tmpConsensusIndexs.insert(dataIter);
			}
			meanError += distance;
			dataIter++;
		}

		// Step4: 判断一致性: 满足一致性集合的最小元素个数条件 + 至少比上一次的好
		if (tmpConsensusIndexs.size() >= bestConsensusCnt && tmpConsensusIndexs.size() >= consensusCntThreshold)
		{
			bestConsensusCnt = tmpConsensusIndexs.size();  // 更新一致性索引集合元素个数
			modelMeanError = meanError / dataCnt;
			consensusIndexs.clear();
			consensusIndexs = tmpConsensusIndexs;        // 更新一致性索引集合
			A = line_A;
			B = line_B;
			C = line_C;
			isFind = 1;
		}
		iter++;
	}
	return isFind;
}

int EdgeRake::RZ_FitLine(vector<Point2f>vPoints, Point2f p1, Point2f p2, Point2f &outP1, Point2f &outP2)
{
	try
	{
		/*cv::Vec4f line;
		cv::fitLine(vPoints, line, DIST_HUBER, 0, 0.01, 0.01);
		double cos_theta = line[0];
		double sin_theta = line[1];
		double x0 = line[2], y0 = line[3];

		double k1 = sin_theta / cos_theta;
		if (k1 > 1e8)
		{
			outP1.y = p1.y;
			outP1.x = vPoints[0].x;

			outP2.y = p2.y;
			outP2.x = vPoints[0].x;
		}
		else
		{
			double b = y0 - k1 * x0;

			outP1.x = p1.x;
			outP1.y = k1 * outP1.x + b;

			outP2.x = p2.x;
			outP2.y = k1 * outP2.x + b;
		}*/
		double A = 0, B = 0, C = 0, err = 0;
		if (RZ_FitLine(vPoints, 3, 30, 3, 2, A, B, C, err) == -1)return -1;
		outP1.x = p1.x;
		outP1.y = -(A*p1.x + C) / B;

		outP2.x = p2.x;
		outP2.y = -(A*p2.x + C) / B;

		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_FitCircle(vector<Point2f> vPoints, cv::Point2f & centerPoint, float & fRadius, float fErr)
{
	try
	{
		if (vPoints.size() < 3)
		{
			return -1;
		}
		unsigned int nItor = 0;
		cv::Point2f bestCircleCenter;
		float bestCircleRadius = 0;
		int mostNumOK = 0;

		int maxNrOfIterations = vPoints.size() * 4;
		for (int i = 0; i < maxNrOfIterations; ++i)
		{
			//RANSAC: 随机选择3个不同的点创建圆；

			unsigned int idx1 = rand() % vPoints.size();
			unsigned int idx2 = rand() % vPoints.size();
			unsigned int idx3 = rand() % vPoints.size();

			// 三个点不能相同
			if (idx1 == idx2 || idx1 == idx3 || idx2 == idx3)
			{
				continue;
			}
			cv::Point2f center; float radius;
			//创建圆
			float x1 = vPoints[idx1].x;
			float x2 = vPoints[idx2].x;
			float x3 = vPoints[idx3].x;
			float y1 = vPoints[idx1].y;
			float y2 = vPoints[idx2].y;
			float y3 = vPoints[idx3].y;
			center.x = (x1*x1 + y1 * y1)*(y2 - y3) + (x2*x2 + y2 * y2)*(y3 - y1) + (x3*x3 + y3 * y3)*(y1 - y2);
			center.x /= (2 * (x1*(y2 - y3) - y1 * (x2 - x3) + x2 * y3 - x3 * y2));
			center.y = (x1*x1 + y1 * y1)*(x3 - x2) + (x2*x2 + y2 * y2)*(x1 - x3) + (x3*x3 + y3 * y3)*(x2 - x1);
			center.y /= (2 * (x1*(y2 - y3) - y1 * (x2 - x3) + x2 * y3 - x3 * y2));
			radius = sqrt((center.x - x1)*(center.x - x1) + (center.y - y1)*(center.y - y1));
			//调整圆
			int numOK = 0;

			for (int i = 0; i < vPoints.size(); i++)
			{
				float diff = sqrt(pow(vPoints[i].x - center.x, 2) + pow(vPoints[i].y - center.y, 2));
				if (fabs(diff - radius) < fErr)
				{
					numOK++;
				}
			}
			//更新最优拟合结果
			if (numOK >= mostNumOK)
			{
				mostNumOK = numOK;
				bestCircleRadius = radius;
				bestCircleCenter = center;
			}
		}
		centerPoint = bestCircleCenter;
		fRadius = bestCircleRadius;
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_FitCircle(vector<Point2f> vPoints, cv::Point2f& centerPoint, float& fR)
{
	try
	{
		RotatedRect rotateRect = fitEllipse(vPoints);
		centerPoint = rotateRect.center;
		fR = (rotateRect.size.width + rotateRect.size.height) / 4;
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_GenParallelLine(Point2f p1, Point2f p2, float distance, int nDitection, Point2f & outP1, Point2f & outP2)
{
	try
	{
		cv::Mat tansMatrix = cv::Mat::zeros(2, 3, CV_32FC1);
		tansMatrix.at<float>(0, 0) = 1;
		tansMatrix.at<float>(0, 2) = 0; //水平平移量
		tansMatrix.at<float>(1, 1) = 1;
		tansMatrix.at<float>(1, 2) = 0; //竖直平移量

		if (nDitection == 0)//x方向
		{
			tansMatrix.at<float>(0, 2) = distance; //水平平移量
		}
		else if (nDitection == 1)//y方向
		{
			tansMatrix.at<float>(1, 2) = distance; //竖直平移量
		}
		else
		{
			outP1 = p1;
			outP2 = p2;
			return -1;
		}
		vector<Point2f>vPoint;
		vector<Point2f>vPointOut;
		vPoint.push_back(p1);
		vPoint.push_back(p2);

		cv::transform(vPoint, vPointOut, tansMatrix);
		outP1 = vPointOut[0];
		outP2 = vPointOut[1];
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_DistancePointLine(Point2f pnt, Point2f p1, Point2f p2, float & Distance)
{
	try
	{
		float a, b, c;
		LinePoint2ABC(p1, p2, a, b, c);
		Distance = abs(a*pnt.x + b * pnt.y + c) / sqrt(a*a + b * b);
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_ProjectionPointLine(Point2f pnt, Point2f p1, Point2f p2, Point2f & outP)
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

int EdgeRake::RZ_DistancePointPoint(Point2f p1, Point2f p2, float & distance)
{
	try
	{
		distance = sqrt((p1.x - p2.x)*(p1.x - p2.x) + (p1.y - p2.y)*(p1.y - p2.y));
		return distance;
	}
	catch (...)
	{
		return 0;
	}

}

int EdgeRake::RZ_DistanceLineLine(const Point2f Line1Start, const Point2f Line1End, const Point2f Line2Start, const Point2f Line2End, float & distance)
{
	try
	{
		cv::Point2f midPoint((Line1Start.x + Line1End.x) / 2, (Line1Start.y + Line1End.y) / 2);
		cv::Point2f projectPoint;
		int nRet = RZ_ProjectionPointLine(midPoint, Line2Start, Line2End, projectPoint);
		if (nRet == 1)
		{
			nRet = RZ_DistancePointPoint(midPoint, projectPoint, distance);
			return nRet;
		}
		else
		{
			return -1;
		}
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_AngleLineLX(Point2f pointStart, Point2f pointEnd, float & angle)
{
	try
	{
		if (fabs(pointStart.x - pointEnd.x) < 0.000001)
		{
			if (pointStart.y >= pointEnd.y)
			{
				angle = CV_PI / 2;
			}
			else
			{
				angle = -CV_PI / 2;
			}
		}
		else
		{
			float t = atan((pointEnd.y - pointStart.y) / (pointEnd.x - pointStart.x));;
			if (pointEnd.x >= pointStart.x &&pointEnd.y < pointStart.y)//1象限
			{
				angle = -t;
			}
			else if (pointEnd.x < pointStart.x &&pointEnd.y < pointStart.y)//2象限
			{
				angle = CV_PI - t;
			}
			else if (pointEnd.x < pointStart.x &&pointEnd.y >= pointStart.y)//3象限
			{
				angle = -CV_PI - t;
			}
			else if (pointEnd.x >= pointStart.x &&pointEnd.y >= pointStart.y)//4象限
			{
				angle = -t;
			}
		}
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_AngleLineLine(Point2f pointStart1, Point2f pointEnd1, Point2f pointStart2, Point2f pointEnd2, float & angle)
{
	try
	{
		float a1, a2;
		RZ_AngleLineLX(pointStart1, pointEnd1, a1);
		RZ_AngleLineLX(pointStart2, pointEnd2, a2);
		angle = abs(a1 - a2) < CV_PI ? abs(a1 - a2) : abs(CV_PI * 2 - abs(a1 - a2));
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_RigidAnglePoint(Point2f point1, float angle1, Point2f point2, float angle2, Mat& matrix)
{
	try
	{
		Mat Rotate = Mat::zeros(Size(3, 3), CV_32FC1);
		Mat Translate = Mat::zeros(Size(3, 3), CV_32FC1);
		float rad;
		RZ_DegToRad((angle1 - angle2), rad);
		float a11 = cos(rad);
		float a12 = -sin(rad);
		float a21 = -a12;
		float a22 = a11;

		float tx = point2.x - point1.x;
		float ty = point2.y - point1.y;

		Translate.at<float>(0, 0) = 1.0f;
		Translate.at<float>(1, 1) = 1.0f;
		Translate.at<float>(2, 2) = 1.0f;
		Translate.at<float>(0, 2) = tx;
		Translate.at<float>(1, 2) = ty;

		Rotate.at<float>(2, 2) = 1.0f;
		Rotate.at<float>(0, 0) = a11;
		Rotate.at<float>(0, 1) = a12;
		Rotate.at<float>(1, 0) = a21;
		Rotate.at<float>(1, 1) = a22;

		matrix = Translate * Rotate;
		return 1;
	}
	catch (...)
	{
		return 0;
	}
}

int EdgeRake::RZ_RadToDeg(float inRad, float & outDeg)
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

int EdgeRake::RZ_DegToRad(float inDeg, float &outRad)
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

int EdgeRake::RZ_CheckPointInPologon(Point2f pnt, vector<Point2f> vPoints)
{
	try
	{
		//自己写的方法-射线法

	  //先判断点是否在多边形最小外接矩形内
		int nMinX = 100000;
		int nMinY = 100000;
		int nMaxX = 0;
		int nMaxY = 0;
		int nCount = vPoints.size();
		//求外接矩形
		for (int i = 0; i < nCount; i++)
		{
			Point2f cpt(vPoints[i]);
			if (cpt.x < nMinX)
			{
				nMinX = cpt.x;
			}
			if (cpt.y < nMinY)
			{
				nMinY = cpt.y;
			}
			if (cpt.x > nMaxX)
			{
				nMaxX = cpt.x;
			}
			if (cpt.y > nMaxY)
			{
				nMaxY = cpt.y;
			}
		}
		if (pnt.x < nMinX || pnt.x > nMaxX || pnt.y < nMinY || pnt.y > nMaxY)//不在外接矩形内，直接排除
		{
			return 0;
		}
		//进一步判断是否在多边形区域内
		bool bInPolygon = false;
		int i, j, c = 0;
		for (i = 0, j = nCount - 1; i < nCount; j = i++)
		{
			if (((vPoints[i].y > pnt.y) != (vPoints[j].y > pnt.y)) && (pnt.x < (vPoints[j].x - vPoints[i].x) * (pnt.y - vPoints[i].y) / (vPoints[j].y - vPoints[i].y) + vPoints[i].x))
			{
				c = !c;
			}
		}
		bInPolygon = c;
		return (bInPolygon ? 1 : 0);
	}
	catch (...)
	{
		return -1;
	}
}