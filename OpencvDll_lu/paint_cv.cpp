#include "paint_cv.h"




void SSIM(HObject ho_img1, HObject ho_img2, HTuple* hv_Mean)
{

	// Local iconic variables
	HObject  ho_image11, ho_image22, ho_image1, ho_image2;
	HObject  ho_ImageMult1, ho_ImageMult2, ho_ImageMult3, ho_ImageGauss1;
	HObject  ho_ImageGauss2, ho_ImageMult4, ho_ImageMult5, ho_ImageMult6;
	HObject  ho_ImageGauss3, ho_ImageGauss4, ho_ImageGauss5;
	HObject  ho_ImageConvariance1, ho_ImageConvariance2, ho_ImageConvariance3;
	HObject  ho_t1, ho_t2, ho_t3, ho_ImageAdd1, ho_ImageAdd2;
	HObject  ho_ImageMult7, ho_ImageResult;

	// Local control variables
	HTuple  hv_C1, hv_C2, hv_Deviation;

	ho_image11 = ho_img1;
	ho_image22 = ho_img2;

	//转换图像类型
	ConvertImageType(ho_image11, &ho_image1, "real");
	ConvertImageType(ho_image22, &ho_image2, "real");

	MultImage(ho_image1, ho_image1, &ho_ImageMult1, 1, 0);
	MultImage(ho_image2, ho_image2, &ho_ImageMult2, 1, 0);
	MultImage(ho_image1, ho_image2, &ho_ImageMult3, 1, 0);

	GaussFilter(ho_image1, &ho_ImageGauss1, 11);
	GaussFilter(ho_image2, &ho_ImageGauss2, 11);

	MultImage(ho_ImageGauss1, ho_ImageGauss1, &ho_ImageMult4, 1, 0);
	MultImage(ho_ImageGauss2, ho_ImageGauss2, &ho_ImageMult5, 1, 0);
	MultImage(ho_ImageGauss1, ho_ImageGauss2, &ho_ImageMult6, 1, 0);

	GaussFilter(ho_ImageMult1, &ho_ImageGauss3, 11);
	GaussFilter(ho_ImageMult2, &ho_ImageGauss4, 11);
	GaussFilter(ho_ImageMult3, &ho_ImageGauss5, 11);

	//计算协方差
	SubImage(ho_ImageGauss3, ho_ImageMult4, &ho_ImageConvariance1, 1, 0);
	SubImage(ho_ImageGauss4, ho_ImageMult5, &ho_ImageConvariance2, 1, 0);
	SubImage(ho_ImageGauss5, ho_ImageMult6, &ho_ImageConvariance3, 1, 0);

	hv_C1 = 6.5025;
	hv_C2 = 58.5225;

	ScaleImage(ho_ImageMult6, &ho_t1, 2, hv_C1);
	ScaleImage(ho_ImageConvariance3, &ho_t2, 2, hv_C2);
	MultImage(ho_t1, ho_t2, &ho_t3, 1, 0);

	AddImage(ho_ImageMult4, ho_ImageMult5, &ho_ImageAdd1, 1, hv_C1);
	AddImage(ho_ImageConvariance1, ho_ImageConvariance2, &ho_ImageAdd2, 1, hv_C2);
	MultImage(ho_ImageAdd1, ho_ImageAdd2, &ho_ImageMult7, 1, 0);

	DivImage(ho_t3, ho_ImageMult7, &ho_ImageResult, 1, 0);
	//求平均值
	Intensity(ho_ImageResult, ho_ImageResult, &(*hv_Mean), &hv_Deviation);
	return;

	//原理参考
	//Image quality assessment: from error visibility to structural similarity
	//https://en.wikipedia.org/wiki/Structural_similarity
	//https://blog.csdn.net/z_dmsd/article/details/108104291
}


void drawHalconXLD(const cv::Mat &colorImg, HObject xlds, cv::Scalar scalar) {
	HTuple hv_Number, hv_Index, hv_Row, hv_Col;
	HObject ho_ObjectSelected;
	CountObj(xlds, &hv_Number);
	HTuple end_val9 = hv_Number;
	HTuple step_val9 = 1;
	std::vector<std::vector<cv::Point>> xld_L;
	for (hv_Index = 1; hv_Index.Continue(end_val9, step_val9); hv_Index += step_val9)
	{

		SelectObj(xlds, &ho_ObjectSelected, hv_Index);
		GetContourXld(ho_ObjectSelected, &hv_Row, &hv_Col);
		int size = hv_Row.Length();
		std::vector<cv::Point> points;
		for (size_t i = 0; i < size; i++)
		{
			HTuple y = hv_Row[i];
			HTuple x = hv_Col[i];
			double yd = x.D();
			double xd = y.D();
			int ix = roundl(xd);
			int iy = roundl(yd);
			cv::Point p(iy, ix);
			points.push_back(p);
		}
		xld_L.push_back(points);
	}
	cv::drawContours(colorImg, xld_L, -1, scalar, 1);
}

void DispObjCv(const HObject& ho_Region, cv::Mat& colorImg, cv::Scalar scalar) {
	HObject ho_Contours;
	HTuple classType=ho_Region.GetObjClass();
	if (classType=="xld_cont") {
		drawHalconXLD(colorImg, ho_Region, scalar);
	}
	else if(classType == "region"){
		GenContourRegionXld(ho_Region, &ho_Contours, "border_holes");
		drawHalconXLD(colorImg, ho_Contours, scalar);
	}
}

void DispObjCV(const HObject & Object, cv::Mat& colorImg)
{
	DispObjCv(Object, colorImg, cv::Scalar(10, 255, 10));
}

void DispTextCVImg(const cv::Mat &colorImg, const HTuple& String, const HTuple& CoordSystem, const HTuple& Row, const HTuple& Column, const HTuple& Color, const HTuple& GenParamName, const HTuple& GenParamValue) {

	cv::Scalar color = cv::Scalar(10, 10, 255);


	if (0 != (int(Color == HTuple("green")))) {
		color = cv::Scalar(10, 255, 10);
	}
	else {

		if (0 != (int(Color == HTuple("blue")))) {
			color = cv::Scalar(10, 255, 10);
		}

		if (0 != (int(Color == HTuple("red")))) {
			color = cv::Scalar(10, 10, 255);
		}

	}

	double col = Column.D();
	double row = Row.D();
	int col11 = roundl(col);
	int row12 = roundl(row);
	HString st = String.ToString();
	const char* dispTxt = st.Text();
	//HString *st = String.ToSArr();

	string dt = string(dispTxt);
	putText(colorImg, dt, cv::Point(col11, row12), cv::FONT_HERSHEY_COMPLEX, 2, color, 1);

}


void DispTextCVImgSmall(const cv::Mat &colorImg, const HTuple& String, const HTuple& CoordSystem, const HTuple& Row, const HTuple& Column, const HTuple& Color, const HTuple& GenParamName, const HTuple& GenParamValue) {

	cv::Scalar color = cv::Scalar(10, 10, 255);


	if (0 != (int(Color == HTuple("green")))) {
		color = cv::Scalar(10, 255, 10);
	}
	else {

		if (0 != (int(Color == HTuple("blue")))) {
			color = cv::Scalar(10, 255, 10);
		}

		if (0 != (int(Color == HTuple("red")))) {
			color = cv::Scalar(10, 10, 255);
		}

	}

	double col = Column.D();
	double row = Row.D();
	int col11 = roundl(col);
	int row12 = roundl(row);
	putText(colorImg, String.ToString().TextA(), cv::Point(col11, row12), cv::FONT_HERSHEY_COMPLEX, 1, color, 1);
}

void scale_image_range(HObject& ho_Image, HObject *ho_ImageScaled, HTuple hv_Min,
	HTuple hv_Max)
{

	// Local iconic variables
	HObject  ho_ImageSelected, ho_SelectedChannel;
	HObject  ho_LowerRegion, ho_UpperRegion, ho_ImageSelectedScaled;

	// Local control variables
	HTuple  hv_LowerLimit, hv_UpperLimit, hv_Mult;
	HTuple  hv_Add, hv_NumImages, hv_ImageIndex, hv_Channels;
	HTuple  hv_ChannelIndex, hv_MinGray, hv_MaxGray, hv_Range;

	//Convenience procedure to scale the gray values of the
	//input image Image from the interval [Min,Max]
	//to the interval [0,255] (default).
	//Gray values < 0 or > 255 (after scaling) are clipped.
	//
	//If the image shall be scaled to an interval different from [0,255],
	//this can be achieved by passing tuples with 2 values [From, To]
	//as Min and Max.
	//Example:
	//scale_image_range(Image:ImageScaled:[100,50],[200,250])
	//maps the gray values of Image from the interval [100,200] to [50,250].
	//All other gray values will be clipped.
	//
	//input parameters:
	//Image: the input image
	//Min: the minimum gray value which will be mapped to 0
	//     If a tuple with two values is given, the first value will
	//     be mapped to the second value.
	//Max: The maximum gray value which will be mapped to 255
	//     If a tuple with two values is given, the first value will
	//     be mapped to the second value.
	//
	//Output parameter:
	//ImageScale: the resulting scaled image.
	//
	if (0 != (int((hv_Min.TupleLength()) == 2)))
	{
		hv_LowerLimit = ((const HTuple&)hv_Min)[1];
		hv_Min = ((const HTuple&)hv_Min)[0];
	}
	else
	{
		hv_LowerLimit = 0.0;
	}
	if (0 != (int((hv_Max.TupleLength()) == 2)))
	{
		hv_UpperLimit = ((const HTuple&)hv_Max)[1];
		hv_Max = ((const HTuple&)hv_Max)[0];
	}
	else
	{
		hv_UpperLimit = 255.0;
	}
	//
	//Calculate scaling parameters.
	//Only scale if the scaling range is not zero.
	if (0 != (HTuple(int(((hv_Max - hv_Min).TupleAbs()) < 1.0E-6)).TupleNot()))
	{
		hv_Mult = ((hv_UpperLimit - hv_LowerLimit).TupleReal()) / (hv_Max - hv_Min);
		hv_Add = ((-hv_Mult)*hv_Min) + hv_LowerLimit;
		//Scale image.
		ScaleImage(ho_Image, &ho_Image, hv_Mult, hv_Add);
	}
	//
	//Clip gray values if necessary.
	//This must be done for each image and channel separately.
	GenEmptyObj(&(*ho_ImageScaled));
	CountObj(ho_Image, &hv_NumImages);
	{
		HTuple end_val51 = hv_NumImages;
		HTuple step_val51 = 1;
		for (hv_ImageIndex = 1; hv_ImageIndex.Continue(end_val51, step_val51); hv_ImageIndex += step_val51)
		{
			SelectObj(ho_Image, &ho_ImageSelected, hv_ImageIndex);
			CountChannels(ho_ImageSelected, &hv_Channels);
			{
				HTuple end_val54 = hv_Channels;
				HTuple step_val54 = 1;
				for (hv_ChannelIndex = 1; hv_ChannelIndex.Continue(end_val54, step_val54); hv_ChannelIndex += step_val54)
				{
					AccessChannel(ho_ImageSelected, &ho_SelectedChannel, hv_ChannelIndex);
					MinMaxGray(ho_SelectedChannel, ho_SelectedChannel, 0, &hv_MinGray, &hv_MaxGray,
						&hv_Range);
					Threshold(ho_SelectedChannel, &ho_LowerRegion, (hv_MinGray.TupleConcat(hv_LowerLimit)).TupleMin(),
						hv_LowerLimit);
					Threshold(ho_SelectedChannel, &ho_UpperRegion, hv_UpperLimit, (hv_UpperLimit.TupleConcat(hv_MaxGray)).TupleMax());
					PaintRegion(ho_LowerRegion, ho_SelectedChannel, &ho_SelectedChannel, hv_LowerLimit,
						"fill");
					PaintRegion(ho_UpperRegion, ho_SelectedChannel, &ho_SelectedChannel, hv_UpperLimit,
						"fill");
					if (0 != (int(hv_ChannelIndex == 1)))
					{
						CopyObj(ho_SelectedChannel, &ho_ImageSelectedScaled, 1, 1);
					}
					else
					{
						AppendChannel(ho_ImageSelectedScaled, ho_SelectedChannel, &ho_ImageSelectedScaled
						);
					}
				}
			}
			ConcatObj((*ho_ImageScaled), ho_ImageSelectedScaled, &(*ho_ImageScaled));
		}
	}
	return;
}