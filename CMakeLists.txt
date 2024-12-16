project(MyopencvLIb)
cmake_minimum_required(VERSION 3.2)
#set(Opencv_DIR "E:/OpenCV/OpenCV411/build")# 注意引号的中英文
set(CMAKE_PREFIX_PATH "E:/OpenCV/OpenCV411/build")

find_package(Opencv REQUIRED)

message( STATUS "OpenCV library status:" )
message( STATUS "    version: ${OpenCV_VERSION}" )
message( STATUS "    libraries: ${OpenCV_LIBS}" )
message( STATUS "    include path: ${OpenCV_INCLUDE_DIRS}" )


include_directories( ${OpenCV_INCLUDE_DIRS} )
include_directories( ${OpenCV_INCLUDE_DIRS}/opencv2)

aux_source_directory(${PROJECT_SOURCE_DIR}/OpencvDll_lu dir)
add_executable(projectlu ${dir})
target_link_libraries( projectlu  ${OpenCV_LIBS} )    
# 将 OpencvDll_lu/image 文件夹复制到构建目录
file(COPY ${PROJECT_SOURCE_DIR}/OpencvDll_lu/image DESTINATION ${CMAKE_BINARY_DIR})