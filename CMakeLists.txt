cmake_minimum_required(VERSION 3.10)
project(task3)

find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED CONFIG)

include_directories(${OpenCV_INCLUDE_DIRS} ${Ceres_INCLUDE_DIRS})
add_executable(task3 src/main.cpp)

target_link_libraries(task3
    ${OpenCV_LIBS}   
    Ceres::ceres     
)
