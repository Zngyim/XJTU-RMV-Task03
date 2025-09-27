#include <iostream>
#include <opencv2/opencv.hpp>
#include <ceres/ceres.h>

using namespace std;

struct Residual {
    Residual(double x, double y, double t, double x0, double y0) : x_(x), y_(y), t_(t), x0_(x0), y0_(y0) {}
    template <typename T>
    bool operator()(const T* const params, T* residual) const {
        T vx0 = params[0];
        T vy0 = params[1];
        T g = params[2];
        T k = params[3];

        residual[0] = x_ - (x0_ + (vx0/k)*(1.0 - ceres::exp(-k*t_)));
        residual[1] = y_ - (y0_ + (1.0/k)*(vy0 + g/k)*(1.0 - ceres::exp(-k*t_)) - g*t_/k);

        return true;
    }
    const double x_, y_, t_,x0_,y0_;
};

int main() {
    cv::VideoCapture cap("../resources/video.mp4");
    cv::Mat frame;

    if (!cap.isOpened()) {
        cout << "Error opening video file" << endl;
        return -1;
    }

    int height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    vector<int> x_data, y_data;
    vector<double> t_data;
    int x_0, y_0;
    int i = 0;

    double param[4] = {0.0, 0.0, 500, 0.1}; 
    ceres::Problem problem;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        
        cv::Mat binary;
        cv::cvtColor(frame, binary, cv::COLOR_BGR2GRAY);
        cv::threshold(binary, binary, 128, 255, cv::THRESH_BINARY);
        cv::Moments m = cv::moments(binary, true);

        if(m.m00){//如果面积为0，说明没有检测到物体

            cv::Point center(m.m10/m.m00, height - m.m01/m.m00);
            double t = cap.get(cv::CAP_PROP_POS_MSEC) / 1000.0;
            //cv::circle(frame,center,1,cv::Scalar(255,0,0),-1);
            cout << "Center: (" << center.x << ", " << center.y << ")" << " time: " << t << "s" << endl;
            
            if(!i){
                x_0 = center.x;
                y_0 = center.y;
            }
                
            x_data.push_back(center.x);
            y_data.push_back(center.y);
            t_data.push_back(t);

        }else{
            break;
        }

        cv::imshow("video", frame);
        
        i++;
        
        if (cv::waitKey(30) >= 0) break;
    }
    

    for(int j = 0;j<x_data.size();j++){
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<Residual, 2, 4>(
                new Residual(x_data[j], y_data[j], t_data[j], x_0, y_0)
            ),
            nullptr,
            param
        );
    }

    problem.SetParameterLowerBound(param, 2, 100);
    problem.SetParameterUpperBound(param, 2, 1000);
    problem.SetParameterLowerBound(param, 3, 0.01);
    problem.SetParameterUpperBound(param, 3, 1.0);
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    options.minimizer_progress_to_stdout = true;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    cout << summary.FullReport() << endl;
    cout << "Estimated parameters: " 
    << "vx0 = " << param[0] << ", "
    << "vy0 = " << param[1] << ", "
    << "g = " << param[2] << ", "
    << "k = " << param[3] << endl;

    return 0;
}
