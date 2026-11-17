#include "image_search/ransac.hpp"
#include "image_search/homography.hpp"
#include <iostream>
#include <cassert>
#include <random>
#include <cmath>
#include <opencv2/core.hpp>

int main() {
    std::cout << "Starting RANSAC test...\n";

    // Define a known homography 
    cv::Matx33d H_true(1.1, 0.1, 10.0, 
                       -0.1, 0.9, 20.0, 
                       0.001, 0.002, 1.0);

    std::vector<image_search::PointMatch> matches;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-500.0, 500.0);

    // create 100 Inliers 
    int num_inliers = 100;
    for (int i = 0; i < num_inliers; ++i) {
         cv::Point2d p1(dist(rng) * 0.2, dist(rng) * 0.2);  // Σημείο στο query
        
        
        double x = p1.x, y = p1.y;
        double u = H_true(0,0)*x + H_true(0,1)*y + H_true(0,2);
        double v = H_true(1,0)*x + H_true(1,1)*y + H_true(1,2);
        double w = H_true(2,0)*x + H_true(2,1)*y + H_true(2,2);
        
        
        cv::Point2d p2(u/w + dist(rng)*0.002, v/w + dist(rng)*0.002);
        
        matches.push_back({p1, p2});
    }

    // create 50 Outliers (wrong matches)
    int num_outliers = 50;
    for (int i = 0; i < num_outliers; ++i) {
        cv::Point2d p1(dist(rng), dist(rng));
        cv::Point2d p2(dist(rng), dist(rng)); // random point not related to p1
        matches.push_back({p1, p2});`
    }

    // run RANSAC
    std::cout << "Running RANSAC on " << matches.size() << " matches...\n";
    auto result = image_search::run_ransac(
        matches, 
        3.0,    // tau
        2000,   // max_iterations
        0.99,   // confidence
        true,   // adaptive
        42      // seed
    );

    // basic checks
    if (!result.success) {
        std::cerr << "FAILED: RANSAC returned failure.\n";
        return 1;
    }

    std::cout << "RANSAC Success!\n";
    std::cout << "Inliers found: " << result.inliers_count << " (Expected ~100)\n";
    std::cout << "Median Error: " << result.median_error << " px\n";

    //check if the right number of inliers was found (allowing some tolerance)
    assert(result.inliers_count >= 95 && result.inliers_count <= 105);
    
    // check if the estimated homography is close to the true one
    cv::Point2d test_pt(100.0, 50.0);
    double x = test_pt.x, y = test_pt.y;
    double u_true = H_true(0,0)*x + H_true(0,1)*y + H_true(0,2);
    double v_true = H_true(1,0)*x + H_true(1,1)*y + H_true(1,2);
    double w_true = H_true(2,0)*x + H_true(2,1)*y + H_true(2,2);
    cv::Point2d pt_true(u_true/w_true, v_true/w_true);

    double u_est = result.H(0,0)*x + result.H(0,1)*y + result.H(0,2);
    double v_est = result.H(1,0)*x + result.H(1,1)*y + result.H(1,2);
    double w_est = result.H(2,0)*x + result.H(2,1)*y + result.H(2,2);
    cv::Point2d pt_est(u_est/w_est, v_est/w_est);

    double diff = std::hypot(pt_true.x - pt_est.x, pt_true.y - pt_est.y);
    std::cout << "Projection difference for test point: " << diff << " px\n";
    assert(diff < 1.0); 

    std::cout << "test_ransac: ALL PASSED\n";  

    return 0;
}