#include "image_search/representation.hpp"
#include "image_search/sift_extract.hpp"
#include "image_search/distance.hpp"
#include <limits>
#include <iostream>

namespace image_search {

std::vector<double> compute_bovw_from_descriptors(const cv::Mat& descriptors, const cv::Mat& centers) {
    int K = centers.rows; // number of clusters 
    int dims = centers.cols; // 128 

    int n_I = descriptors.rows; // num of descriptors 

    // if image has no descriptors, return a zero vector
    if (n_I == 0) {
        return std::vector<double>(K, 0.0);
    }

    //modify the centers into std::vector so that we can use the euclidean_distance function from distance.cpp
    //doing it out of the loop to avoid repeated conversions
    std::vector<std::vector<double>> centers_vec(K, std::vector<double>(dims));
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < dims; ++j) {
            centers_vec[i][j] = centers.at<float>(i, j);
        }
    }

    std::vector<double> histogram(K, 0.0);
    std::vector<double> desc_vec(dims);

    //for every sift descriptor find the closest center 
    for (int i = 0; i < n_I; ++i) {
        //modify the current descriptor into std::vector 
        for (int j = 0; j < dims; ++j) {
            desc_vec[j] = descriptors.at<float>(i, j);
        }

        double min_dist = std::numeric_limits<double>::max();
        int best_c = 0;   

        for (int c = 0; c < K; ++c) {
            double dist = euclidean_distance(desc_vec, centers_vec[c]);
            if (dist < min_dist) {
                min_dist = dist;
                best_c = c;
            }
        }
        
        histogram[best_c] += 1.0; //change the count of the closest center
    }

    // divide each count by the total number of descriptors to get a histogram (κανονικοποιηση)
    for (int c = 0; c < K; ++c) {
        histogram[c] /= static_cast<double>(n_I);
    }

    return histogram;
}

std::vector<double> compute_image_vector(const cv::Mat& image, const cv::Mat& centers) {
    return compute_bovw_from_descriptors(extract_sift(image), centers);
}

} 