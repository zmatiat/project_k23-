#include <omp.h> 
#include "image_search/kmeans.hpp"
#include <vector>
#include <random>
#include <stdexcept>
#include <limits>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace image_search {

//helper function to compute squared Euclidean distance between two float arrays
inline float squared_euclidean(const float* a, const float* b, int dims) {
    float dist = 0.0f;
    for (int i = 0; i < dims; ++i) {
        float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return dist;
}


cv::Mat train_kmeans(const cv::Mat& descriptors, int K, unsigned int seed, int max_iters) {
    if (descriptors.empty()) { 
        throw std::runtime_error("train_kmeans: empty input descriptors");
    }
    if (descriptors.rows < K) {
        throw std::runtime_error("train_kmeans: fewer descriptors than clusters (K)");
    }

    const int N = descriptors.rows;
    const int dims = descriptors.cols;
    
    //convert descriptors to CV_32F if they are not already (float type is required for k-means)
    cv::Mat data;
    if (descriptors.type() != CV_32F) {
        descriptors.convertTo(data, CV_32F);
    } else {
        data = descriptors;
    }

    cv::Mat centers(K, dims, CV_32F);
    std::mt19937 rng(seed);

    //choose the first center randomly 
    std::uniform_int_distribution<int> uniform_int(0, N - 1);
    int first_idx = uniform_int(rng); 
    data.row(first_idx).copyTo(centers.row(0));

    std::vector<float> min_dists_sq(N, 0.0f); 

    // compute the squared distances from the first center
    
    for (int i = 0; i < N; ++i) {
        min_dists_sq[i] = squared_euclidean(data.ptr<float>(i), centers.ptr<float>(0), dims);
    }

    // choose the remaining K-1 centers using the k-means++ initialization
    for (int k = 1; k < K; ++k) {
        double total_sum = 0.0;
        for (int i = 0; i < N; ++i) {
            total_sum += min_dists_sq[i];
        }

        //if all distances are zero, choose a random point as the next center
        if (total_sum == 0.0) {
            int next_idx = uniform_int(rng);
            data.row(next_idx).copyTo(centers.row(k)); 
            continue;
        }

        //we choose the next center with probability proportional to the squared distance from the nearest existing center
        std::uniform_real_distribution<double> uniform_real(0.0, total_sum); 
        double r = uniform_real(rng); 
        
        double cumulative_sum = 0.0;
        int next_idx = N - 1;
        for (int i = 0; i < N; ++i) {
            cumulative_sum += min_dists_sq[i];
            if (cumulative_sum >= r) {
                next_idx = i;
                break;
            }
        }

        data.row(next_idx).copyTo(centers.row(k));

        //update the minimum squared distances for all points to the nearest center
        for (int i = 0; i < N; ++i) {
            float dist = squared_euclidean(data.ptr<float>(i), centers.ptr<float>(k), dims);
            if (dist < min_dists_sq[i]) {
                min_dists_sq[i] = dist;
            }
        }
    }

    std::vector<int> labels(N, 0);
    std::vector<float> center_sums(K * dims, 0.0f);
    std::vector<int> counts(K, 0);

    for (int iter = 0; iter < max_iters; ++iter) {
        
        std::cout << "K-means iteration " << iter + 1 << " / " << max_iters << "\r" << std::flush;

        // assign each point to the nearest center
        #pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            float min_dist = std::numeric_limits<float>::max();
            int best_c = 0;
            const float* desc_ptr = data.ptr<float>(i);
            
            for (int c = 0; c < K; ++c) {
                float dist = squared_euclidean(desc_ptr, centers.ptr<float>(c), dims);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_c = c;
                }
            }
            labels[i] = best_c;
        }

        // update the centers based on the assigned points
        
        std::fill(center_sums.begin(), center_sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (int i = 0; i < N; ++i) {
            int c = labels[i];
            counts[c]++;
            const float* desc_ptr = data.ptr<float>(i);
            float* sum_ptr = &center_sums[c * dims];
            
            for (int d = 0; d < dims; ++d) {
                sum_ptr[d] += desc_ptr[d];
            }
        }

        //compute again the new centers 
        double max_center_shift = 0.0;
        #pragma omp parallel for 
        for (int c = 0; c < K; ++c) {
            float* center_ptr = centers.ptr<float>(c);
            
            if (counts[c] == 0) {
                //if a cluster has no points assigned, we reinitialize it to a random point from the dataset
                int next_idx = uniform_int(rng);
                data.row(next_idx).copyTo(centers.row(c));
            } else {
                float* sum_ptr = &center_sums[c * dims];
                for (int d = 0; d < dims; ++d) {
                    float new_val = static_cast<float>(sum_ptr[d] / counts[c]);
                    //find the maximum shift of any center to check for convergence
                    max_center_shift = std::max(max_center_shift, std::abs(static_cast<double>(new_val) - center_ptr[d])); 
                    center_ptr[d] = new_val;
                }
            }
        }

        // checking convergence
        //if the centroids have not moved significantly, we can stop the iterations
        if (max_center_shift < 1e-3f) {
            std::cout << "\nK-means converged at iteration " << iter + 1 << "!\n";
            break;
        }
    }
    std::cout << "\n"; 
    return centers; 
}

} // namespace image_search
