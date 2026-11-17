#include "image_search/ransac.hpp"
#include <numeric>    
#include <algorithm>    
#include <cmath>   
#include <limits>

namespace image_search {

namespace {
double compute_reprojection_error(const cv::Matx33d& H, const cv::Point2d& src, const cv::Point2d& dst) {
    // Extract coordinates
    double x = src.x, y = src.y;
    
    // H * [x, y, 1]^T
    double u = H(0,0)*x + H(0,1)*y + H(0,2);
    double v = H(1,0)*x + H(1,1)*y + H(1,2);
    double w = H(2,0)*x + H(2,1)*y + H(2,2);

    // checking denominator
    if (std::abs(w) < 1e-10) return std::numeric_limits<double>::max();

    
    double u_proj = u / w;
    double v_proj = v / w;

    // euclidean distance 
    return std::hypot(u_proj - dst.x, v_proj - dst.y);
}
} // namespace

RansacResult run_ransac(
    const std::vector<PointMatch>& all_matches,
    double tau, int max_iterations, double confidence, bool adaptive, unsigned int seed) {
    
    RansacResult result;
    const int M = all_matches.size();
    //if we have less than 4 matches then return failure (cannot compute homography)
    if (M < 4) {
        return result; 
    }

    std::mt19937 rng(seed);

    int best_inliers = 0;
    double best_median = std::numeric_limits<double>::max();
    std::optional<cv::Matx33d> best_H = std::nullopt;
    int T_limit = max_iterations;
    
    // here store the matches of the best inliers found so far
    std::vector<PointMatch> best_inlier_matches; 

    
    for (int t = 0; t < T_limit; ++t) {
        //randomly pick (only)4 matches
        std::vector<PointMatch> sample;
        sample.reserve(4);
        std::vector<int> indices(M);
        std::iota(indices.begin(), indices.end(), 0); 
        std::shuffle(indices.begin(), indices.end(), rng); // shuffle to get random indices
        for (int i = 0; i < 4; ++i) {
            sample.push_back(all_matches[indices[i]]); //take the first 4 
        }

        //use dlt
        auto H_opt = estimate_homography_dlt(sample);
        if (!H_opt) {
            continue; 
        }

        // compute inliers
        int current_inliers = 0;
        std::vector<PointMatch> current_inlier_matches;
        std::vector<double> current_errors;

        for (int i = 0; i < M; ++i) {
            double err = compute_reprojection_error(*H_opt, all_matches[i].query, all_matches[i].candidate);
            if (err < tau) {
                current_inliers++;
                current_inlier_matches.push_back(all_matches[i]);
                current_errors.push_back(err);
            }
        }

        // store the best model based on the number of inliers and median error
        if (current_inliers > 0) {
            std::sort(current_errors.begin(), current_errors.end());
            double median = current_errors[current_errors.size() / 2];

            if (current_inliers > best_inliers || (current_inliers == best_inliers && median < best_median)) {
                best_inliers = current_inliers;
                best_median = median;
                best_H = H_opt;
                
                //update best matches
                best_inlier_matches = current_inlier_matches; 
            }
        }

        // using adaptive ransac 
        if (adaptive && best_inliers > 0) {
            double w_hat = static_cast<double>(best_inliers) / M;
            if (w_hat >= 0.9999) { 
                break; 
            }
            double w4 = std::pow(w_hat, 4);
            if (w4 < 1.0) {
                double T_new = std::log(1.0 - confidence) / std::log(1.0 - w4);
                T_limit = std::min(T_limit, static_cast<int>(std::ceil(T_new)));
            }
        }
    } 

    if (!best_H || best_inliers < 4) { //retunr failure if valid homography was not found or not enough inliers
        return result;
    }

 
    //use best_inlier_matches (not current)
    auto refit_H_opt = estimate_homography_dlt(best_inlier_matches);

    if (refit_H_opt) {
        int final_inliers = 0;
        std::vector<double> final_errors;
        std::vector<PointMatch> final_inlier_matches;

        //compute again with new M
        for (int i = 0; i < M; ++i) {
            double err = compute_reprojection_error(*refit_H_opt, all_matches[i].query, all_matches[i].candidate);
            if (err < tau) {
                final_inliers++;
                final_errors.push_back(err);
                final_inlier_matches.push_back(all_matches[i]);
            }
        }

        if (final_inliers >= 4) {
            std::sort(final_errors.begin(), final_errors.end());
            result.success = true;
            result.H = *refit_H_opt;
            result.inliers_count = final_inliers;
            result.median_error = final_errors[final_errors.size() / 2];
            result.inlier_matches = final_inlier_matches;
        }
    }
    
    // if the refit fails keep best_H found in the loop
    if (!result.success) {
        result.success = true;
        result.H = *best_H;
        result.inliers_count = best_inliers;
        result.median_error = best_median;
        result.inlier_matches = best_inlier_matches; 
    }

    return result;
}

} // namespace image_search