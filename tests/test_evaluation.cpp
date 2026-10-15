#include "image_search/evaluation.hpp"

#include <iostream>
#include <vector>

using namespace std;

int main() {
    vector<size_t> ranked = {7, 2, 9, 4, 1, 6, 3, 8, 11, 12};
    vector<size_t> relevant = {2, 4, 6, 8, 10};

    cout << "Recall@5: "
         << image_search::recall_at_k(ranked, relevant, 5)
         << endl;

    cout << "Recall@10: "
         << image_search::recall_at_k(ranked, relevant, 10)
         << endl;

    // AP test
    vector<size_t> ranked_ap = {2, 4, 7, 6, 9, 1, 3, 8, 11, 12};

    cout << "AP@10: "
         << image_search::precision_at_k(ranked_ap, relevant, 10)
         << endl;


    return 0;
}