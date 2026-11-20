#include "image_search/evaluation.hpp"

#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>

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


    // Reranking can move relevant candidates from positions 11-12 into Top-10.
    const vector<size_t> five_relevant{1, 2, 3, 4, 5};
    const vector<size_t> before{90, 91, 1, 92, 93, 2, 94, 3, 95, 96, 4, 5};
    const vector<size_t> after{1, 2, 3, 4, 5, 90, 91, 92, 93, 94, 95, 96};
    const auto close = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    assert(close(image_search::recall_at_k(before, five_relevant, 5), 0.2));
    assert(close(image_search::recall_at_k(before, five_relevant, 10), 0.6));
    assert(close(image_search::precision_at_k(before, five_relevant, 10),
                 (1.0 / 3 + 2.0 / 6 + 3.0 / 8) / 5));
    assert(close(image_search::recall_at_k(after, five_relevant, 5), 1.0));
    assert(close(image_search::recall_at_k(after, five_relevant, 10), 1.0));
    assert(close(image_search::precision_at_k(after, five_relevant, 10), 1.0));
    assert(image_search::recall_at_k(after, five_relevant, 10) <=
           image_search::recall_at_k(before, five_relevant, before.size()));

    // With C=10, reranking preserves Recall@10 but may improve AP@10.
    const vector<size_t> before10(before.begin(), before.begin() + 10);
    const vector<size_t> after10{1, 2, 3, 90, 91, 92, 93, 94, 95, 96};
    assert(close(image_search::recall_at_k(before10, five_relevant, 10),
                 image_search::recall_at_k(after10, five_relevant, 10)));
    assert(image_search::precision_at_k(after10, five_relevant, 10) >
           image_search::precision_at_k(before10, five_relevant, 10));

    // Fewer than ten results never reduces the denominator from five.
    assert(close(image_search::recall_at_k({90, 1}, five_relevant, 10), 0.2));
    assert(close(image_search::precision_at_k({90, 1}, five_relevant, 10), 0.1));
    assert(close(image_search::recall_at_k({}, five_relevant, 10), 0));
    assert(close(image_search::precision_at_k({}, five_relevant, 10), 0));
    cout << "Before/after retrieval metric tests passed\n";
    return 0;
}
