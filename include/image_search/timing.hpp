#pragma once

#include <chrono>

namespace image_search {

using TimingClock = std::chrono::steady_clock;

inline double elapsed_ms(TimingClock::time_point start) {
    return std::chrono::duration<double, std::milli>(TimingClock::now() - start).count();
}

} // namespace image_search
