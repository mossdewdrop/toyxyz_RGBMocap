// One Euro filter over a series, for the checks.
//
// usage: one_euro_probe --series "0,0,1,1" [--min-cutoff 2.4] [--beta 0.9]
//                       [--max-cutoff 16] [--dt 0.0333333]
//
// Prints the filtered series, one value per line.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/one_euro.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

double number(int argc, char** argv, const char* name, double fallback) {
    const std::string text = option(argc, argv, name);
    return text.empty() ? fallback : std::atof(text.c_str());
}

std::vector<double> series(const std::string& text) {
    std::vector<double> values;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string piece =
            text.substr(start, comma == std::string::npos ? comma : comma - start);
        if (!piece.empty()) values.push_back(std::atof(piece.c_str()));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return values;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string text = option(argc, argv, "--series");
    if (text.empty()) {
        std::fprintf(stderr, "usage: one_euro_probe --series \"0,0,1\" [--min-cutoff 2.4] "
                             "[--beta 0.9] [--max-cutoff 16] [--dt 0.0333333]\n");
        return 2;
    }
    one_euro::Settings settings;
    settings.min_cutoff = number(argc, argv, "--min-cutoff", settings.min_cutoff);
    settings.beta = number(argc, argv, "--beta", settings.beta);
    settings.max_cutoff = number(argc, argv, "--max-cutoff", settings.max_cutoff);
    const double dt = number(argc, argv, "--dt", 1.0 / 30.0);
    one_euro::Filter filter(settings);
    for (const double value : series(text)) std::printf("%.9f\n", filter.update(value, dt));
    return 0;
}
