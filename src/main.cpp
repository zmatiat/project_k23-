#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    int D = 0;
    int S = 0;
    int vocab = 0;
    int seed = 0;
    std::string set;
    std::string method;
    std::string hp;
    std::string mir;
    std::string o;
    std::string split;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-D" && i + 1 < argc) {
            D = std::stoi(argv[++i]);
        }else if (arg == "-S" && i + 1 < argc) {
            S = std::stoi(argv[++i]);
        }else if (arg == "-vocab" && i + 1 < argc) {
            vocab = std::stoi(argv[++i]);
        }else if (arg == "-seed" && i + 1 < argc) {
            seed = std::stoi(argv[++i]);
        }else if (arg == "-hp" && i + 1 < argc) {
            hp = argv[++i];
        }else if (arg == "-mir" && i + 1 < argc) {
            mir = argv[++i];
        } else if (arg == "-set" && i + 1 < argc) {
            set = argv[++i];
        }else if (arg == "-o" && i + 1 < argc) {
            o = argv[++i];
        } else if (arg == "-split" && i + 1 < argc) {
            split = argv[++i];
        } else if (arg == "-exact") {
            method = "exact";
        } else if (arg == "-lsh") {
            method = "lsh";
        } else if (arg == "-hypercube") {
            method = "hypercube";
        }else if (arg == "-ivfflat") {
            method = "ivfflat";
        } else if (arg == "-ivfpq") {
            method = "ivfpq";
        } 
    }
    // debug print
    std::cout << "D: " << D << '\n';
    std::cout << "S: " << S << '\n';
    std::cout << "Vocab: " << vocab << '\n';
    std::cout << "Seed: " << seed << '\n';
    std::cout << "HP: " << hp << '\n';
    std::cout << "MIR: " << mir << '\n';
    std::cout << "Set: " << set <<  '\n';
    std::cout << "Output: " << o <<  '\n';
    std::cout << "Split: " << split <<  '\n';
    std::cout << "Method: " << method <<  '\n';

    return 0;
}
