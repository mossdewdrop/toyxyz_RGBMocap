// Project storage primitives and the person manifest, without Python in the loop.
//
// usage: project_probe --op stat|sha256|key|child|stage|people|group|runs|write
//                      --path <file> [--root <dir>] [--start <f>] [--end <f>]
//                      [--stage <name> --status <text> [--elapsed <s>] [--message <text>]]
//                      [--payload <json text | index list>] [--out <file>]
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../src/json.h"
#include "../src/people_store.h"
#include "../src/project.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string operation = option(argc, argv, "--op");
    const std::string path = option(argc, argv, "--path");
    const std::string root = option(argc, argv, "--root");
    const std::string start_text = option(argc, argv, "--start");
    const std::string end_text = option(argc, argv, "--end");
    const std::string payload = option(argc, argv, "--payload");
    const std::string out_text = option(argc, argv, "--out");
    std::string error;
    if (operation == "stat") {
        project::Stat receipt;
        if (!project::file_stat(path, receipt)) {
            std::printf("error=missing\n");
            return 1;
        }
        std::printf("size=%lld\n", static_cast<long long>(receipt.size));
        std::printf("modified=%lld\n", static_cast<long long>(receipt.modified));
        return 0;
    }
    if (operation == "sha256") {
        const std::string digest = project::sha256(path, error);
        if (digest.empty()) {
            std::printf("error=%s\n", error.c_str());
            return 1;
        }
        std::printf("digest=%s\n", digest.c_str());
        return 0;
    }
    if (operation == "key") {
        const std::string key = project::project_key(path, std::atof(start_text.c_str()),
                                                     std::atof(end_text.c_str()), error);
        if (key.empty()) {
            std::printf("error=%s\n", error.c_str());
            return 1;
        }
        std::printf("key=%s\n", key.c_str());
        return 0;
    }
    if (operation == "child") {
        std::string child;
        if (!project::safe_child(root, path, child)) {
            std::printf("error=Invalid person project path\n");
            return 1;
        }
        std::printf("path=%s\n", child.c_str());
        return 0;
    }
    if (operation == "stage") {
        const std::string stage = option(argc, argv, "--stage");
        const std::string status = option(argc, argv, "--status");
        const std::string message = option(argc, argv, "--message");
        const std::string elapsed_text = option(argc, argv, "--elapsed");
        const double elapsed = elapsed_text.empty() ? 0.0 : std::atof(elapsed_text.c_str());
        if (!project::record_stage(path, stage, status, elapsed, message)) {
            std::printf("error=stage record failed\n");
            return 1;
        }
        std::printf("wrote=%s\n", path.c_str());
        return 0;
    }
    if (operation == "people") {
        bool found = false;
        jsonlite::Value state;
        if (!people_store::load(path, found, state, error)) {
            std::printf("error=%s\n", error.c_str());
            return 1;
        }
        std::printf("found=%d\n", found ? 1 : 0);
        if (found) {
            const jsonlite::Value* people = state.find("people");
            std::printf("people=%zu\n", people == nullptr ? 0 : people->items().size());
        }
        return 0;
    }
    if (operation == "group") {
        jsonlite::Value manifest;
        if (!payload.empty() && !jsonlite::Value::parse(payload, manifest, error)) {
            std::printf("error=%s\n", error.c_str());
            return 1;
        }
        std::string group;
        if (!people_store::root_for(path, manifest, group, error)) {
            std::printf("error=%s\n", error.c_str());
            return 1;
        }
        std::printf("path=%s\n", group.c_str());
        return 0;
    }
    if (operation == "runs") {
        std::vector<int> indices;
        for (size_t start = 0; start < payload.size();) {
            const size_t comma = payload.find(',', start);
            const size_t length = comma == std::string::npos ? std::string::npos : comma - start;
            indices.push_back(std::atoi(payload.substr(start, length).c_str()));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        const int first = static_cast<int>(std::atof(start_text.c_str()));
        const int end = static_cast<int>(std::atof(end_text.c_str()));
        const std::vector<std::array<int, 2>> runs =
            people_store::visible_runs(indices, 30.0, first, end);
        for (const std::array<int, 2>& run : runs)
            std::printf("run=%d,%d\n", run[0], run[1]);
        std::printf("count=%zu\n", runs.size());
        return 0;
    }
    if (operation == "write") {
        jsonlite::Value value;
        if (!jsonlite::Value::parse(payload, value, error)) {
            std::printf("error=%s\n", error.c_str());
            return 1;
        }
        if (!project::atomic_json(out_text, value, error)) {
            std::printf("error=%s\n", error.c_str());
            return 1;
        }
        std::printf("wrote=%s\n", out_text.c_str());
        return 0;
    }
    // `--op sleep` waits, and so does a bare `--project` call: the job-chain check
    // stands this binary in for a stage that takes a while.
    if (operation == "sleep" || (operation.empty() && !option(argc, argv, "--project").empty())) {
        const std::string elapsed_text = option(argc, argv, "--elapsed");
        const double elapsed = elapsed_text.empty() ? 5.0 : std::atof(elapsed_text.c_str());
        std::this_thread::sleep_for(
            std::chrono::milliseconds(static_cast<long long>(elapsed * 1000.0)));
        std::printf("slept=%.3f\n", elapsed);
        return 0;
    }
    std::fprintf(stderr, "usage: project_probe --op stat|sha256|key|child|stage|people|group|"
                         "runs|write|sleep ...\n");
    return 2;
}
