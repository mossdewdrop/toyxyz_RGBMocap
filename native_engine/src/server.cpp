// Local HTTP server for the browser front end.
//
// The application opens a browser instead of a desktop window: this process serves
// the static UI, the project listing and (from the next milestone) the pipeline
// API. It binds loopback only, prints the URL it is serving, and can open the
// default browser itself.
//
// usage: mocap_server [--port 8765] [--open] [--root <application root>]
#ifdef _WIN32
// Before every Windows header: `ws2tcpip.h` pulls in the min/max macros otherwise.
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#include <tlhelp32.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

// The names Winsock gives the socket layer, so the code below stays one text.
using SOCKET = int;
using socket_length = socklen_t;
constexpr SOCKET INVALID_SOCKET = -1;
constexpr int SD_SEND = SHUT_WR;
inline int closesocket(SOCKET socket) { return ::close(socket); }
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "artifacts.h"
#include "gnm.h"
#include "blender.h"
#include "dotenv.h"
#include "foot_records.h"
#include "gpu.h"
#include "vram.h"
#include "compute_policy.h"
#include "json.h"
#include "placement.h"
#include "platform.h"
#include "project.h"
#include "face_arkit.h"
#include "rig_map.h"
#include "scene_floor.h"
#include "services.h"
#include "transcode.h"
#include "video.h"

#ifdef _WIN32
#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "psapi.lib")
using socket_length = int;
#endif

namespace fs = std::filesystem;
using jsonlite::Value;

namespace {

constexpr const char* kVersion = "0.1.0";
constexpr int kDefaultPort = 8765;
constexpr size_t kMaxRequestBytes = 8 << 20;
// Clips are uploaded as the raw request body, so they get their own, larger bound.
constexpr size_t kMaxUploadBytes = 4ull << 30;

struct Options {
    int port = kDefaultPort;
    bool open_browser = false;
    // Whether the command line set them, so `.env` can supply the ones it did not.
    bool port_given = false;
    bool open_given = false;
    fs::path root;
    std::string tools;  // where the stage executables live; defaults under `root`
};

// -- process log -------------------------------------------------------------
//
// One file per start under `log/`, plus everything on the console: a run is long,
// and what it did has to outlive the window. Stage output is echoed here as it
// arrives, so the console shows progress instead of a single banner.

std::mutex g_log_mutex;
std::FILE* g_log_file = nullptr;

std::string stamp_now(bool with_date) {
    const std::time_t seconds = std::time(nullptr);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &seconds);
#else
    localtime_r(&seconds, &local);
#endif
    char text[40] = {0};
    std::strftime(text, sizeof(text), with_date ? "%Y%m%d-%H%M%S" : "%H:%M:%S", &local);
    return text;
}

void log_line(const std::string& text) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    const std::string line = "[" + stamp_now(false) + "] " + text + "\n";
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
    if (g_log_file != nullptr) {
        std::fwrite(line.data(), 1, line.size(), g_log_file);
        std::fflush(g_log_file);
    }
}

// Appends one line to a stage log. The page shows that file through
// `GET /api/jobs/<id>`, so a fact the run should explain itself with belongs here
// rather than only in the server's own log.
void append_job_line(const fs::path& file, const std::string& text) {
    std::ofstream out(file, std::ios::binary | std::ios::app);
    if (!out) return;
    out << text << '\n';
}

std::string log_open(const fs::path& root) {
    std::error_code code;
    const fs::path folder = root / "log";
    fs::create_directories(folder, code);
    if (!fs::is_directory(folder, code)) return {};
    fs::path file = folder / ("mocap-" + stamp_now(true) + ".log");
    // Two starts in the same second keep their own files.
    for (int suffix = 1; fs::exists(file, code) && suffix < 100; ++suffix)
        file = folder / ("mocap-" + stamp_now(true) + "-" + std::to_string(suffix) + ".log");
    g_log_file = std::fopen(file.generic_string().c_str(), "w");
    return g_log_file == nullptr ? std::string() : file.generic_string();
}

// -- resource safety ---------------------------------------------------------
//
// The desktop preference the original keeps in `config/local.json`: stop a run
// when RAM or Windows commit headroom runs out, and cap the model arena so the
// rest of the desktop keeps working. It is local, not part of a project.

#ifdef _WIN32
std::string narrow_text(const std::wstring& text);
std::wstring widen_text(const std::string& text);
#endif

// FlowHMR's per-branch RoPE table pins this; the reference refuses longer clips.
constexpr int64_t kMaxMotionFrames = 5000;

constexpr unsigned long long kGiB = 1024ull * 1024 * 1024;
constexpr unsigned long long kMiB = 1024ull * 1024;

struct MemoryFacts {
    unsigned long long available = 0;
    unsigned long long total = 0;
    unsigned long long commit = 0;  // commit limit minus commit total
    bool commit_known = false;
};

MemoryFacts read_memory() {
    MemoryFacts facts;
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) {
        facts.available = status.ullAvailPhys;
        facts.total = status.ullTotalPhys;
    }
    PERFORMANCE_INFORMATION info{};
    info.cb = sizeof(info);
    if (GetPerformanceInfo(&info, sizeof(info)) != 0) {
        facts.commit = (info.CommitLimit - info.CommitTotal) * info.PageSize;
        facts.commit_known = true;
    }
#else
    // Linux has no commit charge to read, so the guard watches available RAM.
    std::ifstream stream("/proc/meminfo");
    std::string line;
    while (std::getline(stream, line)) {
        unsigned long long value = 0;
        if (std::sscanf(line.c_str(), "MemTotal: %llu", &value) == 1) {
            facts.total = value * 1024ull;
        } else if (std::sscanf(line.c_str(), "MemAvailable: %llu", &value) == 1) {
            facts.available = value * 1024ull;
        }
    }
#endif
    return facts;
}

// Enough left for the desktop: the reference's 8 % of RAM, between 1 and 4 GiB.
unsigned long long ram_reserve(unsigned long long total) {
    if (const char* text = std::getenv("RGB_MOCAP_RAM_RESERVE_MIB")) {
        const unsigned long long mib = std::strtoull(text, nullptr, 10);
        if (mib > 0) return mib * kMiB;
    }
    const unsigned long long wanted = total * 8 / 100;
    return std::max(kGiB, std::min(4 * kGiB, wanted));
}

struct MemoryPressure {
    bool low = false;
    bool critical = false;
    std::string detail;
};

MemoryPressure memory_pressure(const MemoryFacts& facts) {
    MemoryPressure out;
    unsigned long long reserve = ram_reserve(facts.total);
    const bool available_low = facts.available < reserve;
    const bool commit_low = facts.commit_known && facts.commit < kGiB;
    if (!available_low && !commit_low) return out;
    char text[192] = {0};
    std::snprintf(text, sizeof(text), "available RAM %.2f GiB (system reserve %.2f GiB)",
                  static_cast<double>(facts.available) / kGiB,
                  static_cast<double>(reserve) / kGiB);
    out.detail = text;
    if (facts.commit_known) {
        std::snprintf(text, sizeof(text), "; Windows allocation headroom %.2f GiB",
                      static_cast<double>(facts.commit) / kGiB);
        out.detail += text;
    }
    out.low = true;
    out.critical = facts.available < 256 * kMiB || (facts.commit_known && facts.commit < 256 * kMiB);
    return out;
}

// Naming the holders turns a dead end into something the operator can fix.
std::string rank_holders(const std::map<std::string, unsigned long long>& by_name,
                         size_t limit) {
    std::vector<std::pair<unsigned long long, std::string>> ranked;
    for (const auto& item : by_name) ranked.emplace_back(item.second, item.first);
    std::sort(ranked.rbegin(), ranked.rend());
    std::string text;
    for (size_t index = 0; index < ranked.size() && index < limit; ++index) {
        if (!text.empty()) text += ", ";
        char size[48] = {0};
        std::snprintf(size, sizeof(size), " %.1f GiB",
                      static_cast<double>(ranked[index].first) / kGiB);
        text += ranked[index].second + size;
    }
    return text;
}

#ifdef _WIN32
std::string top_committers(size_t limit = 6) {
    std::map<std::string, unsigned long long> by_name;
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot != INVALID_HANDLE_VALUE) {
        PROCESSENTRY32W entry{};
        entry.dwSize = sizeof(entry);
        if (Process32FirstW(snapshot, &entry) != 0) {
            do {
                const HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE,
                                                   entry.th32ProcessID);
                if (process == nullptr) continue;
                PROCESS_MEMORY_COUNTERS_EX counters{};
                if (GetProcessMemoryInfo(process, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                                         sizeof(counters)) != 0)
                    by_name[narrow_text(entry.szExeFile)] += counters.PrivateUsage;
                CloseHandle(process);
            } while (Process32NextW(snapshot, &entry) != 0);
        }
        CloseHandle(snapshot);
    }
    return rank_holders(by_name, limit);
}
#else
std::string top_committers(size_t limit = 6) {
    // /proc/<pid>/status carries the same two facts: the name and the resident
    // size of the process.
    std::map<std::string, unsigned long long> by_name;
    std::error_code code;
    for (const auto& entry : fs::directory_iterator(
             "/proc", fs::directory_options::skip_permission_denied, code)) {
        if (code) break;
        const std::string name = entry.path().filename().generic_string();
        if (name.empty() || name.find_first_not_of("0123456789") != std::string::npos) continue;
        std::ifstream status(entry.path() / "status");
        std::string line;
        std::string process_name;
        unsigned long long resident = 0;
        while (std::getline(status, line)) {
            char value[256] = {0};
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str(), "Name: %255s", value) == 1) {
                process_name = value;
            } else if (std::sscanf(line.c_str(), "VmRSS: %llu kB", &kb) == 1) {
                resident = kb * 1024ull;
            }
        }
        if (!process_name.empty() && resident > 0) by_name[process_name] += resident;
    }
    return rank_holders(by_name, limit);
}
#endif

fs::path local_settings_path(const fs::path& root) { return root / "config" / "local.json"; }

// Only an explicit opt-out disables the guard, as in the original.
bool resource_safety_enabled(const fs::path& root) {
    if (const char* value = std::getenv("RGB_MOCAP_RESOURCE_SAFETY"))
        if (std::strcmp(value, "0") == 0) return false;
    bool found = false;
    Value settings;
    std::string error;
    if (project::read_json(local_settings_path(root).generic_string(), found, settings, error) &&
        found)
        if (const Value* value = settings.find("resource_safety"))
            if (value->is_bool()) return value->boolean();
    return true;
}

bool save_resource_safety(const fs::path& root, bool enabled, std::string& error) {
    Value settings = Value::object();
    bool found = false;
    if (project::read_json(local_settings_path(root).generic_string(), found, settings, error) &&
        found && settings.is_object()) {
        // keep whatever else the file holds
    } else {
        settings = Value::object();
        error.clear();
    }
    settings.set("resource_safety", Value(enabled));
    std::error_code code;
    fs::create_directories(local_settings_path(root).parent_path(), code);
    return project::atomic_json(local_settings_path(root).generic_string(), settings, error);
}

// The VRAM this run may use: the arena cap when one is set, else the whole card.
// `MOCAP_VRAM_BUDGET` wins over both, which is how a small card is simulated on a
// large one.
unsigned long long usable_vram(bool safety) {
    const char* hand = std::getenv("MOCAP_VRAM_BUDGET");
    if (hand != nullptr && *hand != '\0') {
        const unsigned long long asked = std::strtoull(hand, nullptr, 10);
        if (asked != 0) return asked;
    }
    const gpu::Info info = gpu::query();
    if (!info.available || info.devices.empty()) return 0;
    const unsigned long long total = info.devices[0].total_bytes;
    if (!safety) return total;
    const unsigned long long reserve = (600 + (total > 15 * kGiB ? 100 : 0)) * kMiB;
    return total > reserve ? total - reserve : 0;
}

// Sampled camera views that budget holds: the VGGT model has a fixed footprint and
// every view adds an activation set. The stage samples to fit this number.
int camera_view_budget(unsigned long long bytes) { return vram::view_budget(bytes); }

// Hands the model services the arena budget this run may use; no variable means
// "no cap", which is what an unguarded run or a CPU run wants.
void apply_gpu_budget(const fs::path& root, bool safety, bool on_gpu) {
    if (!on_gpu) {
        platform::unset_env("RGB_MOCAP_GPU_MEM_LIMIT");
        return;
    }
    // An operator override is the budget: the services inherit it as their arena
    // cap, so a run on a small card is planned and capped with the same number.
    const char* hand = std::getenv("MOCAP_VRAM_BUDGET");
    if (hand != nullptr && *hand != '\0' && std::strtoull(hand, nullptr, 10) != 0) {
        platform::set_env("RGB_MOCAP_GPU_MEM_LIMIT", hand);
        char line[192] = {0};
        std::snprintf(line, sizeof(line), "resource safety: VRAM budget %.2f GiB (MOCAP_VRAM_BUDGET)",
                      static_cast<double>(std::strtoull(hand, nullptr, 10)) / kGiB);
        log_line(line);
        return;
    }
    if (!safety) {
        platform::unset_env("RGB_MOCAP_GPU_MEM_LIMIT");
        return;
    }
    const gpu::Info info = gpu::query();
    if (!info.available || info.devices.empty()) return;
    const unsigned long long total = info.devices[0].total_bytes;
    const unsigned long long free_bytes = info.devices[0].free_bytes;
    // The cap is a share of the whole card. Budgeting from the free count instead
    // makes a crowded desktop fail a model that would otherwise fit, and ORT's
    // arena cannot grow past the cap when a later activation needs more.
    const unsigned long long reserve = (600 + (total > 15 * kGiB ? 100 : 0)) * kMiB;
    const unsigned long long limit = total > reserve ? total - reserve : 0;
    if (limit == 0) {
        platform::unset_env("RGB_MOCAP_GPU_MEM_LIMIT");
        return;
    }
    const std::string text = std::to_string(limit);
    platform::set_env("RGB_MOCAP_GPU_MEM_LIMIT", text);
    char line[192] = {0};
    std::snprintf(line, sizeof(line),
                  "resource safety: VRAM budget %.2f GiB of %.2f GiB (%.2f GiB free)",
                  static_cast<double>(limit) / kGiB, static_cast<double>(total) / kGiB,
                  static_cast<double>(free_bytes) / kGiB);
    log_line(line);
}

// Mirrors a stage log into the process log line by line, at whatever rate it grows.
class LogEcho {
public:
    explicit LogEcho(fs::path file) : file_(std::move(file)) {}

    void poll() {
        std::error_code code;
        const auto size = static_cast<long long>(fs::file_size(file_, code));
        if (code || size <= offset_) return;
        std::ifstream input(file_, std::ios::binary);
        if (!input) return;
        input.seekg(static_cast<std::streamoff>(offset_));
        std::string text(static_cast<size_t>(size - offset_), '\0');
        input.read(text.data(), static_cast<std::streamsize>(text.size()));
        offset_ = size;
        carry_ += text;
        size_t start = 0;
        for (size_t at = carry_.find('\n', start); at != std::string::npos;
             at = carry_.find('\n', start)) {
            std::string line = carry_.substr(start, at - start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) log_line("  " + line);
            start = at + 1;
        }
        carry_.erase(0, start);
    }

private:
    fs::path file_;
    long long offset_ = 0;
    std::string carry_;
};

std::string read_file(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

bool write_all(SOCKET socket, const char* data, size_t size) {
    while (size) {
        const int sent = ::send(socket, data, static_cast<int>(size), 0);
        if (sent <= 0) return false;
        data += sent;
        size -= static_cast<size_t>(sent);
    }
    return true;
}

// Walk up from the executable until the web front end is found, so the binary can
// live in build/Release, native_engine/gpu_run or the application root.
// Every IPv4 address this machine answers on, so a wildcard bind can say which URL
// to hand out instead of leaving the operator to guess.
std::vector<std::string> local_addresses() {
    std::vector<std::string> out;
    char host[256] = {0};
    if (::gethostname(host, sizeof(host)) != 0) return out;
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found = nullptr;
    if (::getaddrinfo(host, nullptr, &hints, &found) != 0) return out;
    for (addrinfo* entry = found; entry != nullptr; entry = entry->ai_next) {
        if (entry->ai_addr == nullptr) continue;
        const auto* address = reinterpret_cast<const sockaddr_in*>(entry->ai_addr);
        const auto* bytes = reinterpret_cast<const unsigned char*>(&address->sin_addr);
        if (bytes[0] == 127) continue;
        char text[INET_ADDRSTRLEN] = {0};
        if (::inet_ntop(AF_INET, &address->sin_addr, text, sizeof(text)) == nullptr) continue;
        const std::string value(text);
        if (std::find(out.begin(), out.end(), value) == out.end()) out.push_back(value);
    }
    ::freeaddrinfo(found);
    return out;
}

fs::path discover_root(const fs::path& override_root) {
    if (!override_root.empty()) return override_root;
    std::error_code error;
    fs::path current = fs::path(platform::self_dir());
    for (int depth = 0; depth < 5 && !current.empty(); ++depth) {
        if (fs::is_regular_file(current / "web" / "index.html", error)) return current;
        if (!current.has_parent_path() || current.parent_path() == current) break;
        current = current.parent_path();
    }
    return fs::path(".");
}

std::string mime_type(const std::string& extension) {
    static const std::map<std::string, std::string> types = {
        {".html", "text/html; charset=utf-8"}, {".js", "text/javascript; charset=utf-8"},
        {".mjs", "text/javascript; charset=utf-8"}, {".css", "text/css; charset=utf-8"},
        {".json", "application/json; charset=utf-8"}, {".svg", "image/svg+xml"},
        {".png", "image/png"}, {".jpg", "image/jpeg"}, {".webp", "image/webp"},
        {".ico", "image/x-icon"}, {".wasm", "application/wasm"}, {".glb", "model/gltf-binary"},
        {".gltf", "model/gltf+json"}, {".map", "application/json"},
    };
    auto item = types.find(extension);
    return item == types.end() ? "application/octet-stream" : item->second;
}

// A response body that comes from a file rather than from memory. The range is
// already resolved when it is built; the writer reads it in chunks, so a 2 GB
// export costs the same RAM as a 2 KB one and the first byte leaves at once.
struct Stream {
    fs::path path;
    long long offset = 0;
    long long length = 0;
    // The file is temporary (a freshly built archive): remove it once it has been
    // sent, including when the client goes away in the middle.
    bool remove_after = false;
    // Opened before the head is written, so a file that vanished between the size
    // check and now still becomes a 404 instead of a truncated 200.
    std::unique_ptr<platform::SequentialFile> file;
};

struct Response {
    int status = 200;
    std::string content_type = "application/json; charset=utf-8";
    std::string body;
    std::unique_ptr<Stream> stream;
    std::vector<std::pair<std::string, std::string>> headers;

    long long content_length() const {
        return stream != nullptr ? stream->length : static_cast<long long>(body.size());
    }
};

// The request headers a file response answers to: what part is wanted and which
// version the client already holds.
struct Conditionals {
    std::string range;
    std::string if_none_match;
    std::string if_range;
};

Response json_response(Value value, int status = 200) {
    Response response;
    response.status = status;
    response.body = value.dump();
    return response;
}

Response error_response(int status, const std::string& message) {
    Value body = Value::object();
    body.set("error", message);
    return json_response(std::move(body), status);
}

// An error the page can say in its own language: `message` stays the English
// fallback, `code` names an i18n key and `params` supplies its placeholders.
Response error_response(int status, const std::string& message, const std::string& code,
                        const Value& params) {
    Value body = Value::object();
    body.set("error", message);
    body.set("code", code);
    body.set("params", params);
    return json_response(std::move(body), status);
}

const char* status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 206: return "Partial Content";
        case 304: return "Not Modified";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 416: return "Range Not Satisfiable";
        case 422: return "Unprocessable Content";
        case 500: return "Internal Server Error";
        default: return "OK";
    }
}



// Every person's boxes for the clip overlay. `people/person_000N/tracking.npz`
// holds one row per frame; frames the tracker did not see stay null.
struct TrackingDocument {
    bool ok = false;
    std::string error;
    Value value;
};

// One person's table, named in `people.json`.
struct PersonTracking {
    int id = 0;
    std::string name;
    std::string color;
    std::string source;
};

float tracking_value(const artifacts::Array* array, size_t index) {
    if (array == nullptr) return 0.0f;
    switch (array->dtype) {
        case artifacts::Dtype::F64: return static_cast<float>(array->f64()[index]);
        case artifacts::Dtype::I64: return static_cast<float>(array->i64()[index]);
        case artifacts::Dtype::Bool: return array->u8()[index] ? 1.0f : 0.0f;
        default: return array->f32()[index];
    }
}

// Projects written before the people folder layout keep one `person_NNN`
// directory at the root. Nothing is moved on open: the port reads that layout
// and writes the current one the next time the project is reconstructed.
std::vector<std::pair<int, std::string>> legacy_people(const fs::path& folder) {
    std::vector<std::pair<int, std::string>> found;
    std::error_code code;
    for (const auto& entry : fs::directory_iterator(folder, code)) {
        if (code || !entry.is_directory()) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("person_", 0) != 0) continue;
        const std::string digits = name.substr(7);
        if (digits.empty() ||
            !std::all_of(digits.begin(), digits.end(),
                         [](unsigned char character) { return std::isdigit(character); }))
            continue;
        found.emplace_back(std::atoi(digits.c_str()), name);
    }
    std::sort(found.begin(), found.end());
    return found;
}

// `slot == 0` means "the first person on disk". The name stays relative to the
// project so it can be joined or validated like a manifest's `preview`.
std::string legacy_person_folder(const fs::path& folder, int slot) {
    const std::vector<std::pair<int, std::string>> people = legacy_people(folder);
    if (people.empty()) return {};
    if (slot == 0) return people.front().second;
    for (const auto& person : people)
        if (person.first == slot) return person.second;
    return {};
}

TrackingDocument read_tracking(const fs::path& folder) {
    TrackingDocument out;
    // A take carries its own trimmed table at its root and names its person in
    // its manifest; a full project points at the active person's folder.
    const fs::path own = folder / "tracking.npz";
    std::error_code present;
    const bool local = fs::is_regular_file(own, present);
    bool found = false;
    std::string error;
    int active = 1;
    std::string source = own.generic_string();
    std::vector<PersonTracking> persons;
    Value body;
    if (!project::read_json((folder / "project.json").generic_string(), found, body, error)) {
        out.error = "no project";
        return out;
    }
    if (local) {
        if (const Value* id = body.find("person_id"))
            if (id->is_integer()) active = static_cast<int>(id->integer64());
    } else if (!fs::is_regular_file(folder / "people.json", present)) {
        std::string legacy;
        if (const Value* id = body.find("person_id"))
            if (id->is_integer()) legacy = legacy_person_folder(folder, id->integer());
        if (legacy.empty()) legacy = legacy_person_folder(folder, 0);
        if (legacy.empty()) {
            out.error = "no people";
            return out;
        }
        if (const Value* id = body.find("person_id"))
            if (id->is_integer()) active = static_cast<int>(id->integer64());
        source = (folder / legacy / "tracking.npz").generic_string();
    } else {
        Value people;
        if (!project::read_json((folder / "people.json").generic_string(), found, people,
                                error) ||
            !found) {
            out.error = "no people";
            return out;
        }
        if (const Value* value = people.find("active"))
            if (value->is_integer()) active = static_cast<int>(value->integer64());
        std::string preview;
        if (const Value* list = people.find("people")) {
            for (const Value& person : list->items()) {
                const Value* number = person.find("id");
                const Value* guard = person.find("preview");
                if (number == nullptr || guard == nullptr || !guard->is_string()) continue;
                std::string manifest;
                if (!project::safe_child(folder.generic_string(), guard->text(), manifest))
                    continue;
                PersonTracking entry;
                entry.id = static_cast<int>(number->integer64());
                if (const Value* name = person.find("name")) entry.name = name->text();
                if (const Value* color = person.find("color")) entry.color = color->text();
                entry.source = (fs::path(manifest) / "tracking.npz").generic_string();
                persons.push_back(entry);
                if (entry.id == active) preview = entry.source;
            }
        }
        if (preview.empty()) {
            out.error = "no tracking";
            return out;
        }
        source = preview;
    }
    artifacts::Archive archive;
    if (!artifacts::load_any(source, archive, error)) {
        out.error = "no tracking";
        return out;
    }
    const artifacts::Array* boxes = archive.find("boxes");
    if (boxes == nullptr || boxes->shape.size() < 2) {
        out.error = "no tracking";
        return out;
    }
    Value document = Value::object();
    if (const Value* width = body.find("width")) document.set("width", *width);
    if (const Value* height = body.find("height")) document.set("height", *height);
    // The window the stages ran on. people_stage writes each person's table over
    // that window, so the rows already start at its first frame; a table that
    // covers the whole clip (the earlier layout) is sliced down to it instead.
    size_t window_begin = 0;
    size_t window_length = 0;
    if (const Value* window = body.find("person_frames")) {
        const auto& bounds = window->items();
        if (window->is_array() && bounds.size() == 2 && bounds[0].integer64() >= 0 &&
            bounds[1].integer64() > bounds[0].integer64()) {
            window_begin = static_cast<size_t>(bounds[0].integer64());
            window_length = static_cast<size_t>(bounds[1].integer64() - bounds[0].integer64());
        }
    }
    const auto window_of = [&](size_t total, size_t* from, size_t* take) {
        *from = 0;
        *take = total;
        if (window_length == 0) return;
        if (total <= window_length) {
            *take = std::min(total, window_length);
            return;
        }
        *from = std::min(window_begin, total);
        *take = std::min(window_length, total - *from);
    };
    // One table's boxes over its own window, as the page indexes them.
    const auto window_boxes = [&](const artifacts::Archive& table, Value* boxes_out,
                                  Value* seen_out) {
        const artifacts::Array* boxes = table.find("boxes");
        const artifacts::Array* observed = table.find("observed");
        const size_t total = boxes == nullptr || boxes->shape.size() < 2
                                 ? 0
                                 : static_cast<size_t>(boxes->shape[0]);
        size_t first = 0, count = 0;
        window_of(total, &first, &count);
        Value list = Value::array();
        Value seen = Value::array();
        for (size_t index = 0; index < count; ++index) {
            const size_t frame = first + index;
            const bool visible = observed != nullptr && tracking_value(observed, frame) > 0.5f;
            seen.push(Value(visible));
            if (!visible) {
                list.push(Value());
                continue;
            }
            Value box = Value::array();
            for (size_t axis = 0; axis < 4; ++axis)
                box.push(Value(static_cast<double>(tracking_value(boxes, frame * 4 + axis))));
            list.push(std::move(box));
        }
        *boxes_out = std::move(list);
        *seen_out = std::move(seen);
    };
    Value list, seen;
    window_boxes(archive, &list, &seen);
    const size_t frames = list.items().size();
    document.set("frames", Value(static_cast<int64_t>(frames)));
    document.set("person", Value(active));
    size_t first = 0, ignored = 0;
    window_of(static_cast<size_t>(boxes->shape[0]), &first, &ignored);
    document.set("first", Value(static_cast<int64_t>(first)));
    document.set("observed", std::move(seen));
    document.set("boxes", std::move(list));
    // Every person's boxes too, so the overlay can show who is who; the active
    // person's stay in the top level fields for the older readers.
    if (!persons.empty()) {
        Value everyone = Value::array();
        for (const PersonTracking& person : persons) {
            artifacts::Archive table;
            std::string read_error;
            if (!artifacts::load_any(person.source, table, read_error)) continue;
            Value boxes_out, seen_out;
            window_boxes(table, &boxes_out, &seen_out);
            Value entry = Value::object();
            entry.set("id", Value(int64_t{person.id}));
            entry.set("name", Value(person.name));
            entry.set("color", Value(person.color));
            entry.set("observed", std::move(seen_out));
            entry.set("boxes", std::move(boxes_out));
            everyone.push(std::move(entry));
        }
        document.set("people", std::move(everyone));
    }
    out.ok = true;
    out.value = std::move(document);
    return out;
}

// A project reference: a plain id, or any `<...>/takes/<window>` path, because a
// person's takes live in their own folder (`people/person_0001/takes/...`). Every
// segment has to be safe, so a reference can never leave the projects folder.
fs::path project_folder(const fs::path& root, const std::string& ref) {
    const auto safe = [](const std::string& piece) {
        return !piece.empty() && piece.find("..") == std::string::npos &&
               piece.find('/') == std::string::npos && piece.find('\\') == std::string::npos;
    };
    std::vector<std::string> pieces;
    size_t at = 0;
    while (true) {
        const size_t hit = ref.find('/', at);
        pieces.push_back(ref.substr(at, hit == std::string::npos ? std::string::npos : hit - at));
        if (hit == std::string::npos) break;
        at = hit + 1;
    }
    for (const std::string& piece : pieces)
        if (!safe(piece)) return fs::path();
    if (pieces.size() == 1) return root / "projects" / pieces[0];
    if (pieces.size() < 3 || pieces[pieces.size() - 2] != "takes") return fs::path();
    fs::path path = root / "projects";
    for (const std::string& piece : pieces) path /= piece;
    return path;
}

// An uploaded character file, by name: the upload itself, or the model of that name inside a
// zipped character folder the importer unpacked beside it. A zip is how one upload carries a PMX
// and the textures beside it, so the model inside has to stay addressable by its own name.
// Uploads land in the shared library's `.incoming`, so this takes the root, not a project.
fs::path uploaded_model(const fs::path& root, const std::string& name, std::error_code& code) {
    const fs::path direct = root / "characters" / ".incoming" / name;
    if (fs::is_regular_file(direct, code)) return direct;
    std::error_code walk;
    for (const auto& entry :
         fs::recursive_directory_iterator(root / "characters" / ".incoming", walk)) {
        if (walk) break;
        if (!entry.is_regular_file(walk)) continue;
        if (entry.path().filename().generic_string() == name) return entry.path();
    }
    return {};
}

// A character assembled from a model on the server: its import record names the file the
// import actually ran on (`model`, a zip's own PMX) or, failing that, the upload it came from
// (`source`, which for a zip is not a model at all). The export route, the VMD route and the
// blend job all resolve a character this way, because an assembled character need not be an
// upload — a folder on the server is a valid origin, and `.incoming` never sees it.
// characters live in the shared library, not per project, so these take the root.
fs::path character_model(const fs::path& root, const std::string& id, std::string& error) {
    const fs::path home = root / "characters" / id;
    std::error_code code;
    if (id.empty() || id.find('/') != std::string::npos ||
        id.find('\\') != std::string::npos || id.find("..") != std::string::npos ||
        id == "." || !fs::is_directory(home, code)) {
        error = "no such character: " + id;
        return {};
    }
    bool found = false;
    Value origin;
    std::string ignored;
    if (!project::read_json((home / "import.json").generic_string(), found, origin, ignored) ||
        !found || !origin.is_object()) {
        error = "that character recorded no import: " + id;
        return {};
    }
    // rig.json and map.json are what the downstream stages read; a folder without them was
    // never finished assembling.
    for (const char* name : {"rig.json", "map.json"})
        if (!fs::is_regular_file(home / name, code)) {
            error = std::string("that character is not assembled (no ") + name + "): " + id;
            return {};
        }
    std::string recorded;
    if (const Value* from = origin.find("model"))
        if (from->is_string()) recorded = from->text();
    if (recorded.empty() && origin.find("source") != nullptr &&
        origin.find("source")->is_string())
        recorded = origin.find("source")->text();
    if (recorded.empty()) {
        error = "that character recorded no source model: " + id;
        return {};
    }
    if (!fs::is_regular_file(fs::path(recorded), code)) {
        error = "the character's model file is missing: " + recorded +
                "; re-import the character";
        return {};
    }
    return fs::path(recorded);
}

// How many of an assembled character's shape keys this stage can drive: the rig's recorded
// shape-key names against the ARKit vocabulary and the MMD aliases, compared side-aware —
// a VRM ships ARKit's own names, a PMX Japanese morph names, and both count when they map
// onto a channel. Zero is a face the stage has nothing to say to.
int character_face_count(const fs::path& root, const std::string& id) {
    bool found = false;
    Value rig;
    std::string ignored;
    if (!project::read_json((root / "characters" / id / "rig.json").generic_string(), found,
                            rig, ignored) ||
        !found || !rig.is_object())
        return 0;
    const Value* meshes = rig.find("meshes");
    if (meshes == nullptr) return 0;
    std::set<std::string> spoken;
    for (const std::string& name : face_arkit::canonical()) spoken.insert(face_arkit::key(name));
    for (const face_arkit::MmdMorph& morph : face_arkit::mmd_morphs())
        spoken.insert(face_arkit::key(morph.morph));
    std::set<std::string> seen;
    int count = 0;
    for (const Value& mesh : meshes->items()) {
        if (!mesh.is_object()) continue;
        const Value* keys = mesh.find("shape_keys");
        if (keys == nullptr) continue;
        for (const Value& key : keys->items()) {
            if (!key.is_string()) continue;
            const std::string flat = face_arkit::key(key.text());
            if (spoken.count(flat) == 0) continue;
            if (seen.insert(flat).second) ++count;
        }
    }
    return count;
}

// The character id a model's file name becomes: the stem with the bytes a path
// cannot carry flattened to underscores. Import, lookup and the startup migration
// all derive it this way, so the same file always lands in the same library folder.
std::string character_id_for(const std::string& stem) {
    std::string id;
    id.reserve(stem.size());
    for (char c : stem) {
        const unsigned char b = static_cast<unsigned char>(c);
        if (b < 0x20 || b == 0x7f || std::strchr("/\\:*?\"<>|", c) != nullptr)
            id += '_';
        else
            id += c;
    }
    while (!id.empty() && (id.back() == '.' || id.back() == ' ')) id.pop_back();
    return id;
}

// One-time adoption of per-project characters into the shared library. Characters
// used to be imported into `projects/<pid>/characters/<id>/`; those folders hold the
// rig, the map and the textures every project should share now, while the take
// artifacts beside them stay per project. Same-volume renames keep file stats, so
// take receipts stay valid; anything that fails (a file held open on Windows) is
// logged and retried on the next start. Runs before the listener comes up, so no
// request can race it.
void share_library(const fs::path& root) {
    std::error_code code;
    const fs::path library = root / "characters";
    const fs::path projects = root / "projects";
    if (!fs::is_directory(projects, code)) return;
    fs::create_directories(library / ".incoming", code);
    fs::create_directories(library / ".trash", code);
    code.clear();
    for (const auto& project_entry : fs::directory_iterator(projects, code)) {
        if (code) {
            code.clear();
            break;
        }
        if (!project_entry.is_directory(code)) {
            code.clear();
            continue;
        }
        const std::string pid = project_entry.path().filename().generic_string();
        if (!pid.empty() && pid[0] == '.') continue;
        const fs::path old_characters = project_entry.path() / "characters";
        if (!fs::is_directory(old_characters, code)) {
            code.clear();
            continue;
        }

        // Loose uploads and the trash first: the path rewrites below need the new
        // `.incoming` in place before any import.json is made to point at it.
        for (const char* slot : {".incoming", ".trash"}) {
            const fs::path from = old_characters / slot;
            if (!fs::is_directory(from, code)) {
                code.clear();
                continue;
            }
            std::vector<fs::path> entries;
            for (const auto& entry : fs::directory_iterator(from, code)) {
                if (code) break;
                entries.push_back(entry.path());
            }
            code.clear();
            for (const fs::path& item : entries) {
                const std::string name = item.filename().generic_string();
                fs::path target = library / slot / name;
                if (std::string(slot) == ".trash")
                    target = library / ".trash" / (pid + "-" + name);
                if (fs::exists(target, code)) {
                    code.clear();
                    continue;
                }
                fs::rename(item, target, code);
                if (code) {
                    log_line("character library: cannot move " + item.generic_string() + ": " +
                             code.message());
                    code.clear();
                }
            }
        }

        std::vector<fs::path> folders;
        for (const auto& entry : fs::directory_iterator(old_characters, code)) {
            if (code) break;
            if (!entry.is_directory(code)) {
                code.clear();
                continue;
            }
            const std::string name = entry.path().filename().generic_string();
            if (!name.empty() && name[0] == '.') continue;
            folders.push_back(entry.path());
        }
        code.clear();
        for (const fs::path& home : folders) {
            const std::string id = home.filename().generic_string();
            if (!fs::is_regular_file(home / "rig.json", code)) {
                code.clear();
                continue;
            }
            const fs::path into = library / id;
            if (fs::is_regular_file(into / "rig.json", code)) {
                code.clear();
                log_line("character library: " + id + " is already in the library; the copy in "
                         "project " + pid + " stays in place and is no longer read");
                continue;
            }
            std::error_code make;
            fs::create_directories(into, make);
            make.clear();
            bool moved = true;
            for (const char* name :
                 {"rig.json", "rig.bin", "map.json", "import.json", "character.glb", "glb.json"}) {
                std::error_code one;
                if (!fs::is_regular_file(home / name, one)) continue;
                fs::rename(home / name, into / name, one);
                if (one) {
                    log_line("character library: cannot move " + (home / name).generic_string() +
                             ": " + one.message());
                    moved = false;
                }
            }
            std::error_code tex;
            if (fs::is_directory(home / "textures", tex)) {
                std::error_code one;
                fs::rename(home / "textures", into / "textures", one);
                if (one) {
                    log_line("character library: cannot move " +
                             (home / "textures").generic_string() + ": " + one.message());
                    moved = false;
                }
            }
            tex.clear();
            if (moved) log_line("character library: adopted " + id + " from project " + pid);
        }

        // Paths recorded before the adoption. Rewrite only where the file really sits
        // now, so a character whose move failed keeps its old, still-correct record.
        const std::string old_prefix = (old_characters / ".incoming").generic_string() + "/";
        // Uploads were recorded the way they arrived: absolute, or root-relative with a
        // leading "./". Try each spelling so a record dangles only when its file truly
        // did not move.
        const std::string rel_prefix = (fs::path("projects") / pid / "characters" / ".incoming")
                                           .generic_string() +
                                       "/";
        const std::string dot_prefix = "./" + rel_prefix;
        auto strip_prefix = [&](const std::string& text) -> std::string {
            for (const std::string* prefix : {&old_prefix, &dot_prefix, &rel_prefix})
                if (text.rfind(*prefix, 0) == 0) return text.substr(prefix->size());
            return {};
        };
        auto rewrite = [&](const fs::path& file, const std::vector<const char*>& keys) {
            bool found = false;
            Value document;
            std::string error;
            if (!project::read_json(file.generic_string(), found, document, error) || !found ||
                !document.is_object())
                return;
            bool changed = false;
            for (const char* key : keys)
                if (const Value* field = document.find(key))
                    if (field->is_string()) {
                        const std::string rest = strip_prefix(field->text());
                        if (rest.empty()) continue;
                        const fs::path moved = library / ".incoming" / rest;
                        std::error_code probe;
                        if (fs::is_regular_file(moved, probe)) {
                            document.set(key, Value(moved.generic_string()));
                            changed = true;
                        }
                    }
            if (changed) project::atomic_json(file.generic_string(), document, error);
        };
        for (const fs::path& home : folders) {
            const fs::path record = library / home.filename().generic_string() / "import.json";
            if (fs::is_regular_file(record, code)) rewrite(record, {"source", "model"});
            code.clear();
        }
        // project.json nests its upload paths under "export"; rewrite those in place.
        const fs::path manifest = project_entry.path() / "project.json";
        if (fs::is_regular_file(manifest, code)) {
            bool found = false;
            Value document;
            std::string error;
            if (project::read_json(manifest.generic_string(), found, document, error) && found &&
                document.is_object()) {
                bool changed = false;
                if (const Value* exported = document.find("export"))
                    if (exported->is_object()) {
                        Value record = *exported;
                        for (const char* key : {"pmx", "face_head"})
                            if (const Value* field = record.find(key))
                                if (field->is_string()) {
                                    const std::string rest = strip_prefix(field->text());
                                    if (rest.empty()) continue;
                                    const fs::path moved = library / ".incoming" / rest;
                                    std::error_code probe;
                                    if (fs::is_regular_file(moved, probe)) {
                                        record.set(key, Value(moved.generic_string()));
                                        changed = true;
                                    }
                                }
                        if (changed) document.set("export", std::move(record));
                    }
                if (changed) project::atomic_json(manifest.generic_string(), document, error);
            }
            code.clear();
        }
    }
}

// What a stage read and the settings it ran with. Equal fingerprints mean the
// recorded result still describes this project, the reference's content check.
std::string stage_fingerprint(const fs::path& project, const std::string& stage) {
    std::string payload = "v1|" + stage;
    const auto add_file = [&payload](const char* label, const fs::path& path) {
        project::Stat stamp;
        payload += "|";
        payload += label;
        if (project::file_stat(path.generic_string(), stamp))
            payload += "=" + std::to_string(stamp.size) + ":" + std::to_string(stamp.modified);
        else
            payload += "=missing";
    };
    add_file("clip", project / "input.mp4");
    if (stage == "people" || stage == "flowhmr") {
        add_file("observations", project / "people" / "observations.npz");
    } else if (stage == "hand_refine") {
        add_file("prediction", project / "flow_prediction.npz");
        add_file("hand_boxes", project / "flow_hand_boxes.npy");
    } else if (stage == "correct") {
        add_file("prediction", project / "flow_prediction.npz");
        add_file("hamer", project / "flow_hamer_prediction.npz");
    } else if (stage == "flow_export" || stage == "motion_mesh") {
        add_file("corrected", project / "corrected_initial.npz");
    }
    bool found = false;
    jsonlite::Value state;
    std::string error;
    if (project::read_json((project / "project.json").generic_string(), found, state, error) &&
        found) {
        for (const char* key : {"flow_options", "correction", "export", "person_frames"}) {
            if (const Value* value = state.find(key))
                payload += "|" + std::string(key) + "=" + value->dump();
        }
    }
    return project::digest_text(payload).substr(0, 16);
}

// Where one person's motion lives: their own `motion/` folder (this port), the
// newest take (the reference keeps every reconstructed interval as a take), or
// the legacy `person_NNN` folder at the project root.
fs::path person_motion_path(const fs::path& project, int slot, const std::string& name) {
    char folder[24] = {0};
    std::snprintf(folder, sizeof(folder), "person_%04d", slot);
    std::error_code code;
    const fs::path base = project / "people" / folder;
    fs::path candidate = base / "motion" / name;
    if (fs::is_regular_file(candidate, code)) return candidate;
    std::vector<fs::path> windows;
    for (const auto& entry : fs::directory_iterator(base / "takes", code)) {
        if (code || !entry.is_directory()) continue;
        windows.push_back(entry.path());
    }
    std::sort(windows.begin(), windows.end());
    for (auto it = windows.rbegin(); it != windows.rend(); ++it) {
        candidate = *it / name;
        if (fs::is_regular_file(candidate, code)) return candidate;
    }
    const std::string legacy = legacy_person_folder(project, slot);
    if (!legacy.empty()) {
        candidate = project / legacy / name;
        if (fs::is_regular_file(candidate, code)) return candidate;
    }
    return {};
}

// The one camera every placed actor is viewed with: the anchor take's camera, its
// heading folded out, standing at the shared camera height. Mirrors
// `flow_scene.prepare_cameras`; false when the scene has no placement yet.
// The one camera every placed actor is viewed with, in the form
// `flow_scene.prepare_cameras` publishes: the anchor take's camera with its own
// heading folded out, standing at the shared camera height.
struct SceneCamera {
    bool ok = false;
    double view[16] = {0};   // world-to-camera, OpenCV axes
    double height = 0.0;
    double intrinsics[9] = {0};
    int anchor_id = 0;
    double rotation[9] = {0};
};

SceneCamera resolve_scene_camera(const fs::path& project) {
    SceneCamera scene;
    std::error_code code;
    artifacts::Archive camera;
    std::string error;
    if (!artifacts::load_any((project / "flow_camera.npz").generic_string(), camera, error))
        return scene;
    const artifacts::Array* track = camera.find("camera_RT_yup");
    if (track == nullptr || track->dtype != artifacts::Dtype::F32 || track->count() < 16)
        return scene;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            scene.rotation[row * 3 + column] =
                static_cast<double>(track->f32()[row * 4 + column]);
    {
        Value state;
        bool found = false;
        std::string ignored;
        if (project::read_json((project / "project.json").generic_string(), found, state, ignored) &&
            found) {
            if (const Value* owner = state.find("root_person"))
                if (owner->is_integer()) scene.anchor_id = static_cast<int>(owner->integer64());
        }
    }
    std::vector<int> ids;
    {
        Value people;
        bool found = false;
        std::string ignored;
        if (project::read_json((project / "people.json").generic_string(), found, people,
                               ignored) &&
            found) {
            if (const Value* list = people.find("people"))
                for (const Value& person : list->items()) {
                    const Value* id = person.find("id");
                    if (id != nullptr && id->is_integer())
                        ids.push_back(static_cast<int>(id->integer64()));
                }
        }
    }
    // Equal-actor median of the fitted camera heights; one take per actor here, so
    // each actor contributes its own estimate.
    std::vector<double> heights;
    for (const int id : ids) {
        fs::path record = person_motion_path(project, id, "flow_world.json");
        if (id == scene.anchor_id && fs::is_regular_file(project / "flow_world.json", code))
            record = project / "flow_world.json";
        if (record.empty()) continue;
        Value placement_record;
        bool found = false;
        std::string ignored;
        if (!project::read_json(record.generic_string(), found, placement_record, ignored) ||
            !found)
            continue;
        const Value* height = placement_record.find("camera_height");
        if (height != nullptr && height->is_number()) heights.push_back(height->number());
        // The intrinsics the anchors were measured with; every actor shares them.
        if (scene.intrinsics[0] == 0.0) {
            if (const Value* intrinsic = placement_record.find("intrinsics"))
                if (intrinsic->is_array() && intrinsic->items().size() == 3) {
                    int row = 0;
                    for (const Value& line : intrinsic->items()) {
                        if (!line.is_array() || line.items().size() != 3 || row > 2) break;
                        int column = 0;
                        for (const Value& number : line.items()) {
                            if (column > 2) break;
                            scene.intrinsics[row * 3 + column] = number.number();
                            ++column;
                        }
                        ++row;
                    }
                }
        }
    }
    if (heights.empty()) return scene;
    std::sort(heights.begin(), heights.end());
    const size_t middle = heights.size() / 2;
    scene.height = heights.size() % 2 == 1
                       ? heights[middle]
                       : (heights[middle - 1] + heights[middle]) * 0.5;
    std::string camera_error;
    scene.ok = placement::scene_camera(scene.rotation, scene.height, scene.view, camera_error);
    return scene;
}

bool scene_view(const fs::path& project, double view[16]) {
    const SceneCamera scene = resolve_scene_camera(project);
    if (!scene.ok) return false;
    std::memcpy(view, scene.view, sizeof(scene.view));
    return true;
}

// The scene camera as the reference keeps it: `scene_camera.json` in the take that
// carries the camera and `people_scene.json` at the scene root. The page reads the
// same numbers from `/cameras.json`, which derives them; these files exist so the
// layout and any outside reader see what the reference sees.
bool write_scene_camera(const fs::path& root, const fs::path& project, std::string& error) {
    const SceneCamera scene = resolve_scene_camera(project);
    if (!scene.ok) return false;
    Value sources = Value::object();
    for (const char* name : {"flow_camera.npz", "people.json", "flow_world.json"}) {
        project::Stat stamp;
        if (!project::file_stat((project / name).generic_string(), stamp)) continue;
        Value entry = Value::array();
        entry.push(Value(int64_t{static_cast<int64_t>(stamp.size)}));
        entry.push(Value(int64_t{static_cast<int64_t>(stamp.modified)}));
        sources.set(name, std::move(entry));
    }
    Value model = Value::array();
    {
        project::Stat stamp;
        if (project::file_stat((root / "models" / "body_models" / "smplh" / "neutral" / "model.npz")
                                   .generic_string(),
                               stamp)) {
            model.push(Value(int64_t{static_cast<int64_t>(stamp.size)}));
            model.push(Value(int64_t{static_cast<int64_t>(stamp.modified)}));
        }
    }
    const auto matrix = [](const double* values, int rows, int columns) {
        Value out = Value::array();
        for (int row = 0; row < rows; ++row) {
            Value line = Value::array();
            for (int column = 0; column < columns; ++column)
                line.push(Value(values[row * columns + column]));
            out.push(std::move(line));
        }
        return out;
    };
    Value camera_record = Value::object();
    camera_record.set("version", Value(int64_t{2}));
    camera_record.set("source_model", Value("flowhmr"));
    camera_record.set("sources", sources);
    camera_record.set("model", model);
    camera_record.set("world_to_camera", matrix(scene.view, 4, 4));
    camera_record.set("K", matrix(scene.intrinsics, 3, 3));
    camera_record.set("htd_compatible", Value(false));
    camera_record.set("placement_version", Value(int64_t{2}));
    camera_record.set("camera_height", Value(scene.height));
    camera_record.set("method",
                      Value("Shared FlowHMR WV world; SAM XZ placement; common camera "
                            "height; native body height"));
    // The take that carries the camera is the one at the project root.
    const std::string camera_text = (project / "scene_camera.json").generic_string();
    if (!project::atomic_json(camera_text, camera_record, error)) return false;
    Value scene_record = Value::object();
    scene_record.set("version", Value(int64_t{2}));
    Value input = Value::array();
    {
        project::Stat receipt;
        if (project::media_receipt(project.generic_string(), receipt)) {
            input.push(Value(int64_t{static_cast<int64_t>(receipt.size)}));
            input.push(Value(int64_t{static_cast<int64_t>(receipt.modified)}));
        }
    }
    scene_record.set("input", std::move(input));
    scene_record.set("anchor", Value("."));
    scene_record.set("anchor_id", Value(int64_t{scene.anchor_id}));
    scene_record.set("world_to_camera", matrix(scene.view, 4, 4));
    scene_record.set("sources", sources);
    scene_record.set("floor", Value(0.0));
    scene_record.set("K", matrix(scene.intrinsics, 3, 3));
    scene_record.set("camera_mode", Value("shared_rotation"));
    scene_record.set("scale", Value(1.0));
    scene_record.set("placement_version", Value(int64_t{2}));
    scene_record.set("camera_height", Value(scene.height));
    return project::atomic_json((project / "people_scene.json").generic_string(), scene_record,
                                error);
}

// A person's name as a file stem, the way `person_names.export_stem` does it:
// characters Windows forbids become underscores, trailing dots and spaces go,
// and a reserved device name is prefixed so the file can still be written.
std::string sanitized_stem(const std::string& name) {
    std::string stem;
    for (const char character : name) {
        const bool bad = std::string("<>:\"/\\|?*").find(character) != std::string::npos;
        stem.push_back(bad ? '_' : character);
    }
    while (!stem.empty() && (stem.back() == ' ' || stem.back() == '.')) stem.pop_back();
    const size_t first = stem.find_first_not_of(' ');
    if (first != std::string::npos) stem.erase(0, first);
    if (stem.empty()) return "Person";
    std::string head = stem.substr(0, stem.find('.'));
    for (char& character : head)
        character = static_cast<char>(std::toupper(static_cast<unsigned char>(character)));
    static const char* kReserved[] = {"CON", "PRN", "AUX", "NUL"};
    bool reserved = false;
    for (const char* word : kReserved) reserved = reserved || head == word;
    for (int number = 1; number <= 9 && !reserved; ++number) {
        reserved = head == "COM" + std::to_string(number) || head == "LPT" + std::to_string(number);
    }
    return reserved ? "_" + stem : stem;
}

// What a download is called: the active person's name, and for a take its number
// inside that person's list, exactly like the reference's source export.
std::string download_filename(const fs::path& folder, int slot, const std::string& file) {
    bool found = false;
    std::string error;
    Value state;
    project::read_json((folder / "project.json").generic_string(), found, state, error);
    fs::path group = folder;
    std::string own;
    if (found) {
        if (const Value* id = state.find("person_id"))
            if (id->is_integer()) slot = static_cast<int>(id->integer64());
        if (const Value* relative = state.find("people_root")) {
            if (relative->is_string()) {
                std::error_code code;
                group = fs::weakly_canonical(folder / relative->text(), code);
                if (code) group = folder;
                own = fs::relative(folder, group, code).generic_string();
                if (code) own.clear();
            }
        }
    }
    std::string name;
    int take_number = 0;
    Value people;
    if (project::read_json((group / "people.json").generic_string(), found, people, error) &&
        found) {
        if (slot <= 0)
            if (const Value* active = people.find("active"))
                if (active->is_integer()) slot = static_cast<int>(active->integer64());
        if (slot <= 0) slot = 1;
        if (const Value* list = people.find("people")) {
            for (const Value& person : list->items()) {
                const Value* id = person.find("id");
                if (id == nullptr || !id->is_integer() || id->integer() != slot) continue;
                if (const Value* label = person.find("name")) name = label->text();
                if (const Value* takes = person.find("takes")) {
                    int index = 0;
                    for (const Value& take : takes->items()) {
                        ++index;
                        const Value* path = take.find("project");
                        if (path != nullptr && !own.empty() && path->text() == own)
                            take_number = index;
                    }
                }
            }
        }
    }
    if (name.empty() && slot > 0) name = "Person " + std::to_string(slot);
    std::string stem = sanitized_stem(name);
    if (take_number > 0) {
        char suffix[16] = {0};
        std::snprintf(suffix, sizeof(suffix), "_take_%02d", take_number);
        stem += suffix;
    }
    return stem + fs::path(file).extension().string();
}

// One project directory: the manifest plus whatever stages were recorded in it.
// `id` is the path relative to `root/projects`, so a take reads `demo/takes/30_42`.
Value describe_project(const fs::path& root, const fs::path& directory) {
    Value project = Value::object();
    // The id is the path under `projects/` as it was asked for. `fs::relative` resolves
    // symlinks and junctions first, so a project mounted into `projects/` from another drive
    // came back as `../../…` — an id every sub-route refuses, handed to a page that then shows
    // the project as open with nothing in it.
    fs::path relative;
    {
        const fs::path base = (root / "projects").lexically_normal();
        const fs::path whole = directory.lexically_normal();
        auto base_it = base.begin();
        auto whole_it = whole.begin();
        while (base_it != base.end() && whole_it != whole.end() && *base_it == *whole_it) {
            ++base_it;
            ++whole_it;
        }
        if (base_it == base.end())
            for (; whole_it != whole.end(); ++whole_it) relative /= *whole_it;
    }
    if (relative.empty()) {
        std::error_code rel_code;
        relative = fs::relative(directory, root / "projects", rel_code);
        if (rel_code || relative.empty()) relative = directory.filename();
    }
    project.set("id", relative.generic_string());
    project.set("rel", relative.generic_string());
    project.set("path", directory.generic_string());
    const fs::path manifest = directory / "project.json";
    Value state;
    std::string error;
    if (!fs::is_regular_file(manifest) || !Value::parse(read_file(manifest), state, error))
        return project;
    if (const Value* name = state.find("name")) project.set("name", name->text());
    // Which person the root motion belongs to (written by the reconstruction).
    if (const Value* root_person = state.find("root_person"))
        project.set("root_person", *root_person);
    for (const char* key : {"frames", "fps", "width", "height", "start", "end"}) {
        if (const Value* item = state.find(key)) project.set(key, item->number());
    }
    // A take keeps the clip's frame grid and names its window; the page needs the
    // window to lay out a timeline as long as the trimmed motion.
    if (const Value* window = state.find("person_frames"))
        if (window->is_array() && window->items().size() == 2)
            project.set("person_frames", *window);
    // The page's camera and overlay choices belong to the project, as they did in
    // the original: reopening a project restores the view it was left in.
    if (const Value* workspace = state.find("workspace"))
        if (workspace->is_object()) project.set("workspace", *workspace);
    if (const Value* pipeline = state.find("pipeline")) {
        if (const Value* model = pipeline->find("model")) project.set("model", model->text());
        if (const Value* result = pipeline->find("result")) project.set("result", result->text());
    }
    if (const Value* stages = state.find("stages")) {
        Value summary = Value::object();
        for (const auto& stage : stages->members()) {
            Value entry = Value::object();
            if (const Value* status = stage.second.find("status"))
                entry.set("status", status->text());
            if (const Value* elapsed = stage.second.find("elapsed"))
                entry.set("elapsed", elapsed->number());
            // A failed stage says why, so the page can show it without the log.
            if (const Value* problem = stage.second.find("error"))
                entry.set("error", problem->text());
            // Freshness is content based: the inputs and settings the stage read
            // are compared with what is on disk now.
            const std::string current = stage_fingerprint(directory, stage.first);
            entry.set("current", Value(current));
            if (const Value* key = stage.second.find("key")) {
                if (key->is_string()) {
                    entry.set("key", *key);
                    entry.set("fresh", Value(key->text() == current));
                }
            }
            summary.set(stage.first, std::move(entry));
        }
        project.set("stages", std::move(summary));
    }
    std::error_code code;
    project.set("has_motion",
                fs::is_regular_file(directory / "hmr4d_results.npz", code) ||
                    fs::is_regular_file(directory / "hmr4d_results.pt", code) ||
                    fs::is_regular_file(directory / "flow_prediction.npz", code));
    project.set("has_tracking", fs::is_regular_file(directory / "tracking.npz", code));
    project.set("has_bvh", fs::is_regular_file(directory / "motion.bvh", code));
    project.set("has_fbx", fs::is_regular_file(directory / "motion.fbx", code));
    project.set("has_hands",
                fs::is_regular_file(directory / "flow_hamer_hands.npz", code));
    // The face stage's mesh, so the page knows whether there is a track to draw.
    project.set("has_face", fs::is_regular_file(directory / "face_landmarks.npy", code));
    // The GNM backend's full output: parameters and sample landmarks for the viewer.
    project.set("has_gnm", fs::is_regular_file(directory / "face_gnm.npz", code));
    // The native FLAME head baked over this take, if the sidebar action has run.
    project.set("has_flame", fs::is_regular_file(directory / "flame.npz", code));

    // A delivered BVH is current only while the receipt still matches it. Older
    // projects have no receipt at all, which is unknown rather than stale.
    Value bvh_current;
    if (fs::is_regular_file(directory / "motion_artifacts.json", code) &&
        fs::is_regular_file(directory / "motion.bvh", code)) {
        Value receipt;
        std::string problem;
        if (Value::parse(read_file(directory / "motion_artifacts.json"), receipt, problem)) {
            const Value* outputs = receipt.find("outputs");
            const Value* delivered = outputs == nullptr ? nullptr : outputs->find("motion.bvh");
            project::Stat stamp;
            if (delivered != nullptr && delivered->items().size() == 2 &&
                project::file_stat((directory / "motion.bvh").generic_string(), stamp))
                bvh_current = Value(delivered->items()[0].integer64() == stamp.size &&
                                    delivered->items()[1].integer64() == stamp.modified);
        }
    }
    project.set("bvh_current", std::move(bvh_current));

    // Which person the motion chain follows, and who else is available.
    bool found = false;
    Value people_state;
    std::string people_error;
    if (project::read_json((directory / "people.json").generic_string(), found, people_state,
                           people_error) &&
        found && people_state.is_object()) {
        if (const Value* list = people_state.find("people")) {
            Value entries = Value::array();
            for (const Value& person : list->items()) {
                Value entry = Value::object();
                if (const Value* slot = person.find("id")) entry.set("id", *slot);
                if (const Value* label = person.find("name")) entry.set("name", *label);
                // The timeline paints the motion row in the person'''s colour.
                if (const Value* colour = person.find("color")) entry.set("color", *colour);
                if (const Value* tick = person.find("checked")) entry.set("checked", *tick);
                // The People strip lists this person's takes, one interval each.
                if (const Value* takes = person.find("takes")) entry.set("takes", *takes);
                // Whether this person has their own reconstruction on disk.
                if (const Value* slot = person.find("id")) {
                    if (slot->is_integer()) {
                        entry.set("has_motion",
                                  Value(!person_motion_path(
                                            directory, static_cast<int>(slot->integer64()),
                                            "motion.bvh")
                                             .empty()));
                    }
                }
                entries.push(std::move(entry));
            }
            project.set("people", std::move(entries));
        }
        if (const Value* active = people_state.find("active")) project.set("active", *active);
    }
    if (project.find("people") == nullptr) {
        const std::vector<std::pair<int, std::string>> legacy = legacy_people(directory);
        if (!legacy.empty()) {
            Value entries = Value::array();
            for (const auto& person : legacy) {
                Value item = Value::object();
                item.set("id", Value(int64_t{person.first}));
                item.set("name", Value("Person " + std::to_string(person.first)));
                item.set("checked", Value(person.first == legacy.front().first));
                item.set("preview", Value(person.second));
                entries.push(std::move(item));
            }
            project.set("people", std::move(entries));
            project.set("active", Value(int64_t{legacy.front().first}));
            project.set("legacy", Value(true));
        }
    }

    // Takes live deeper in the tree (people/<id>/person_*/takes/<range>); find them
    // wherever the manifest sits so the UI can open one directly.
    Value takes = Value::array();
    const fs::path base = directory;
    fs::recursive_directory_iterator iterator(base, fs::directory_options::skip_permission_denied,
                                             code);
    for (const auto& entry : iterator) {
        if (code) break;
        if (!entry.is_regular_file() || entry.path().filename() != "project.json") continue;
        const fs::path take = entry.path().parent_path();
        if (take.parent_path().filename() != "takes") continue;
        Value item = Value::object();
        item.set("id", take.filename().string());
        item.set("path", take.generic_string());
        Value state;
        std::string problem;
        if (Value::parse(read_file(entry.path()), state, problem)) {
            if (const Value* frames = state.find("frames")) item.set("frames", frames->number());
            if (const Value* range = state.find("person_frames")) {
                // Older manifests carry a plain frame count here; only a pair is
                // a window, and only a window can be laid out on the timeline.
                if (range->is_array() && range->items().size() == 2) {
                    item.set("person_frames", *range);
                    item.set("frames", Value(range->items()[1].integer64() -
                                             range->items()[0].integer64()));
                }
            }
        }
        // `code` belongs to the iterator: probing a missing file must not stop the scan.
        std::error_code probe;
        item.set("has_motion", fs::is_regular_file(take / "hmr4d_results.npz", probe));
        takes.push(std::move(item));
    }
    project.set("takes", std::move(takes));
    return project;
}

Value list_projects(const fs::path& root) {
    Value projects = Value::array();
    std::error_code code;
    const fs::path directory = root / "projects";
    if (!fs::is_directory(directory, code)) return projects;
    for (const auto& entry : fs::directory_iterator(directory, code)) {
        if (!entry.is_directory()) continue;
        if (!fs::is_regular_file(entry.path() / "project.json", code)) continue;
        projects.push(describe_project(root, entry.path()));
    }
    return projects;
}

// The FlowHMR runtime needs these. The layout is resolved once: `engine/` +
// `models/graphs/` in a clean install, or the older `native_engine/{gpu_run,onnx}`.
struct ModelAsset {
    const char* role;
    fs::path path;
};

std::vector<ModelAsset> model_assets(const fs::path& root) {
    const fs::path engine = services::engine_dir(root.generic_string());
    const fs::path graphs = services::graph_dir(root.generic_string());
    return {
        {"sam_service", engine / platform::exe("sam_service")},
        {"detector_service", engine / platform::exe("detector_service")},
        {"reid_service", engine / platform::exe("reid_service")},
        {"flow_dit_service", engine / platform::exe("flow_dit_service")},
        {"vggt_service", engine / platform::exe("vggt_service")},
        {"hamer_service", engine / platform::exe("hamer_service")},
        {"sam_graphs", graphs / "sam" / "backbone.onnx"},
        {"yolo_graph", graphs / "yolov8x.onnx"},
        {"osnet_graph", graphs / "osnet_x0_25.onnx"},
        {"dit_graph", graphs / "flow" / "denoise_step.onnx"},
        {"vggt_graph", graphs / "flow" / "vggt_pose_enc_mha.onnx"},
        {"hamer_graph", graphs / "hamer" / "hand_pose.onnx"},
        {"yolo_model", root / "models" / "yolo" / "yolov8x.pt"},
        {"reid_model", root / "models" / "reid" / "osnet_x0_25_msmt17.pth"},
        {"smplh_model", root / "models" / "body_models" / "smplh" / "neutral" / "model.npz"},
        // GNM Head face backend: GMR (camera + image-only), GLR, mapper, shape model
        // and the GLR landmark metadata.
        {"gnm_gmr_graph", graphs / "face" / "gnm" / "gmr_head_camera.onnx"},
        {"gnm_gmr_plain_graph", graphs / "face" / "gnm" / "gmr_head.onnx"},
        {"gnm_glr_small_graph", graphs / "face" / "gnm" / "glr_head_small.onnx"},
        {"gnm_glr_large_graph", graphs / "face" / "gnm" / "glr_head_large.onnx"},
        {"gnm_mapper_graph", graphs / "face" / "gnm" / "gnm_openxr_mapper.onnx"},
        {"gnm_shape_model", graphs / "face" / "gnm" / "gnm_head.npz"},
        {"gnm_glr_meta", graphs / "face" / "gnm" / "glr_meta.json"},
        {"gnm_expression_gram", graphs / "face" / "gnm" / "gnm_expression_gram.npz"},
        {"gnm_convex_hull_tests",
         graphs / "face" / "gnm" / "vertex_groups" / "convex_hull_tests.npz"},
    };
}

// A receipt remembers the digest a file had when it was last accepted, so a
// replaced or truncated file is visible instead of silently trusted.
fs::path receipt_path(const fs::path& asset) {
    return fs::path(asset.generic_string() + ".receipt.json");
}

// `true` when the receipt still describes the file on disk.
bool receipt_current(const fs::path& asset, const Value& receipt, const project::Stat& stamp) {
    const Value* stat = receipt.find("stat");
    if (stat == nullptr || !stat->is_array() || stat->items().size() != 2) return false;
    const Value* digest = receipt.find("sha256");
    return digest != nullptr && digest->is_string() &&
           stat->items()[0].integer64() == stamp.size &&
           stat->items()[1].integer64() == stamp.modified;
}

bool write_receipt(const fs::path& asset, const std::string& digest, const project::Stat& stamp,
                   std::string& error) {
    Value receipt = Value::object();
    receipt.set("sha256", Value(digest));
    Value stat = Value::array();
    stat.push(Value(static_cast<int64_t>(stamp.size)));
    stat.push(Value(static_cast<int64_t>(stamp.modified)));
    receipt.set("stat", std::move(stat));
    return project::atomic_json(receipt_path(asset).generic_string(), receipt, error);
}

// One model download at a time: the operator gives a URL and the digest the file
// must have, and the slot is replaced only after the bytes verify.
struct ModelDownloadState {
    std::mutex mutex;
    std::string role;
    std::string status;  // "", "running", "done", "failed"
    std::string message;
    long long bytes = 0;
};

ModelDownloadState g_model_download;

// The reference honours HF_ENDPOINT; a mirror is the working default here because
// direct Hugging Face access is not available on every network.
std::string huggingface_endpoint() {
    if (const char* value = std::getenv("HF_ENDPOINT")) {
        std::string endpoint = value;
        while (!endpoint.empty() && endpoint.back() == '/') endpoint.pop_back();
        if (!endpoint.empty()) return endpoint;
    }
    return "https://hf-mirror.com";
}

std::string mirror_url(const std::string& url) {
    const std::string prefix = "https://huggingface.co";
    if (url.rfind(prefix, 0) != 0) return url;
    return huggingface_endpoint() + url.substr(prefix.size());
}

void set_download(const std::string& role, const std::string& status, const std::string& message,
                  long long bytes) {
    std::lock_guard<std::mutex> lock(g_model_download.mutex);
    g_model_download.role = role;
    g_model_download.status = status;
    g_model_download.message = message;
    g_model_download.bytes = bytes;
}

Value model_download_document() {
    std::lock_guard<std::mutex> lock(g_model_download.mutex);
    Value state = Value::object();
    state.set("role", Value(g_model_download.role));
    state.set("status", Value(g_model_download.status));
    state.set("message", Value(g_model_download.message));
    state.set("bytes", Value(g_model_download.bytes));
    return state;
}

// curl ships with Windows 10 and up and every distribution has it: it handles
// TLS, redirects and resumption, which is what a model download needs and the
// hand-written server does not.
bool run_curl(const std::string& url, const fs::path& target, const std::string& role,
              std::string& error) {
    const std::string curl = platform::find_on_path("curl");
    if (curl.empty()) {
        error = "curl is not installed";
        return false;
    }
    const std::vector<std::string> arguments{"--silent", "--show-error", "--fail", "--location",
                                             "--retry", "2", "--connect-timeout", "30",
                                             "--output", target.generic_string(), url};
    const std::string log =
        (fs::path(platform::temp_dir()) / "rgbmocap_curl.log").generic_string();
    platform::Handle process = nullptr;
    if (!platform::spawn_logged(curl, arguments, log, false, "", process, error)) {
        error = "curl could not be started";
        return false;
    }
    while (!platform::wait(process, 400)) {
        std::error_code code;
        const auto size = fs::file_size(target, code);
        if (!code) set_download(role, "running", "", static_cast<long long>(size));
    }
    const int code = platform::exit_code(process);
    platform::close_handle(process);
    if (code != 0) {
        error = "the download failed (curl exit " + std::to_string(code) + ")";
        return false;
    }
    return true;
}

void start_model_download(const fs::path& target, const std::string& role,
                          const std::string& url, const std::string& sha256) {
    set_download(role, "running", "", 0);
    std::thread worker([target, role, url, sha256]() {
        std::error_code code;
        fs::create_directories(target.parent_path(), code);
        const fs::path part(target.generic_string() + ".part");
        std::string error;
        bool ok = run_curl(mirror_url(url), part, role, error);
        std::string digest;
        if (ok) {
            digest = project::sha256(part.generic_string(), error);
            if (digest.empty()) {
                ok = false;
                error = "cannot read the downloaded file";
            } else if (digest != sha256) {
                ok = false;
                error = "the file does not match its sha256";
            }
        }
        if (ok) {
            fs::rename(part, target, code);
            if (code) {
                ok = false;
                error = "cannot replace the model file";
            }
        }
        if (ok) {
            project::Stat stamp;
            std::string write_error;
            if (!project::file_stat(target.generic_string(), stamp) ||
                !write_receipt(target, digest, stamp, write_error)) {
                ok = false;
                error = "cannot record the model receipt";
            }
        }
        if (!ok) {
            fs::remove(part, code);
            log_line("model download failed: " + role + ": " + error);
            set_download(role, "failed", error, 0);
            return;
        }
        const auto size = fs::file_size(target, code);
        log_line("model downloaded: " + role + " from " + mirror_url(url));
        set_download(role, "done", "", code ? 0 : static_cast<long long>(size));
    });
    worker.detach();
}

Value describe_assets(const fs::path& root) {
    Value list = Value::array();
    std::error_code code;
    for (const ModelAsset& asset : model_assets(root)) {
        Value item = Value::object();
        item.set("role", asset.role);
        item.set("path", asset.path.generic_string());
        const bool ready = fs::is_regular_file(asset.path, code);
        item.set("ready", Value(ready));
        // The size makes a placeholder or truncated download obvious.
        if (ready) {
            project::Stat stamp;
            if (project::file_stat(asset.path.generic_string(), stamp)) {
                item.set("size", Value(static_cast<int64_t>(stamp.size)));
                bool found = false;
                Value receipt;
                std::string error;
                if (project::read_json(receipt_path(asset.path).generic_string(), found, receipt,
                                       error) &&
                    found && receipt.is_object()) {
                    if (const Value* digest = receipt.find("sha256"))
                        item.set("sha256", *digest);
                    item.set("verified", Value(receipt_current(asset.path, receipt, stamp)));
                } else {
                    item.set("verified", Value(false));
                }
            }
        }
        list.push(std::move(item));
    }
    return list;
}

// One numeric query parameter (`?key=value`), or `fallback` when it is absent.
long long query_number(const std::string& path, const std::string& key, long long fallback) {
    const std::string needle = key + "=";
    size_t at = path.find("?" + needle);
    if (at == std::string::npos) {
        at = path.find("&" + needle);
        if (at == std::string::npos) return fallback;
    }
    at += needle.size() + 1;
    const size_t end = path.find('&', at);
    const std::string text = path.substr(at, end == std::string::npos ? std::string::npos : end - at);
    if (text.empty()) return fallback;
    return std::atoll(text.c_str());
}

std::string url_decode(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t index = 0; index < text.size(); ++index) {
        const char character = text[index];
        if (character == '%' && index + 2 < text.size()) {
            const auto hex = [](char digit) -> int {
                if (digit >= '0' && digit <= '9') return digit - '0';
                if (digit >= 'a' && digit <= 'f') return digit - 'a' + 10;
                if (digit >= 'A' && digit <= 'F') return digit - 'A' + 10;
                return -1;
            };
            const int high = hex(text[index + 1]);
            const int low = hex(text[index + 2]);
            if (high >= 0 && low >= 0) {
                out.push_back(static_cast<char>(high * 16 + low));
                index += 2;
                continue;
            }
        }
        out.push_back(character == '+' ? ' ' : character);
    }
    return out;
}

Response serve_static(const fs::path& root, std::string path) {
    if (path == "/" || path.empty()) path = "/index.html";
    // Browsers ask for this unprompted. A 204 keeps a 404 that says nothing about the
    // application out of the console — which is what lets the next swallowed 404 be seen.
    if (path == "/favicon.ico") {
        Response empty;
        empty.status = 204;
        return empty;
    }
    if (path.find("..") != std::string::npos) return error_response(403, "forbidden path");
    const fs::path file = root / "web" / path.substr(1);
    std::error_code code;
    if (!fs::is_regular_file(file, code)) return error_response(404, "not found");
    Response response;
    response.body = read_file(file);
    response.content_type = mime_type(file.extension().string());
    response.headers.emplace_back("Cache-Control", "no-cache");
    return response;
}
// A clip is played by the browser, which asks for byte ranges while it seeks;
// project files are otherwise small enough to send whole. Nothing is read here:
// the range is resolved, the file is opened, and the writer streams it.
Response file_response(const fs::path& file, const std::string& type,
                       const Conditionals& asked) {
    std::error_code code;
    const auto total = static_cast<long long>(fs::file_size(file, code));
    if (code) return error_response(404, "no such file");
    // What tells a cache this is the same version: a local export only changes
    // size or write time when it changes at all.
    const long long stamp = static_cast<long long>(
        fs::last_write_time(file, code).time_since_epoch().count());
    if (code) return error_response(404, "no such file");
    char tag[64] = {0};
    std::snprintf(tag, sizeof(tag), "\"%llx-%llx\"", static_cast<unsigned long long>(total),
                  static_cast<unsigned long long>(stamp));
    const std::string etag = tag;
    // A validator list, or `*`; a weak tag means the same version here.
    const auto matches = [&etag](const std::string& test) {
        if (test.empty()) return false;
        if (test == "*") return true;
        size_t at = 0;
        while (at <= test.size()) {
            const size_t comma = test.find(',', at);
            std::string token = test.substr(
                at, comma == std::string::npos ? std::string::npos : comma - at);
            while (!token.empty() && (token.front() == ' ' || token.front() == '\t'))
                token.erase(token.begin());
            while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) token.pop_back();
            if (token.rfind("W/", 0) == 0) token = token.substr(2);
            if (token == etag) return true;
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
        return false;
    };
    if (matches(asked.if_none_match)) {
        Response response;
        response.status = 304;
        response.headers.emplace_back("ETag", etag);
        return response;
    }
    // A range belongs to the version the client already has: If-Range naming a
    // different one means "send the whole new file" instead.
    std::string range = asked.range;
    if (!range.empty() && !asked.if_range.empty() && !matches(asked.if_range)) range.clear();
    long long begin = 0;
    long long end = total - 1;
    bool partial = false;
    if (range.rfind("bytes=", 0) == 0) {
        const std::string spec = range.substr(6);
        const size_t dash = spec.find('-');
        if (dash == std::string::npos) return error_response(416, "invalid range");
        const std::string first = spec.substr(0, dash);
        const std::string last = spec.substr(dash + 1);
        try {
            if (!first.empty()) {
                begin = std::stoll(first);
                if (!last.empty()) end = std::stoll(last);
            } else if (!last.empty()) {
                begin = total - std::stoll(last);
            }
        } catch (...) {
            return error_response(416, "invalid range");
        }
        if (begin < 0) begin = 0;
        if (begin >= total || end < begin) return error_response(416, "range not satisfiable");
        end = std::min(end, total - 1);
        partial = true;
    }
    auto stream = std::make_unique<Stream>();
    stream->path = file;
    stream->offset = begin;
    stream->length = end - begin + 1;
    stream->file = std::make_unique<platform::SequentialFile>();
    std::string open_error;
    if (!stream->file->open(file.generic_string(), static_cast<unsigned long long>(begin),
                            open_error))
        return error_response(404, "no such file");
    Response response;
    response.status = partial ? 206 : 200;
    response.content_type = type;
    response.headers.emplace_back("Accept-Ranges", "bytes");
    response.headers.emplace_back("ETag", etag);
    if (partial)
        response.headers.emplace_back("Content-Range",
                                      "bytes " + std::to_string(begin) + "-" +
                                          std::to_string(begin + stream->length - 1) + "/" +
                                          std::to_string(total));
    response.stream = std::move(stream);
    return response;
}


// -- jobs -------------------------------------------------------------------
//
// A job is one run of the native pipeline for a project. The tool is started with
// its output going to a log file in the project, so the browser can poll the
// state and show what the run is doing without holding a connection open.

struct Job {
    std::string id;
    std::string project;
    fs::path log;
    // What the chain needs; kept on the job so the worker owns it.
    std::string root;
    std::string folder;
    std::string tools;
    std::string start;
    std::atomic<int> state{4};    // 0 running, 1 finished, 2 failed, 3 cancelled, 4 queued
    std::atomic<int> cancel{0};   // set by the API; the chain and the worker honour it
    std::atomic<void*> process{nullptr};  // the child currently running
    // What each stage put on the card, sampled while it ran. `idle` is the reading
    // taken before the stage started, so the difference is what the stage itself
    // costs. Written by the job worker and read by the request threads.
    struct StageVram {
        unsigned long long peak = 0;
        unsigned long long idle = 0;
    };
    std::mutex vram_mutex;
    std::map<std::string, StageVram> stage_vram;
    unsigned long long vram_total = 0;

    void record_peak(const std::string& stage, unsigned long long used,
                     unsigned long long idle, unsigned long long total) {
        std::lock_guard<std::mutex> guard(vram_mutex);
        vram_total = total;
        StageVram& entry = stage_vram[stage];
        entry.idle = idle;
        if (used > entry.peak) entry.peak = used;
    }
};

// File > Exit stops the application, which for this front end means stopping the
// local server the launcher started.
std::atomic<bool> g_shutdown{false};
std::atomic<int> g_listen_port{0};
// The address the listener was bound to, so the shutdown wake-up can reach it.
std::atomic<unsigned long> g_listen_address{INADDR_LOOPBACK};

std::mutex g_jobs_mutex;
std::map<std::string, std::shared_ptr<Job>> g_jobs;
int g_job_counter = 0;
// One chain at a time: two runs would start two sets of GPU services at once,
// which an 8 GiB card cannot hold. Extra jobs wait here.
std::deque<std::shared_ptr<Job>> g_queue;
std::mutex g_queue_mutex;
std::condition_variable g_queue_signal;
// Where the stage executables live; `--tools` overrides the shipped layout.
std::string g_tools;

#ifdef _WIN32
std::string narrow_text(const std::wstring& text) {
    if (text.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (size <= 1) return {};
    std::string out(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, out.data(), size, nullptr, nullptr);
    out.resize(static_cast<size_t>(size - 1));
    return out;
}

std::wstring widen_text(const std::string& text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
    if (size <= 1) return {};
    std::wstring out(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, out.data(), size);
    out.resize(static_cast<size_t>(size - 1));
    return out;
}
#endif

std::string tail_of(const fs::path& path, size_t limit = 4000) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    const std::string text = buffer.str();
    return text.size() > limit ? text.substr(text.size() - limit) : text;
}

// Starts the tool with stdout and stderr both going to `log`.
bool spawn_logged(const std::string& executable, const std::vector<std::string>& arguments,
                  const fs::path& log, bool append, void*& process, std::string& error) {
    platform::Handle child = nullptr;
    if (!platform::spawn_logged(executable, arguments, log.generic_string(), append, "", child,
                                error)) {
        if (error.empty()) error = "cannot open the job log";
        return false;
    }
    process = child;
    return true;
}

// The correction options that actually reach the stage.
struct CorrectionSettings {
    bool enabled = true;
    std::string preset = "normal";
    std::string mode = "flat";
    bool auto_floor = true;
    double floor = 0.0;
    bool foot_lock = true;
    bool hand_lock = false;
    double pelvis_offset = 0.0;
    // The character-side foot lock: after a take is retargeted onto a character, its
    // planted feet are solved against the character's own legs (the correction's
    // stances as timing). Off until the operator asks for it.
    bool character_foot_lock = false;
    bool shared = false;  // the floor and mode come from the scene record
};

// The project's own block, overridden by the shared floor when this project is
// part of a people group. The floor record is only created for such projects.
bool effective_correction(const fs::path& project, CorrectionSettings& out, std::string& error) {
    error.clear();
    out = CorrectionSettings{};
    bool found = false;
    Value manifest;
    if (!project::read_json((project / "project.json").generic_string(), found, manifest, error))
        return false;
    if (!found) {
        error = "no project.json";
        return false;
    }
    if (const Value* correction = manifest.find("correction")) {
        if (const Value* value = correction->find("enabled")) out.enabled = value->boolean(true);
        if (const Value* value = correction->find("foot_lock")) out.foot_lock = value->boolean(true);
        if (const Value* value = correction->find("pelvis_offset"))
            out.pelvis_offset = value->number();
        if (const Value* value = correction->find("preset")) out.preset = value->text();
        if (const Value* value = correction->find("mode")) out.mode = value->text();
        if (const Value* value = correction->find("auto_floor")) out.auto_floor = value->boolean();
        if (const Value* value = correction->find("floor")) out.floor = value->number();
        if (const Value* value = correction->find("hand_lock")) out.hand_lock = value->boolean();
        if (const Value* value = correction->find("character_foot_lock"))
            out.character_foot_lock = value->boolean();
    }
    scene_floor::Options settings;
    bool shared = false;
    if (!scene_floor::read_config(project.generic_string(), shared, settings, error)) return false;
    if (!shared && fs::exists(project / "people_scene.json")) {
        if (!scene_floor::ensure_config(project.generic_string(), settings, error)) return false;
        shared = true;
    }
    if (shared) {
        out.auto_floor = settings.auto_floor;
        out.floor = settings.floor;
        out.mode = settings.mode;
    }
    out.shared = shared;
    return true;
}

bool known_preset(const std::string& name) {
    return name == "weak" || name == "normal" || name == "strong";
}

bool known_mode(const std::string& name) { return name == "flat" || name == "multi_level"; }

// The correction's contact plan, which the character foot lock reads: this tree's
// correct stage writes it into its own result, the reference's Python-era projects
// keep it in a separate file. Empty when the correction has not run.
fs::path contact_plan_path(const fs::path& project) {
    std::error_code code;
    const fs::path own = project / "corrected_initial.npz";
    if (fs::is_regular_file(own, code)) return own;
    const fs::path legacy = project / "corrected_initial_contacts.npz";
    if (fs::is_regular_file(legacy, code)) return legacy;
    return {};
}

Value correction_json(const CorrectionSettings& settings) {
    Value document = Value::object();
    document.set("enabled", Value(settings.enabled));
    document.set("preset", Value(settings.preset));
    document.set("mode", Value(settings.mode));
    document.set("foot_lock", Value(settings.foot_lock));
    document.set("pelvis_offset", Value(settings.pelvis_offset));
    document.set("auto_floor", Value(settings.auto_floor));
    document.set("floor", Value(settings.floor));
    document.set("hand_lock", Value(settings.hand_lock));
    document.set("character_foot_lock", Value(settings.character_foot_lock));
    document.set("shared", Value(settings.shared));
    Value presets = Value::array();
    for (const char* name : {"weak", "normal", "strong"}) presets.push(Value(name));
    document.set("presets", std::move(presets));
    Value modes = Value::array();
    for (const char* name : {"flat", "multi_level"}) modes.push(Value(name));
    document.set("modes", std::move(modes));
    return document;
}

// The correction stage's arguments: shared floor first, then the project options.
std::vector<std::string> correction_arguments(const fs::path& root, const fs::path& project,
                                              const std::string& prediction,
                                              const std::string& out, std::string& error,
                                              bool has_shared_floor = false,
                                              double shared_floor = 0.0) {
    CorrectionSettings settings;
    if (!effective_correction(project, settings, error)) return {};
    const std::string preset = settings.preset;
    const std::string mode = settings.mode;
    const bool auto_floor = settings.auto_floor;
    const double floor = settings.floor;
    const bool hand_lock = settings.hand_lock;
    const std::string model =
        (root / "models" / "body_models" / "smplh" / "neutral" / "model.npz").generic_string();
    std::vector<std::string> arguments = {
        "--model", model, "--prediction", prediction, "--out", out, "--preset", preset,
        "--mode", mode,
        // Beside the motion it describes: the active person's is the project root,
        // every other actor keeps their own instead of overwriting that one.
        "--report",
        (fs::path(out).parent_path() / "corrected_initial_correction.json").generic_string(),
        "--project", project.generic_string()};
    // A manual height wins; otherwise the scene's single plane is passed down, so
    // every actor is grounded on the same floor instead of its own estimate.
    if (!auto_floor)
        arguments.insert(arguments.end(), {"--floor", std::to_string(floor)});
    else if (has_shared_floor)
        arguments.insert(arguments.end(), {"--floor", std::to_string(shared_floor)});
    if (!settings.foot_lock) arguments.insert(arguments.end(), {"--foot-lock", "0"});
    if (hand_lock) arguments.insert(arguments.end(), {"--hand-lock", "1"});
    if (settings.pelvis_offset != 0.0)
        arguments.insert(arguments.end(), {"--pelvis-offset",
                                           std::to_string(settings.pelvis_offset)});
    return arguments;
}

// What the export stage should deliver: the skeleton flavour, whether a rest pose
// leads the motion, and whether the binary FBX is written beside the BVH. The last
// two only describe the portable Blender project: whether it carries the baked body
// surface, and whether it puts the whole cast in one world instead of one take.
struct ExportSettings {
    std::string profile = "generic";
    bool tpose = false;
    bool origin = false;
    bool symmetric = false;
    bool fbx = true;
    bool mesh = false;
    bool scene = false;
    // The camera travels with the deliverable: `camera` asks for it in the FBX, and
    // `camera_source` says which one — this take's tracked view or the shared scene camera.
    bool camera = false;
    std::string camera_source = "source";
    // How much of the camera's real travel the deliverable carries, in percent: 0 keeps it
    // standing at the calibrated centre, 100 is the tracked movement.
    double camera_move = 100.0;
    // A Blender project whose body is an imported MMD character instead of the recorded
    // surface: `pmx` is that model and `character` the assembled rig its take is solved on.
    bool mmd = false;
    std::string pmx;
    std::string pmx_name;
    std::string character;
    // A blendshape head staged beside the body for a blend project: `face_head` is the file
    // (under `.incoming`) and `face_head_name` the name the dialog showed.
    std::string face_head;
    std::string face_head_name;
    // The GNM head (GNM Head v4 mesh with the face stage's per-frame expression) in a blend
    // project: the scene builder mounts it on the body's head like the viewport does.
    bool gnm_head = false;
    // Temporary test option: a generated Rigify Human rig (bones only) in the scene.
    bool rigify_rig = false;
    // What was last exported: the file format the dialog was set to and the download
    // name the user typed. `name` empty means "never exported", so the UI falls back to
    // the take's own name instead of remembering a stale one.
    std::string format = "bvh";
    std::string name;
};

bool read_export_settings(const fs::path& project, ExportSettings& out, std::string& error) {
    error.clear();
    out = ExportSettings{};
    bool found = false;
    Value manifest;
    if (!project::read_json((project / "project.json").generic_string(), found, manifest, error))
        return false;
    if (!found) {
        error = "no project.json";
        return false;
    }
    if (const Value* record = manifest.find("export")) {
        if (const Value* value = record->find("profile"))
            if (value->is_string()) out.profile = value->text();
        if (const Value* value = record->find("tpose"))
            if (value->is_bool()) out.tpose = value->boolean();
        if (const Value* value = record->find("origin"))
            if (value->is_bool()) out.origin = value->boolean();
        if (const Value* value = record->find("symmetric"))
            if (value->is_bool()) out.symmetric = value->boolean();
        if (const Value* value = record->find("fbx"))
            if (value->is_bool()) out.fbx = value->boolean();
        if (const Value* value = record->find("mesh"))
            if (value->is_bool()) out.mesh = value->boolean();
        if (const Value* value = record->find("scene"))
            if (value->is_bool()) out.scene = value->boolean();
        if (const Value* value = record->find("camera"))
            if (value->is_bool()) out.camera = value->boolean();
        if (const Value* value = record->find("camera_source"))
            if (value->is_string()) out.camera_source = value->text();
        if (const Value* value = record->find("camera_move"))
            if (value->is_number()) out.camera_move = value->number();
        if (const Value* value = record->find("mmd"))
            if (value->is_bool()) out.mmd = value->boolean();
        if (const Value* value = record->find("pmx"))
            if (value->is_string()) out.pmx = value->text();
        if (const Value* value = record->find("pmx_name"))
            if (value->is_string()) out.pmx_name = value->text();
        if (const Value* value = record->find("character"))
            if (value->is_string()) out.character = value->text();
        if (const Value* value = record->find("face_head"))
            if (value->is_string()) out.face_head = value->text();
        if (const Value* value = record->find("face_head_name"))
            if (value->is_string()) out.face_head_name = value->text();
        if (const Value* value = record->find("gnm_head"))
            if (value->is_bool()) out.gnm_head = value->boolean();
        if (const Value* value = record->find("rigify_rig"))
            if (value->is_bool()) out.rigify_rig = value->boolean();
        if (const Value* value = record->find("format"))
            if (value->is_string()) out.format = value->text();
        if (const Value* value = record->find("name"))
            if (value->is_string()) out.name = value->text();
    }
    return true;
}

// The export stage's arguments.
std::vector<std::string> export_arguments(const fs::path& root, const fs::path& project,
                                          const std::string& prediction,
                                          const std::string& out, std::string& error,
                                          const fs::path& tracking = {}) {
    ExportSettings settings;
    if (!read_export_settings(project, settings, error)) return {};
    const std::string model =
        (root / "models" / "body_models" / "smplh" / "neutral" / "model.npz").generic_string();
    std::vector<std::string> arguments = {"--model", model, "--prediction", prediction, "--out",
                                          out, "--project", project.generic_string(),
                                          "--profile", settings.profile};
    if (settings.tpose) arguments.insert(arguments.end(), {"--tpose", "1"});
    if (settings.origin) arguments.insert(arguments.end(), {"--origin", "1"});
    if (settings.symmetric) arguments.insert(arguments.end(), {"--symmetric", "1"});
    // The FBX is written from the same retargeted motion, so one stage pass
    // delivers both formats.
    if (settings.fbx)
        arguments.insert(arguments.end(),
                         {"--fbx", (project / "motion.fbx").generic_string()});
    // The camera the motion was reconstructed against, when the operator asked for it: the FBX
    // then carries the shot instead of an empty viewport. Without a track there is nothing to
    // write, so the flag is simply not passed.
    if (settings.camera) {
        std::error_code code;
        const fs::path track = project / "flow_camera.npz";
        if (fs::is_regular_file(track, code)) {
            arguments.insert(arguments.end(),
                             {"--camera", track.generic_string(), "--animate-camera"});
            // The take is in the scene the placement solved, and the tracked camera is not:
            // without the world the shot sits beside the actor instead of filming it.
            const fs::path world = project / "flow_world.json";
            if (fs::is_regular_file(world, code))
                arguments.insert(arguments.end(), {"--world", world.generic_string()});
            arguments.insert(arguments.end(),
                             {"--camera-move", std::to_string(settings.camera_move / 100.0)});
            // The person's own tracked box, written beside their prediction: with it the
            // camera is rebuilt around the actor so the shot frames the take the way the clip
            // does, which the reconstruction's own body path does not manage later in a take.
            const fs::path boxes = tracking.empty()
                                       ? fs::path(prediction).parent_path() / "tracking.npz"
                                       : tracking;
            if (fs::is_regular_file(boxes, code))
                arguments.insert(arguments.end(), {"--camera-fit", boxes.generic_string()});
        }
    }
    return arguments;
}

// The folder a person's tracking and results live in, as the stage tools name it.
std::string person_folder_text(int slot) {
    const std::string number = slot < 10 ? std::string("000") + std::to_string(slot)
                                         : (slot < 100 ? std::string("00") + std::to_string(slot)
                                                       : std::to_string(slot));
    return "person_" + number;
}

// Everyone the operator ticked; an empty list means "just the active person".
std::vector<int> checked_people(const fs::path& project) {
    std::vector<int> slots;
    bool found = false;
    Value people;
    std::string error;
    if (!project::read_json((project / "people.json").generic_string(), found, people, error) ||
        !found || !people.is_object())
        return slots;
    if (const Value* list = people.find("people")) {
        for (const Value& person : list->items()) {
            const Value* slot = person.find("id");
            const Value* checked = person.find("checked");
            if (slot != nullptr && slot->is_integer() && checked != nullptr && checked->is_bool() &&
                checked->boolean())
                slots.push_back(static_cast<int>(slot->integer64()));
        }
    }
    std::sort(slots.begin(), slots.end());
    slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
    return slots;
}

// The person the motion chain should follow: the manifest's active slot, or the
// only checked one, defaulting to the first.
int active_person(const fs::path& project) {
    bool found = false;
    Value people;
    std::string error;
    if (!project::read_json((project / "people.json").generic_string(), found, people, error) ||
        !found || !people.is_object())
        return 1;
    if (const Value* active = people.find("active"))
        if (active->is_integer() && active->integer64() >= 1) return static_cast<int>(active->integer64());
    if (const Value* list = people.find("people")) {
        for (const Value& person : list->items()) {
            const Value* slot = person.find("id");
            const Value* checked = person.find("checked");
            if (slot != nullptr && slot->is_integer() && checked != nullptr && checked->boolean())
                return static_cast<int>(slot->integer64());
        }
    }
    return 1;
}

// Contact timing for one take: the automatic runs recorded by the last
// correction, plus the manual edit `foot_records` keeps beside the project.
struct ContactsContext {
    int frames = 0;
    double fps = 0.0;
    foot_records::Context record;
};

// The time base a saved edit is compared against: the motion the correction ran
// on, stamped exactly the way `correct_flow --project` stamps it.
bool contact_context(const fs::path& project, ContactsContext& out, std::string& error) {
    bool found = false;
    Value state;
    if (!project::read_json((project / "project.json").generic_string(), found, state, error))
        return false;
    if (!found) {
        error = "no project.json";
        return false;
    }
    if (const Value* frames = state.find("frames")) out.frames = frames->integer();
    if (const Value* fps = state.find("fps")) out.fps = fps->number();
    out.record.frames = out.frames;
    out.record.fps = out.fps;
    project::Stat receipt;
    const fs::path prediction = project / "flow_prediction.npz";
    if (project::file_stat(prediction.generic_string(), receipt)) {
        Value sources = Value::object();
        Value stamp = Value::array();
        stamp.push(Value(receipt.size));
        stamp.push(Value(receipt.modified));
        sources.set(prediction.filename().string(), std::move(stamp));
        out.record.sources = sources.dump();
    }
    return true;
}

Value runs_json(const std::vector<std::array<int, 2>>& runs) {
    Value array = Value::array();
    for (const std::array<int, 2>& run : runs) {
        Value pair = Value::array();
        pair.push(Value(run[0]));
        pair.push(Value(run[1]));
        array.push(std::move(pair));
    }
    return array;
}

// `[[a, b], ...]` in frames. Ordering and overlaps are left to the record
// layer, which merges them exactly as the reference `foot_contacts` does.
bool read_runs(const Value* value, int frames, std::vector<std::array<int, 2>>& out,
               std::string& error) {
    out.clear();
    if (value == nullptr || value->is_null()) return true;
    if (!value->is_array()) {
        error = "ranges must be arrays of [start, end]";
        return false;
    }
    for (const Value& item : value->items()) {
        if (!item.is_array() || item.size() != 2 || !item.items()[0].is_number() ||
            !item.items()[1].is_number()) {
            error = "ranges must be arrays of [start, end]";
            return false;
        }
        const int64_t begin = item.items()[0].integer64();
        const int64_t end = item.items()[1].integer64();
        if (begin < 0 || end <= begin || end > frames) {
            error = "range " + std::to_string(begin) + "-" + std::to_string(end) +
                    " is outside the clip";
            return false;
        }
        out.push_back({static_cast<int>(begin), static_cast<int>(end)});
    }
    return true;
}

// The document both contact endpoints answer with.
bool contacts_document(const fs::path& project, Value& out, std::string& error) {
    ContactsContext context;
    if (!contact_context(project, context, error)) return false;
    out = Value::object();
    out.set("frames", Value(context.frames));
    out.set("fps", Value(context.fps));
    Value automatic = Value::object();
    automatic.set("left", Value::array());
    automatic.set("right", Value::array());
    bool found = false;
    Value report;
    if (project::read_json((project / "corrected_initial_correction.json").generic_string(), found,
                           report, error) &&
        found && report.is_object()) {
        if (const Value* ranges = report.find("automatic_ranges"))
            if (ranges->is_array() && ranges->size() == 2) {
                automatic.set("left", ranges->items()[0]);
                automatic.set("right", ranges->items()[1]);
            }
    }
    out.set("automatic", std::move(automatic));
    std::vector<std::vector<std::array<int, 2>>> saved;
    std::string revision, warning;
    if (!foot_records::read_edit(project.generic_string(), "initial", context.record, saved,
                                 revision, warning, error))
        return false;
    if (saved.empty()) {
        out.set("manual", Value());
    } else {
        const std::vector<std::array<int, 2>> none;
        Value manual = Value::object();
        manual.set("left", runs_json(saved[0]));
        manual.set("right", runs_json(saved.size() > 1 ? saved[1] : none));
        if (saved.size() > 2) {
            Value hands = Value::object();
            hands.set("left", runs_json(saved[2]));
            hands.set("right", runs_json(saved.size() > 3 ? saved[3] : none));
            manual.set("hands", std::move(hands));
        }
        out.set("manual", std::move(manual));
    }
    foot_records::State state;
    if (!foot_records::contact_state(project.generic_string(), "initial", state, error))
        return false;
    Value info = Value::object();
    info.set("manual", Value(state.manual));
    info.set("revision", Value(state.revision));
    info.set("saved", Value(state.exists));
    out.set("state", std::move(info));
    out.set("warning", Value(warning));
    return true;
}

// The workspace's FlowHMR options. HaMeR refinement is on by default, as in the
// original; a project that switched it off keeps that choice.
struct FlowOptions {
    bool hamer = true;
    // The face stage in the chain: on by default, and switchable, because a clip with no
    // visible face pays a landmarker pass per frame for nothing.
    bool face = true;
    // Which landmarker the face stage runs: "mediapipe" (the default), "auto" (SMIRK,
    // with a per-frame MediaPipe fallback) or "smirk" (SMIRK only). A missing smirk model
    // under "auto" degrades to MediaPipe; under "smirk" the stage fails, which is what an
    // explicit request should do. Kept as a string so the value round-trips through the UI.
    std::string face_backend = "mediapipe";
    // GNM refinement (backend gnm): Adam steps against the GLR landmarks, 0 =
    // off, and whether the identity is refined as well. The defaults follow the
    // reference video preset (gnm/prediction/fitter/scenarios/presets.py): no
    // per-frame refinement stage, 2000 calibration steps over the keyframes and
    // 2000 temporal steps per chunk.
    int face_gnm_fit = 0;
    bool face_gnm_fit_identity = false;
    bool face_gnm_fit_focal = false;
    int face_gnm_temporal = 2000;
    int face_gnm_calibration = 2000;
    // -1 static camera, 0 automatic sampling, N every Nth frame (camera only).
    int camera_interval = 0;
    // The reference's Fast SAM switches. The native service is one fused, batched,
    // GPU-crop implementation, so these are recorded and reported rather than
    // changing the run; `hamer` pins the two it needs, exactly as upstream does.
    bool fast_sam = true;
    bool sam_batch4 = true;
    bool sam_gpu_crop = true;
    bool sam_hand_stride4 = true;
    // Refine Camera Rotation (background-based camera display refinement).
    bool background = false;
};

// Processing Resources: automatic runs the models on the GPU, low memory on the
// CPU provider, which is this engine's form of CPU loading and offloading.
struct RunOptions {
    // "auto" or "low_memory"; both run on the GPU, the second one reserves less.
    std::string compute_mode = "auto";
};

bool read_flow_options(const fs::path& project, FlowOptions& out, std::string& error) {
    error.clear();
    out = FlowOptions{};
    bool found = false;
    Value manifest;
    if (!project::read_json((project / "project.json").generic_string(), found, manifest, error))
        return false;
    if (!found) {
        error = "no project.json";
        return false;
    }
    if (const Value* options = manifest.find("flow_options")) {
        if (const Value* value = options->find("hamer"))
            if (value->is_bool()) out.hamer = value->boolean();
        if (const Value* value = options->find("camera_interval"))
            if (value->is_number()) out.camera_interval = static_cast<int>(value->integer64());
        const auto read_switch = [&options](const char* key, bool& out_value) {
            if (const Value* value = options->find(key))
                if (value->is_bool()) out_value = value->boolean();
        };
        read_switch("fast_sam", out.fast_sam);
        read_switch("sam_batch4", out.sam_batch4);
        read_switch("sam_gpu_crop", out.sam_gpu_crop);
        read_switch("sam_hand_stride4", out.sam_hand_stride4);
        read_switch("background", out.background);
        read_switch("face", out.face);
        if (const Value* backend = options->find("face_backend"))
            if (backend->is_string()) {
                const std::string text = backend->text();
                if (text == "mediapipe" || text == "smirk" || text == "auto" ||
                    text == "gnm")
                    out.face_backend = text;
            }
        if (const Value* steps = options->find("face_gnm_fit"))
            if (steps->is_number()) out.face_gnm_fit = static_cast<int>(steps->integer64());
        if (const Value* identity = options->find("face_gnm_fit_identity"))
            if (identity->is_bool()) out.face_gnm_fit_identity = identity->boolean();
        if (const Value* focal = options->find("face_gnm_fit_focal"))
            if (focal->is_bool()) out.face_gnm_fit_focal = focal->boolean();
        if (const Value* temporal = options->find("face_gnm_temporal"))
            if (temporal->is_number()) out.face_gnm_temporal = static_cast<int>(temporal->integer64());
        if (const Value* calibration = options->find("face_gnm_calibration"))
            if (calibration->is_number()) out.face_gnm_calibration = static_cast<int>(calibration->integer64());
    }
    // HaMeR refines hands every frame off Fast SAM, so it forces both on.
    if (out.hamer) {
        out.fast_sam = true;
        out.sam_hand_stride4 = true;
    }
    return true;
}

RunOptions read_run_options(const fs::path& project) {
    RunOptions out;
    bool found = false;
    Value manifest;
    std::string error;
    if (project::read_json((project / "project.json").generic_string(), found, manifest, error) &&
        found) {
        if (const Value* mode = manifest.find("compute_mode"))
            if (mode->is_string()) out.compute_mode = mode->text();
    }
    return out;
}

// The motion the late stages consume: the HaMeR-refined prediction when the hand
// pass ran, otherwise the plain FlowHMR one.
std::string preferred_prediction(const fs::path& project, const std::string& project_text) {
    std::error_code code;
    FlowOptions options;
    std::string ignored;
    if (read_flow_options(project, options, ignored) && options.hamer &&
        fs::is_regular_file(project / "flow_hamer_prediction.npz", code))
        return project_text + "/flow_hamer_prediction.npz";
    return project_text + "/flow_prediction.npz";
}

// Where a person's own results live: their own folder, or the project root when
// they are the one whose motion the root holds. The root follows the active row, so
// a person who was active earlier has their prediction there and nowhere else.
fs::path person_results(const fs::path& project, int slot, const std::string& folder) {
    std::error_code code;
    const fs::path own = project / "people" / folder / "motion";
    if (fs::is_regular_file(own / "flow_prediction.npz", code)) return own;
    int root_owner = 0;
    {
        Value state;
        bool found = false;
        std::string ignored;
        if (project::read_json((project / "project.json").generic_string(), found, state,
                               ignored) &&
            found) {
            if (const Value* owner = state.find("root_person"))
                if (owner->is_integer()) root_owner = static_cast<int>(owner->integer64());
        }
    }
    if (root_owner > 0 && slot == root_owner) return project;
    return own;
}

// True when the project carries a GNM face output with its 52-channel ARKit
// track (face_gnm.npz: arkit, frames x 52, canonical order).
bool has_gnm_arkit(const fs::path& folder) {
    std::error_code code;
    const fs::path file = folder / "face_gnm.npz";
    if (!fs::is_regular_file(file, code)) return false;
    artifacts::Archive archive;
    std::string error;
    if (!artifacts::load_npz(file.generic_string(), archive, error)) return false;
    const artifacts::Array* arkit = archive.find("arkit");
    return arkit != nullptr && arkit->count() > 0 && arkit->count() % 52 == 0;
}

// The GNM track is the current face solve when it is at least as new as the
// 24-channel face_params track beside it: a later MediaPipe/SMIRK run rewrites
// face_params and leaves the older face_gnm.npz behind.
bool gnm_arkit_current(const fs::path& folder) {
    if (!has_gnm_arkit(folder)) return false;
    std::error_code code;
    const fs::path params = folder / "face_params.npz";
    if (!fs::is_regular_file(params, code)) return true;
    const auto gnm_time = fs::last_write_time(folder / "face_gnm.npz", code);
    if (code) return true;
    const auto params_time = fs::last_write_time(params, code);
    if (code) return true;
    return gnm_time >= params_time;
}

// One run: people first, then the motion chain, with every stage appending to the
// same log so the UI can show one timeline. Returns whether all of them passed.
bool run_chain(const std::shared_ptr<Job>& job, const std::string& root_text,
               const std::string& project_text, const std::string& tools,
               const std::string& start) {
        const fs::path project(project_text);
        std::string error;
        // Resource Mode decides which provider the model services load on.
        const RunOptions run_options = read_run_options(project);
        // The models need CUDA either way; Low Memory only changes how much of the
        // card the allocator holds, which is what the services read here.
        const std::vector<std::string> gpu = {"--gpu"};
        const auto with_gpu = [&gpu](std::vector<std::string> arguments) {
            arguments.insert(arguments.end(), gpu.begin(), gpu.end());
            return arguments;
        };
        platform::set_env("RGB_MOCAP_COMPUTE_MODE", run_options.compute_mode);
        log_line(run_options.compute_mode == "low_memory"
                     ? "resource mode: low memory (GPU arena hands out exactly what is asked)"
                     : "resource mode: automatic (GPU)");
        log_line("threads: " + std::to_string(compute_policy::logical_cpus()) + " logical, "
                 "services " + std::to_string(compute_policy::worker_threads("flowhmr")) +
                 ", refinement " + std::to_string(compute_policy::worker_threads("refine")));
        const bool safety = resource_safety_enabled(fs::path(root_text));
        std::string guard_error;
        log_line(safety ? "resource safety: on" : "resource safety: off");
        // The page console shows this file, so each run starts from empty.
        { std::ofstream clear(job->log, std::ios::binary | std::ios::trunc); }
        LogEcho echo(job->log);
        // One stage: mark it running, wait for the tool, record how it ended.
        const auto run_stage = [&](const std::string& stage, const std::string& executable,
                                   const std::vector<std::string>& arguments, bool append) {
            const auto started = std::chrono::steady_clock::now();
            const std::string key = stage_fingerprint(project, stage);
            project::record_stage((project / "project.json").generic_string(), stage, "running",
                                  0.0, {}, key);
            void* process = nullptr;
            std::string spawn_error;
            log_line("stage " + stage + " started");
            // The arena cap travels with the environment the stage inherits.
            const bool wants_gpu =
                std::find(arguments.begin(), arguments.end(), "--gpu") != arguments.end();
            apply_gpu_budget(project, safety, wants_gpu);
            bool ok = spawn_logged(executable, arguments, job->log, append, process, spawn_error);
            int code = 1;
            // A stage owns the services it starts: stopping the stage has to take
            // them with it, or a stopped run leaves models resident and the retry
            // competes with them. Windows ties them together with a job object; on
            // Linux the child leads its own process group, which terminate() signals.
#ifdef _WIN32
            HANDLE stage_job = CreateJobObjectW(nullptr, nullptr);
            if (ok && stage_job != nullptr &&
                AssignProcessToJobObject(stage_job, static_cast<HANDLE>(process)) == 0) {
                CloseHandle(stage_job);
                stage_job = nullptr;
            }
#else
            void* stage_job = nullptr;  // the process group covers it
#endif
            const auto stop_stage = [&]() {
#ifdef _WIN32
                if (stage_job != nullptr) TerminateJobObject(stage_job, 1);
                else platform::terminate(process, false);
#else
                platform::terminate(process, true);
#endif
                platform::wait(process, 5000);
            };
            if (ok) {
                job->process.store(process);
                // What the stage puts on the card, sampled while it runs. This is
                // the figure the residency plan is calibrated from, and the one a
                // failed run needs to explain itself.
                unsigned long long peak = 0;
                unsigned long long total = 0;
                unsigned long long idle = 0;
                const auto sample_vram = [&]() {
                    const gpu::Info info = gpu::query();
                    if (!info.available || info.devices.empty()) return;
                    const gpu::Device& device = info.devices[0];
                    total = device.total_bytes;
                    peak = std::max(peak, device.total_bytes - device.free_bytes);
                    job->record_peak(stage, peak, idle, total);
                };
                {
                    // The rest of the desktop is already on the card; what the stage
                    // costs is the difference from here.
                    const gpu::Info info = gpu::query();
                    if (info.available && !info.devices.empty())
                        idle = info.devices[0].total_bytes - info.devices[0].free_bytes;
                }
                sample_vram();
                // Poll rather than block, so the console shows the stage working.
                int low_samples = 0;
                for (;;) {
                    const bool exited = platform::wait(process, 400);
                    echo.poll();
                    sample_vram();
                    if (exited) break;
                    if (job->cancel.load()) {
                        stop_stage();
                        break;
                    }
                    // Resource Safety: two low samples in a row stop the run before
                    // the machine starts paging; a critical reading stops it at once.
                    if (safety && guard_error.empty()) {
                        const MemoryPressure pressure = memory_pressure(read_memory());
                        if (pressure.low) ++low_samples;
                        else low_samples = 0;
                        if (pressure.low && (low_samples >= 2 || pressure.critical)) {
                            const std::string holders = top_committers();
                            guard_error = "Processing stopped because available system memory is low. " +
                                          pressure.detail +
                                          (holders.empty() ? std::string()
                                                           : ". Largest memory holders: " + holders) +
                                          ". Completed stages can be reused.";
                            log_line("resource safety: " + guard_error);
                            stop_stage();
                            break;
                        }
                    }
                }
                echo.poll();
                code = platform::exit_code(process);
                if (peak > 0) {
                    char line[192] = {0};
                    std::snprintf(line, sizeof(line),
                                  "vram: %s peak %llu MiB of %llu MiB (idle %llu MiB)",
                                  stage.c_str(), peak / kMiB, total / kMiB, idle / kMiB);
                    append_job_line(job->log, line);
                }
                platform::close_handle(process);
                // Whatever the stage left behind (a service that outlived it) goes now.
#ifdef _WIN32
                if (stage_job != nullptr) {
                    TerminateJobObject(stage_job, 1);
                    CloseHandle(stage_job);
                    stage_job = nullptr;
                }
#endif
                job->process.store(nullptr);
                ok = code == 0 && !job->cancel.load();
            }
            if (!ok && error.empty())
                error = job->cancel.load() ? "cancelled"
                                           : (!guard_error.empty() ? guard_error
                                                                   : (spawn_error.empty()
                                                                          ? stage + " stage failed"
                                                                          : spawn_error));
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                                 started)
                                       .count();
            const char* status =
                ok ? "complete" : (job->cancel.load() ? "cancelled" : "failed");
            log_line("stage " + stage + " " + status + " in " + std::to_string(
                         static_cast<int>(elapsed + 0.5)) + "s"
                     + (ok ? std::string() : " (" + error + ")"));
            project::record_stage((project / "project.json").generic_string(), stage, status,
                                  elapsed, ok ? std::string() : error, key);
            // The page's console reads this file, so a failure reason belongs in it.
            if (!ok) {
                std::ofstream message(job->log, std::ios::app);
                message << "error: " << error << "\n";
            }
            return ok;
        };

        // Who to reconstruct: every checked person, or the active one. Each person
        // keeps their own results; the active person's are also the deliverable at
        // the project root, which every existing route and the timeline read.
        // Read before the people stage runs: that stage rewrites `people.json` and
        // ticks only the first person, and a "Reconstruct 3D" click has to rebuild
        // the cast the user ticked, not that default.
        const int active = active_person(project);
        std::vector<int> targets = checked_people(project);
        if (targets.empty()) targets.push_back(active);
        // A Blender bundle normally covers one person's take, unless the page asked
        // for the whole cast in one project.
        bool whole_scene = false;
        if (start == "blend") {
            ExportSettings asked;
            std::string asked_error;
            if (read_export_settings(project, asked, asked_error)) whole_scene = asked.scene;
            if (!whole_scene) {
                targets.assign(1, active);
            } else {
                // A scene needs a motion per person, so a checked row whose take was
                // never reconstructed is left out instead of failing the export.
                std::vector<int> ready;
                for (const int slot : targets) {
                    const fs::path source = person_results(project, slot, person_folder_text(slot));
                    const std::string prediction =
                        preferred_prediction(source, source.generic_string());
                    std::error_code code;
                    if (fs::is_regular_file(prediction, code)) ready.push_back(slot);
                }
                if (!ready.empty()) targets = std::move(ready);
            }
        }
        // The active person writes the scene camera at the project root, and every
        // other actor is placed against it, so that one goes first.
        std::stable_partition(targets.begin(), targets.end(),
                              [active](int slot) { return slot == active; });
        bool ok = true;
        // The people stage decides who is in the clip.
        if (start == "people")
            ok = run_stage("people", tools + platform::exe("people_stage"),
                           with_gpu({"--project", project_text, "--root", root_text, "--write"}),
                           false);
        // "Find person" only detects and tracks. A long clip can then be trimmed
        // into a take without paying for the whole motion chain first.
        if (start == "detect") {
            const bool found = run_stage("people", tools + platform::exe("people_stage"),
                                         with_gpu({"--project", project_text, "--root", root_text,
                                                   "--write"}),
                                         false);
            if (!found) {
                std::ofstream log(job->log, std::ios::app);
                log << (error.empty() ? "the people stage failed" : error) << "\n";
            }
            return found;
        }
        // The cast runs in two passes: every actor's motion is generated first, then
        // the scene agrees on one ground plane, then the delivery stages run. The
        // floor has to be known before the first correction, and it can only be
        // estimated once every actor's motion exists.
        struct Target {
            int slot = 0;
            bool primary = false;
            std::string folder;
            fs::path out;
            std::string out_text;
            std::string prediction;   // the motion the delivery stages read
        };
        std::vector<Target> cast;
        const std::string model = root_text + "/models/body_models/smplh/neutral/model.npz";
        CorrectionSettings correction_settings;
        std::string settings_error;
        const bool correction_on = !effective_correction(project, correction_settings,
                                                        settings_error) ||
                                   correction_settings.enabled;

        // --- generate: reconstruction, finger pass, placement ------------------
        for (const int slot : targets) {
            if (!ok) break;
            Target target;
            target.slot = slot;
            target.primary = slot == active;
            target.folder = person_folder_text(slot);
            target.out =
                target.primary ? project : project / "people" / target.folder / "motion";
            target.out_text = target.out.generic_string();
            const std::string& out_text = target.out_text;
            const bool primary = target.primary;
            const fs::path& out = target.out;
            // The root outputs are this person's. Naming them means switching the
            // active row later cannot draw them twice.
            if (primary) {
                Value state;
                bool found = false;
                std::string read_error;
                if (project::read_json((project / "project.json").generic_string(), found, state,
                                       read_error) && found) {
                    state.set("root_person", Value(int64_t{slot}));
                    std::string write_error;
                    if (!project::atomic_json((project / "project.json").generic_string(), state,
                                              write_error))
                        log_line("cannot record the root person: " + write_error);
                }
            }
            // Their own results, wherever the last run left them: the folder, or the
            // project root when they are the root owner.
            const fs::path source = person_results(project, slot, target.folder);
            std::string prediction = preferred_prediction(source, source.generic_string());
            if (start == "people" || start == "flowhmr") {
                std::vector<std::string> arguments = {
                    "--project", project_text, "--root", root_text,
                    "--person",  std::to_string(slot), "--out-dir", out_text};
                // The scene solves its camera once, and every other actor is
                // reconstructed against that one, so the cast shares a view instead
                // of each take inventing its own.
                const fs::path scene_camera = project / "flow_camera.npz";
                std::error_code camera_probe;
                if (!primary && fs::is_regular_file(scene_camera, camera_probe)) {
                    arguments.push_back("--camera-from");
                    arguments.push_back(scene_camera.generic_string());
                }
                ok = run_stage("flowhmr", tools + platform::exe("flowhmr_project"),
                               with_gpu(std::move(arguments)), true);
                if (ok) prediction = out_text + "/flow_prediction.npz";
            }
            // The face stage: the landmarker over each frame's own tracked box. It reads
            // the project's tracking table rather than the body solve, so it can run
            // before placement and never invalidates the flow, SAM or correction cache.
            // The settings switch skips it for a clip with no face; an explicit face job
            // (`from: face`, the sidebar's "re-run face") runs it whatever the switch says,
            // because that is the caller asking for it directly.
            bool face_wanted = true;
            std::string face_backend = "mediapipe";
            int face_gnm_fit = 0;
            bool face_gnm_fit_identity = false;
            bool face_gnm_fit_focal = false;
            int face_gnm_temporal = 2000;
            int face_gnm_calibration = 2000;
            {
                FlowOptions face_options;
                std::string option_error;
                if (read_flow_options(project, face_options, option_error)) {
                    face_wanted = face_options.face;
                    face_backend = face_options.face_backend;
                    face_gnm_fit = face_options.face_gnm_fit;
                    face_gnm_fit_identity = face_options.face_gnm_fit_identity;
                    face_gnm_fit_focal = face_options.face_gnm_fit_focal;
                    face_gnm_temporal = face_options.face_gnm_temporal;
                    face_gnm_calibration = face_options.face_gnm_calibration;
                }
            }
            // A blend job with a face deliverable runs it too: a head model, or a character
            // whose morphs the ARKit/MMD vocabulary can drive, needs the parameter track the
            // scene builder keys expressions from. With neither there is nothing in the
            // project that could show an expression, and the stage would only cost minutes.
            bool blend_face = false;
            if (ok && start == "blend" && face_wanted) {
                ExportSettings blend_settings;
                std::string blend_error;
                if (read_export_settings(project, blend_settings, blend_error))
                    blend_face =
                        !blend_settings.face_head.empty() ||
                        (blend_settings.mmd && !blend_settings.character.empty() &&
                         character_face_count(fs::path(root_text),
                                              blend_settings.character) > 0);
            }
            if (ok && (start == "face" ||
                       (face_wanted && (start == "people" || start == "flowhmr")) ||
                       (blend_face && start == "blend"))) {
                std::vector<std::string> face_arguments = {
                    "--project", project_text, "--root", root_text,
                    "--person", std::to_string(slot),
                    "--out", out_text + "/face_params.npz"};
                // The backend is the project's run option: only pass it when it differs
                // from the default, so a MediaPipe project's command line is unchanged.
                if (face_backend != "mediapipe")
                    face_arguments.insert(face_arguments.end(), {"--backend", face_backend});
                if (face_backend == "gnm") {
                    if (face_gnm_fit > 0)
                        face_arguments.insert(face_arguments.end(),
                                              {"--gnm-fit", std::to_string(face_gnm_fit)});
                    if (face_gnm_fit_identity)
                        face_arguments.insert(face_arguments.end(), {"--gnm-fit-identity"});
                    if (face_gnm_fit_focal)
                        face_arguments.insert(face_arguments.end(), {"--gnm-fit-focal"});
                    if (face_gnm_temporal > 0)
                        face_arguments.insert(face_arguments.end(),
                                              {"--gnm-temporal", std::to_string(face_gnm_temporal)});
                    if (face_gnm_calibration > 0)
                        face_arguments.insert(face_arguments.end(),
                                              {"--gnm-calibration", std::to_string(face_gnm_calibration)});
                }
                ok = run_stage("face", tools + platform::exe("face_track"), face_arguments,
                               true);
                // A GNM face run carries its own 52-channel ARKit weights: map them
                // into the project's standard ARKit track automatically, so a model
                // with ARKit-52 shape keys picks it up on the next export.
                if (ok && face_backend == "gnm" && has_gnm_arkit(fs::path(out_text))) {
                    const fs::path gnm_out = fs::path(out_text) / "face_gnm.npz";
                    const fs::path arkit_out = fs::path(out_text) / "face_arkit.json";
                    std::vector<std::string> auto_args{
                        "--gnm", gnm_out.generic_string(), "--out", arkit_out.generic_string()};
                    void* auto_process = nullptr;
                    std::string auto_error;
                    if (spawn_logged(tools + platform::exe("face_arkit_export"), auto_args,
                                     job->log, true, auto_process, auto_error)) {
                        platform::wait(auto_process, 120000);
                        platform::close_handle(auto_process);
                    } else {
                        log_line("face arkit auto: " + auto_error);
                    }
                }
            }
            // A face-only job is this stage and nothing else: it reads the tracking table
            // and writes `face_params.npz`, which no later stage consumes until an export
            // asks for it, so the motion chain must not be re-entered. A failure ends the run
            // the way it does everywhere else in this loop.
            if (start == "face") {
                if (!ok) break;
                continue;
            }
            // The optional finger pass runs on the prediction the SAM hand boxes
            // belong to, so it follows the motion stage and precedes correction.
            if (ok && (start == "people" || start == "flowhmr" || start == "hands")) {
                FlowOptions options;
                std::string option_error;
                if (read_flow_options(project, options, option_error) && options.hamer) {
                    ok = run_stage("hand_refine", tools + platform::exe("hand_refine"),
                                   with_gpu({"--project", project_text, "--root", root_text,
                                             "--out-dir", out_text}),
                                   true);
                    if (ok) prediction = preferred_prediction(out, out_text);
                }
            }
            // Placement puts this take into the shared scene: the heading comes from
            // the project's own camera and the offset from the take's own SAM pelvis
            // anchors. It reads the raw prediction, so re-running never compounds the
            // offset, and correction and export work on the placed motion from here.
            // Every run re-places, the way Prepare Preview re-establishes the scene.
            if (ok) {
                std::vector<std::string> arguments = {
                    "--project",    project_text,         "--root",   root_text,
                    "--person",     std::to_string(slot), "--out-dir", out_text,
                    "--source-dir", source.generic_string(),
                    "--prediction", prediction,           "--model",  model};
                const fs::path scene_camera = project / "flow_camera.npz";
                std::error_code scene_probe;
                if (primary || fs::is_regular_file(scene_camera, scene_probe)) {
                    arguments.push_back("--scene-camera");
                    arguments.push_back(scene_camera.generic_string());
                }
                ok = run_stage("place", tools + platform::exe("place_motion"), arguments, true);
                if (ok) prediction = out_text + "/placed_prediction.npz";
            }
            if (!ok) break;
            target.prediction = prediction;
            cast.push_back(std::move(target));
        }

        // A face-only job ends with the stage it asked for: the delivered take is left
        // exactly as it was, down to the scene camera it was solved against.
        if (start == "face") return ok;

        // Publish the scene camera the way the reference keeps it on disk: the take
        // record at the root and the scene record beside it. Nothing reads them back
        // -- `/cameras.json` derives the same numbers -- but the layout matches.
        if (ok) {
            std::string camera_error;
            write_scene_camera(fs::path(root_text), project, camera_error);
            if (!camera_error.empty())
                log_line("cannot record the scene camera: " + camera_error);
        }

        // --- one ground plane for the whole scene ------------------------------
        // Each actor's automatic ground is estimated from the motion the correction
        // will read, and the scene uses the equal-actor median, so nobody stands on
        // a private plane. A manual floor still wins over this.
        double scene_floor = 0.0;
        bool has_scene_floor = false;
        if (ok && correction_on && correction_settings.auto_floor && !cast.empty()) {
            std::vector<Value> rows;
            std::vector<double> estimates;
            // The reference splits a fixed sampling budget over the actors, so a
            // crowded scene reads fewer frames per actor instead of more work.
            const int actors = static_cast<int>(cast.size());
            const int budget = std::max(2, std::min(512, 8192 / std::max(1, actors)));
            for (const Target& target : cast) {
                const std::string out_file =
                    (target.out / "floor_estimate.json").generic_string();
                std::error_code code;
                fs::remove(out_file, code);
                // The reference samples the ground with its normal preset whatever
                // the user picked for the correction itself, and at the clip's own
                // frame rate, which the stage reads from the project manifest.
                ok = run_stage("scene_floor", tools + platform::exe("correct_flow"),
                               {"--model",     model,           "--prediction", target.prediction,
                                "--preset",    "normal",        "--mode",       "flat",
                                "--project",   project_text,    "--estimate-floor",
                                "--sample-budget", std::to_string(budget), "--floor-out",
                                out_file},
                               true);
                if (!ok) break;
                Value record;
                bool found = false;
                std::string read_error;
                if (!project::read_json(out_file, found, record, read_error) || !found) {
                    error = "cannot read the floor estimate";
                    ok = false;
                    break;
                }
                const Value* value = record.find("floor");
                // An actor with no detected contact brings no estimate; the scene
                // builds its plane from the ones that did, as the reference does.
                if (value == nullptr || !value->is_number()) continue;
                estimates.push_back(value->number());
                Value row = Value::object();
                row.set("person", Value(int64_t{target.slot}));
                row.set("floor", Value(value->number()));
                rows.push_back(std::move(row));
            }
            if (ok) {
                bool warned = false;
                std::vector<double> sorted(estimates);
                std::sort(sorted.begin(), sorted.end());
                if (sorted.empty()) {
                    scene_floor = 0.0;
                    warned = true;
                    log_line("scene floor: no reliable ground samples; using 0 m");
                } else {
                    const size_t middle = sorted.size() / 2;
                    scene_floor = sorted.size() % 2 == 1
                                      ? sorted[middle]
                                      : (sorted[middle - 1] + sorted[middle]) * 0.5;
                    log_line("scene floor: " + std::to_string(scene_floor) + " m from " +
                             std::to_string(sorted.size()) + " actor(s)");
                }
                has_scene_floor = true;
                Value record = Value::object();
                record.set("version", Value(int64_t{1}));
                record.set("floor", Value(scene_floor));
                Value options = Value::object();
                options.set("auto_floor", Value(true));
                options.set("mode", Value(correction_settings.mode));
                options.set("preset", Value(correction_settings.preset));
                record.set("options", std::move(options));
                Value estimates_value = Value::array();
                for (Value& row : rows) estimates_value.push(std::move(row));
                record.set("estimates", std::move(estimates_value));
                if (warned)
                    record.set("warning",
                               Value("No reliable ground samples. The shared floor is 0 m; "
                                     "set it by hand if that is wrong."));
                record.set("method",
                           Value("One common SMPL-H plane; equal-actor median of original "
                                 "sole estimates"));
                std::string write_error;
                if (!project::atomic_json((project / "scene_floor_resolved.json")
                                              .generic_string(),
                                          record, write_error))
                    log_line("cannot record the scene floor: " + write_error);
            }
        }

        // --- deliver: correction, export, receipt, preview surface -------------
        for (Target& target : cast) {
            if (!ok) break;
            const std::string& out_text = target.out_text;
            const bool primary = target.primary;
            const fs::path& out = target.out;
            // Only the active person owns the project's stage summary.
            const auto remember = [&](const char* stage, const char* status, double seconds,
                                      const std::string& message) {
                if (primary)
                    project::record_stage((project / "project.json").generic_string(), stage,
                                          status, seconds, message);
            };
            std::string prediction = target.prediction;
            if (ok && correction_on) {
                // Ground the motion before export: the shared floor decides whether
                // the height is automatic, and the options pick the preset.
                std::string argument_error;
                const std::vector<std::string> arguments = correction_arguments(
                    fs::path(root_text), project, prediction,
                    out_text + "/corrected_initial.npz", argument_error, has_scene_floor,
                    scene_floor);
                if (arguments.empty()) {
                    error = argument_error;
                    remember("correct", "failed", 0.0, error);
                    ok = false;
                } else {
                    ok = run_stage("correct", tools + platform::exe("correct_flow"), arguments, true);
                    if (ok) prediction = out_text + "/corrected_initial.npz";
                }
            }
            if (ok) {
                // Retarget to the export skeleton and write the deliverable BVH.
                std::string argument_error;
                const std::vector<std::string> arguments = export_arguments(
                    fs::path(root_text), project, prediction, out_text + "/motion.bvh",
                    argument_error,
                    project / "people" / person_folder_text(target.slot) / "tracking.npz");
                if (arguments.empty()) {
                    error = argument_error;
                    remember("flow_export", "failed", 0.0, error);
                    ok = false;
                } else {
                    ok = run_stage("flow_export", tools + platform::exe("export_flow"), arguments, true);
                }
            }
            if (ok && primary) {
                // Receipt of the delivered motion, so the UI can tell a stale BVH
                // from a current one without re-reading the file.
                project::Stat source;
                project::Stat output;
                if (project::file_stat(prediction, source) &&
                    project::file_stat(out_text + "/motion.bvh", output)) {
                    Value receipt = Value::object();
                    receipt.set("version", Value(int64_t{1}));
                    Value sources = Value::array();
                    sources.push(Value(source.size));
                    sources.push(Value(source.modified));
                    receipt.set("source_stat", std::move(sources));
                    project::Stat model_receipt;
                    if (project::file_stat(root_text + "/models/body_models/smplh/neutral/model.npz",
                                           model_receipt)) {
                        Value modelled = Value::array();
                        modelled.push(Value(model_receipt.size));
                        modelled.push(Value(model_receipt.modified));
                        receipt.set("model_stat", std::move(modelled));
                    }
                    Value outputs = Value::object();
                    Value delivered = Value::array();
                    delivered.push(Value(output.size));
                    delivered.push(Value(output.modified));
                    outputs.set("motion.bvh", std::move(delivered));
                    project::Stat fbx;
                    if (project::file_stat(out_text + "/motion.fbx", fbx)) {
                        Value binary = Value::array();
                        binary.push(Value(fbx.size));
                        binary.push(Value(fbx.modified));
                        outputs.set("motion.fbx", std::move(binary));
                    }
                    receipt.set("outputs", std::move(outputs));
                    std::string receipt_error;
                    project::atomic_json((project / "motion_artifacts.json").generic_string(),
                                         receipt, receipt_error);
                }
            }
            if (ok) {
                // The preview surface is derived from the same motion the viewer plays, and has
                // to stand in the same world: a deliverable moved to the origin moves the body
                // with it, or the viewport draws it a scene away from its own skeleton.
                ExportSettings mesh_settings;
                std::string mesh_error;
                read_export_settings(project, mesh_settings, mesh_error);
                std::vector<std::string> mesh_arguments = {"--model", model,
                                                           "--prediction", prediction,
                                                           "--out", out_text};
                if (mesh_settings.origin) mesh_arguments.push_back("--origin");
                run_stage("motion_mesh", tools + platform::exe("export_mesh"), mesh_arguments,
                          true);
                // Whatever this person ends up with is what a scene export carries.
                target.prediction = prediction;
            }
        }
        // The portable Blender project is the deliverable when one is asked for: the
        // active person's corrected motion, the source clip and the scene camera,
        // with Blender saving the `.blend` itself. With the whole-cast option the
        // same bundle carries every checked person in the shared scene instead.
        if (ok && start == "blend") {
            ExportSettings settings;
            std::string settings_error;
            if (!read_export_settings(project, settings, settings_error)) {
                error = settings_error;
                ok = false;
            }
            if (ok) {
                const bool scene_mode = settings.scene && cast.size() > 1;
                // The download carries the person's name, so the project inside does;
                // a scene is the whole clip rather than one take, so it is named after
                // the project.
                std::string stem = download_filename(project, 0, "motion.blend");
                const std::string suffix = ".blend";
                if (stem.size() > suffix.size() &&
                    stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0)
                    stem.resize(stem.size() - suffix.size());
                if (scene_mode) {
                    Value state;
                    bool found = false;
                    std::string ignored;
                    std::string name;
                    if (project::read_json((project / "project.json").generic_string(), found,
                                           state, ignored) &&
                        found)
                        if (const Value* project_name = state.find("name"))
                            if (project_name->is_string()) name = project_name->text();
                    if (!name.empty()) {
                        name = fs::path(name).stem().string();
                        stem = sanitized_stem(name);
                    }
                    stem += " scene";
                }
                std::vector<std::string> arguments = {
                    "--project", project_text,
                    "--out",     (project / "blend").generic_string(),
                    "--model",   model,
                    "--engine",  tools,
                    "--stem",    stem,
                    "--profile", settings.profile};
                if (settings.tpose) arguments.push_back("--prepend-tpose");
                // An imported character replaces the recorded body: its own mesh and rig come
                // from the PMX, and the take is solved from the same BVH in the staging folder.
                // A model the dialog asked for but the server cannot read is a failed export,
                // not a plain one: silently delivering the recorded surface would look like
                // success while drawing a different person.
                std::error_code model_code;
                bool character_body = false;
                if (settings.mmd && !settings.character.empty()) {
                    if (!settings.pmx.empty() && fs::is_regular_file(settings.pmx, model_code)) {
                        character_body = true;
                    } else {
                        error = "the character's model file is missing" +
                                (settings.pmx.empty() ? "" : ": " + settings.pmx) +
                                "; re-import the character";
                        ok = false;
                    }
                }
                if (ok && (!settings.face_head.empty() ||
                           (character_body &&
                            character_face_count(fs::path(root_text),
                                                 settings.character) > 0))) {
                    // The scene builder keys expressions from the face stage's parameter track;
                    // with neither head nor a face-able character there is nothing to key, but
                    // with either the track has to be there.
                    if (!fs::is_regular_file(project / "face_params.npz", model_code)) {
                        error = "no face parameters; run the face stage first";
                        ok = false;
                    } else if (!settings.face_head.empty()) {
                        if (!fs::is_regular_file(settings.face_head, model_code)) {
                            error = "that head is not on the server: " + settings.face_head;
                            ok = false;
                        } else {
                            arguments.insert(arguments.end(),
                                             {"--face-head", settings.face_head});
                        }
                    }
                }
                if (settings.mesh && !character_body) arguments.push_back("--mesh");
                if (settings.gnm_head) {
                    // The GNM head is the fitted GNM Head v4 mesh; it needs the project's face
                    // output and the shape model the server already serves the viewer from.
                    const fs::path gnm_model =
                        fs::path(services::graph_dir(root_text)) / "face" / "gnm" / "gnm_head.npz";
                    if (fs::is_regular_file(project / "face_gnm.npz", model_code) &&
                        fs::is_regular_file(gnm_model, model_code))
                        arguments.insert(arguments.end(),
                                         {"--gnm-head", "--gnm-model",
                                          gnm_model.generic_string()});
                }
                {
                    // The ARKit-52 -> Rigify Human face control table rides beside the face
                    // track so a Rigify character in the project is keyed as well.
                    const fs::path rigify_map =
                        fs::path(root_text) / "models" / "face" / "rigify_face_map.json";
                    if (fs::is_regular_file(rigify_map, model_code))
                        arguments.insert(arguments.end(),
                                         {"--rigify-map", rigify_map.generic_string()});
                }
                if (settings.rigify_rig) arguments.push_back("--rigify-rig");
                if (character_body) {
                    arguments.insert(
                        arguments.end(),
                        {"--character", settings.pmx,
                         "--character-dir",
                         (fs::path(root_text) / "characters" / settings.character)
                             .generic_string(),
                         "--character-name", settings.character});
                }
                // The bundle's body goes through the same export the deliverable does, so it
                // follows the same origin setting; without it the body and the take's placed
                // camera would stand in two different worlds.
                if (settings.origin) arguments.push_back("--origin");
                // Which camera the project carries. "scene" is the shared camera the placement
                // was solved against — what a cast needs, since its actors stand in that world;
                // "source" is this take's own tracked view; empty keeps the long-standing
                // behaviour of preferring the shared camera when one exists.
                if (settings.camera_source == "scene" || settings.camera_source.empty()) {
                    std::error_code camera_code;
                    fs::path chosen;
                    for (const char* name : {"people_scene.json", "scene_camera.json"}) {
                        const fs::path candidate = project / name;
                        if (!fs::is_regular_file(candidate, camera_code)) continue;
                        chosen = candidate;
                        break;
                    }
                    if (settings.camera_source == "scene" && chosen.empty()) {
                        // Asked for a camera this project does not have: say so rather than
                        // silently exporting the take's own view.
                        error = "this project has no shared scene camera";
                        ok = false;
                    } else if (!chosen.empty()) {
                        arguments.insert(arguments.end(),
                                         {"--scene-camera", chosen.generic_string()});
                    }
                }
                const fs::path cast_file = project / ".blend-cast.json";
                if (scene_mode) {
                    // One entry per checked person: who they are, what colour the page
                    // gives them, and the corrected motion that goes in the project.
                    Value actors = Value::array();
                    for (const Target& target : cast) {
                        Value entry = Value::object();
                        Value person;
                        bool listed = false;
                        std::string ignored;
                        if (project::read_json((project / "people.json").generic_string(), listed,
                                               person, ignored) &&
                            listed) {
                            if (const Value* list = person.find("people"))
                                for (const Value& row : list->items()) {
                                    const Value* id = row.find("id");
                                    if (id == nullptr || !id->is_integer() ||
                                        id->integer() != target.slot)
                                        continue;
                                    if (const Value* name = row.find("name"))
                                        if (name->is_string()) entry.set("name", *name);
                                    if (const Value* color = row.find("color"))
                                        if (color->is_string()) entry.set("color", *color);
                                }
                        }
                        if (entry.find("name") == nullptr)
                            entry.set("name",
                                      Value("Person " + std::to_string(target.slot)));
                        entry.set("prediction", Value(target.prediction));
                        // The face track is the active person's: one parameter take keys one
                        // face, and pasting it on every actor would make the whole cast blink
                        // in unison.
                        entry.set("face", Value(target.primary));
                        actors.push(std::move(entry));
                    }
                    Value document = Value::object();
                    document.set("actors", std::move(actors));
                    if (!project::atomic_json(cast_file.generic_string(), document, error)) {
                        ok = false;
                    } else {
                        arguments.insert(arguments.end(), {"--cast", cast_file.generic_string()});
                    }
                } else {
                    std::string prediction;
                    for (const Target& target : cast)
                        if (target.primary) prediction = target.prediction;
                    if (prediction.empty()) {
                        error = "no motion to put in the Blender project";
                        ok = false;
                    } else {
                        arguments.insert(arguments.end(), {"--prediction", prediction});
                    }
                }
                if (ok) ok = run_stage("blend", tools + platform::exe("blend_bundle"), arguments, true);
                std::error_code cast_code;
                fs::remove(cast_file, cast_code);
            }
        }
        if (!ok) {
            std::ofstream log(job->log, std::ios::app);
            log << (error.empty() ? "the pipeline exited with an error" : error) << "\n";
        }
    return ok;
}

// The single worker: whatever was queued runs in order, one chain at a time.
void job_worker() {
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lock(g_queue_mutex);
            g_queue_signal.wait(lock, [] { return !g_queue.empty(); });
            job = g_queue.front();
            g_queue.pop_front();
        }
        if (job->cancel.load()) {
            job->state = 3;
            continue;
        }
        job->state = 0;
        const auto started = std::chrono::steady_clock::now();
        log_line("job " + job->id + " started: " + job->project + " from " + job->start);
        const bool ok = run_chain(job, job->root, job->folder, job->tools, job->start);
        job->state = job->cancel.load() ? 3 : (ok ? 1 : 2);
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        log_line("job " + job->id + " "
                 + (job->state == 1 ? "finished" : job->state == 3 ? "cancelled" : "failed")
                 + " in " + std::to_string(static_cast<int>(elapsed + 0.5)) + "s");
    }
}

std::shared_ptr<Job> start_job(const fs::path& root, const fs::path& project,
                               const std::string& start) {
    auto job = std::make_shared<Job>();
    job->project = project.filename().generic_string();
    job->log = project / ".job.log";
    job->root = root.generic_string();
    job->folder = project.generic_string();
    job->tools = g_tools;
    job->start = start;
    {
        std::lock_guard<std::mutex> lock(g_jobs_mutex);
        job->id = "job-" + std::to_string(++g_job_counter);
        g_jobs[job->id] = job;
    }
    {
        std::lock_guard<std::mutex> lock(g_queue_mutex);
        g_queue.push_back(job);
    }
    g_queue_signal.notify_one();
    return job;
}

Value job_json(const std::shared_ptr<Job>& job, bool with_log) {
    Value value = Value::object();
    value.set("id", job->id);
    value.set("project", job->project);
    const int state = job->state.load();
    value.set("state", state == 0   ? std::string("running")
                        : state == 1 ? std::string("finished")
                        : state == 3 ? std::string("cancelled")
                        : state == 4 ? std::string("queued")
                                     : std::string("failed"));
    if (with_log) {
        const std::string log = tail_of(job->log, 6000);
        value.set("log", Value(log));
        // The stages print `progress <done> <total> <label>`; the last complete
        // line is what the bar shows. Anything else in the log is free text.
        long long current = -1, total = -1;
        std::string label;
        size_t at = 0;
        while ((at = log.find("progress ", at)) != std::string::npos) {
            const bool line_start =
                at == 0 || log[at - 1] == '\n' || log[at - 1] == '\r';
            size_t cursor = at + 9;
            char* end = nullptr;
            const long long done = std::strtoll(log.c_str() + cursor, &end, 10);
            if (line_start && end != log.c_str() + cursor) {
                cursor = static_cast<size_t>(end - log.c_str());
                while (cursor < log.size() && log[cursor] == ' ') ++cursor;
                const long long size = std::strtoll(log.c_str() + cursor, &end, 10);
                if (end != log.c_str() + cursor && size > 0) {
                    const size_t digits = static_cast<size_t>(end - log.c_str());
                    const size_t stop = log.find_first_of("\r\n", digits);
                    current = done;
                    total = size;
                    label = log.substr(digits, stop == std::string::npos
                                                  ? std::string::npos
                                                  : stop - digits);
                    while (!label.empty() && label.front() == ' ') label.erase(label.begin());
                }
            }
            at += 9;
        }
        if (current >= 0 && total > 0) {
            Value progress = Value::object();
            progress.set("current", Value(current));
            progress.set("total", Value(total));
            progress.set("label", Value(label));
            value.set("progress", std::move(progress));
        }
    }
    // What each stage put on the card, so a slow run or a refusal can be explained
    // after the fact instead of only from the stage log.
    {
        std::lock_guard<std::mutex> guard(job->vram_mutex);
        if (!job->stage_vram.empty()) {
            Value vram = Value::object();
            vram.set("total_mb", Value(static_cast<long long>(job->vram_total / kMiB)));
            Value stages = Value::object();
            for (const auto& item : job->stage_vram) {
                Value entry = Value::object();
                entry.set("peak_mb", Value(static_cast<long long>(item.second.peak / kMiB)));
                entry.set("idle_mb", Value(static_cast<long long>(item.second.idle / kMiB)));
                stages.set(item.first, std::move(entry));
            }
            vram.set("stages", std::move(stages));
            value.set("vram", std::move(vram));
        }
    }

    return value;
}

Response route(const fs::path& root, const std::string& method,
                  const std::string& target, const std::string& body,
                  const Conditionals& asked) {
    // POST starts jobs or switches state; DELETE removes a project; the rest is
    // read-only.
    if (method != "GET" && method != "HEAD" && method != "POST" && method != "DELETE")
        return error_response(405, "method not allowed");
    std::string path = target;
    const size_t query = path.find('?');
    if (query != std::string::npos) path = path.substr(0, query);
    path = url_decode(path);
    // `GET /api/projects/<id>/log?lines=N` returns the tail of the run log, so the
    // page can show what a stage actually printed.
    const std::string log_suffix = "/log";
    if (path.rfind("/api/projects/", 0) == 0 && path.size() > log_suffix.size() &&
        path.compare(path.size() - log_suffix.size(), log_suffix.size(), log_suffix) == 0) {
        const std::string id = path.substr(14, path.size() - 14 - log_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        const fs::path file = folder / ".job.log";
        std::error_code code;
        if (!fs::is_regular_file(file, code)) return error_response(404, "no log yet");
        int wanted = 50;
        const size_t at = target.find("lines=");
        if (at != std::string::npos) {
            try {
                wanted = std::stoi(target.substr(at + 6));
            } catch (...) {
                wanted = 50;
            }
        }
        wanted = std::max(1, std::min(wanted, 500));
        // Only the tail is read: a long run can outgrow the request budget.
        const auto size = static_cast<long long>(fs::file_size(file, code));
        const long long window = std::min<long long>(size, 256 * 1024);
        std::ifstream input(file, std::ios::binary);
        if (!input) return error_response(500, "cannot read the log");
        input.seekg(size - window);
        std::string text(static_cast<size_t>(window), '\0');
        input.read(text.data(), static_cast<std::streamsize>(text.size()));
        text.resize(static_cast<size_t>(input.gcount()));
        std::vector<std::string> lines;
        std::istringstream stream(text);
        std::string line;
        while (std::getline(stream, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lines.push_back(line);
        }
        // A clipped first line is a fragment of a longer one, so it is dropped.
        if (window < size && !lines.empty()) lines.erase(lines.begin());
        if (static_cast<int>(lines.size()) > wanted)
            lines.erase(lines.begin(), lines.end() - wanted);
        Value body = Value::object();
        body.set("id", Value(id));
        body.set("size", Value(size));
        Value entries = Value::array();
        for (const std::string& entry : lines) entries.push(Value(entry));
        body.set("lines", std::move(entries));
        return json_response(std::move(body));
    }
    if (path == "/api/health") {
        Value body = Value::object();
        body.set("status", "ok");
        body.set("version", kVersion);
        body.set("root", root.generic_string());
        // The page warns before a run when the card is already busy.
        const gpu::Info hardware = gpu::query();
        if (hardware.available && !hardware.devices.empty()) {
            const gpu::Device& device = hardware.devices.front();
            Value card = Value::object();
            card.set("name", Value(device.name));
            card.set("driver", Value(hardware.driver));
            card.set("total_mb", Value(static_cast<int64_t>(device.total_bytes >> 20)));
            card.set("free_mb", Value(static_cast<int64_t>(device.free_bytes >> 20)));
            body.set("gpu", std::move(card));
        } else {
            body.set("gpu", Value());
        }
        Value stages = Value::array();
        for (const char* stage : {"people", "flow_camera", "flow_features", "flowhmr", "place",
                                  "scene_floor", "correct", "flow_export"})
            stages.push(Value(stage));
        body.set("stages", std::move(stages));
        // External tools the deployment provides; nothing here is a page setting, it
        // only tells the operator (and the export dialog) what this image can do.
        Value tools = Value::object();
        {
            Value entry = Value::object();
            const std::string found = blender::locate(root.generic_string());
            entry.set("ready", Value(!found.empty()));
            entry.set("path", Value(found));
            tools.set("blender", std::move(entry));
        }
        body.set("tools", std::move(tools));
        return json_response(std::move(body));
    }
    if (path == "/api/jobs" && method == "POST") {
        Value request;
        std::string parse_error;
        if (!Value::parse(body, request, parse_error)) return error_response(400, "invalid json");
        const Value* project = request.find("project");
        if (project == nullptr || !project->is_string()) return error_response(400, "project is required");
        const fs::path folder = project_folder(root, project->text());
        std::error_code code;
        if (folder.empty()) return error_response(403, "forbidden path");
        if (!fs::is_regular_file(folder / "project.json", code))
            return error_response(404, "no such project");
        // An edited contact timing or BVH profile only changes the late stages, so
        // the browser can start there instead of paying for camera and SAM again.
        std::string start = "people";
        if (const Value* from = request.find("from")) {
            if (!from->is_string()) return error_response(400, "invalid from");
            start = from->text();
            if (start != "people" && start != "detect" && start != "flowhmr" &&
                start != "hands" && start != "face" && start != "correct" &&
                start != "export" && start != "blend")
                return error_response(
                    400, "from must be people, detect, flowhmr, hands, face, correct, export "
                         "or blend");
        }
        if (start == "detect" && !fs::is_regular_file(folder / "input.mp4", code))
            return error_response(409, "that project has no clip");
        if (start == "flowhmr" && !fs::is_regular_file(folder / "people.json", code))
            return error_response(409, "run the people stage first");
        if (start == "face" && !fs::is_regular_file(folder / "people.json", code))
            return error_response(409, "run the people stage first");
        if (start == "correct" && !fs::is_regular_file(folder / "flow_prediction.npz", code))
            return error_response(409, "run the motion chain first");
        if (start == "hands" && !fs::is_regular_file(folder / "flow_prediction.npz", code))
            return error_response(409, "run the motion chain first");
        if (start == "export" &&
            !fs::is_regular_file(folder / "flow_prediction.npz", code) &&
            !fs::is_regular_file(folder / "corrected_initial.npz", code))
            return error_response(409, "run the motion chain first");
        // FlowHMR's temporal context is bounded; refusing here costs nothing and
        // beats failing after the models have loaded.
        if (start == "people" || start == "flowhmr" || start == "hands") {
            bool found = false;
            Value manifest;
            std::string ignored;
            if (project::read_json((folder / "project.json").generic_string(), found, manifest,
                                   ignored) &&
                found) {
                const int64_t total = manifest.find("frames")
                                          ? manifest.find("frames")->integer64() : 0;
                int64_t begin = 0;
                int64_t end = total;
                if (const Value* window = manifest.find("person_frames"))
                    if (window->is_array() && window->items().size() == 2) {
                        begin = window->items()[0].integer64();
                        end = window->items()[1].integer64();
                    }
                const int64_t length = std::max<int64_t>(0, end - begin);
                if (length > kMaxMotionFrames) {
                    char message[192];
                    std::snprintf(message, sizeof(message),
                                  "FlowHMR supports up to %lld frames (%.1f s at 30 fps); "
                                  "trim the timeline clip",
                                  static_cast<long long>(kMaxMotionFrames),
                                  static_cast<double>(kMaxMotionFrames) / 30.0);
                    return error_response(422, message);
                }
            }
        }
        const std::shared_ptr<Job> job = start_job(root, folder, start);
        return json_response(job_json(job, false), 202);
    }
    if (path == "/api/jobs") {
        Value jobs = Value::array();
        std::lock_guard<std::mutex> lock(g_jobs_mutex);
        for (const auto& entry : g_jobs) jobs.push(job_json(entry.second, false));
        return json_response(jobs);
    }
    if (path.rfind("/api/jobs/", 0) == 0 && path.find('/', 10) == std::string::npos) {
        const std::string id = path.substr(10);
        std::lock_guard<std::mutex> lock(g_jobs_mutex);
        const auto found = g_jobs.find(id);
        if (found == g_jobs.end()) return error_response(404, "no such job");
        return json_response(job_json(found->second, true));
    }
    // `POST /api/jobs/<id>/cancel` ends the run: the flag stops the chain and the
    // running child is terminated through a duplicated handle.
    const std::string cancel_suffix = "/cancel";
    if (method == "POST" && path.rfind("/api/jobs/", 0) == 0 &&
        path.size() > cancel_suffix.size() &&
        path.compare(path.size() - cancel_suffix.size(), cancel_suffix.size(), cancel_suffix) ==
            0) {
        const std::string id = path.substr(10, path.size() - 10 - cancel_suffix.size());
        std::shared_ptr<Job> job;
        {
            std::lock_guard<std::mutex> lock(g_jobs_mutex);
            const auto found = g_jobs.find(id);
            if (found == g_jobs.end()) return error_response(404, "no such job");
            job = found->second;
        }
        job->cancel.store(1);
        // A queued job never reaches a process, so cancelling it is immediate.
        int expected = 4;
        job->state.compare_exchange_strong(expected, 3);
        // The worker still owns the handle, so the stop goes through the
        // platform's thread-safe terminate rather than closing it here.
        void* const running = job->process.load();
        if (running != nullptr) platform::terminate(running, false);
        return json_response(job_json(job, true));
    }
    // `DELETE /api/characters/<id>` retires one library character. The library is shared
    // by every project, so the rig goes to the library's `.trash`, and every project's
    // take artifacts for it to that project's own `.trash`.
    if (method == "DELETE" && path.rfind("/api/characters/", 0) == 0) {
        const std::string id = path.substr(std::strlen("/api/characters/"));
        const auto one_component = [](const std::string& text) {
            return !text.empty() && text != "." && text != ".." &&
                   text.find('/') == std::string::npos &&
                   text.find('\\') == std::string::npos;
        };
        if (!one_component(id)) return error_response(403, "forbidden path");
        std::error_code code;
        const fs::path home = root / "characters" / id;
        if (!fs::is_regular_file(home / "rig.json", code))
            return error_response(404, "no such character");
        // Retired, not unlinked: a character holds somebody's slot map and every
        // project's baked take for it.
        const fs::path trash = root / "characters" / ".trash";
        fs::create_directories(trash, code);
        const std::string stamp = std::to_string(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count());
        const fs::path moved = trash / (id + "-" + stamp);
        fs::rename(home, moved, code);
        if (code) return error_response(500, "cannot retire the character");
        log_line("character retired: " + id);
        std::error_code walk;
        for (const auto& project_entry : fs::directory_iterator(root / "projects", walk)) {
            if (walk) break;
            // A fresh error code per probe: `is_directory` writes ENOENT into it for
            // every project that never assembled this character, and a shared code —
            // read by the `if (walk) break` above — stopped the sweep silently at the
            // first such project, leaving every later take folder in place.
            std::error_code probe;
            if (!project_entry.is_directory(probe)) continue;
            const fs::path one = project_entry.path() / "characters" / id;
            if (!fs::is_directory(one, probe)) continue;
            const fs::path take_trash = project_entry.path() / "characters" / ".trash";
            std::error_code make;
            fs::create_directories(take_trash, make);
            std::error_code take_code;
            fs::rename(one, take_trash / (id + "-" + stamp), take_code);
            if (take_code)
                log_line("character take artifacts could not be retired: " +
                         one.generic_string());
        }
        Value body = Value::object();
        body.set("removed", Value(id));
        body.set("trash", Value(moved.generic_string()));
        return json_response(std::move(body));
    }
    // `DELETE /api/projects/<id>` retires a project; it is moved into `.trash`
    // rather than destroyed, and a running job blocks it.
    if (method == "DELETE" && path.rfind("/api/projects/", 0) == 0) {
        const std::string id = path.substr(14);
        if (id.empty() || id.find("..") != std::string::npos || id.find('/') != std::string::npos ||
            id.find('\\') != std::string::npos)
            return error_response(403, "forbidden path");
        {
            std::lock_guard<std::mutex> lock(g_jobs_mutex);
            for (const auto& entry : g_jobs) {
                const int state = entry.second->state.load();
                if ((state == 0 || state == 4) && entry.second->project == id)
                    return error_response(409, "a job is running on that project");
            }
        }
        std::error_code code;
        const fs::path folder = root / "projects" / id;
        if (!fs::is_directory(folder, code)) return error_response(404, "no such project");
        const fs::path trash = root / "projects" / ".trash";
        fs::create_directories(trash, code);
        const std::string stamp = std::to_string(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count());
        fs::rename(folder, trash / (id + "-" + stamp), code);
        if (code) return error_response(500, "cannot retire the project");
        Value body = Value::object();
        body.set("removed", Value(id));
        body.set("trash", Value((trash / (id + "-" + stamp)).generic_string()));
        return json_response(std::move(body));
    }
    // -- the character library ------------------------------------------------
    // The library lives at `<root>/characters/` and is shared by every project: the
    // descriptor the import stage published plus, once the operator has assembled it,
    // `map.json`. The page lists characters, reads a slot map (saved, or inferred on
    // demand) and saves an edited one. Nothing here starts Blender or touches the
    // reconstruction; the per-project take routes live in their own block below.
    if (path.rfind("/api/characters", 0) == 0 && (path.size() == 15 || path[15] == '/')) {
        const fs::path characters = root / "characters";
        std::string error;
        std::error_code code;
        std::string tail = path.substr(15);

        // Apply one slot group: every key has to be a slot name and every value a
        // bone of this rig (or null). `strict` is what a save uses; a saved map
        // that no longer fits the rig is read leniently so a renamed bone does not
        // brick the page.
        const auto apply_group = [](const rig_map::Rig& rig, const Value& group,
                                    auto& slots, const auto& names, bool strict,
                                    std::string& why) {
            for (const auto& member : group.members()) {
                int index = -1;
                for (size_t slot = 0; slot < names.size(); ++slot)
                    if (member.first == names[slot]) index = static_cast<int>(slot);
                if (index < 0) {
                    if (strict) why = "unknown slot " + member.first;
                    continue;
                }
                if (member.second.is_null()) {
                    slots[static_cast<size_t>(index)] = rig_map::Slot{};
                    continue;
                }
                if (!member.second.is_string()) {
                    if (strict) why = "slot " + member.first + " wants a bone name";
                    continue;
                }
                bool known = false;
                for (const rig_map::Bone& bone : rig.bones)
                    known = known || bone.name == member.second.text();
                if (!known) {
                    if (strict) why = "no bone named " + member.second.text();
                    continue;
                }
                slots[static_cast<size_t>(index)] = {member.second.text(), 1.0};
            }
        };

        if (tail.empty() || tail == "/") {
            // Import runs the shipping stage synchronously: Blender takes seconds,
            // not minutes, and the page shows a spinner while it waits.
            if (method == "POST") {
                Value request;
                std::string parse_error;
                if (!Value::parse(body, request, parse_error) || !request.is_object())
                    return error_response(400, "invalid json");
                // Two ways in: a file on this machine, or a preset card that carries the
                // file and the map that was assembled for it.
                const Value* preset_value = request.find("preset");
                const std::string preset =
                    preset_value != nullptr && preset_value->is_string() ? preset_value->text() : "";
                std::string source_text;
                Value preset_map;
                bool has_preset_map = false;
                if (!preset.empty()) {
                    if (preset == "." || preset == ".." ||
                        fs::path(preset).filename().generic_string() != preset)
                        return error_response(403, "forbidden path");
                    Value card;
                    bool stored = false;
                    const fs::path card_path = root / "presets" / preset / "card.json";
                    if (!project::read_json(card_path.generic_string(), stored, card, error) ||
                        !stored || !card.is_object())
                        return error_response(404, "no preset named " + preset);
                    const Value* from = card.find("source");
                    if (from == nullptr || !from->is_string())
                        return error_response(400, "the preset records no source file");
                    source_text = from->text();
                    if (const Value* map = card.find("map")) {
                        if (!map->is_object()) return error_response(500, "the preset has no map");
                        preset_map = *map;
                        has_preset_map = true;
                    }
                } else {
                    // Two ways in: the file the page just uploaded, named rather than pathed
                    // — a server-side path is not the page's to know — or, for a headless
                    // deployment, the path of a file already on this machine.
                    const Value* source_value = request.find("source");
                    const Value* named = request.find("name");
                    if (source_value != nullptr && source_value->is_string()) {
                        source_text = source_value->text();
                    } else if (named != nullptr && named->is_string()) {
                        const std::string file = named->text();
                        if (file.empty() || fs::path(file).filename().generic_string() != file)
                            return error_response(400, "name must be a file name");
                        source_text = (characters / ".incoming" / file).generic_string();
                        if (!fs::is_regular_file(source_text, code))
                            return error_response(400, "that file is not uploaded yet");
                    } else {
                        return error_response(400,
                                              "source must be the path of a character file");
                    }
                }
                const fs::path source(source_text);
                if (!fs::is_regular_file(source, code))
                    return error_response(400, "no such file on the server: " + source_text);
                std::string id = preset.empty() ? character_id_for(source.stem().generic_string())
                                                : preset;
                // The name is the operator's, and on an MMD character it is Japanese:
                // replacing every byte of UTF-8 with '_' turned "式マーちゃん" into a row
                // of underscores. `character_id_for` replaces only what a path cannot hold.
                if (id.empty()) return error_response(400, "the file name gives no character id");
                // The library is shared, so importing a name that is already there replaces
                // the character for every project — including each project's slot map. Ask
                // first (`replace: true` is the page's confirmation), and when the operator
                // did confirm, keep their map: bones whose names survive the re-import keep
                // the operator's binding, the rest fall back to the inference.
                bool replace = false;
                if (const Value* asked = request.find("replace"))
                    if (asked->is_bool()) replace = asked->boolean();
                const bool replacing = fs::is_regular_file(characters / id / "rig.json", code);
                code.clear();
                if (replacing && !replace)
                    return error_response(
                        409, "a character named " + id +
                                 " is already in the library; importing again replaces it for "
                                 "every project");
                Value kept_map;
                bool has_kept_map = false;
                if (replacing && !has_preset_map) {
                    bool stored = false;
                    if (project::read_json((characters / id / "map.json").generic_string(), stored,
                                           kept_map, error) &&
                        stored && kept_map.is_object())
                        has_kept_map = true;
                }
                fs::create_directories(characters, code);
                if (code) return error_response(500, "cannot create the characters folder");
                const fs::path log = root / "log" / "rig_import.log";
                fs::create_directories(log.parent_path(), code);
                void* process = nullptr;
                const std::vector<std::string> arguments{
                    "--source", source.generic_string(), "--out", (characters / id).generic_string(),
                    "--engine", (root / "engine").generic_string(), "--copy-textures"};
                if (!spawn_logged((root / "engine" / platform::exe("rig_import")).generic_string(),
                                  arguments, log, false, process, error))
                    return error_response(500, error);
                platform::wait(process, -1);
                const int status = platform::exit_code(process);
                platform::close_handle(process);
                if (status != 0) {
                    // The stage's own `error:` line is the reason the page can show — "Blender is\n                    // not provisioned", an FBX this Blender cannot read, a PMX without its
                    // textures — and a path into a log is not something a user can act on. The
                    // stage writes one line per refusal; a traceback after it is noise here.
                    const std::string tail = tail_of(log, 4000);
                    std::string reason;
                    size_t at = 0;
                    while (at < tail.size()) {
                        const size_t end = tail.find('\n', at);
                        const std::string line =
                            tail.substr(at, end == std::string::npos ? std::string::npos : end - at);
                        if (line.rfind("error:", 0) == 0) {
                            reason = line;
                            break;
                        }
                        if (end == std::string::npos) break;
                        at = end + 1;
                    }
                    if (reason.size() > 400) reason.resize(400);
                    return error_response(500, reason.empty()
                                                   ? "the import failed; see " + log.generic_string()
                                                   : reason);
                }
                rig_map::Rig imported;
                if (!rig_map::load((characters / id).generic_string(), imported, error))
                    return error_response(500, error);
                // Where this rig came from, so a card can be made from it later without
                // asking the operator to find the file again.
                {
                    Value origin = Value::object();
                    origin.set("source", Value(source.generic_string()));
                    // The model the import actually ran on. It differs from `source` when the
                    // upload was a zipped character folder, and everything that later asks for
                    // "the model this character came from" means this one.
                    Value descriptor;
                    bool read = false;
                    if (project::read_json((characters / id / "rig.json").generic_string(), read,
                                           descriptor, error) &&
                        read) {
                        if (const Value* kind = descriptor.find("kind"))
                            origin.set("kind", *kind);
                        if (const Value* model_file = descriptor.find("source_file")) {
                            origin.set("model_name", *model_file);
                            origin.set("model", Value(uploaded_model(root, model_file->text(),
                                                                     code).generic_string()));
                        }
                    }
                    project::Stat stat;
                    Value stat_value = Value::array();
                    if (project::file_stat(source.generic_string(), stat)) {
                        stat_value.push(Value(stat.size));
                        stat_value.push(Value(stat.modified));
                    }
                    origin.set("source_stat", std::move(stat_value));
                    if (!preset.empty()) origin.set("preset", Value(preset));
                    if (!project::atomic_json(
                            (characters / id / "import.json").generic_string(), origin, error))
                        return error_response(500, error);
                }
                // A fresh rig invalidates any map left from a previous import: the bones can
                // carry different names now, and a stale map would silently drive nothing.
                rig_map::Map map = rig_map::infer(imported);
                if (has_preset_map) {
                    // The card's map is applied strictly: a card whose map names a bone this
                    // rig does not have would otherwise assemble half a character silently.
                    std::string why;
                    if (const Value* group = preset_map.find("body"))
                        apply_group(imported, *group, map.body, rig_map::kBodyNames, true, why);
                    if (why.empty())
                        if (const Value* group = preset_map.find("fingers"))
                            apply_group(imported, *group, map.fingers, rig_map::kFingerNames, true,
                                        why);
                    if (!why.empty())
                        return error_response(400, "the preset does not fit this rig: " + why);
                }
                if (has_kept_map) {
                    // The operator's own map, leniently: a bone that survived the re-import
                    // under the same name keeps its binding, one that did not falls back to
                    // what the inference guessed. Strict would brick the library on any rename.
                    std::string ignored;
                    if (const Value* group = kept_map.find("body"))
                        apply_group(imported, *group, map.body, rig_map::kBodyNames, false,
                                    ignored);
                    if (const Value* group = kept_map.find("fingers"))
                        apply_group(imported, *group, map.fingers, rig_map::kFingerNames, false,
                                    ignored);
                }
                if (!project::atomic_json(
                        (characters / id / "map.json").generic_string(),
                        rig_map::document(map, (characters / id).generic_string()), error))
                    return error_response(500, error);
                Value answer = Value::object();
                answer.set("id", Value(id));
                answer.set("bones", Value(static_cast<int64_t>(imported.bones.size())));
                answer.set("height", Value(imported.height));
                answer.set("mapped", Value(has_preset_map || has_kept_map));
                return json_response(std::move(answer));
            }
            if (method != "GET") return error_response(405, "GET or POST");
            std::vector<fs::path> found;
            if (fs::is_directory(characters, code)) {
                // A fresh error_code per probe: `.incoming` and `.trash` sit beside the
                // characters and have no rig.json, and a probe that failed must not mute
                // the rest of the walk.
                for (const auto& entry : fs::directory_iterator(characters, code)) {
                    std::error_code probe;
                    if (entry.is_directory(probe) &&
                        fs::is_regular_file(entry.path() / "rig.json", probe))
                        found.push_back(entry.path());
                }
            }
            code.clear();
            std::sort(found.begin(), found.end());
            Value list = Value::array();
            for (const fs::path& one : found) {
                rig_map::Rig rig;
                std::string load_error;
                // The list is a summary: a rig the mapper cannot read is not offered.
                if (!rig_map::load(one.generic_string(), rig, load_error)) continue;
                Value entry = Value::object();
                entry.set("id", Value(one.filename().generic_string()));
                entry.set("bones", Value(static_cast<int64_t>(rig.bones.size())));
                entry.set("height", Value(rig.height));
                entry.set("map", Value(fs::is_regular_file(one / "map.json", code)));
                {
                    bool stored = false;
                    Value origin;
                    std::string ignored;
                    if (project::read_json((one / "import.json").generic_string(), stored, origin,
                                           ignored) &&
                        stored && origin.is_object())
                        if (const Value* from = origin.find("source"))
                            if (from->is_string()) entry.set("source", Value(from->text()));
                }
                list.push(std::move(entry));
            }
            Value document = Value::object();
            document.set("characters", std::move(list));
            return json_response(std::move(document));
        }

        // The page picks a file on the operator's own machine and is never told where it
        // lands here: it names the file and its size, and this answers whether the same file
        // is already uploaded and whether a character was already assembled from it, so an
        // unchanged model does not travel the network twice or get imported twice.
        if (tail == "/lookup" && method == "GET") {
            // The routing path carries no query, so the file name and size come from the
            // request target — read from the `/characters` marker on, never from the project id.
            const size_t at_characters = target.find("/characters");
            const std::string asked =
                at_characters == std::string::npos ? std::string() : target.substr(at_characters);
            const auto query_of = [&](const char* key) {
                const std::string needle = std::string(key) + "=";
                const size_t at = asked.find(needle);
                if (at == std::string::npos) return std::string();
                const size_t from = at + needle.size();
                const size_t to = asked.find('&', from);
                return url_decode(asked.substr(from, to == std::string::npos ? std::string::npos
                                                                             : to - from));
            };
            const std::string wanted = query_of("name");
            const auto size_text = query_of("size");
            const long long size = size_text.empty() ? -1 : std::strtoll(size_text.c_str(), nullptr, 10);
            Value answer = Value::object();
            answer.set("name", Value(wanted));
            bool uploaded = false;
            if (!wanted.empty() && fs::path(wanted).filename().generic_string() == wanted &&
                size >= 0) {
                const fs::path stored = characters / ".incoming" / wanted;
                uploaded = fs::is_regular_file(stored, code) &&
                           static_cast<long long>(fs::file_size(stored, code)) == size;
            }
            answer.set("uploaded", Value(uploaded));
            // The id this file's name would become, when a character of that id is already
            // in the library: the page confirms with the operator before uploading, so the
            // upload cannot clobber `.incoming/<name>` (which the old import.json points at)
            // until they have agreed to the replacement.
            std::string replacement;
            if (!wanted.empty() && fs::path(wanted).filename().generic_string() == wanted) {
                const std::string candidate = character_id_for(fs::path(wanted).stem().generic_string());
                std::error_code probe;
                if (!candidate.empty() &&
                    fs::is_regular_file(characters / candidate / "rig.json", probe))
                    replacement = candidate;
            }
            answer.set("replaces", Value(replacement));
            Value built = Value::array();
            std::error_code walk;
            if (!wanted.empty())
                for (const auto& entry : fs::directory_iterator(characters, walk)) {
                    if (walk || !entry.is_directory(walk)) continue;
                    Value origin;
                    bool stored = false;
                    if (!project::read_json((entry.path() / "import.json").generic_string(),
                                            stored, origin, error) ||
                        !stored)
                        continue;
                    const Value* source = origin.find("source");
                    if (source == nullptr || !source->is_string()) continue;
                    if (fs::path(source->text()).filename().generic_string() != wanted) continue;
                    // The recorded size is what makes the name an identity: a different model
                    // that happens to share a name is not the one that was assembled.
                    const Value* stat = origin.find("source_stat");
                    if (size >= 0 && stat != nullptr && stat->is_array() &&
                        stat->items().size() == 2 && stat->items()[0].is_integer() &&
                        stat->items()[0].integer64() != size)
                        continue;
                    const fs::path rig = entry.path() / "rig.json";
                    if (!fs::is_regular_file(rig, code)) continue;
                    Value item = Value::object();
                    item.set("id", Value(entry.path().filename().generic_string()));
                    Value height;
                    bool read = false;
                    if (project::read_json(rig.generic_string(), read, height, error) && read)
                        if (const Value* bones = height.find("bones"))
                            item.set("bones", Value(static_cast<int64_t>(bones->items().size())));
                    built.push(std::move(item));
                }
            answer.set("characters", std::move(built));
            return json_response(std::move(answer));
        }

        // The models the export dialog can offer: every character assembled here, whatever the
        // file it came from (PMX/PMD, VRM, GLB/GLTF or FBX), by the model's name. An upload
        // nobody assembled is not a deliverable target — the dialog says so rather than listing
        // files the export would fail on.
        if (tail == "/models" && method == "GET") {
            std::error_code walk;
            Value list = Value::array();
            std::vector<std::pair<std::string, std::string>> found;
            std::map<std::string, std::string> kinds;
            for (const auto& entry : fs::directory_iterator(characters, walk)) {
                if (walk || !entry.is_directory(walk)) continue;
                Value origin;
                bool stored = false;
                if (!project::read_json((entry.path() / "import.json").generic_string(), stored,
                                        origin, error) ||
                    !stored)
                    continue;
                // What the import recorded, not what the upload was named: a zipped character
                // folder arrives as `x.zip` and is still an MMD model.
                const Value* kind = origin.find("kind");
                const Value* source = origin.find("source");
                const Value* model = origin.find("model_name");
                std::string flavor = kind != nullptr && kind->is_string() ? kind->text() : "";
                if (flavor.empty()) {
                    if (source == nullptr || !source->is_string()) continue;
                    const fs::path file(source->text());
                    std::string extension = file.extension().generic_string();
                    for (char& letter : extension)
                        letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
                    if (extension != ".pmx" && extension != ".pmd") continue;
                    flavor = "pmx";
                }
                const std::string shown = model != nullptr && model->is_string()
                                              ? model->text()
                                              : fs::path(source != nullptr && source->is_string()
                                                             ? source->text()
                                                             : std::string())
                                                    .filename()
                                                    .generic_string();
                if (!shown.empty()) {
                    found.emplace_back(shown, entry.path().filename().generic_string());
                    kinds.emplace(shown, flavor);
                }
            }
            std::sort(found.begin(), found.end());
            for (const auto& [name, id] : found) {
                Value item = Value::object();
                item.set("name", Value(name));
                item.set("character", Value(id));
                const auto flavor = kinds.find(name);
                item.set("kind", Value(flavor != kinds.end() ? flavor->second : "pmx"));
                // How many expressions the dialog can promise: the shape keys this rig shows
                // against the ARKit/MMD vocabulary. Zero means the model carries no face the
                // mapping can drive, and the dialog says so instead of promising one.
                item.set("faces", Value(int64_t{character_face_count(root, id)}));
                list.push(std::move(item));
            }
            Value answer = Value::object();
            answer.set("models", std::move(list));
            return json_response(std::move(answer));
        }

        // The panel draws the rig from these positions, so the skeleton is a separate
        // read: the slot map does not carry geometry.
        if (tail.size() > 9 && tail.compare(tail.size() - 9, 9, "/skeleton") == 0) {
            tail.resize(tail.size() - 9);
            if (tail.size() < 2 || tail[0] != '/')
                return error_response(404, "unknown character route");
            const fs::path folder_of = characters / tail.substr(1);
            if (fs::path(tail.substr(1)).filename().generic_string() != tail.substr(1))
                return error_response(403, "forbidden path");
            if (!fs::is_regular_file(folder_of / "rig.json", code))
                return error_response(404, "no such character");
            rig_map::Rig skeleton;
            if (!rig_map::load(folder_of.generic_string(), skeleton, error))
                return error_response(500, error);
            Value document = Value::object();
            document.set("id", Value(tail.substr(1)));
            document.set("height", Value(skeleton.height));
            Value list = Value::array();
            for (const rig_map::Bone& bone : skeleton.bones) {
                Value entry = Value::object();
                entry.set("name", Value(bone.name));
                entry.set("parent", Value(bone.parent));
                entry.set("depth", Value(bone.depth));
                entry.set("length", Value(bone.length));
                entry.set("topology", Value(bone.topology));
                Value rest = Value::array();
                for (const double axis : bone.rest) rest.push(Value(axis));
                entry.set("rest", std::move(rest));
                list.push(std::move(entry));
            }
            document.set("bones", std::move(list));
            return json_response(std::move(document));
        }

        // The character as a skinned glTF: the mesh the importer baked, bound to the rig, in
        // Y-up. Written on request rather than cached — it is a rewrite of rig.bin, and a
        // handful of seconds is cheaper than a second copy that can go stale unnoticed.
        if (tail.size() > 4 && tail.compare(tail.size() - 4, 4, "/glb") == 0) {
            tail.resize(tail.size() - 4);
            if (tail.size() < 2 || tail[0] != '/')
                return error_response(404, "unknown character route");
            const std::string id = tail.substr(1);
            if (id.empty() || id == "." || id == ".." ||
                fs::path(id).filename().generic_string() != id)
                return error_response(403, "forbidden path");
            const fs::path one = characters / id;
            if (!fs::is_regular_file(one / "rig.json", code))
                return error_response(404, "no such character");
            if (method != "POST") return error_response(405, "POST");
            const fs::path out = one / "character.glb";
            const fs::path log = root / "log" / "character_glb.log";
            fs::create_directories(log.parent_path(), code);
            std::vector<std::string> arguments{"--rig", one.generic_string(),
                                               "--out", out.generic_string()};
            void* process = nullptr;
            if (!spawn_logged((root / "engine" / platform::exe("character_glb")).generic_string(),
                              arguments, log, false, process, error))
                return error_response(500, error);
            platform::wait(process, -1);
            const int status = platform::exit_code(process);
            platform::close_handle(process);
            if (status != 0)
                return error_response(500, "the GLB export failed; see " + log.generic_string());
            Value receipt = Value::object();
            receipt.set("character", Value(id));
            Value written = Value::array();
            project::Stat stat;
            if (project::file_stat(out.generic_string(), stat)) {
                written.push(Value(stat.size));
                written.push(Value(stat.modified));
            }
            receipt.set("glb_stat", std::move(written));
            Value inputs = Value::object();
            for (const auto& entry : {std::pair<const char*, fs::path>{"rig", one / "rig.json"},
                                      {"bin", one / "rig.bin"},
                                      {"tool", root / "engine" /
                                                   platform::exe("character_glb")}}) {
                project::Stat source;
                Value kept = Value::array();
                if (project::file_stat(entry.second.generic_string(), source)) {
                    kept.push(Value(source.size));
                    kept.push(Value(source.modified));
                }
                inputs.set(entry.first, std::move(kept));
            }
            receipt.set("inputs", std::move(inputs));
            if (!project::atomic_json((one / "glb.json").generic_string(), receipt, error))
                return error_response(500, error);
            receipt.set("exists", Value(true));
            return json_response(std::move(receipt));
        }

        // The character's files: `rig.json` and `rig.bin` are the descriptor and its
        // buffers, served so the assembly panel can draw the character's own mesh
        // under the bones instead of only the sticks. The take artifacts are served
        // from their project folders by the block below.
        struct ServedCharacter {
            const char* suffix;
            const char* file;
            const char* type;
        };
        for (const ServedCharacter served :
             {ServedCharacter{"/rig.json", "rig.json", "application/json; charset=utf-8"},
              ServedCharacter{"/rig.bin", "rig.bin", "application/octet-stream"},
              ServedCharacter{"/character.glb", "character.glb", "model/gltf-binary"}}) {
            const std::string suffix(served.suffix);
            if (tail.size() <= suffix.size() ||
                tail.compare(tail.size() - suffix.size(), suffix.size(), suffix) != 0)
                continue;
            const std::string id = tail.substr(1, tail.size() - 1 - suffix.size());
            if (id.empty() || id == "." || id == ".." ||
                fs::path(id).filename().generic_string() != id)
                return error_response(403, "forbidden path");
            const fs::path file = characters / id / served.file;
            if (!fs::is_regular_file(file, code))
                return error_response(404, "no " + std::string(served.file) + " yet");
            return file_response(file, served.type, asked);
        }

        // A character's textures, by file name: the preview draws the baked surface with them,
        // and the GLB embeds the same files, so one copy beside the character serves both.
        {
            const std::string marker = "/textures/";
            const size_t at = tail.find(marker);
            if (at != std::string::npos) {
                const std::string id = tail.substr(1, at - 1);
                const std::string name = tail.substr(at + marker.size());
                if (id.empty() || id == "." || id == ".." ||
                    fs::path(id).filename().generic_string() != id || name.empty() ||
                    name == "." || name == ".." ||
                    fs::path(name).filename().generic_string() != name)
                    return error_response(403, "forbidden path");
                const fs::path where = characters / id / "textures" / name;
                if (!fs::is_regular_file(where, code))
                    return error_response(404, "no such texture");
                std::string lower = name;
                for (char& letter : lower) letter = static_cast<char>(std::tolower(letter));
                const char* type = "application/octet-stream";
                if (lower.size() > 4 && lower.compare(lower.size() - 4, 4, ".png") == 0)
                    type = "image/png";
                else if (lower.size() > 4 && lower.compare(lower.size() - 4, 4, ".jpg") == 0)
                    type = "image/jpeg";
                return file_response(where, type, asked);
            }
        }

        bool wants_map = false;
        if (tail.size() > 4 && tail.compare(tail.size() - 4, 4, "/map") == 0) {
            wants_map = true;
            tail.resize(tail.size() - 4);
        }
        if (tail.size() < 2 || tail[0] != '/') return error_response(404, "unknown character route");
        const std::string name = tail.substr(1);
        // A character name is one path component: anything that walks out of
        // `characters/` is refused without spelling a separator literal here.
        if (name.empty() || name == "." || name == ".." ||
            fs::path(name).filename().generic_string() != name)
            return error_response(403, "forbidden path");
        const fs::path one = characters / name;
        if (!fs::is_regular_file(one / "rig.json", code))
            return error_response(404, "no such character");
        rig_map::Rig rig;
        if (!rig_map::load(one.generic_string(), rig, error)) return error_response(500, error);
        if (!wants_map) return error_response(404, "unknown character route");

        rig_map::Map map = rig_map::infer(rig);
        const std::string map_path = (one / "map.json").generic_string();
        bool stored = false;
        Value saved;
        if (project::read_json(map_path, stored, saved, error) && stored) {
            std::string ignored;
            if (const Value* group = saved.find("body"))
                apply_group(rig, *group, map.body, rig_map::kBodyNames, false, ignored);
            if (const Value* group = saved.find("fingers"))
                apply_group(rig, *group, map.fingers, rig_map::kFingerNames, false, ignored);
        }
        if (method == "GET")
            return json_response(rig_map::document(map, one.generic_string()));
        if (method != "POST") return error_response(405, "GET or POST");

        Value request;
        std::string parse_error;
        if (!Value::parse(body, request, parse_error) || !request.is_object())
            return error_response(400, "invalid json");
        std::string why;
        if (const Value* group = request.find("body")) {
            if (!group->is_object()) return error_response(400, "body must be an object");
            apply_group(rig, *group, map.body, rig_map::kBodyNames, true, why);
        }
        if (why.empty())
            if (const Value* group = request.find("fingers")) {
                if (!group->is_object()) return error_response(400, "fingers must be an object");
                apply_group(rig, *group, map.fingers, rig_map::kFingerNames, true, why);
            }
        if (!why.empty()) return error_response(400, why);
        Value document = rig_map::document(map, one.generic_string());
        if (!project::atomic_json(map_path, document, error)) return error_response(500, error);
        return json_response(std::move(document));
    }

    // -- one project's take of a library character ----------------------------
    // `/api/projects/<pid>/characters/<cid>/…` is what a project holds about a
    // library character: the delivered motion retargeted onto the shared rig (the
    // take) and the mesh baked beside it. The rig, the slot map and the textures
    // live in the library, shared by every project; the take is built from this
    // project's motion and this project's settings, so it stays here.
    if (path.rfind("/api/projects/", 0) == 0) {
        const size_t at_characters = path.find("/characters", 14);
        if (at_characters != std::string::npos) {
            const std::string pid = path.substr(14, at_characters - 14);
            std::string error;
            std::error_code code;
            const auto one_component = [](const std::string& text) {
                return !text.empty() && text != "." && text != ".." &&
                       text.find('/') == std::string::npos &&
                       text.find('\\') == std::string::npos;
            };
            if (!one_component(pid)) return error_response(403, "forbidden path");
            const fs::path folder = project_folder(root, pid);
            if (folder.empty()) return error_response(403, "forbidden path");
            const std::string tail = path.substr(at_characters + std::strlen("/characters"));
            if (tail.size() < 2 || tail[0] != '/')
                return error_response(404, "unknown character route");
            const size_t slash = tail.find('/', 1);
            const std::string id =
                slash == std::string::npos ? tail.substr(1) : tail.substr(1, slash - 1);
            if (!one_component(id)) return error_response(403, "forbidden path");
            const std::string suffix =
                slash == std::string::npos ? std::string() : tail.substr(slash);
            const fs::path home = root / "characters" / id;
            const fs::path one = folder / "characters" / id;
            if (!fs::is_regular_file(home / "rig.json", code))
                return error_response(404, "no such character");
            // The character's own take: the delivered motion retargeted onto this rig, for whoever
            // wants to look at or hand off the character rather than the measurement skeleton.
            // `align_hands` is the one choice that visibly changes how the hands land, so the
            // request carries it and the receipt records which one produced the file on disk — a
            // receipt that did not would make the toggle look ignored.
            if (suffix == "/take") {
                const fs::path receipt_path = one / "take.json";
                if (method == "GET") {
                    bool stored = false;
                    Value receipt;
                    if (!project::read_json(receipt_path.generic_string(), stored, receipt,
                                            error) ||
                        !stored || !receipt.is_object())
                        return error_response(404, "no take yet");
                    receipt.set("exists", Value(fs::is_regular_file(one / "take.bvh", code)));
                    // Stale means an input no longer matches what the file was built from: the map
                    // was edited, the motion re-exported, or the rig re-imported. Saying so is the
                    // difference between a receipt and a claim.
                    bool stale = false;
                    if (const Value* inputs = receipt.find("inputs")) {
                        if (inputs->is_object()) {
                            for (const auto& entry : inputs->members()) {
                                fs::path where;
                                if (entry.first == "motion") where = folder / "motion.bvh";
                                else if (entry.first == "map") where = home / "map.json";
                                else if (entry.first == "rig") where = home / "rig.json";
                                else if (entry.first == "face") where = folder / "face_gnm.npz";
                                // The solver itself: a rebuilt retargeter answers differently, so
                                // every take it wrote is stale until it runs again.
                                else if (entry.first == "tool")
                                    where = root / "engine" / platform::exe("retarget_rig");
                                // The stances the foot lock was solved against.
                                else if (entry.first == "contacts") where = contact_plan_path(folder);
                                else continue;
                                project::Stat stat;
                                if (!project::file_stat(where.generic_string(), stat)) {
                                    stale = true;
                                    continue;
                                }
                                const auto& items = entry.second.items();
                                if (items.size() != 2 || !items[0].is_integer() ||
                                    !items[1].is_number() ||
                                    items[0].integer64() != stat.size ||
                                    items[1].number() != stat.modified)
                                    stale = true;
                            }
                        }
                    }
                    // A bake that wrote its metadata but lost the vertex file it names
                    // cannot serve the viewport: the page would fall back to skinning in
                    // the browser, which draws no textures and anchors by joints, not
                    // soles. Calling such a take stale is what makes the next play
                    // rebuild the bake beside the motion.
                    const fs::path mesh_record = one / "char_mesh.json";
                    if (fs::is_regular_file(mesh_record, code)) {
                        Value mesh;
                        bool parsed = false;
                        std::string mesh_error;
                        if (project::read_json(mesh_record.generic_string(), parsed, mesh,
                                               mesh_error) &&
                            parsed && mesh.is_object()) {
                            const Value* vertices = mesh.find("vertices");
                            if (vertices == nullptr || !vertices->is_string() ||
                                !fs::is_regular_file(one / vertices->text(), code))
                                stale = true;
                        }
                    }
                    receipt.set("stale", Value(stale));
                    // The character foot lock is a project setting: a take built under the
                    // other answer is not the take the operator now asks for.
                    const Value* foot_lock = receipt.find("foot_lock");
                    if (foot_lock != nullptr && foot_lock->is_bool()) {
                        CorrectionSettings settings;
                        std::string ignore;
                        if (effective_correction(folder, settings, ignore) &&
                            settings.character_foot_lock != foot_lock->boolean())
                            receipt.set("stale", Value(true));
                    }
                    return json_response(std::move(receipt));
                }
                if (method != "POST") return error_response(405, "GET or POST");
                // Every connection runs on its own thread, and two builds of one take must
                // not overlap: the retarget and the bake replace files beside the take, and
                // a racing pair can leave the bake missing with no take.json to say why.
                static std::mutex take_build_mutex;
                std::lock_guard<std::mutex> take_build_lock(take_build_mutex);
                const fs::path source = folder / "motion.bvh";
                if (!fs::is_regular_file(source, code))
                    return error_response(400, "no delivered motion at " + source.generic_string());
                Value request;
                std::string parse_error;
                if (!Value::parse(body, request, parse_error) || !request.is_object())
                    return error_response(400, "invalid json");
                // The hand chain is rest-aligned by default; without it a rig whose hand rest
                // pose differs from the source's comes out 60 degrees off (measured on Dedue).
                bool align_hands = true;
                bool fbx = false;
                // How the root travels: the original's scaled path by default, the source's own
                // translation for a take meant to line up with it, or no horizontal travel at all.
                std::string root_motion = "reference";
                // The character foot lock: asked for here, or else the project's setting under
                // the correction panel, which is where the operator keeps it.
                bool foot_lock = false;
                bool foot_lock_asked = false;
                for (const auto& member : request.members()) {
                    if (member.first == "root_motion") {
                        if (!member.second.is_string())
                            return error_response(400, "root_motion must be a string");
                        root_motion = member.second.text();
                        if (root_motion != "reference" && root_motion != "exact" &&
                            root_motion != "in-place")
                            return error_response(
                                400, "root_motion takes reference, exact or in-place");
                        continue;
                    }
                    if (member.first == "foot_lock") {
                        if (!member.second.is_bool())
                            return error_response(400, "foot_lock must be true or false");
                        foot_lock = member.second.boolean();
                        foot_lock_asked = true;
                        continue;
                    }
                    if (member.first != "align_hands" && member.first != "fbx")
                        return error_response(400, "unknown option " + member.first);
                    if (!member.second.is_bool())
                        return error_response(400, member.first + " must be true or false");
                    (member.first == "align_hands" ? align_hands : fbx) = member.second.boolean();
                }
                CorrectionSettings correction_settings;
                std::string settings_error;
                if (!effective_correction(folder, correction_settings, settings_error))
                    return error_response(500, settings_error);
                if (!foot_lock_asked) foot_lock = correction_settings.character_foot_lock;
                // A frozen root keeps the body over its own feet, so a planted foot travels with
                // it by construction; there is nothing a world lock could hold it to.
                if (foot_lock && root_motion == "in-place")
                    return error_response(400, "foot_lock needs a travelling root; root_motion "
                                               "in-place freezes the feet with the body");
                // The lock reads the correction's stances: timing, and the floor the anchors
                // are measured from. A rest frame in front of the motion stays as it is.
                fs::path contacts;
                double source_floor = 0.0;
                bool has_source_floor = false;
                bool prefix_frame = false;
                if (foot_lock) {
                    contacts = contact_plan_path(folder);
                    if (contacts.empty())
                        return error_response(409, "foot_lock needs the correction's stances: "
                                                   "apply the correction first");
                    Value report;
                    bool reported = false;
                    if (project::read_json(
                            (folder / "corrected_initial_correction.json").generic_string(),
                            reported, report, error) &&
                        reported) {
                        if (const Value* value = report.find("floor"))
                            if (value->is_number()) {
                                source_floor = value->number();
                                has_source_floor = true;
                            }
                    }
                    Value state;
                    bool found = false;
                    if (project::read_json((folder / "project.json").generic_string(), found,
                                           state, error) &&
                        found) {
                        if (const Value* exported = state.find("export"))
                            if (const Value* tpose = exported->find("tpose"))
                                prefix_frame = tpose->boolean();
                    }
                }
                // A character nobody assembled still has the inferred map the panel opens on;
                // writing it out is what keeps the two from disagreeing. The map is the
                // library's, so the inference lands there, not beside the take.
                const fs::path map_path = home / "map.json";
                if (!fs::is_regular_file(map_path, code)) {
                    rig_map::Rig rig;
                    if (!rig_map::load(home.generic_string(), rig, error))
                        return error_response(500, error);
                    if (!project::atomic_json(map_path.generic_string(),
                                              rig_map::document(rig_map::infer(rig),
                                                                home.generic_string()),
                                              error))
                        return error_response(500, error);
                }
                fs::create_directories(one, code);
                if (code) return error_response(500, "cannot create the character's take folder");
                const fs::path take = one / "take.bvh";
                std::vector<std::string> arguments{"--source", source.generic_string(),
                                                   "--rig", home.generic_string(),
                                                   "--map", map_path.generic_string(),
                                                   "--out", take.generic_string()};
                // The face stage's head pose corrects the body tracker's biased head pitch
                // when both the face output and its camera track are there.
                {
                    const fs::path face_head = folder / "face_gnm.npz";
                    const fs::path camera_track = folder / "flow_camera.npz";
                    if (fs::is_regular_file(face_head, code) &&
                        fs::is_regular_file(camera_track, code))
                        arguments.insert(arguments.end(),
                                         {"--face-head", face_head.generic_string(), "--camera",
                                          camera_track.generic_string()});
                }
                arguments.push_back(align_hands ? "--align-hands" : "--no-align-hands");
                if (root_motion != "reference")
                    arguments.insert(arguments.end(), {"--root-motion", root_motion});
                if (foot_lock) {
                    arguments.push_back("--foot-lock");
                    arguments.insert(arguments.end(), {"--contacts", contacts.generic_string()});
                    if (has_source_floor)
                        arguments.insert(arguments.end(),
                                         {"--source-floor", std::to_string(source_floor)});
                    if (prefix_frame) arguments.insert(arguments.end(), {"--prefix-frames", "1"});
                }
                if (fbx)
                    arguments.insert(arguments.end(),
                                     {"--out-fbx", (one / "take.fbx").generic_string()});
                const fs::path log = folder / "log" / "retarget_rig.log";
                fs::create_directories(log.parent_path(), code);
                void* process = nullptr;
                if (!spawn_logged((root / "engine" / platform::exe("retarget_rig")).generic_string(),
                                  arguments, log, false, process, error))
                    return error_response(500, error);
                platform::wait(process, -1);
                const int status = platform::exit_code(process);
                platform::close_handle(process);
                if (status != 0)
                    return error_response(500, "the retarget failed; see " + log.generic_string());
                // The character's own surface, baked beside the take so the viewport streams it a
                // frame at a time like the body's. A bake that fails leaves the take usable and
                // the viewer falls back to skinning in the page, so it is not an error here.
                {
                    const fs::path mesh_tool =
                        root / "engine" / platform::exe("export_character_mesh");
                    if (fs::is_regular_file(mesh_tool, code)) {
                        std::vector<std::string> mesh_arguments{
                            "--rig", home.generic_string(),
                            "--take", take.generic_string(),
                            "--out", one.generic_string()};
                        const fs::path mesh_log = folder / "log" / "export_character_mesh.log";
                        void* mesh_process = nullptr;
                        std::string mesh_error;
                        if (spawn_logged(mesh_tool.generic_string(), mesh_arguments, mesh_log,
                                         false, mesh_process, mesh_error)) {
                            platform::wait(mesh_process, -1);
                            platform::close_handle(mesh_process);
                        } else {
                            log_line("character mesh skipped: " + mesh_error);
                        }
                    }
                }
                Value receipt = Value::object();
                receipt.set("align_hands", Value(align_hands));
                receipt.set("root_motion", Value(root_motion));
                receipt.set("fbx", Value(fbx));
                receipt.set("foot_lock", Value(foot_lock));
                Value written = Value::array();
                project::Stat stat;
                if (project::file_stat(take.generic_string(), stat)) {
                    written.push(Value(stat.size));
                    written.push(Value(stat.modified));
                }
                receipt.set("take_stat", std::move(written));
                {
                    // What this take was made from: the delivered motion, the slot map and the rig.
                    // A map edited afterwards makes every number in the file unanswered by the
                    // character it claims to show.
                    Value inputs = Value::object();
                    for (const auto& entry : {std::pair<const char*, fs::path>{
                                                  "motion", source},
                                              {"map", map_path},
                                              {"rig", home / "rig.json"},
                                              {"face", fs::is_regular_file(folder / "face_gnm.npz",
                                                                           code)
                                                           ? folder / "face_gnm.npz"
                                                           : fs::path{}},
                                              {"tool", root / "engine" /
                                                           platform::exe("retarget_rig")},
                                              {"contacts", foot_lock ? contacts : fs::path{}}}) {
                        if (entry.second.empty()) continue;
                        project::Stat stat;
                        Value kept = Value::array();
                        if (project::file_stat(entry.second.generic_string(), stat)) {
                            kept.push(Value(stat.size));
                            kept.push(Value(stat.modified));
                        }
                        inputs.set(entry.first, std::move(kept));
                    }
                    receipt.set("inputs", std::move(inputs));
                }
                if (!project::atomic_json(receipt_path.generic_string(), receipt, error))
                    return error_response(500, error);
                receipt.set("exists", Value(true));
                return json_response(std::move(receipt));
            }
            // The take as a file: the panel draws the BVH with its own reader, the FBX is
            // for handing the character to a DCC, and the `char_*` files are the surface
            // the bake wrote beside the take.
            struct ServedTake {
                const char* suffix;
                const char* file;
                const char* type;
            };
            for (const ServedTake served :
                 {ServedTake{"/take.bvh", "take.bvh", "application/octet-stream"},
                  ServedTake{"/take.fbx", "take.fbx", "application/octet-stream"},
                  ServedTake{"/char_mesh.json", "char_mesh.json",
                             "application/json; charset=utf-8"},
                  ServedTake{"/char_vertices.f32", "char_vertices.f32",
                             "application/octet-stream"},
                  // The surface's texture coordinates and per-triangle material, so the preview can
                  // texture the baked mesh instead of only shading it.
                  ServedTake{"/char_uv.f32", "char_uv.f32", "application/octet-stream"},
                  ServedTake{"/char_material.u32", "char_material.u32",
                             "application/octet-stream"},
                  ServedTake{"/char_faces.u32", "char_faces.u32",
                             "application/octet-stream"}}) {
                const std::string wanted(served.suffix);
                if (suffix != wanted) continue;
                const fs::path file = one / served.file;
                if (!fs::is_regular_file(file, code))
                    return error_response(404, "no " + std::string(served.file) + " yet");
                return file_response(file, served.type, asked);
            }
            return error_response(404, "unknown character route");
        }
    }
    // `POST /api/projects/<id>/person` switches which actor the chain follows.
    const std::string take_suffix_probe = "/take";
    const bool take_route =
        method == "POST" && path.rfind("/api/projects/", 0) == 0 &&
        path.size() > take_suffix_probe.size() &&
        path.compare(path.size() - take_suffix_probe.size(), take_suffix_probe.size(),
                     take_suffix_probe) == 0;
    const std::string person_suffix = "/person";
    const bool person_route =
        method == "POST" && path.rfind("/api/projects/", 0) == 0 &&
        path.size() > person_suffix.size() &&
        path.compare(path.size() - person_suffix.size(), person_suffix.size(), person_suffix) == 0;
    // Contact timing reads and writes the same resource, so the route matches
    // both verbs and the method picks the handler below.
    const std::string contacts_suffix = "/contacts";
    const bool contacts_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > contacts_suffix.size() &&
        path.compare(path.size() - contacts_suffix.size(), contacts_suffix.size(),
                     contacts_suffix) == 0;
    // Correction options are read and written the same way.
    const std::string correction_suffix = "/correction";
    const bool correction_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > correction_suffix.size() &&
        path.compare(path.size() - correction_suffix.size(), correction_suffix.size(),
                     correction_suffix) == 0;
    const std::string export_suffix = "/export";
    const bool export_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > export_suffix.size() &&
        path.compare(path.size() - export_suffix.size(), export_suffix.size(), export_suffix) ==
            0;
    const std::string vrma_suffix = "/vrma";
    const bool vrma_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > vrma_suffix.size() &&
        path.compare(path.size() - vrma_suffix.size(), vrma_suffix.size(), vrma_suffix) == 0;
    const std::string npz_suffix = "/npz";
    const bool npz_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > npz_suffix.size() &&
        path.compare(path.size() - npz_suffix.size(), npz_suffix.size(), npz_suffix) == 0;
    const std::string vmd_suffix = "/vmd";
    const bool vmd_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > vmd_suffix.size() &&
        path.compare(path.size() - vmd_suffix.size(), vmd_suffix.size(), vmd_suffix) == 0;
    const std::string hands_suffix = "/hands";
    const bool hands_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > hands_suffix.size() &&
        path.compare(path.size() - hands_suffix.size(), hands_suffix.size(), hands_suffix) == 0;
    const std::string options_suffix = "/options";
    const bool options_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > options_suffix.size() &&
        path.compare(path.size() - options_suffix.size(), options_suffix.size(),
                     options_suffix) == 0;
    // The preview's geometry travels in the query string, which `route` has
    // already stripped from `path`; the handler reads the numbers from `target`.
    const std::string preview_suffix = "/preview";
    const bool preview_route =
        path.rfind("/api/projects/", 0) == 0 && path.size() > preview_suffix.size() &&
        path.compare(path.size() - preview_suffix.size(), preview_suffix.size(), preview_suffix) ==
            0;
    const auto ends_with = [&path](const std::string& suffix) {
        return path.size() > suffix.size() &&
               path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    // GNM viewer data: the head mesh topology, the posed vertices of one frame
    // (computed from face_gnm.npz with the C++ GNM forward) and the 729 2-D
    // sample landmarks the fitter uses.
    const bool gnm_mesh_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/gnm/mesh");
    const bool gnm_head_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/gnm/head");
    const bool gnm_landmarks_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/gnm/landmarks2d");
    const bool copy_route = path.rfind("/api/projects/", 0) == 0 && ends_with("/copy");
    const bool open_route = path.rfind("/api/projects/", 0) == 0 && ends_with("/open");
    const bool trim_route = path.rfind("/api/projects/", 0) == 0 && ends_with("/trim");
    const bool workspace_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/workspace");
    // The two face deliverables: the ARKit weight track, and the rig where a control point
    // drives a bone. Both read the same `face_params.npz` the face stage writes.
    const bool face_arkit_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/face/arkit");
    const bool face_rig_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/face/rig");
    // One submission that produces a `.blend`: a head the operator supplies, judged for the ARKit
    // vocabulary, with the project's own expression track keyed on it.
    const bool face_blend_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/face/blend");
    // The native FLAME head: run the forward as a stage over the take, then build the
    // animated head into a portable `.blend`. Coefficients are external (a project
    // `flame_coeff.npz`), or a neutral template when none was supplied.
    const bool face_flame_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/face/flame");
    // One unified face track: the ARKit weights, the head pose values and a FLAME reference
    // in a single document, so a rig, an ARKit head and the FLAME head read one source.
    const bool face_track_route =
        path.rfind("/api/projects/", 0) == 0 && ends_with("/face/track");
    if (method == "POST" && path != "/api/jobs" && path != "/api/models" &&
        path != "/api/presets" && path.rfind("/api/presets/", 0) != 0 &&
        path != "/api/settings" && path != "/api/shutdown" &&
        !person_route && !take_route && !contacts_route && !vmd_route && !npz_route &&
        !vrma_route &&
        !correction_route && !export_route && !copy_route && !open_route && !hands_route &&
        !preview_route && !trim_route && !options_route && !workspace_route &&
        !face_arkit_route && !face_rig_route && !face_blend_route && !face_flame_route &&
        !face_track_route)
        return error_response(405, "method not allowed");
    // `GET /api/projects/<id>/blend.zip` packs the portable Blender bundle: the
    // project it was built for, the clip beside it and the camera report.
    {
        const std::string suffix = "/blend.zip";
        if (path.rfind("/api/projects/", 0) == 0 && path.size() > suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string id = path.substr(14, path.size() - 14 - suffix.size());
            const fs::path folder = project_folder(root, id);
            if (folder.empty()) return error_response(403, "forbidden path");
            const fs::path bundle = folder / "blend";
            std::error_code code;
            if (!fs::is_directory(bundle, code))
                return error_response(404, "no Blender project; export it first");
            std::vector<artifacts::ZipFileMember> members;
            // The bundle can hold folders (the baked surface caches), so the walk is
            // recursive and members keep their path inside it.
            for (const auto& entry : fs::recursive_directory_iterator(bundle, code)) {
                if (code || !entry.is_regular_file()) continue;
                std::error_code relative_code;
                const std::string name =
                    fs::relative(entry.path(), bundle, relative_code).generic_string();
                if (relative_code || name.empty()) continue;
                artifacts::ZipFileMember member;
                member.name = name;
                member.path = entry.path().generic_string();
                members.push_back(std::move(member));
            }
            std::sort(members.begin(), members.end(),
                      [](const artifacts::ZipFileMember& first,
                         const artifacts::ZipFileMember& second) {
                          return first.name < second.name;
                      });
            if (members.empty()) return error_response(404, "the Blender project is empty");
            const fs::path archive = folder / "blend.zip";
            std::string archive_error;
            if (!artifacts::save_zip_files(archive.generic_string(), members, archive_error))
                return error_response(500, archive_error.empty() ? "cannot pack the project"
                                                                 : archive_error);
            Response response = file_response(archive, "application/zip", Conditionals{});
            // The archive is only the transport: keeping it would double the
            // project's disk use, and the surface caches are the large part. It
            // cannot go before the body does, so the writer removes it afterwards.
            if (response.stream != nullptr) response.stream->remove_after = true;
            response.headers.emplace_back(
                "Content-Disposition",
                "attachment; filename=\"" + download_filename(folder, 0, "motion.zip") + "\"");
            return response;
        }
    }
    // The exported motion and its preview surface are served straight from the
    // project; nothing else in a project directory is reachable.
    struct Served {
        const char* name;
        const char* type;
        bool download;
    };
    static const Served kServed[] = {
        {"motion.bvh", "application/octet-stream", true},
        {"motion.fbx", "application/octet-stream", true},
        {"motion.vmd", "application/octet-stream", true},
        {"motion.npz", "application/octet-stream", true},
        {"motion.vrma", "model/gltf-binary", true},
        {"motion_mesh.json", "application/json; charset=utf-8", false},
        {"motion_vertices.f32", "application/octet-stream", false},
        {"motion_faces.u32", "application/octet-stream", false},
        // The source clip, so the viewer can show the motion over the video.
        {"input.mp4", "video/mp4", false},
        // The face stage's tracked 478-point mesh, in image pixels: the page draws it over the
        // clip, so a tracked take can be checked by eye.
        {"face_landmarks.npy", "application/octet-stream", false},
        // The GNM backend's raw outputs: identity / expression / openxr / arkit.
        {"face_gnm.npz", "application/octet-stream", true},
        // The face deliverables: ARKit weights, the rig binding and the points a rig binds.
        {"face_arkit.json", "application/json; charset=utf-8", true},
        // The unified face track: ARKit weights, head pose values and a FLAME reference in one.
        {"face_track.json", "application/json; charset=utf-8", true},
        {"face_rig.json", "application/json; charset=utf-8", true},
        {"face_points.json", "application/json; charset=utf-8", true},
        // The face Blender project: the submitted head with this project's expressions keyed on it.
        {"face.blend", "application/octet-stream", true},
        // The native FLAME head: its baked mesh for download, and the animated Blender project.
        {"flame.npz", "application/octet-stream", true},
        {"flame.blend", "application/octet-stream", true},
        {"flame_coeff.npz", "application/octet-stream", false},
        // The ARKit->FLAME mapped coefficients, written when the head is driven from ARKit.
        {"flame_arkit_coeff.npz", "application/octet-stream", false},
        // The composed clip + viewport preview written by the encoder.
        {"preview.mp4", "video/mp4", true},
    };
    // A checked person other than the active one keeps their motion in their own
    // folder; the viewport loads each of them through this route.
    {
        const std::string marker = "/people/";
        const size_t people_at = path.find(marker, 14);
        if (path.rfind("/api/projects/", 0) == 0 && people_at != std::string::npos) {
            const std::string id = path.substr(14, people_at - 14);
            const std::string rest = path.substr(people_at + marker.size());
            const size_t slash = rest.find('/');
            if (slash != std::string::npos) {
                const std::string number = rest.substr(0, slash);
                const std::string name = rest.substr(slash + 1);
                const bool digits = !number.empty() &&
                                    std::all_of(number.begin(), number.end(),
                                                [](unsigned char c) { return std::isdigit(c); });
                const Served* served = nullptr;
                for (const Served& entry : kServed)
                    if (name == entry.name) served = &entry;
                if (digits && served != nullptr) {
                    const fs::path folder = project_folder(root, id);
                    if (folder.empty()) return error_response(403, "forbidden path");
                    char person[16] = {0};
                    std::snprintf(person, sizeof(person), "person_%04d", std::stoi(number));
                    const fs::path file =
                        person_motion_path(folder, std::stoi(number), served->name);
                    if (file.empty()) return error_response(404, "no motion for that person");
                    Response response = file_response(file, served->type, asked);
                    if (served->download)
                        response.headers.emplace_back(
                            "Content-Disposition",
                            "attachment; filename=\"" +
                                download_filename(folder, std::stoi(number), served->name) + "\"");
                    return response;
                }
            }
        }
    }
    for (const Served& served : kServed) {
        const std::string suffix = std::string("/") + served.name;
        if (path.rfind("/api/projects/", 0) != 0 || path.size() <= suffix.size() ||
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) != 0)
            continue;
        const std::string id = path.substr(14, path.size() - 14 - suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        const fs::path file = folder / served.name;
        std::error_code code;
        // A preview under construction has not published its name yet; saying so
        // beats handing the page the previous file, or none.
        if (std::string(served.name) == "preview.mp4" &&
            (fs::is_regular_file(folder / "preview.partial.mp4", code) ||
             fs::is_regular_file(folder / ".preview.rgb", code)))
            return error_response(409, "the preview is being written");
        if (!fs::is_regular_file(file, code)) return error_response(404, "no exported motion");
        Response response = file_response(file, served.type, asked);
        if (served.download) {
            // The motion carries the person's name; the composed preview keeps the
            // project's, so the two downloads never look like the same file.
            const bool motion = std::string(served.name).rfind("motion.", 0) == 0;
            const std::string label =
                motion ? download_filename(folder, 0, served.name)
                       : id + "-" + served.name;
            response.headers.emplace_back("Content-Disposition",
                                          "attachment; filename=\"" + label + "\"");
        }
        return response;
    }
    // `GET` reports the delivered BVH flavour; `POST` changes it.
    if (export_route) {
        const std::string id = path.substr(14, path.size() - 14 - export_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::error_code code;
        if (!fs::is_regular_file(folder / "project.json", code))
            return error_response(404, "no such project");
        std::string error;
        if (method == "POST") {
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "invalid json");
            const Value* profile = request.find("profile");
            const Value* tpose = request.find("tpose");
            const Value* origin = request.find("origin");
            const Value* symmetric = request.find("symmetric");
            const Value* fbx = request.find("fbx");
            const Value* mesh = request.find("mesh");
            const Value* scene = request.find("scene");
            const Value* camera = request.find("camera");
            const Value* camera_source = request.find("camera_source");
            const Value* camera_move = request.find("camera_move");
            const Value* format = request.find("format");
            const Value* name = request.find("name");
            const Value* mmd = request.find("mmd");
            const Value* model = request.find("model");
            const Value* character = request.find("character");
            const Value* face_head = request.find("face_head");
            const Value* gnm_head = request.find("gnm_head");
            const Value* rigify_rig = request.find("rigify_rig");
            if (profile == nullptr && tpose == nullptr && origin == nullptr &&
                symmetric == nullptr && fbx == nullptr && mesh == nullptr &&
                scene == nullptr && camera == nullptr && camera_source == nullptr &&
                camera_move == nullptr && mmd == nullptr && model == nullptr &&
                character == nullptr && face_head == nullptr && gnm_head == nullptr &&
                rigify_rig == nullptr &&
                format == nullptr && name == nullptr)
                return error_response(400, "send profile, tpose, origin, symmetric and/or fbx");
            if (profile != nullptr && (!profile->is_string() ||
                                       (profile->text() != "generic" &&
                                        profile->text() != "biped")))
                return error_response(400, "profile must be generic or biped");
            if (tpose != nullptr && !tpose->is_bool())
                return error_response(400, "tpose must be true or false");
            if (origin != nullptr && !origin->is_bool())
                return error_response(400, "origin must be true or false");
            if (symmetric != nullptr && !symmetric->is_bool())
                return error_response(400, "symmetric must be true or false");
            if (fbx != nullptr && !fbx->is_bool())
                return error_response(400, "fbx must be true or false");
            if (mesh != nullptr && !mesh->is_bool())
                return error_response(400, "mesh must be true or false");
            if (scene != nullptr && !scene->is_bool())
                return error_response(400, "scene must be true or false");
            if (camera != nullptr && !camera->is_bool())
                return error_response(400, "camera must be true or false");
            if (camera_source != nullptr && (!camera_source->is_string() ||
                                             (camera_source->text() != "source" &&
                                              camera_source->text() != "scene")))
                return error_response(400, "camera_source must be source or scene");
            if (camera_move != nullptr && (!camera_move->is_number() ||
                                           camera_move->number() < 0.0 ||
                                           camera_move->number() > 100.0))
                return error_response(400, "camera_move must be 0..100 percent");
            if (format != nullptr && (!format->is_string() ||
                                      (format->text() != "bvh" && format->text() != "fbx" &&
                                       format->text() != "blend" && format->text() != "vmd" &&
                                       format->text() != "npz" && format->text() != "vrma")))
                return error_response(400, "format must be bvh, fbx, blend, vmd, npz or vrma");
            if (mmd != nullptr && !mmd->is_bool())
                return error_response(400, "mmd must be true or false");
            if (model != nullptr && !model->is_string())
                return error_response(400, "model must be a file name");
            if (character != nullptr && !character->is_string())
                return error_response(400, "character must be a character id");
            if (face_head != nullptr && !face_head->is_string())
                return error_response(400, "face_head must be a file name");
            if (gnm_head != nullptr && !gnm_head->is_bool())
                return error_response(400, "gnm_head must be true or false");
            if (rigify_rig != nullptr && !rigify_rig->is_bool())
                return error_response(400, "rigify_rig must be true or false");
            if (name != nullptr) {
                // The name becomes a download filename, so it may not carry a directory.
                if (!name->is_string() || name->text().empty() || name->text().size() > 128 ||
                    name->text().find_first_of("/\\") != std::string::npos)
                    return error_response(400, "name must be a plain file name");
            }
            bool found = false;
            Value manifest;
            if (!project::read_json((folder / "project.json").generic_string(), found, manifest,
                                    error))
                return error_response(500, error);
            Value record = Value::object();
            if (const Value* existing = manifest.find("export"))
                if (existing->is_object()) record = *existing;
            if (profile != nullptr) record.set("profile", *profile);
            if (tpose != nullptr) record.set("tpose", *tpose);
            if (origin != nullptr) record.set("origin", *origin);
            if (symmetric != nullptr) record.set("symmetric", *symmetric);
            if (fbx != nullptr) record.set("fbx", *fbx);
            if (mesh != nullptr) record.set("mesh", *mesh);
            if (scene != nullptr) record.set("scene", *scene);
            if (camera != nullptr) record.set("camera", *camera);
            if (camera_source != nullptr) record.set("camera_source", *camera_source);
            if (camera_move != nullptr) record.set("camera_move", *camera_move);
            if (format != nullptr) record.set("format", *format);
            if (name != nullptr) record.set("name", *name);
            if (mmd != nullptr) record.set("mmd", *mmd);
            if (character != nullptr && !character->text().empty()) {
                // A character named by the caller is resolved the way the VMD route resolves
                // one: through its import record, which is what an assembled character has
                // when it came from a server-side path and never entered `.incoming`.
                std::string model_error;
                const fs::path resolved =
                    character_model(root, character->text(), model_error);
                if (resolved.empty()) return error_response(400, model_error);
                record.set("pmx", Value(resolved.generic_string()));
                record.set("pmx_name", Value(resolved.filename().generic_string()));
                record.set("character", *character);
            }
            if (face_head != nullptr) {
                // A blendshape head the project will carry beside the body. Naming it empty
                // clears the choice; naming one that is not an upload is refused, because a
                // silent "no head" would look like a working export.
                const std::string wanted = face_head->text();
                if (wanted.empty()) {
                    record.set("face_head", Value(""));
                    record.set("face_head_name", Value(""));
                } else {
                    const fs::path head_path = uploaded_model(root, wanted, code);
                    if (head_path.empty())
                        return error_response(400, "that head is not uploaded yet: " + wanted);
                    record.set("face_head", Value(head_path.generic_string()));
                    record.set("face_head_name", Value(wanted));
                }
            }
            if (gnm_head != nullptr) record.set("gnm_head", *gnm_head);
            if (rigify_rig != nullptr) record.set("rigify_rig", *rigify_rig);
            if (model != nullptr && !model->text().empty() &&
                !(character != nullptr && !character->text().empty())) {
                // The page names the model; the server resolves it to the uploaded PMX and the
                // assembled character whose rig and slot map its take is solved on. Neither
                // path goes back to the page.
                const std::string wanted = model->text();
                if (fs::path(wanted).filename().generic_string() != wanted)
                    return error_response(400, "model must be a file name");
                const fs::path pmx_path = uploaded_model(root, wanted, code);
                if (pmx_path.empty())
                    return error_response(400, "that model is not uploaded yet: " + wanted);
                record.set("pmx", Value(pmx_path.generic_string()));
                record.set("pmx_name", Value(wanted));
                // Which assembled character came from this file: its rig.json and map.json are
                // what retargets the take onto the model.
                std::string owner;
                for (const auto& entry : fs::directory_iterator(root / "characters", code)) {
                    std::error_code probe;
                    if (!entry.is_directory(probe))
                        continue;
                    Value origin;
                    bool stored = false;
                    if (!project::read_json((entry.path() / "import.json").generic_string(),
                                            stored, origin, error) ||
                        !stored)
                        continue;
                    const Value* model_name = origin.find("model_name");
                    const Value* source = origin.find("source");
                    const std::string came_from =
                        model_name != nullptr && model_name->is_string()
                            ? model_name->text()
                            : source != nullptr && source->is_string()
                                  ? fs::path(source->text()).filename().generic_string()
                                  : std::string();
                    if (came_from == wanted)
                        owner = entry.path().filename().generic_string();
                }
                code.clear();
                if (owner.empty())
                    return error_response(400, "that model has not been assembled: " + wanted);
                record.set("character", Value(owner));
            }
            manifest.set("export", std::move(record));
            if (!project::atomic_json((folder / "project.json").generic_string(), manifest, error))
                return error_response(500, error);
        }
        ExportSettings settings;
        if (!read_export_settings(folder, settings, error)) return error_response(500, error);
        Value document = Value::object();
        document.set("profile", Value(settings.profile));
        document.set("tpose", Value(settings.tpose));
        document.set("origin", Value(settings.origin));
        document.set("symmetric", Value(settings.symmetric));
        document.set("fbx", Value(settings.fbx));
        document.set("mesh", Value(settings.mesh));
        document.set("scene", Value(settings.scene));
        document.set("camera", Value(settings.camera));
        document.set("camera_source", Value(settings.camera_source));
        document.set("camera_move", Value(settings.camera_move));
        document.set("mmd", Value(settings.mmd));
        if (!settings.pmx_name.empty()) document.set("pmx_name", Value(settings.pmx_name));
        if (!settings.face_head_name.empty())
            document.set("face_head_name", Value(settings.face_head_name));
        document.set("gnm_head", Value(settings.gnm_head));
        document.set("rigify_rig", Value(settings.rigify_rig));
        {
            std::error_code track_code;
            document.set("camera_available",
                         Value(fs::is_regular_file(folder / "flow_camera.npz", track_code) ||
                               fs::is_regular_file(folder / "scene_camera.json", track_code)));
        }
        document.set("format", Value(settings.format));
        document.set("name", Value(settings.name));
        Value profiles = Value::array();
        for (const char* name : {"generic", "biped"}) profiles.push(Value(name));
        document.set("profiles", std::move(profiles));
        return json_response(std::move(document));
    }
    // The HaMeR finger pass: one switch, stored with the project's FlowHMR
    // options, so a rerun of the motion chain picks it up.
    if (hands_route) {
        const std::string id = path.substr(14, path.size() - 14 - hands_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::string error;
        std::error_code code;
        if (!fs::is_regular_file(folder / "project.json", code))
            return error_response(404, "no such project");
        if (method == "POST") {
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "invalid json");
            const Value* hamer = request.find("hamer");
            if (hamer == nullptr) return error_response(400, "send hamer");
            if (!hamer->is_bool()) return error_response(400, "hamer must be true or false");
            bool found = false;
            Value manifest;
            if (!project::read_json((folder / "project.json").generic_string(), found, manifest,
                                    error))
                return error_response(500, error);
            Value options = Value::object();
            if (const Value* existing = manifest.find("flow_options"))
                if (existing->is_object()) options = *existing;
            options.set("hamer", *hamer);
            manifest.set("flow_options", std::move(options));
            if (!project::atomic_json((folder / "project.json").generic_string(), manifest, error))
                return error_response(500, error);
        }
        FlowOptions options;
        if (!read_flow_options(folder, options, error)) return error_response(500, error);
        Value document = Value::object();
        document.set("hamer", Value(options.hamer));
        document.set("has_hands",
                     Value(fs::is_regular_file(folder / "flow_hamer_hands.npz", code)));
        return json_response(std::move(document));
    }
    // `GET/POST /api/projects/<id>/options` is the run settings panel: the hand
    // pass, the camera sampling and the processing resources.
    if (options_route) {
        const std::string id = path.substr(14, path.size() - 14 - options_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::error_code code;
        if (!fs::is_regular_file(folder / "project.json", code))
            return error_response(404, "no such project");
        std::string error;
        if (method == "POST") {
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "invalid json");
            bool found = false;
            Value manifest;
            if (!project::read_json((folder / "project.json").generic_string(), found, manifest,
                                    error) ||
                !found)
                return error_response(500, error.empty() ? "no project.json" : error);
            Value flow = Value::object();
            if (const Value* existing = manifest.find("flow_options"))
                if (existing->is_object()) flow = *existing;
            if (const Value* hamer = request.find("hamer")) {
                if (!hamer->is_bool()) return error_response(400, "hamer must be true or false");
                flow.set("hamer", *hamer);
            }
            const char* switches[] = {"fast_sam", "sam_batch4", "sam_gpu_crop",
                                      "sam_hand_stride4", "background", "face"};
            for (const char* key : switches) {
                const Value* value = request.find(key);
                if (value == nullptr) continue;
                if (!value->is_bool()) return error_response(400, std::string(key) +
                                                                     " must be true or false");
                flow.set(key, *value);
            }
            if (const Value* backend = request.find("face_backend")) {
                if (!backend->is_string())
                    return error_response(400, "face_backend must be a string");
                const std::string value = backend->text();
                if (value != "mediapipe" && value != "smirk" && value != "auto" &&
                    value != "gnm")
                    return error_response(400, "face_backend must be mediapipe, smirk, auto or gnm");
                flow.set("face_backend", Value(value));
            }
            if (const Value* steps = request.find("face_gnm_fit")) {
                if (!steps->is_number())
                    return error_response(400, "face_gnm_fit must be a number");
                const int64_t value = steps->integer64();
                if (value < 0 || value > 20000)
                    return error_response(400, "face_gnm_fit must be 0..20000");
                flow.set("face_gnm_fit", Value(value));
            }
            if (const Value* identity = request.find("face_gnm_fit_identity")) {
                if (!identity->is_bool())
                    return error_response(400, "face_gnm_fit_identity must be a bool");
                flow.set("face_gnm_fit_identity", *identity);
            }
            if (const Value* focal = request.find("face_gnm_fit_focal")) {
                if (!focal->is_bool())
                    return error_response(400, "face_gnm_fit_focal must be a bool");
                flow.set("face_gnm_fit_focal", *focal);
            }
            if (const Value* temporal = request.find("face_gnm_temporal")) {
                if (!temporal->is_number())
                    return error_response(400, "face_gnm_temporal must be a number");
                const int64_t value = temporal->integer64();
                if (value < 0 || value > 20000)
                    return error_response(400, "face_gnm_temporal must be 0..20000");
                flow.set("face_gnm_temporal", Value(value));
            }
            if (const Value* calibration = request.find("face_gnm_calibration")) {
                if (!calibration->is_number())
                    return error_response(400, "face_gnm_calibration must be a number");
                const int64_t value = calibration->integer64();
                if (value < 0 || value > 20000)
                    return error_response(400, "face_gnm_calibration must be 0..20000");
                flow.set("face_gnm_calibration", Value(value));
            }
            if (const Value* interval = request.find("camera_interval")) {
                if (!interval->is_number())
                    return error_response(400, "camera_interval must be a number");
                const int64_t value = interval->integer64();
                static const int64_t allowed[] = {-1, 0, 1, 2, 5, 10, 30};
                if (std::find(std::begin(allowed), std::end(allowed), value) ==
                    std::end(allowed))
                    return error_response(400, "unsupported camera interval");
                flow.set("camera_interval", Value(value));
            }
            manifest.set("flow_options", std::move(flow));
            if (const Value* mode = request.find("compute_mode")) {
                if (!mode->is_string()) return error_response(400, "compute_mode must be a string");
                const std::string value = mode->text();
                if (value != "auto" && value != "low_memory")
                    return error_response(400, "compute_mode must be auto or low_memory");
                manifest.set("compute_mode", Value(value));
            }
            if (!project::atomic_json((folder / "project.json").generic_string(), manifest, error))
                return error_response(500, error);
        }
        FlowOptions options;
        if (!read_flow_options(folder, options, error)) return error_response(500, error);
        const RunOptions run = read_run_options(folder);
        Value document = Value::object();
        document.set("hamer", Value(options.hamer));
        document.set("camera_interval", Value(static_cast<int64_t>(options.camera_interval)));
        document.set("compute_mode", Value(run.compute_mode));
        document.set("fast_sam", Value(options.fast_sam));
        document.set("sam_batch4", Value(options.sam_batch4));
        document.set("sam_gpu_crop", Value(options.sam_gpu_crop));
        document.set("sam_hand_stride4", Value(options.sam_hand_stride4));
        document.set("background", Value(options.background));
        document.set("face", Value(options.face));
        document.set("face_backend", Value(options.face_backend));
        document.set("face_gnm_fit", Value(static_cast<int64_t>(options.face_gnm_fit)));
        document.set("face_gnm_fit_identity", Value(options.face_gnm_fit_identity));
        document.set("face_gnm_fit_focal", Value(options.face_gnm_fit_focal));
        document.set("face_gnm_temporal", Value(static_cast<int64_t>(options.face_gnm_temporal)));
        document.set("face_gnm_calibration", Value(static_cast<int64_t>(options.face_gnm_calibration)));
        return json_response(std::move(document));
    }
    // The preview video is posted one composed frame at a time: the page draws the
    // clip and the viewport, and a whole clip would never fit in one request.
    if (gnm_mesh_route || gnm_head_route || gnm_landmarks_route) {
        const std::string suffix = gnm_mesh_route ? "/gnm/mesh"
                                   : gnm_head_route ? "/gnm/head" : "/gnm/landmarks2d";
        const std::string id = path.substr(14, path.size() - 14 - suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        const fs::path gnm_file = folder / "face_gnm.npz";
        std::error_code code;
        if (!fs::is_regular_file(gnm_file, code))
            return error_response(404, "no GNM face output");
        artifacts::Archive archive;
        std::string read_error;
        if (!artifacts::load_npz(gnm_file.generic_string(), archive, read_error))
            return error_response(500, "cannot read face_gnm.npz: " + read_error);
        if (gnm_landmarks_route) {
            const artifacts::Array* marks = archive.find("landmarks");
            if (marks == nullptr || marks->dtype != artifacts::Dtype::F32)
                return error_response(404, "face_gnm.npz has no landmarks");
            Response response;
            response.content_type = "application/octet-stream";
            response.body.assign(reinterpret_cast<const char*>(marks->bytes.data()),
                                 marks->bytes.size());
            return response;
        }
        struct GnmView {
            std::mutex mutex;
            bool tried = false;
            std::shared_ptr<gnm::Model> model;
            std::vector<int32_t> triangles;
            std::vector<int32_t> landmarks;
            std::string error;
        };
        static GnmView view;
        {
            std::lock_guard<std::mutex> lock(view.mutex);
            if (!view.tried) {
                view.tried = true;
                const fs::path graphs =
                    fs::path(services::graph_dir(root.generic_string())) / "face" / "gnm";
                std::shared_ptr<gnm::Model> model(new gnm::Model());
                std::string model_error;
                if (!model->load((graphs / "gnm_head.npz").generic_string(), model_error)) {
                    view.error = "cannot load GNM model: " + model_error;
                } else {
                    std::vector<int32_t> marks;
                    Value meta;
                    bool found = false;
                    std::string meta_error;
                    if (project::read_json((graphs / "glr_meta.json").generic_string(), found,
                                           meta, meta_error) && found) {
                        const Value* signatures = meta.find("signatures");
                        const Value* tasks = signatures && !signatures->items().empty()
                                                 ? signatures->items()[0].find("tasks") : nullptr;
                        const Value* landmarks = tasks && !tasks->items().empty()
                                                     ? tasks->items()[0].find("landmarks") : nullptr;
                        const Value* indices = landmarks ? landmarks->find("landmark_indices")
                                                         : nullptr;
                        if (indices != nullptr)
                            for (const Value& item : indices->items())
                                if (item.is_number())
                                    marks.push_back(static_cast<int32_t>(item.integer64()));
                    }
                    if (marks.size() != 729) {
                        view.error = "glr_meta.json has no 729 landmark_indices";
                    } else {
                        view.model = model;
                        view.triangles = model->triangles();
                        view.landmarks = marks;
                    }
                }
            }
        }
        std::shared_ptr<gnm::Model> model;
        std::vector<int32_t> triangles;
        std::vector<int32_t> landmarks;
        {
            std::lock_guard<std::mutex> lock(view.mutex);
            if (!view.model) {
                return error_response(500, view.error.empty() ? "GNM model unavailable"
                                                              : view.error);
            }
            model = view.model;
            triangles = view.triangles;
            landmarks = view.landmarks;
        }
        const artifacts::Array* identity = archive.find("identity");
        const artifacts::Array* expression = archive.find("expression");
        const artifacts::Array* rotations = archive.find("rotations");
        const artifacts::Array* translation = archive.find("translation");
        if (identity == nullptr || expression == nullptr || rotations == nullptr ||
            translation == nullptr || identity->dtype != artifacts::Dtype::F32 ||
            expression->dtype != artifacts::Dtype::F32 ||
            rotations->dtype != artifacts::Dtype::F32 ||
            translation->dtype != artifacts::Dtype::F32)
            return error_response(500, "face_gnm.npz is missing its parameter arrays");
        const int64_t identity_dim = model->identity_dim();
        const int64_t expression_dim = model->expression_dim();
        const int64_t rotation_count = static_cast<int64_t>(model->joints()) * 3;
        if (identity_dim <= 0 || identity->count() % identity_dim != 0)
            return error_response(500, "face_gnm.npz identity shape is wrong");
        const int64_t frames = identity->count() / identity_dim;
        if (expression->count() != frames * expression_dim ||
            rotations->count() != frames * rotation_count ||
            translation->count() != frames * 3)
            return error_response(500, "face_gnm.npz parameter shapes disagree");
        if (gnm_mesh_route) {
            std::string out;
            out.reserve(16 + triangles.size() * 4 + landmarks.size() * 4);
            const auto append_u32 = [&out](uint32_t value) {
                const char bytes[4] = {static_cast<char>(value & 0xff),
                                       static_cast<char>((value >> 8) & 0xff),
                                       static_cast<char>((value >> 16) & 0xff),
                                       static_cast<char>((value >> 24) & 0xff)};
                out.append(bytes, 4);
            };
            append_u32(static_cast<uint32_t>(model->vertices()));
            append_u32(static_cast<uint32_t>(triangles.size() / 3));
            append_u32(static_cast<uint32_t>(landmarks.size()));
            append_u32(static_cast<uint32_t>(frames));
            for (const int32_t value : triangles) append_u32(static_cast<uint32_t>(value));
            for (const int32_t value : landmarks) append_u32(static_cast<uint32_t>(value));
            Response response;
            response.content_type = "application/octet-stream";
            response.body = std::move(out);
            return response;
        }
        const long long requested = query_number(target, "frame", -1);
        if (requested < 0 || requested >= frames) return error_response(400, "invalid frame");
        const size_t frame_index = static_cast<size_t>(requested);
        std::vector<float> identity_row(static_cast<size_t>(identity_dim));
        std::vector<float> expression_row(static_cast<size_t>(expression_dim));
        std::vector<float> rotation_row(static_cast<size_t>(rotation_count));
        std::vector<float> translation_row(3);
        auto copy_row = [](const artifacts::Array* array, size_t frame, size_t stride,
                           std::vector<float>& out) {
            const char* base = reinterpret_cast<const char*>(array->bytes.data()) +
                               frame * stride * sizeof(float);
            std::memcpy(out.data(), base, stride * sizeof(float));
        };
        copy_row(identity, frame_index, identity_row.size(), identity_row);
        copy_row(expression, frame_index, expression_row.size(), expression_row);
        // Viewer head in canonical template orientation: no head-pose rotation or
        // translation; the client aligns it with the skeleton's forward axis.
        std::fill(rotation_row.begin(), rotation_row.end(), 0.0f);
        std::fill(translation_row.begin(), translation_row.end(), 0.0f);
        std::vector<float> vertices;
        std::string forward_error;
        if (!model->forward(identity_row.data(), expression_row.data(), rotation_row.data(),
                            translation_row.data(), vertices, forward_error))
            return error_response(500, forward_error);
        Response response;
        response.content_type = "application/octet-stream";
        response.body.assign(reinterpret_cast<const char*>(vertices.data()),
                             vertices.size() * sizeof(float));
        return response;
    }

    if (preview_route) {
        const std::string id =
            path.substr(14, path.size() - 14 - preview_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::error_code code;
        if (!fs::is_regular_file(folder / "project.json", code))
            return error_response(404, "no such project");
        if (method != "POST") return error_response(405, "method not allowed");
        const long long width = query_number(target, "width", 0);
        const long long height = query_number(target, "height", 0);
        const long long index = query_number(target, "frame", -1);
        const long long total = query_number(target, "total", 0);
        const long long fps_thousandths = query_number(target, "fps_milli", 30000);
        if (width < 2 || height < 2 || (width % 2) != 0 || (height % 2) != 0)
            return error_response(400, "width and height must be even");
        if (index < 0 || total < 1 || index >= total) return error_response(400, "invalid frame");
        if (total > 20000) return error_response(413, "the preview is too long");
        const size_t stride = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
        if (body.size() != stride) return error_response(400, "the frame size does not match");
        const fs::path staged = folder / ".preview.rgb";
        if (index == 0) {
            std::ofstream clear(staged, std::ios::binary | std::ios::trunc);
            clear.close();
        }
        {
            std::fstream stream(staged, std::ios::binary | std::ios::in | std::ios::out);
            if (!stream) return error_response(500, "cannot stage the preview frames");
            stream.seekp(static_cast<std::streamoff>(stride * static_cast<size_t>(index)));
            stream.write(body.data(), static_cast<std::streamsize>(body.size()));
            if (!stream) return error_response(500, "cannot write the preview frame");
        }
        if (index + 1 < total) {
            Value progress = Value::object();
            progress.set("received", Value(index + 1));
            progress.set("total", Value(total));
            return json_response(std::move(progress));
        }
        // The last frame completes the sequence: encode it and drop the staging file.
        // The encoder writes beside the target and only the finished file takes the
        // name, so preview.mp4 is never served half written. The temporary keeps the
        // `.mp4` suffix: the media writer picks its container from the extension.
        const fs::path published = folder / "preview.mp4";
        const fs::path partial = folder / "preview.partial.mp4";
        std::vector<std::string> arguments{
            "--raw", staged.generic_string(), "--width", std::to_string(width), "--height",
            std::to_string(height), "--fps",
            std::to_string(static_cast<double>(fps_thousandths) / 1000.0), "--out",
            partial.generic_string()};
        void* process = nullptr;
        std::string spawn_error;
        if (!spawn_logged(g_tools + platform::exe("preview_encode"), arguments,
                          folder / ".preview.log", false, process, spawn_error)) {
            fs::remove(staged, code);
            return error_response(500, spawn_error.empty() ? "cannot start the encoder"
                                                           : spawn_error);
        }
        platform::wait(process, 600000);
        const int exit_code = platform::exit_code(process);
        platform::close_handle(process);
        fs::remove(staged, code);
        if (exit_code != 0) {
            fs::remove(partial, code);
            std::string tail;
            std::ifstream log(folder / ".preview.log", std::ios::binary);
            if (log) {
                std::string text((std::istreambuf_iterator<char>(log)),
                                 std::istreambuf_iterator<char>());
                tail = text.size() > 400 ? text.substr(text.size() - 400) : text;
            }
            return error_response(500, "the encoder failed" + (tail.empty() ? "" : ": " + tail));
        }
        // Windows will not rename onto an existing file, so the old preview goes first.
        fs::remove(published, code);
        std::error_code renamed;
        fs::rename(partial, published, renamed);
        if (renamed) {
            fs::remove(partial, code);
            return error_response(500, "cannot publish the preview");
        }
        Value document = Value::object();
        document.set("file", Value("preview.mp4"));
        document.set("frames", Value(total));
        document.set("width", Value(width));
        document.set("height", Value(height));
        return json_response(std::move(document));
    }
    // `GET` reports the correction options that would run; `POST` changes them.
    // In a people group the floor belongs to the scene, so it is written there.
    if (correction_route) {
        const std::string id = path.substr(14, path.size() - 14 - correction_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::error_code code;
        if (!fs::is_regular_file(folder / "project.json", code))
            return error_response(404, "no such project");
        std::string error;
        if (method == "POST") {
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "invalid json");
            CorrectionSettings current;
            if (!effective_correction(folder, current, error)) return error_response(500, error);
            bool found = false;
            Value manifest;
            if (!project::read_json((folder / "project.json").generic_string(), found, manifest,
                                    error))
                return error_response(500, error);
            Value correction = Value::object();
            if (const Value* existing = manifest.find("correction"))
                if (existing->is_object()) correction = *existing;
            bool touches_scene = false;
            bool auto_floor = current.auto_floor;
            double floor = current.floor;
            std::string mode = current.mode;
            if (const Value* value = request.find("auto_floor")) {
                if (!value->is_bool())
                    return error_response(400, "auto_floor must be true or false");
                auto_floor = value->boolean();
                touches_scene = true;
            }
            if (const Value* value = request.find("floor")) {
                if (!value->is_number()) return error_response(400, "floor must be a number");
                floor = value->number();
                touches_scene = true;
            }
            if (const Value* value = request.find("mode")) {
                if (!value->is_string() || !known_mode(value->text()))
                    return error_response(400, "unknown mode");
                mode = value->text();
                touches_scene = true;
            }
            if (!std::isfinite(floor)) return error_response(400, "floor must be finite");
            const Value* enabled = request.find("enabled");
            if (enabled != nullptr && !enabled->is_bool())
                return error_response(400, "enabled must be true or false");
            const Value* foot = request.find("foot_lock");
            if (foot != nullptr && !foot->is_bool())
                return error_response(400, "foot_lock must be true or false");
            const Value* pelvis = request.find("pelvis_offset");
            if (pelvis != nullptr &&
                (!pelvis->is_number() || !std::isfinite(pelvis->number()) ||
                 std::fabs(pelvis->number()) > 0.25))
                return error_response(400, "pelvis_offset must be within -0.25..0.25");
            const Value* preset = request.find("preset");
            if (preset != nullptr && (!preset->is_string() || !known_preset(preset->text())))
                return error_response(400, "unknown preset");
            const Value* hand_lock = request.find("hand_lock");
            if (hand_lock != nullptr && !hand_lock->is_bool())
                return error_response(400, "hand_lock must be true or false");
            const Value* character_foot = request.find("character_foot_lock");
            if (character_foot != nullptr && !character_foot->is_bool())
                return error_response(400, "character_foot_lock must be true or false");
            if (preset != nullptr) correction.set("preset", *preset);
            if (hand_lock != nullptr) correction.set("hand_lock", *hand_lock);
            if (character_foot != nullptr) correction.set("character_foot_lock", *character_foot);
            if (enabled != nullptr) correction.set("enabled", *enabled);
            if (foot != nullptr) correction.set("foot_lock", *foot);
            if (pelvis != nullptr) correction.set("pelvis_offset", *pelvis);
            if (current.shared) {
                if (touches_scene) {
                    scene_floor::Options options;
                    if (!scene_floor::floor_options(auto_floor, floor, mode, options, error))
                        return error_response(400, error);
                    if (!scene_floor::save_config(folder.generic_string(), options, error))
                        return error_response(500, error);
                }
            } else {
                if (request.find("auto_floor") != nullptr)
                    correction.set("auto_floor", Value(auto_floor));
                if (request.find("floor") != nullptr) correction.set("floor", Value(floor));
                if (request.find("mode") != nullptr) correction.set("mode", Value(mode));
            }
            manifest.set("correction", std::move(correction));
            if (!project::atomic_json((folder / "project.json").generic_string(), manifest, error))
                return error_response(500, error);
        }
        CorrectionSettings settings;
        if (!effective_correction(folder, settings, error)) return error_response(500, error);
        Value document = correction_json(settings);
        // The applied floor comes from the last correction run: the page draws the
        // reference plane and the HUD readout from it, not from the request.
        bool reported = false;
        Value report;
        if (project::read_json((folder / "corrected_initial_correction.json").generic_string(),
                               reported, report, error) &&
            reported) {
            if (const Value* value = report.find("floor"))
                if (value->is_number()) document.set("applied_floor", *value);
            if (const Value* value = report.find("auto_floor"))
                if (value->is_bool()) document.set("applied_auto_floor", *value);
        }
        return json_response(std::move(document));
    }
    // `GET` reports the automatic contact runs and the saved manual timing;
    // `POST` replaces that timing (or clears it) for the correction stage.
    if (contacts_route) {
        const std::string id = path.substr(14, path.size() - 14 - contacts_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::error_code code;
        if (!fs::is_regular_file(folder / "project.json", code))
            return error_response(404, "no such project");
        if (method == "POST") {
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "invalid json");
            ContactsContext context;
            std::string error;
            if (!contact_context(folder, context, error)) return error_response(500, error);
            const Value* manual = request.find("manual");
            const Value* feet = request.find("feet");
            const Value* hands = request.find("hands");
            const bool clear = manual != nullptr && manual->is_bool() && !manual->boolean();
            std::vector<std::vector<std::array<int, 2>>> ranges;
            if (!clear) {
                const Value* left = feet != nullptr ? feet->find("left") : nullptr;
                const Value* right = feet != nullptr ? feet->find("right") : nullptr;
                if (left == nullptr && right == nullptr)
                    return error_response(400, "send feet.left / feet.right, or manual:false");
                std::vector<std::array<int, 2>> sides[2];
                std::string range_error;
                if (!read_runs(left, context.frames, sides[0], range_error) ||
                    !read_runs(right, context.frames, sides[1], range_error))
                    return error_response(400, range_error);
                ranges.push_back(sides[0]);
                ranges.push_back(sides[1]);
                if (hands != nullptr) {
                    std::vector<std::array<int, 2>> hand_sides[2];
                    if (!read_runs(hands->find("left"), context.frames, hand_sides[0], range_error) ||
                        !read_runs(hands->find("right"), context.frames, hand_sides[1],
                                   range_error))
                        return error_response(400, range_error);
                    ranges.push_back(hand_sides[0]);
                    ranges.push_back(hand_sides[1]);
                } else {
                    // A foot-only edit keeps the saved hand locks: the page sends
                    // `hands` only after a hand track was edited, and dropping them
                    // here would wipe the automatic palm contacts.
                    std::vector<std::vector<std::array<int, 2>>> previous;
                    std::string revision, warning, read_error;
                    if (foot_records::read_edit(folder.generic_string(), "initial",
                                                context.record, previous, revision, warning,
                                                read_error) &&
                        previous.size() > 2) {
                        ranges.push_back(previous[2]);
                        ranges.push_back(previous.size() > 3
                                             ? previous[3]
                                             : std::vector<std::array<int, 2>>{});
                    }
                }
            }
            foot_records::State saved;
            if (!foot_records::save_edit(folder.generic_string(), "initial",
                                         clear ? nullptr : &ranges, context.record, saved, error))
                return error_response(400, error);
            Value document;
            if (!contacts_document(folder, document, error)) return error_response(500, error);
            return json_response(std::move(document));
        }
        Value document;
        std::string error;
        if (!contacts_document(folder, document, error)) return error_response(500, error);
        return json_response(std::move(document));
    }
    if (person_route) {
        const std::string id = path.substr(14, path.size() - 14 - person_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        Value request;
        std::string error;
        if (!Value::parse(body, request, error) || !request.is_object())
            return error_response(400, "expected a person slot");
        const Value* wanted = request.find("person");
        if (wanted == nullptr || !wanted->is_integer())
            return error_response(400, "expected a person slot");
        bool found = false;
        Value people;
        if (!project::read_json((folder / "people.json").generic_string(), found, people, error) ||
            !found)
            return error_response(404, "no people in that project");
        bool known = false;
        const Value* list = people.find("people");
        if (list != nullptr)
            for (const Value& person : list->items())
                if (const Value* slot = person.find("id"))
                    known = known || (slot->is_integer() &&
                                      slot->integer64() == wanted->integer64());
        if (!known) return error_response(400, "unknown person");
        // A rename has to be a short single line: it is a label, not data.
        const Value* name = request.find("name");
        if (name != nullptr) {
            if (!name->is_string()) return error_response(400, "name must be text");
            const std::string label = name->text();
            if (label.empty() || label.size() > 64)
                return error_response(400, "name must be 1-64 characters");
            for (unsigned char character : label)
                if (character < 0x20) return error_response(400, "name has control characters");
        }
        // A colour is one #rrggbb triplet: it drives the mesh, the timeline row and
        // the path, exactly like the original's per-person picker.
        const Value* colour = request.find("color");
        if (colour != nullptr) {
            if (!colour->is_string() || colour->text().size() != 7 || colour->text()[0] != '#')
                return error_response(400, "color must be #rrggbb");
            for (size_t index = 1; index < 7; ++index)
                if (!std::isxdigit(static_cast<unsigned char>(colour->text()[index])))
                    return error_response(400, "color must be #rrggbb");
        }
        if (list != nullptr) {
            Value entries = Value::array();
            for (const Value& person : list->items()) {
                Value entry = person;
                const Value* slot = person.find("id");
                if (slot != nullptr && slot->is_integer() &&
                    slot->integer64() == wanted->integer64()) {
                    if (name != nullptr) entry.set("name", *name);
                    if (colour != nullptr) entry.set("color", *colour);
                    if (const Value* checked = request.find("checked"))
                        if (checked->is_bool()) entry.set("checked", *checked);
                }
                entries.push(std::move(entry));
            }
            people.set("people", std::move(entries));
        }
        // Ticking a person decides whether they are reconstructed; clicking the row
        // makes them the one the timeline and the viewport edit. A request that
        // only renames or recolours keeps the old "make them active" behaviour.
        bool activate = true;
        if (const Value* flag = request.find("activate")) {
            if (!flag->is_bool()) return error_response(400, "activate must be true or false");
            activate = flag->boolean();
        } else if (request.find("checked") != nullptr) {
            activate = false;
        }
        if (activate) people.set("active", *wanted);
        if (!project::atomic_json((folder / "people.json").generic_string(), people, error))
            return error_response(500, "cannot record the choice");
        return json_response(describe_project(root, folder));
    }
    // `POST /api/projects/<id>/take {start, end}` splits the clip into takes.
    const std::string take_suffix = "/take";
    if (method == "POST" && path.rfind("/api/projects/", 0) == 0 &&
        path.size() > take_suffix.size() &&
        path.compare(path.size() - take_suffix.size(), take_suffix.size(), take_suffix) == 0) {
        const std::string id = path.substr(14, path.size() - 14 - take_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        if (!fs::is_directory(folder)) return error_response(404, "no such project");
        // A take trims the tracking and the observations, so it needs the people
        // stage; say that here instead of letting the tool fail with the path.
        std::error_code probe;
        if (!fs::is_regular_file(folder / "people" / "observations.npz", probe))
            return error_response(409, "run Find person first");
        Value request;
        std::string error;
        if (!Value::parse(body, request, error) || !request.is_object())
            return error_response(400, "expected a frame range");
        std::vector<std::string> arguments = {"--project", folder.generic_string()};
        for (const char* key : {"start", "end"}) {
            const Value* value = request.find(key);
            if (value == nullptr) continue;
            if (!value->is_number()) return error_response(400, "expected a frame range");
            arguments.push_back(std::string("--") + key);
            arguments.push_back(std::to_string(value->integer64()));
        }
        void* process = nullptr;
        std::string spawn_error;
        if (!spawn_logged(g_tools + platform::exe("make_take"), arguments, folder / ".take.log", true,
                          process, spawn_error))
            return error_response(500, spawn_error);
        platform::wait(process, 120 * 1000);
        const int take_status = platform::exit_code(process);
        platform::close_handle(process);
        if (take_status != 0) return error_response(422, tail_of(folder / ".take.log", 400));
        return json_response(describe_project(root, folder));
    }
    // `POST /api/projects/<id>/workspace {view, settings}` is the viewport state:
    // camera orbit and the overlay switches, saved with the project.
    {
        const std::string suffix = "/workspace";
        if (method == "POST" && path.rfind("/api/projects/", 0) == 0 &&
            path.size() > suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string id = path.substr(14, path.size() - 14 - suffix.size());
            const fs::path folder = project_folder(root, id);
            if (folder.empty()) return error_response(403, "forbidden path");
            std::error_code code;
            if (!fs::is_regular_file(folder / "project.json", code))
                return error_response(404, "no such project");
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "invalid json");
            bool found = false;
            Value manifest;
            if (!project::read_json((folder / "project.json").generic_string(), found, manifest,
                                    parse_error) ||
                !found)
                return error_response(500, "cannot read the project");
            Value workspace = Value::object();
            if (const Value* existing = manifest.find("workspace"))
                if (existing->is_object()) workspace = *existing;
            if (const Value* view = request.find("view")) {
                if (!view->is_object()) return error_response(400, "view must be an object");
                for (const char* key : {"yaw", "pitch", "distance"}) {
                    const Value* value = view->find(key);
                    if (value != nullptr && (!value->is_number() || !std::isfinite(value->number())))
                        return error_response(400, "invalid view");
                }
                if (const Value* pan = view->find("pan")) {
                    if (!pan->is_array() || pan->items().size() != 3)
                        return error_response(400, "invalid view");
                    for (const Value& axis : pan->items())
                        if (!axis.is_number() || !std::isfinite(axis.number()))
                            return error_response(400, "invalid view");
                }
                workspace.set("view", *view);
            }
            if (const Value* settings = request.find("settings")) {
                if (!settings->is_object())
                    return error_response(400, "settings must be an object");
                for (const auto& member : settings->members())
                    if (!member.second.is_bool())
                        return error_response(400, "settings must be booleans");
                workspace.set("settings", *settings);
            }
            if (const Value* head = request.find("gnmHead")) {
                if (!head->is_object())
                    return error_response(400, "gnmHead must be an object");
                for (const char* key : {"offset", "scale"}) {
                    const Value* value = head->find(key);
                    if (value != nullptr && (!value->is_number() || !std::isfinite(value->number())))
                        return error_response(400, "invalid gnmHead");
                }
                workspace.set("gnmHead", *head);
            }
            manifest.set("workspace", std::move(workspace));
            if (!project::atomic_json((folder / "project.json").generic_string(), manifest,
                                      parse_error))
                return error_response(500, "cannot write the project");
            return json_response(describe_project(root, folder));
        }
    }
    // `POST /api/projects/<id>/trim {start,end}` is the timeline's working range:
    // the stages run over it and every reload keeps it. It lives on the project
    // itself rather than in a copy, because that is what the original window did.
    {
        const std::string suffix = "/trim";
        if (method == "POST" && path.rfind("/api/projects/", 0) == 0 &&
            path.size() > suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string id = path.substr(14, path.size() - 14 - suffix.size());
            const fs::path folder = project_folder(root, id);
            if (folder.empty()) return error_response(403, "forbidden path");
            std::error_code code;
            if (!fs::is_regular_file(folder / "project.json", code))
                return error_response(404, "no such project");
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "expected a frame range");
            Value state;
            bool found = false;
            if (!project::read_json((folder / "project.json").generic_string(), found, state,
                                    parse_error) || !found)
                return error_response(500, "cannot read the project");
            const int64_t frames = state.find("frames") ? state.find("frames")->integer64() : 0;
            int64_t begin = 0, end = frames;
            for (const char* key : {"start", "end"}) {
                const Value* value = request.find(key);
                if (value == nullptr) continue;
                if (!value->is_number()) return error_response(400, "expected a frame range");
                (key[0] == 's' ? begin : end) = value->integer64();
            }
            // Reconstruction needs four frames at 30 fps, so the window has to
            // be at least that long; the timeline enforces the same floor.
            const double fps = state.find("fps") ? state.find("fps")->number() : 30.0;
            const int64_t minimum =
                std::max<int64_t>(1, static_cast<int64_t>(std::ceil(fps * 4.0 / 30.0)));
            if (frames < 1 || begin < 0 || end <= begin || end > frames)
                return error_response(400, "the range must fit the clip");
            if (end - begin < minimum)
                return error_response(400, "the range is too short to reconstruct");
            Value window = Value::array();
            window.push(Value(begin));
            window.push(Value(end));
            state.set("person_frames", std::move(window));
            if (!project::atomic_json((folder / "project.json").generic_string(), state,
                                      parse_error))
                return error_response(500, "cannot write the project");
            log_line("trim " + id + " = [" + std::to_string(begin) + "," +
                     std::to_string(end) + ")");
            return json_response(describe_project(root, folder));
        }
    }
    // `GET /api/projects/<id>/people/<n>/thumbnail.png` is the person's preview.
    {
        const std::string suffix = "/thumbnail.png";
        if (path.rfind("/api/projects/", 0) == 0 && path.size() > suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string rest = path.substr(14, path.size() - 14 - suffix.size());
            const size_t slash = rest.rfind("/people/");
            if (slash == std::string::npos) return error_response(404, "no such person");
            const std::string id = rest.substr(0, slash);
            const std::string slot_text = rest.substr(slash + 8);
            const fs::path folder = project_folder(root, id);
            if (folder.empty()) return error_response(403, "forbidden path");
            int slot = 0;
            try {
                slot = std::stoi(slot_text);
            } catch (...) {
                return error_response(404, "no such person");
            }
            bool found = false;
            Value people;
            std::string error;
            std::string preview;
            if (!project::read_json((folder / "people.json").generic_string(), found, people,
                                    error) ||
                !found) {
                // A legacy project keeps the person's files in their own folder.
                preview = legacy_person_folder(folder, slot);
                if (preview.empty()) return error_response(404, "no such person");
            } else if (const Value* list = people.find("people")) {
                for (const Value& person : list->items()) {
                    const Value* number = person.find("id");
                    if (number == nullptr || number->integer() != slot) continue;
                    if (const Value* guard = person.find("preview")) preview = guard->text();
                }
            }
            std::string manifest;
            if (preview.empty() || !project::safe_child(folder.generic_string(), preview, manifest))
                return error_response(404, "no thumbnail");
            const fs::path file = fs::path(manifest) / "thumbnail.png";
            std::error_code code;
            if (!fs::is_regular_file(file, code)) return error_response(404, "no thumbnail");
            return file_response(file, "image/png", asked);
        }
    }
    // `GET /api/projects/<id>/tracking.json` feeds the clip overlay: one box per
    // frame for the active person, `null` where it is not visible.
    {
        const std::string suffix = "/tracking.json";
        if (path.rfind("/api/projects/", 0) == 0 && path.size() > suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string id = path.substr(14, path.size() - 14 - suffix.size());
            const fs::path folder = project_folder(root, id);
            if (folder.empty()) return error_response(403, "forbidden path");
            const TrackingDocument document = read_tracking(folder);
            if (!document.ok) return error_response(404, document.error);
            return json_response(document.value);
        }
    }
    // `GET /api/projects/<id>/cameras.json` is the viewport's camera overlay: the
    // sampled cameras the motion was estimated against, in the scene's Y-up frame.
    {
        const std::string suffix = "/cameras.json";
        if (path.rfind("/api/projects/", 0) == 0 && path.size() > suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string id = path.substr(14, path.size() - 14 - suffix.size());
            const fs::path folder = project_folder(root, id);
            if (folder.empty()) return error_response(403, "forbidden path");
            artifacts::Archive archive;
            std::string error;
            if (!artifacts::load_any((folder / "flow_camera.npz").generic_string(), archive,
                                     error))
                return error_response(404, "no camera track");
            // `camera_RT_yup` is the same scene the motion lives in; the raw
            // OpenCV matrices are the fallback for projects written before it.
            const artifacts::Array* track = archive.find("camera_RT_yup");
            if (track == nullptr) track = archive.find("camera_RT");
            const artifacts::Array* intrinsic = archive.find("K");
            if (track == nullptr || track->shape.size() < 3 ||
                track->dtype != artifacts::Dtype::F32 || track->count() < 16) {
                error = "no camera track";
                return error_response(404, error);
            }
            const size_t count = track->shape[0];
            // A placed scene publishes one static view for every actor: the anchor
            // camera standing at the shared camera height, which is the camera they
            // were all placed against. A take keeps its own camera track.
            double static_view[16] = {0};
            std::error_code scene_code;
            const bool placed = fs::is_regular_file(folder / "people.json", scene_code) &&
                                scene_view(folder, static_view);
            const size_t served = placed ? 1 : count;
            Value list = Value::array();
            for (size_t index = 0; index < served; ++index) {
                Value matrix = Value::array();
                for (size_t cell = 0; cell < 16; ++cell)
                    matrix.push(Value(placed ? static_view[cell]
                                             : static_cast<double>(
                                                   track->f32()[index * 16 + cell])));
                list.push(std::move(matrix));
            }
            Value document = Value::object();
            document.set("frames", Value(static_cast<int64_t>(served)));
            document.set("track", std::move(list));
            if (intrinsic != nullptr && intrinsic->count() >= 9 &&
                intrinsic->dtype == artifacts::Dtype::F32) {
                Value k = Value::array();
                for (size_t cell = 0; cell < 9; ++cell)
                    k.push(Value(static_cast<double>(intrinsic->f32()[cell])));
                document.set("intrinsic", std::move(k));
                // A track samples several frames, so it carries one K per view.
                const size_t views = intrinsic->count() / 9;
                if (views > 1 && views >= count) {
                    Value each = Value::array();
                    for (size_t view = 0; view < count; ++view) {
                        Value entry = Value::array();
                        for (size_t cell = 0; cell < 9; ++cell)
                            entry.push(Value(static_cast<double>(
                                intrinsic->f32()[view * 9 + cell])));
                        each.push(std::move(entry));
                    }
                    document.set("intrinsics", std::move(each));
                }
            }
            if (const artifacts::Array* indices = archive.find("camera_sample_indices")) {
                if (indices->dtype == artifacts::Dtype::I64) {
                    Value samples = Value::array();
                    for (size_t index = 0; index < indices->count(); ++index)
                        samples.push(Value(indices->i64()[index]));
                    document.set("samples", std::move(samples));
                }
            }
            return json_response(std::move(document));
        }
    }
    // `POST /api/projects/<id>/copy {name}` is Save Project As: a new folder with
    // the same clip and results.
    {
        const std::string suffix = "/copy";
        if (method == "POST" && path.rfind("/api/projects/", 0) == 0 &&
            path.size() > suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string id = path.substr(14, path.size() - 14 - suffix.size());
            const fs::path folder = project_folder(root, id);
            if (folder.empty()) return error_response(403, "forbidden path");
            std::error_code code;
            if (!fs::is_directory(folder, code)) return error_response(404, "no such project");
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "invalid json");
            const Value* wanted = request.find("name");
            if (wanted == nullptr || !wanted->is_string())
                return error_response(400, "name is required");
            const std::string slug = wanted->text();
            const fs::path target = project_folder(root, slug);
            if (target.empty()) return error_response(403, "invalid name");
            if (fs::exists(target, code)) return error_response(409, "that folder exists");
            fs::create_directories(target, code);
            fs::copy(folder, target, fs::copy_options::recursive |
                                        fs::copy_options::overwrite_existing, code);
            if (code) return error_response(500, "cannot copy the project");
            // The copy forgets which stages produced it, so nothing looks current.
            bool found = false;
            Value manifest;
            std::string error;
            if (project::read_json((target / "project.json").generic_string(), found, manifest,
                                   error) &&
                found && manifest.is_object()) {
                manifest.set("stages", Value::object());
                manifest.set("name", Value(slug));
                project::atomic_json((target / "project.json").generic_string(), manifest, error);
            }
            return json_response(describe_project(root, target), 201);
        }
    }
    // `POST /api/projects/<id>/open` shows the folder in Explorer.
    {
        const std::string suffix = "/open";
        if (method == "POST" && path.rfind("/api/projects/", 0) == 0 &&
            path.size() > suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string id = path.substr(14, path.size() - 14 - suffix.size());
            const fs::path folder = project_folder(root, id);
            std::error_code code;
            if (folder.empty() || !fs::is_directory(folder, code))
                return error_response(404, "no such project");
            if (!platform::open_external(folder.generic_string()))
                return error_response(500, "cannot open the project folder");
            Value result = Value::object();
            result.set("opened", Value(folder.generic_string()));
            return json_response(std::move(result));
        }
    }
    // `GET /api/projects/<ref>` is the detail view and the last project route, so
    // the more specific ones above win; `<ref>` may be `<id>/takes/<window>`.
    // -- the face deliverables -----------------------------------------------------------
    // Two files from one artifact: the ARKit weight track every iOS face asset speaks, and the
    // rig where a control point drives a bone. Both read `face_params.npz` — the face stage's
    // output — and neither is a project format, so they are written on request rather than
    // cached: the stage's output is the only input that can move.
    if (face_arkit_route || face_rig_route) {
        std::string error;
        const std::string suffix = face_arkit_route ? "/face/arkit" : "/face/rig";
        const std::string id = path.substr(14, path.size() - 14 - suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        if (method != "POST") return error_response(405, "POST");
        std::error_code code;
        const fs::path params = folder / "face_params.npz";
        if (!fs::is_regular_file(params, code))
            return error_response(400, "no face parameters; run the face stage first");
        const fs::path log =
            folder / "log" / (face_arkit_route ? "face_arkit.log" : "face_rig.log");
        fs::create_directories(log.parent_path(), code);
        const fs::path out =
            folder / (face_arkit_route ? "face_arkit.json" : "face_rig.json");
        std::vector<std::string> arguments;
        if (face_arkit_route) {
            if (gnm_arkit_current(folder))
                arguments = {"--gnm", (folder / "face_gnm.npz").generic_string(),
                             "--out", out.generic_string()};
            else
                arguments = {"--face", params.generic_string(), "--out", out.generic_string()};
            // A head to check the weights against, when the project remembers one: a weight the
            // model does not have is reported rather than written as if it existed.
            bool found = false;
            Value manifest;
            std::string ignored;
            if (project::read_json((folder / "project.json").generic_string(), found, manifest,
                                   ignored) &&
                found) {
                if (const Value* record = manifest.find("export")) {
                    if (const Value* head = record->find("face_glb"))
                        if (head->is_string() && fs::is_regular_file(head->text(), code))
                            arguments.insert(arguments.end(), {"--glb", head->text()});
                    // The target rig's own vocabulary, when the project names one: a rig with its
                    // own list of weights is driven by those names rather than ARKit's.
                    if (const Value* names = record->find("face_names"))
                        if (names->is_string() && fs::is_regular_file(names->text(), code))
                            arguments.insert(arguments.end(), {"--names", names->text()});
                }
            }
        } else {
            arguments = {"--out", out.generic_string()};
        }
        void* process = nullptr;
        if (!spawn_logged((root / "engine" /
                           platform::exe(face_arkit_route ? "face_arkit_export"
                                                          : "face_rig_export"))
                              .generic_string(),
                          arguments, log, false, process, error))
            return error_response(500, error);
        platform::wait(process, -1);
        const int status = platform::exit_code(process);
        platform::close_handle(process);
        if (status != 0)
            return error_response(500, "the face export failed; see " + log.generic_string());
        // The rig importer binds the empties the points sink writes, so the rig ships with them.
        if (face_rig_route) {
            const fs::path points = folder / "face_points.json";
            void* point_process = nullptr;
            if (!spawn_logged((root / "engine" / platform::exe("face_points_probe")).generic_string(),
                              {"--in", params.generic_string(), "--out", points.generic_string()},
                              log, false, point_process, error))
                return error_response(500, error);
            platform::wait(point_process, -1);
            const int point_status = platform::exit_code(point_process);
            platform::close_handle(point_process);
            if (point_status != 0)
                return error_response(500, "the face points failed; see " + log.generic_string());
        }
        Value receipt = Value::object();
        receipt.set("schema", Value(std::string(face_arkit_route ? "rgbmocap.facestats/1"
                                                                 : "rgbmocap.facerig/1")));
        Value written = Value::array();
        project::Stat stat;
        if (project::file_stat(out.generic_string(), stat)) {
            written.push(Value(stat.size));
            written.push(Value(stat.modified));
        }
        receipt.set("file", Value(fs::path(out).filename().generic_string()));
        receipt.set("size", std::move(written));
        receipt.set("exists", Value(true));
        log_line(std::string(face_arkit_route ? "face arkit: " : "face rig: ") +
                 out.generic_string());
        return json_response(std::move(receipt));
    }

    // -- the unified face track ----------------------------------------------------------
    // One document from the face stage's artifact: the ARKit-52 weights (as face_arkit.json
    // writes them), the head pose values (which that file only names) and a reference to the
    // FLAME coefficients. A rig, an ARKit blendshape head and the native FLAME head all read
    // this one file, all from the one capture.
    if (face_track_route) {
        std::string error;
        const std::string suffix = "/face/track";
        const std::string id = path.substr(14, path.size() - 14 - suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        if (method != "POST") return error_response(405, "POST");
        std::error_code code;
        const fs::path params = folder / "face_params.npz";
        if (!fs::is_regular_file(params, code))
            return error_response(400, "no face parameters; run the face stage first");
        const fs::path log = folder / "log" / "face_track.log";
        fs::create_directories(log.parent_path(), code);
        const fs::path out = folder / "face_track.json";
        void* process = nullptr;
        if (!spawn_logged((root / "engine" / platform::exe("face_track_export")).generic_string(),
                          {"--face", params.generic_string(), "--out", out.generic_string()},
                          log, false, process, error))
            return error_response(500, error);
        platform::wait(process, -1);
        const int status = platform::exit_code(process);
        platform::close_handle(process);
        if (status != 0)
            return error_response(500, "the face track export failed; see " + log.generic_string());
        Value receipt = Value::object();
        receipt.set("schema", Value(std::string("rgbmocap.facetrack/1")));
        Value written = Value::array();
        project::Stat stat;
        if (project::file_stat(out.generic_string(), stat)) {
            written.push(Value(stat.size));
            written.push(Value(stat.modified));
        }
        receipt.set("file", Value(fs::path(out).filename().generic_string()));
        receipt.set("size", std::move(written));
        receipt.set("exists", Value(true));
        log_line("face track: " + out.generic_string());
        return json_response(std::move(receipt));
    }

    // -- the face Blender project --------------------------------------------------------
    // One submission that produces a `.blend`: the operator names the head they uploaded, and the
    // project's own expression track is keyed on it. The head is judged first — a model without
    // the ARKit shapes would make a project whose keys animate nothing — and the verdict names
    // what it lacks rather than failing later inside Blender.
    if (face_blend_route) {
        std::string error;
        const std::string suffix = "/face/blend";
        const std::string id = path.substr(14, path.size() - 14 - suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        if (method != "POST") return error_response(405, "POST");
        std::error_code code;
        const fs::path params = folder / "face_params.npz";
        if (!fs::is_regular_file(params, code))
            return error_response(400, "no face parameters; run the face stage first");
        Value request;
        std::string parse_error;
        if (!body.empty() && (!Value::parse(body, request, parse_error) || !request.is_object()))
            return error_response(400, "the request must be a JSON object");
        const Value* named = request.find("vrm");
        if (named == nullptr || !named->is_string() || named->text().empty())
            return error_response(400, "vrm must be the name of an uploaded head");
        const std::string uploaded = named->text();
        if (fs::path(uploaded).filename().generic_string() != uploaded)
            return error_response(400, "vrm must be a file name");
        const fs::path head = uploaded_model(root, uploaded, code);
        if (head.empty())
            return error_response(400, "that head is not uploaded yet: " + uploaded);
        double scale = 0.063;
        if (const Value* given = request.find("scale"))
            if (given->is_number() && given->number() > 0.0) scale = given->number();

        const fs::path log = folder / "log" / "face_blend.log";
        fs::create_directories(log.parent_path(), code);
        const fs::path arkit = folder / "face_arkit.json";
        const fs::path coverage = folder / "log" / "face_coverage.json";
        const fs::path points = folder / "face_points.json";
        const fs::path rig = folder / "face_rig.json";
        fs::remove(coverage, code);

        const auto run_stage = [&](const char* stage, const std::vector<std::string>& arguments) {
            void* process = nullptr;
            if (!spawn_logged((root / "engine" / platform::exe(stage)).generic_string(),
                              arguments, log, true, process, error))
                return -1;
            platform::wait(process, -1);
            const int status = platform::exit_code(process);
            platform::close_handle(process);
            return status;
        };
        // 1. The ARKit track and the verdict on the head, in one pass. A GNM face
        // output carries its own 52-channel track; otherwise the 24-channel map.
        std::vector<std::string> arkit_args;
        if (gnm_arkit_current(folder))
            arkit_args = {"--gnm", (folder / "face_gnm.npz").generic_string()};
        else
            arkit_args = {"--face", params.generic_string()};
        arkit_args.insert(arkit_args.end(), {"--glb", head.generic_string(), "--coverage",
                                             coverage.generic_string(), "--out",
                                             arkit.generic_string()});
        if (run_stage("face_arkit_export", arkit_args) != 0)
            return error_response(500, "the face export failed; see " + log.generic_string());
        Value verdict;
        bool read = false;
        std::string ignored;
        project::read_json(coverage.generic_string(), read, verdict, ignored);
        std::vector<std::string> missing;
        if (const Value* list = verdict.find("missing"))
            for (const Value& item : list->items())
                if (item.is_string()) missing.push_back(item.text());
        if (!missing.empty()) {
            std::string listed;
            for (size_t index = 0; index < missing.size() && index < 6; ++index)
                listed += (index ? ", " : "") + missing[index];
            if (missing.size() > 6) listed += ", ...";
            Value answer = Value::object();
            answer.set("error", Value("the head is missing " +
                                      std::to_string(missing.size()) +
                                      " of the ARKit shapes: " + listed));
            Value names = Value::array();
            for (const std::string& name : missing) names.push(Value(name));
            answer.set("missing", std::move(names));
            answer.set("head", Value(uploaded));
            return json_response(std::move(answer), 400);
        }
        // 2. The other two documents: the points the rig binds, and the binding.
        if (run_stage("face_points_probe",
                      {"--in", params.generic_string(), "--out", points.generic_string()}) != 0)
            return error_response(500, "the face points failed; see " + log.generic_string());
        if (run_stage("face_rig_export", {"--out", rig.generic_string()}) != 0)
            return error_response(500, "the face rig failed; see " + log.generic_string());
        // 3. The project itself.
        const fs::path blend = folder / "face.blend";
        char scale_text[32] = {0};
        std::snprintf(scale_text, sizeof(scale_text), "%.6f", scale);
        if (run_stage("face_blend",
                      {"--source", head.generic_string(), "--arkit", arkit.generic_string(),
                       "--points", points.generic_string(), "--rig", rig.generic_string(),
                       "--scale", scale_text, "--engine", (root / "engine").generic_string(),
                       "--out", blend.generic_string()}) != 0)
            return error_response(500, "the Blender project failed; see " + log.generic_string());

        Value receipt = Value::object();
        receipt.set("schema", Value(std::string("rgbmocap.faceblend/1")));
        receipt.set("file", Value("face.blend"));
        receipt.set("head", Value(uploaded));
        receipt.set("scale", Value(scale));
        Value stat_value = Value::array();
        project::Stat stat;
        if (project::file_stat(blend.generic_string(), stat)) {
            stat_value.push(Value(stat.size));
            stat_value.push(Value(stat.modified));
        }
        receipt.set("size", std::move(stat_value));
        receipt.set("exists", Value(true));
        log_line("face blend: " + blend.generic_string());
        return json_response(std::move(receipt));
    }

    // -- the native FLAME head ------------------------------------------------------------
    // Run the FLAME forward as a stage over the take (coefficients from a project
    // `flame_coeff.npz`, else a neutral template), then build the animated head into a
    // portable `.blend`. The FLAME model is a build-time asset (flame_to_npz.py), not shipped.
    if (face_flame_route) {
        std::string error;
        const std::string suffix = "/face/flame";
        const std::string id = path.substr(14, path.size() - 14 - suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        if (method != "POST") return error_response(405, "POST");
        std::error_code code;

        const fs::path model = root / "models" / "face" / "smirk" / "flame2020.npz";
        if (!fs::is_regular_file(model, code))
            return error_response(400,
                                  "the FLAME model is not provisioned; run flame_to_npz.py to "
                                  "build models/face/smirk/flame2020.npz");

        Value request;
        std::string parse_error;
        if (!body.empty() &&
            (!Value::parse(body, request, parse_error) || !request.is_object()))
            return error_response(400, "the request must be a JSON object");
        double scale = 0.063;
        if (const Value* given = request.find("scale"))
            if (given->is_number() && given->number() > 0.0) scale = given->number();
        // `from:"arkit"` drives the head from the ARKit-52 weights through the fitted map,
        // instead of the SMIRK coefficients. The default reads flame_coeff.npz / template.
        bool from_arkit = false;
        if (const Value* given = request.find("from"))
            if (given->is_string() && given->text() == "arkit") from_arkit = true;

        const fs::path log = folder / "log" / "face_flame.log";
        fs::create_directories(log.parent_path(), code);
        const fs::path coeff = folder / "flame_coeff.npz";
        const fs::path npz = folder / "flame.npz";
        const fs::path blend = folder / "flame.blend";

        const auto run_stage = [&](const char* stage, const std::vector<std::string>& arguments) {
            void* process = nullptr;
            if (!spawn_logged((root / "engine" / platform::exe(stage)).generic_string(),
                              arguments, log, true, process, error))
                return -1;
            platform::wait(process, -1);
            const int status = platform::exit_code(process);
            platform::close_handle(process);
            return status;
        };

        fs::path effective_coeff = coeff;
        if (from_arkit) {
            const fs::path map = root / "models" / "face" / "arkit_flame_map.npz";
            if (!fs::is_regular_file(map, code))
                return error_response(400,
                                      "the ARKit->FLAME map is not provisioned; run "
                                      "face_map_fit.py to build models/face/arkit_flame_map.npz");
            const fs::path params = folder / "face_params.npz";
            const fs::path arkit_json = folder / "face_arkit.json";
            if (!fs::is_regular_file(arkit_json, code)) {
                if (!fs::is_regular_file(params, code))
                    return error_response(400, "no face parameters; run the face stage first");
                std::vector<std::string> arkit_export_args;
                if (gnm_arkit_current(folder))
                    arkit_export_args = {"--gnm", (folder / "face_gnm.npz").generic_string(),
                                         "--out", arkit_json.generic_string()};
                else
                    arkit_export_args = {"--face", params.generic_string(), "--out",
                                         arkit_json.generic_string()};
                if (run_stage("face_arkit_export", arkit_export_args) != 0)
                    return error_response(500, "the ARKit export failed; see " +
                                                   log.generic_string());
            }
            effective_coeff = folder / "flame_arkit_coeff.npz";
            std::vector<std::string> apply_args{
                "--map", map.generic_string(), "--direction", "arkit_to_flame",
                "--arkit", arkit_json.generic_string(), "--out", effective_coeff.generic_string()};
            if (fs::is_regular_file(coeff, code))
                apply_args.insert(apply_args.end(), {"--shape", coeff.generic_string()});
            if (run_stage("face_map_apply", apply_args) != 0)
                return error_response(500, "the ARKit->FLAME map apply failed; see " +
                                               log.generic_string());
        }

        const bool have_coeff = fs::is_regular_file(effective_coeff, code);
        std::vector<std::string> forward_args{"--model", model.generic_string(), "--out",
                                              npz.generic_string()};
        if (have_coeff)
            forward_args.insert(forward_args.end(),
                                {"--coeff", effective_coeff.generic_string()});
        if (run_stage("flame_forward", forward_args) != 0)
            return error_response(500, "the FLAME forward failed; see " + log.generic_string());

        // The head into a portable `.blend`; a missing Blender is reported, not fatal.
        std::string blend_status;
        char scale_text[32] = {0};
        std::snprintf(scale_text, sizeof(scale_text), "%.6f", scale);
        const fs::path engine = root / "engine";
        if (blender::locate(engine.generic_string()).empty()) {
            blend_status = "no Blender is provisioned; flame.blend was not written";
        } else if (run_stage("face_blend",
                             {"--flame-mesh", npz.generic_string(), "--scale", scale_text,
                              "--engine", engine.generic_string(),
                              "--out", blend.generic_string()}) != 0) {
            blend_status = "the Blender project failed; see " + log.generic_string();
        }

        Value receipt = Value::object();
        receipt.set("schema", Value(std::string("rgbmocap.flame/1")));
        receipt.set("npz", Value("flame.npz"));
        receipt.set("source", Value(std::string(from_arkit ? "arkit_map"
                                                           : (have_coeff ? "coeff" : "template"))));
        receipt.set("scale", Value(scale));
        Value stat_value = Value::array();
        project::Stat stat;
        if (project::file_stat(npz.generic_string(), stat)) {
            stat_value.push(Value(stat.size));
            stat_value.push(Value(stat.modified));
        }
        receipt.set("npz_size", std::move(stat_value));
        const bool have_blend = blend_status.empty() && fs::is_regular_file(blend, code);
        receipt.set("blend", Value(have_blend ? "flame.blend" : ""));
        if (!blend_status.empty()) receipt.set("blend_error", Value(blend_status));
        log_line("face flame: " + npz.generic_string());
        return json_response(std::move(receipt));
    }

    // -- the VRM Animation deliverable ---------------------------------------------------
    // Same shape as the NPZ route: the humanoid animation is written from the prediction the
    // take was decoded from, the receipt records that prediction, and a re-decoded take marks
    // the file stale. A consumer retargets the file onto an avatar, so nothing about a
    // character rig is involved here.
    if (vrma_route) {
        std::string error;
        const std::string id = path.substr(14, path.size() - 14 - vrma_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::error_code code;
        const fs::path receipt_path = folder / "vrma.json";
        const fs::path prediction(preferred_prediction(folder, folder.generic_string()));
        if (method == "GET") {
            bool stored = false;
            Value receipt;
            if (!project::read_json(receipt_path.generic_string(), stored, receipt, error) ||
                !stored || !receipt.is_object())
                return error_response(404, "no vrma yet");
            receipt.set("exists", Value(fs::is_regular_file(folder / "motion.vrma", code)));
            bool stale = false;
            if (const Value* inputs = receipt.find("inputs")) {
                if (inputs->is_object()) {
                    for (const auto& entry : inputs->members()) {
                        if (entry.first != "prediction") continue;
                        project::Stat stat;
                        const auto& items = entry.second.items();
                        stale = !project::file_stat(prediction.generic_string(), stat) ||
                                items.size() != 2 || !items[0].is_integer() ||
                                !items[1].is_number() || items[0].integer64() != stat.size ||
                                items[1].number() != stat.modified;
                    }
                }
            }
            receipt.set("stale", Value(stale));
            return json_response(std::move(receipt));
        }
        if (method != "POST") return error_response(405, "GET or POST");
        if (!fs::is_regular_file(prediction, code))
            return error_response(400, "no prediction yet at " + prediction.generic_string());
        double fps = 30.0;
        {
            bool found = false;
            Value manifest;
            std::string ignored;
            if (project::read_json((folder / "project.json").generic_string(), found, manifest,
                                   ignored) &&
                found) {
                if (const Value* rate = manifest.find("fps"))
                    if (rate->is_number()) fps = rate->number();
            }
        }
        const fs::path out = folder / "motion.vrma";
        const fs::path log = folder / "log" / "vrma_export.log";
        fs::create_directories(log.parent_path(), code);
        std::vector<std::string> arguments{"--prediction", prediction.generic_string(),
                                           "--out", out.generic_string(),
                                           "--fps", std::to_string(fps)};
        void* process = nullptr;
        if (!spawn_logged((root / "engine" / platform::exe("vrma_export")).generic_string(),
                          arguments, log, false, process, error))
            return error_response(500, error);
        platform::wait(process, -1);
        const int status = platform::exit_code(process);
        platform::close_handle(process);
        if (status != 0)
            return error_response(500, "the VRMA export failed; see " + log.generic_string());
        Value receipt = Value::object();
        receipt.set("prediction", Value(prediction.generic_string()));
        receipt.set("fps", Value(fps));
        Value written = Value::array();
        project::Stat stat;
        if (project::file_stat(out.generic_string(), stat)) {
            written.push(Value(stat.size));
            written.push(Value(stat.modified));
        }
        receipt.set("vrma_stat", std::move(written));
        Value inputs = Value::object();
        project::Stat source;
        if (project::file_stat(prediction.generic_string(), source)) {
            Value item = Value::array();
            item.push(Value(source.size));
            item.push(Value(source.modified));
            inputs.set("prediction", std::move(item));
        }
        receipt.set("inputs", std::move(inputs));
        if (!project::atomic_json(receipt_path.generic_string(), receipt, error))
            return error_response(500, error);
        receipt.set("exists", Value(true));
        log_line("vrma written: " + out.generic_string());
        return json_response(std::move(receipt));
    }

    // -- the neutral pose archive --------------------------------------------------------
    // The NPZ deliverable is the motion itself, in the form a research tool or a Blender script
    // reads: axis-angle poses, the root translation, the body shape and the rate. It is written
    // from the prediction the take was decoded from, so it does not depend on the retarget, and
    // its receipt records that prediction so a re-decoded take marks the file stale.
    if (npz_route) {
        std::string error;
        const std::string id = path.substr(14, path.size() - 14 - npz_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::error_code code;
        const fs::path receipt_path = folder / "npz.json";
        const fs::path prediction(preferred_prediction(folder, folder.generic_string()));
        if (method == "GET") {
            bool stored = false;
            Value receipt;
            if (!project::read_json(receipt_path.generic_string(), stored, receipt, error) ||
                !stored || !receipt.is_object())
                return error_response(404, "no npz yet");
            receipt.set("exists", Value(fs::is_regular_file(folder / "motion.npz", code)));
            bool stale = false;
            if (const Value* inputs = receipt.find("inputs")) {
                if (inputs->is_object()) {
                    for (const auto& entry : inputs->members()) {
                        if (entry.first != "prediction") continue;
                        project::Stat stat;
                        const auto& items = entry.second.items();
                        stale = !project::file_stat(prediction.generic_string(), stat) ||
                                items.size() != 2 || !items[0].is_integer() ||
                                !items[1].is_number() || items[0].integer64() != stat.size ||
                                items[1].number() != stat.modified;
                    }
                }
            }
            receipt.set("stale", Value(stale));
            return json_response(std::move(receipt));
        }
        if (method != "POST") return error_response(405, "GET or POST");
        if (!fs::is_regular_file(prediction, code))
            return error_response(400, "no prediction yet at " + prediction.generic_string());
        double fps = 30.0;
        {
            bool found = false;
            Value manifest;
            std::string ignored;
            if (project::read_json((folder / "project.json").generic_string(), found, manifest,
                                   ignored) &&
                found) {
                if (const Value* rate = manifest.find("fps"))
                    if (rate->is_number()) fps = rate->number();
            }
        }
        const fs::path out = folder / "motion.npz";
        const fs::path log = folder / "log" / "npz_export.log";
        fs::create_directories(log.parent_path(), code);
        std::vector<std::string> arguments{"--prediction", prediction.generic_string(),
                                           "--out", out.generic_string(),
                                           "--fps", std::to_string(fps)};
        void* process = nullptr;
        if (!spawn_logged((root / "engine" / platform::exe("npz_export")).generic_string(),
                          arguments, log, false, process, error))
            return error_response(500, error);
        platform::wait(process, -1);
        const int status = platform::exit_code(process);
        platform::close_handle(process);
        if (status != 0)
            return error_response(500, "the NPZ export failed; see " + log.generic_string());
        Value receipt = Value::object();
        receipt.set("prediction", Value(prediction.generic_string()));
        receipt.set("fps", Value(fps));
        Value written = Value::array();
        project::Stat stat;
        if (project::file_stat(out.generic_string(), stat)) {
            written.push(Value(stat.size));
            written.push(Value(stat.modified));
        }
        receipt.set("npz_stat", std::move(written));
        Value inputs = Value::object();
        project::Stat source;
        if (project::file_stat(prediction.generic_string(), source)) {
            Value item = Value::array();
            item.push(Value(source.size));
            item.push(Value(source.modified));
            inputs.set("prediction", std::move(item));
        }
        receipt.set("inputs", std::move(inputs));
        if (!project::atomic_json(receipt_path.generic_string(), receipt, error))
            return error_response(500, error);
        receipt.set("exists", Value(true));
        log_line("npz written: " + out.generic_string());
        return json_response(std::move(receipt));
    }

    // -- the MMD deliverable ------------------------------------------------------------
    // The VMD writer is a tool; this is how a project reaches it. Its inputs are both already
    // in the project: the delivered take and, when the face stage has run, its parameters. The
    // character format's own caveats — MMD itself has never been run here, so facing and the
    // +/-Z handedness are unverified — belong to the file, not to this route, and are recorded
    // in the receipt so a reader of the project can see what was produced and from what.
    if (vmd_route) {
        std::string error;
        const std::string id = path.substr(14, path.size() - 14 - vmd_suffix.size());
        const fs::path folder = project_folder(root, id);
        if (folder.empty()) return error_response(403, "forbidden path");
        std::error_code code;
        const fs::path motion_take = folder / "motion.bvh";
        const fs::path receipt_path = folder / "vmd.json";
        if (method == "GET") {
            bool stored = false;
            Value receipt;
            if (!project::read_json(receipt_path.generic_string(), stored, receipt, error) ||
                !stored || !receipt.is_object())
                return error_response(404, "no vmd yet");
            receipt.set("exists", Value(fs::is_regular_file(folder / "motion.vmd", code)));
            // Stale means an input no longer matches what the file was built from — the same
            // answer the character take gives, because the same thing goes wrong here: the
            // motion re-exported, the face stage re-run, or the PMX moved.
            bool stale = false;
            Value changed = Value::array();
            if (const Value* inputs = receipt.find("inputs")) {
                if (inputs->is_object()) {
                    for (const auto& entry : inputs->members()) {
                        fs::path where;
                        if (entry.first == "motion") {
                            where = folder / "motion.bvh";
                        } else if (entry.first == "face") {
                            where = folder / "face_params.npz";
                        } else if (entry.first == "pmx") {
                            if (const Value* which = receipt.find("pmx"))
                                if (which->is_string()) where = fs::path(which->text());
                        } else if (entry.first == "camera") {
                            if (const Value* which = receipt.find("camera_track"))
                                if (which->is_string()) where = fs::path(which->text());
                        } else if (entry.first == "take") {
                            // A file written from a character's take goes stale when that take is
                            // rebuilt, exactly as one written from the body motion does.
                            if (const Value* which = receipt.find("take"))
                                if (which->is_string()) where = fs::path(which->text());
                        } else if (entry.first == "tool") {
                            // A rebuilt writer answers differently — the transfer itself is
                            // code — so every file it wrote is stale until it runs again, the
                            // same contract the character take keeps for its solver.
                            where = root / "engine" / platform::exe("vmd_export");
                        }
                        if (where.empty()) continue;
                        bool same = false;
                        project::Stat stat;
                        if (project::file_stat(where.generic_string(), stat)) {
                            const auto& items = entry.second.items();
                            same = items.size() == 2 && items[0].is_integer() &&
                                   items[1].is_number() &&
                                   items[0].integer64() == stat.size &&
                                   items[1].number() == stat.modified;
                        }
                        if (!same) {
                            stale = true;
                            changed.push(Value(entry.first));
                        }
                    }
                }
            }
            receipt.set("stale", Value(stale));
            if (changed.items().size()) receipt.set("stale_inputs", std::move(changed));
            return json_response(std::move(receipt));
        }
        if (method != "POST") return error_response(405, "GET or POST");
        Value request;
        std::string parse_error;
        if (!Value::parse(body, request, parse_error) || !request.is_object())
            return error_response(400, "invalid json");
        bool face = true;
        bool face_asked = false;
        // The model-name field is left alone by default: `vmd_export` writes the PMX's own name,
        // which is what MMD shows and what a user expects. A `name` overrides it.
        std::string name;
        // The model the motion is written for, named rather than pathed: the page picks one of
        // the files it uploaded, and where those live here is the server's business.
        std::string model_name;
        // The root's travel is the one VMD choice that changes what the file is for: a
        // hand-off to MMD wants the take's whole path, an engine that drives the root itself
        // wants the horizontal frozen. Both are written from the same take.
        std::string root_motion = "reference";
        // A character's own take, when the caller names one: the retarget has already applied
        // the hand alignment, the foot pitch and the root-motion choice to it, so the VMD then
        // carries the motion the viewport plays instead of the raw body take.
        std::string character_id;
        fs::path take = motion_take;
        for (const auto& member : request.members()) {
            if (member.first == "pmx") continue;
            if (member.first == "character") {
                if (!member.second.is_string())
                    return error_response(400, "character must be an id");
                character_id = member.second.text();
                if (character_id.empty() || character_id == "." || character_id == ".." ||
                    fs::path(character_id).filename().generic_string() != character_id)
                    return error_response(403, "forbidden character id");
                continue;
            }
            if (member.first == "root_motion") {
                if (!member.second.is_string())
                    return error_response(400, "root_motion must be a string");
                root_motion = member.second.text();
                if (root_motion != "reference" && root_motion != "in-place")
                    return error_response(400, "root_motion takes reference or in-place");
                continue;
            }
            if (member.first == "name") {
                if (!member.second.is_string())
                    return error_response(400, "name must be text");
                name = member.second.text();
                continue;
            }
            if (member.first == "model") {
                if (!member.second.is_string())
                    return error_response(400, "model must be a file name");
                model_name = member.second.text();
                continue;
            }
            if (member.first != "face")
                return error_response(400, "unknown option " + member.first);
            if (!member.second.is_bool())
                return error_response(400, "face must be true or false");
            face = member.second.boolean();
            face_asked = true;
        }
        if (!character_id.empty()) {
            take = folder / "characters" / character_id / "take.bvh";
            if (!fs::is_regular_file(take, code))
                return error_response(400, "that character has no take yet: build it first");
        } else if (!fs::is_regular_file(take, code)) {
            return error_response(400, "no delivered motion at " + take.generic_string());
        }
        const Value* pmx_value = request.find("pmx");
        std::string pmx_text =
            pmx_value != nullptr && pmx_value->is_string() ? pmx_value->text() : "";
        if (!model_name.empty()) {
            if (fs::path(model_name).filename().generic_string() != model_name)
                return error_response(400, "model must be a file name");
            const fs::path resolved = uploaded_model(root, model_name, code);
            if (resolved.empty())
                return error_response(400, "that model is not uploaded yet: " + model_name);
            pmx_text = resolved.generic_string();
        }
        // A character named by the caller is written for the model it was assembled from, which
        // is what the take was solved on; naming a different one would key one rig's motion onto
        // another's bones. The resolution is the shared one — through the import record, which
        // is what an assembled character has when it came from a server-side path.
        if (pmx_text.empty() && !character_id.empty()) {
            std::string model_error;
            const fs::path resolved = character_model(root, character_id, model_error);
            if (resolved.empty()) return error_response(400, model_error);
            pmx_text = resolved.generic_string();
            if (fs::path(pmx_text).extension() != ".pmx")
                return error_response(400, "that character was not imported from a PMX");
        }
        if (pmx_text.empty()) {
            // Remembered per project, like every other export choice: the dialog opens with the
            // path it used last time, and a path is the one thing a user cannot guess.
            bool found = false;
            Value manifest;
            if (project::read_json((folder / "project.json").generic_string(), found, manifest,
                                   error) &&
                found) {
                if (const Value* record = manifest.find("export"))
                    if (const Value* value = record->find("pmx"))
                        if (value->is_string()) pmx_text = value->text();
            }
            if (pmx_text.empty())
                return error_response(400, "pmx must be the path of a PMX file on the server");
        }
        const fs::path pmx(pmx_text);
        if (!fs::is_regular_file(pmx, code))
            return error_response(400, "no such file on the server: " + pmx_text);
        const std::string pmx_name = model_name.empty() ? pmx.filename().generic_string()
                                                        : model_name;
        const fs::path face_path = folder / "face_params.npz";
        const bool have_face = face && fs::is_regular_file(face_path, code);
        // A caller that asked for the expression track and did not get one has to be told: the
        // route used to write a bone-only file and report success, which is a silent downgrade —
        // the dialog shows the size and nothing else. Leaving `face` out stays lenient, because
        // that is the caller saying "use it if it is there".
        if (face_asked && face && !have_face)
            return error_response(400, "no face parameters at " + face_path.generic_string() +
                                           "; run the face stage first, or set face to false");
        const fs::path out = folder / "motion.vmd";
        // No `--quiet`: the writer has no such flag, and its report is already captured in the
        // stage log below. Passing a flag the tool does not read would be a caller pretending to
        // configure something.
        std::vector<std::string> arguments{"--pmx", pmx.generic_string(),
                                           "--take", take.generic_string(),
                                           "--out", out.generic_string()};
        if (!name.empty()) arguments.insert(arguments.end(), {"--label", name});
        if (have_face) arguments.insert(arguments.end(), {"--face", face_path.generic_string()});
        // The camera the motion was reconstructed against travels with the bone track, so MMD
        // plays the shot rather than a static view. A project without one writes bones only.
        // `motion_camera.npz` is that camera already placed in the take's world — the export
        // stage writes it beside the BVH — so the VMD needs no world maths of its own.
        fs::path camera_track = folder / "motion_camera.npz";
        if (!fs::is_regular_file(camera_track, code)) camera_track = folder / "flow_camera.npz";
        const bool have_camera = fs::is_regular_file(camera_track, code);
        if (have_camera)
            arguments.insert(arguments.end(), {"--camera", camera_track.generic_string()});
        if (root_motion == "in-place")
            arguments.insert(arguments.end(), {"--root-motion", "in-place"});
        // VMD is a fixed 30 Hz format; a take at a whole multiple of it is resampled, and the
        // report says so — the dialog must not silently change the timing of an export.
        const fs::path report = folder / "log" / "vmd_report.json";
        fs::remove(report, code);
        arguments.insert(arguments.end(), {"--report", report.generic_string()});
        const fs::path log = folder / "log" / "vmd_export.log";
        fs::create_directories(log.parent_path(), code);
        void* process = nullptr;
        if (!spawn_logged((root / "engine" / platform::exe("vmd_export")).generic_string(),
                          arguments, log, false, process, error))
            return error_response(500, error);
        platform::wait(process, -1);
        const int status = platform::exit_code(process);
        platform::close_handle(process);
        if (status != 0)
            return error_response(500, "the VMD export failed; see " + log.generic_string());
        Value receipt = Value::object();
        receipt.set("pmx", Value(pmx.generic_string()));
        // The name is what the dialog shows and remembers; the path it resolved to stays here.
        receipt.set("pmx_name", Value(pmx_name));
        {
            project::Stat stat;
            Value kept = Value::array();
            if (project::file_stat(pmx.generic_string(), stat)) {
                kept.push(Value(stat.size));
                kept.push(Value(stat.modified));
            }
            receipt.set("pmx_stat", std::move(kept));
        }
        receipt.set("face", Value(have_face));
        receipt.set("camera", Value(have_camera));
        receipt.set("root_motion", Value(root_motion));
        {
            bool stored = false;
            Value numbers;
            std::string ignored;
            if (project::read_json(report.generic_string(), stored, numbers, ignored) && stored) {
                // `resampled` is the writer's own word for it; a report from before arbitrary
                // ratios were resampled only carried the decimation `stride`.
                bool resampled = false;
                if (const Value* value = numbers.find("resampled")) {
                    if (value->is_bool()) resampled = value->boolean();
                } else if (const Value* value = numbers.find("stride")) {
                    if (value->is_integer()) resampled = value->integer64() > 1;
                }
                receipt.set("resampled", Value(resampled));
                receipt.set("fps_in", numbers.find("fps_in") ? *numbers.find("fps_in")
                                                             : Value(30.0));
                receipt.set("fps_out", numbers.find("fps_out") ? *numbers.find("fps_out")
                                                               : Value(30.0));
                if (const Value* value = numbers.find("frames_out"))
                    receipt.set("frames", *value);
                // The travel the take has, in PMX units, so the dialog can say what an
                // in-place file left behind rather than showing only the file's size.
                if (const Value* value = numbers.find("travel"))
                    receipt.set("travel", *value);
            }
        }
        receipt.set("name", Value(name));
        // Which parameters were read, so a stale face track is visible from the receipt rather
        // than from the file it silently shaped.
        if (have_face) {
            project::Stat face_stat;
            Value read = Value::array();
            if (project::file_stat(face_path.generic_string(), face_stat)) {
                read.push(Value(face_stat.size));
                read.push(Value(face_stat.modified));
            }
            receipt.set("face_stat", std::move(read));
        }
        Value written = Value::array();
        project::Stat stat;
        if (project::file_stat(out.generic_string(), stat)) {
            written.push(Value(stat.size));
            written.push(Value(stat.modified));
        }
        receipt.set("vmd_stat", std::move(written));
        // What the file was built from, the way the character take records its own: the
        // delivered motion, the PMX, and the face parameters when a track was written. GET
        // compares these, so a file that no longer describes its inputs can say so.
        Value inputs = Value::object();
        const auto record_input = [&inputs](const char* key, const fs::path& where) {
            project::Stat stat;
            Value item = Value::array();
            if (project::file_stat(where.generic_string(), stat)) {
                item.push(Value(stat.size));
                item.push(Value(stat.modified));
            }
            inputs.set(key, std::move(item));
        };
        record_input("motion", motion_take);
        if (!character_id.empty()) {
            receipt.set("character", Value(character_id));
            receipt.set("take", Value(take.generic_string()));
            record_input("take", take);
        }
        record_input("pmx", pmx);
        if (have_face) record_input("face", face_path);
        if (have_camera) {
            // The path goes in the receipt too, or GET cannot tell which of the two tracks
            // (placed or raw) the file was built from.
            receipt.set("camera_track", Value(camera_track.generic_string()));
            record_input("camera", camera_track);
        }
        record_input("tool", root / "engine" / platform::exe("vmd_export"));
        receipt.set("inputs", std::move(inputs));
        if (!project::atomic_json(receipt_path.generic_string(), receipt, error))
            return error_response(500, error);
        receipt.set("exists", Value(true));
        // Write the path back so the next open of the dialog has it. The rest of `project.json`
        // is preserved: this touches one key of one object.
        {
            bool found = false;
            Value manifest;
            std::string ignored;
            if (project::read_json((folder / "project.json").generic_string(), found, manifest,
                                   ignored) &&
                found && manifest.is_object()) {
                Value record = Value::object();
                if (const Value* existing = manifest.find("export"))
                    if (existing->is_object()) record = *existing;
                record.set("pmx", Value(pmx.generic_string()));
                record.set("pmx_name", Value(pmx_name));
                manifest.set("export", std::move(record));
                project::atomic_json((folder / "project.json").generic_string(), manifest, ignored);
            }
        }
        log_line("vmd written: " + out.generic_string());
        return json_response(std::move(receipt));
    }

    if (path.rfind("/api/projects/", 0) == 0) {
        const std::string id = path.substr(14);
        const fs::path folder = project_folder(root, id);
        std::error_code code;
        if (folder.empty()) return error_response(403, "forbidden path");
        if (!fs::is_regular_file(folder / "project.json", code))
            return error_response(404, "no such project");
        return json_response(describe_project(root, folder));
    }
    if (path == "/api/projects") return json_response(list_projects(root));
    if (path == "/api/assets") return json_response(describe_assets(root));
    // The degraded model manager: where the files belong, what is there, and a
    // button that opens the folder. `POST {"open": false}` only prepares it.
    // `GET/POST /api/settings` is the local execution preference: it belongs to
    // this installation, not to a project, so it lives beside the model store.
    if (path == "/api/settings") {
        if (method == "POST") {
            Value request;
            std::string parse_error;
            if (!Value::parse(body, request, parse_error) || !request.is_object())
                return error_response(400, "invalid json");
            const Value* value = request.find("resource_safety");
            if (value == nullptr || !value->is_bool())
                return error_response(400, "resource_safety must be true or false");
            std::string error;
            if (!save_resource_safety(root, value->boolean(), error))
                return error_response(500, error.empty() ? "cannot save the settings" : error);
            log_line(std::string("resource safety: ") + (value->boolean() ? "on" : "off"));
        }
        const bool safety = resource_safety_enabled(root);
        Value document = Value::object();
        document.set("resource_safety", Value(safety));
        // Cameras the page can offer: the stage samples the clip to fit this.
        document.set("camera_views",
                     Value(static_cast<int64_t>(camera_view_budget(usable_vram(safety)))));
        // The CPU budget each service pool gets, so Check System can show it.
        Value threads = Value::object();
        threads.set("logical", Value(static_cast<int64_t>(compute_policy::logical_cpus())));
        for (const char* stage : {"detect", "flowhmr", "refine", "correct"}) {
            threads.set(stage,
                        Value(static_cast<int64_t>(compute_policy::worker_threads(stage))));
        }
        document.set("threads", std::move(threads));
        return json_response(std::move(document));
    }
    // `POST /api/shutdown` is File > Exit: the page asks the local server to stop,
    // which is what ends the launcher's console session.
    if (path == "/api/shutdown" && method == "POST") {
        log_line("shutdown requested from the page");
        g_shutdown.store(true);
        // Wake the blocking accept: its own loop breaks on the flag.
        const int port = g_listen_port.load();
        SOCKET wake = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (wake != INVALID_SOCKET) {
            sockaddr_in address{};
            address.sin_family = AF_INET;
            address.sin_port = htons(static_cast<unsigned short>(port));
            address.sin_addr.s_addr = g_listen_address.load();
            ::connect(wake, reinterpret_cast<sockaddr*>(&address), sizeof(address));
            ::closesocket(wake);
        }
        Value body = Value::object();
        body.set("status", Value("stopping"));
        return json_response(std::move(body));
    }
    // -- character presets (B6's cards) ------------------------------------------------
    // A card is the file a character came from plus the slot map assembled for it, kept beside
    // the installation because it is a property of the rig rather than of the project that
    // first used it. It is what makes the second character cost minutes: one request imports
    // the rig and applies the map, instead of importing and then walking 22 slots.
    if (path.rfind("/api/presets", 0) == 0 && (path.size() == 12 || path[12] == '/')) {
        const fs::path presets = root / "presets";
        std::error_code code;
        std::string error;
        const std::string tail = path.size() > 13 ? path.substr(13) : "";
        // A card name is one path component, as a character name is.
        const auto safe = [](const std::string& name) {
            return !name.empty() && name != "." && name != ".." &&
                   fs::path(name).filename().generic_string() == name;
        };
        const auto describe = [&](const fs::path& folder, Value& entry) {
            bool stored = false;
            Value card;
            if (!project::read_json((folder / "card.json").generic_string(), stored, card, error) ||
                !stored || !card.is_object())
                return false;
            entry = Value::object();
            entry.set("id", Value(folder.filename().generic_string()));
            for (const char* key : {"name", "kind", "source"}) {
                if (const Value* field = card.find(key))
                    if (field->is_string()) entry.set(key, Value(field->text()));
            }
            const Value* source = card.find("source");
            const bool present = source != nullptr && source->is_string() &&
                                 fs::is_regular_file(fs::path(source->text()), code);
            entry.set("source_exists", Value(present));
            bool changed = false;
            if (present) {
                project::Stat stat;
                if (project::file_stat(source->text(), stat)) {
                    const Value* kept = card.find("source_stat");
                    if (kept != nullptr && kept->is_array()) {
                        const auto& items = kept->items();
                        if (items.size() == 2 && items[0].is_integer() && items[1].is_number())
                            changed = items[0].integer64() != stat.size ||
                                      items[1].number() != stat.modified;
                    }
                }
            }
            entry.set("source_changed", Value(changed));
            const Value* map = card.find("map");
            entry.set("map", Value(map != nullptr && map->is_object()));
            entry.set("thumbnail",
                      Value(fs::is_regular_file(folder / "thumbnail.png", code)));
            return true;
        };
        if (tail.empty()) {
            if (method == "POST") {
                Value request;
                std::string parse_error;
                if (!Value::parse(body, request, parse_error) || !request.is_object())
                    return error_response(400, "invalid json");
                // A card is made from a character this installation already assembled (the
                // usual way: it knows the source and the map), or from a bare file.
                std::string source;
                std::string id;
                Value map;
                bool has_map = false;
                const Value* character = request.find("from_character");
                if (character != nullptr && character->is_string()) {
                    if (!safe(character->text())) return error_response(403, "forbidden path");
                    const fs::path one = root / "characters" / character->text();
                    rig_map::Rig rig;
                    if (!rig_map::load(one.generic_string(), rig, error))
                        return error_response(400, error);
                    id = character->text();
                    bool origin_stored = false;
                    Value origin;
                    if (project::read_json((one / "import.json").generic_string(), origin_stored,
                                           origin, error) &&
                        origin_stored && origin.is_object())
                        if (const Value* from = origin.find("source"))
                            if (from->is_string()) source = from->text();
                    // The map in effect: the saved one when the panel has written it, the
                    // inferred one otherwise — a character nobody edited still has the map the
                    // take would use, and that is what a card has to carry.
                    bool map_stored = false;
                    Value saved;
                    if (!project::read_json((one / "map.json").generic_string(), map_stored, saved,
                                            error) ||
                        !map_stored || !saved.is_object()) {
                        saved = rig_map::document(rig_map::infer(rig), one.generic_string());
                        map_stored = true;
                    }
                    if (map_stored && saved.is_object()) {
                        map = Value::object();
                        for (const char* group : {"body", "fingers"})
                            if (const Value* part = saved.find(group))
                                map.set(group, *part);
                        has_map = true;
                    }
                } else {
                    const Value* from = request.find("source");
                    if (from == nullptr || !from->is_string())
                        return error_response(400,
                                              "source, or from_character, is required");
                    source = from->text();
                    if (const Value* given = request.find("map"))
                        if (given->is_object()) {
                            map = *given;
                            has_map = true;
                        }
                }
                const Value* wanted = request.find("id");
                if (id.empty() && wanted != nullptr && wanted->is_string()) id = wanted->text();
                if (id.empty()) {
                    const fs::path file(source);
                    id = file.stem().generic_string();
                    for (char& letter : id)
                        if (!std::isalnum(static_cast<unsigned char>(letter)) && letter != '-' &&
                            letter != '_')
                            letter = '_';
                }
                if (!safe(id)) return error_response(400, "the preset needs a file-name id");
                if (source.empty())
                    return error_response(400,
                                          "this character did not record the file it came from; "
                                          "pass the source path");
                const fs::path folder = presets / id;
                // Re-saving the same character keeps its map, so a card carrying one may replace
                // a card; a bare file replacing a card *with* a map would lose it, and that is
                // refused rather than done silently.
                if (!has_map) {
                    bool stored = false;
                    Value existing;
                    if (project::read_json((folder / "card.json").generic_string(), stored,
                                           existing, error) &&
                        stored && existing.is_object()) {
                        const Value* old_map = existing.find("map");
                        if (old_map != nullptr && old_map->is_object())
                            return error_response(409, "a card named " + id + " already exists "
                                                       "with a slot map; saving it without one "
                                                       "would lose that map");
                    }
                }
                fs::create_directories(folder, code);
                if (code) return error_response(500, "cannot create the presets folder");
                std::string extension = fs::path(source).extension().generic_string();
                for (char& letter : extension) letter = static_cast<char>(std::tolower(
                    static_cast<unsigned char>(letter)));
                const std::string kind = extension == ".pmx"   ? "pmx"
                                         : extension == ".fbx" ? "fbx"
                                         : extension == ".vrm" ? "vrm"
                                                               : "file";
                Value card = Value::object();
                card.set("version", Value(int64_t{1}));
                card.set("id", Value(id));
                const Value* name = request.find("name");
                card.set("name", Value(name != nullptr && name->is_string() && !name->text().empty()
                                           ? name->text()
                                           : id));
                card.set("kind", Value(kind));
                card.set("source", Value(source));
                // The stat the card was made from: `source_exists` says whether the file is
                // there, this says whether it is still the same file.
                {
                    project::Stat stat;
                    Value kept = Value::array();
                    if (project::file_stat(source, stat)) {
                        kept.push(Value(stat.size));
                        kept.push(Value(stat.modified));
                    }
                    card.set("source_stat", std::move(kept));
                }
                if (has_map) card.set("map", std::move(map));
                if (!project::atomic_json((folder / "card.json").generic_string(), card, error))
                    return error_response(500, error);
                log_line("preset written: " + id + " from " + source);
                Value answer = Value::object();
                describe(folder, answer);
                return json_response(std::move(answer));
            }
            if (method != "GET") return error_response(405, "GET or POST");
            std::vector<fs::path> found;
            if (fs::is_directory(presets, code))
                for (const auto& entry : fs::directory_iterator(presets, code))
                    if (!code && entry.is_directory(code) &&
                        fs::is_regular_file(entry.path() / "card.json", code))
                        found.push_back(entry.path());
            std::sort(found.begin(), found.end());
            Value list = Value::array();
            for (const fs::path& one : found) {
                Value entry;
                if (describe(one, entry)) list.push(std::move(entry));
            }
            Value document = Value::object();
            document.set("presets", std::move(list));
            return json_response(std::move(document));
        }
        // The thumbnail is the one thing a card cannot derive: it is a picture of the
        // character, and only the page can draw one — there is no mesh renderer here. It is
        // uploaded as raw PNG bytes and served back as they arrived.
        // `/thumbnail` and `/thumbnail.png` are the same resource: the upload names no
        // extension, and an <img> needs one to be sure of the type.
        const bool is_thumbnail =
            tail.size() > 10 && (tail.compare(tail.size() - 10, 10, "/thumbnail") == 0 ||
                                 (tail.size() > 14 &&
                                  tail.compare(tail.size() - 14, 14, "/thumbnail.png") == 0));
        if (is_thumbnail) {
            const std::string id = tail.substr(
                0, tail.size() - (tail.size() > 14 &&
                                  tail.compare(tail.size() - 14, 14, "/thumbnail.png") == 0
                                      ? 14
                                      : 10));
            if (!safe(id)) return error_response(403, "forbidden path");
            const fs::path folder = presets / id;
            if (!fs::is_regular_file(folder / "card.json", code))
                return error_response(404, "no preset named " + id);
            const fs::path image = folder / "thumbnail.png";
            if (method == "GET") {
                if (!fs::is_regular_file(image, code))
                    return error_response(404, "that preset has no thumbnail");
                return file_response(image, "image/png", asked);
            }
            if (method != "POST") return error_response(405, "GET or POST");
            // A real PNG signature, so a wrong upload fails here rather than as a broken
            // image in the page.
            static const unsigned char kPng[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
            if (body.size() < 8 || body.size() > 2u * 1024u * 1024u ||
                std::memcmp(body.data(), kPng, sizeof(kPng)) != 0)
                return error_response(400, "the thumbnail must be a PNG of at most 2 MiB");
            std::ofstream stream(image.generic_string(), std::ios::binary);
            if (!stream) return error_response(500, "cannot write the thumbnail");
            stream.write(body.data(), static_cast<std::streamsize>(body.size()));
            stream.close();
            if (!stream) return error_response(500, "short write to the thumbnail");
            Value answer = Value::object();
            answer.set("thumbnail", Value(true));
            answer.set("bytes", Value(static_cast<int64_t>(body.size())));
            return json_response(std::move(answer));
        }
        if (!safe(tail)) return error_response(403, "forbidden path");
        const fs::path one = presets / tail;
        if (!fs::is_regular_file(one / "card.json", code))
            return error_response(404, "no preset named " + tail);
        if (method == "GET") {
            bool stored = false;
            Value card;
            if (!project::read_json((one / "card.json").generic_string(), stored, card, error) ||
                !stored)
                return error_response(500, error);
            return json_response(std::move(card));
        }
        if (method == "DELETE") {
            fs::remove_all(one, code);
            if (code) return error_response(500, "cannot remove the preset: " + code.message());
            log_line("preset removed: " + tail);
            Value answer = Value::object();
            answer.set("removed", Value(tail));
            return json_response(std::move(answer));
        }
        return error_response(405, "GET or DELETE");
    }

    if (path == "/api/models") {
        const fs::path models = root / "models";
        std::error_code code;
        if (method == "POST") {
            bool open = true;
            std::string action;
            if (!body.empty()) {
                Value request;
                std::string parse_error;
                if (!Value::parse(body, request, parse_error) || !request.is_object())
                    return error_response(400, "invalid json");
                if (const Value* wanted = request.find("open")) open = wanted->boolean(true);
                if (const Value* kind = request.find("action")) {
                    if (!kind->is_string()) return error_response(400, "action must be text");
                    action = kind->text();
                }
                if (action == "import") {
                    // The reference imported a file the operator picked on this
                    // machine; the path has to stay a local one.
                    const Value* role = request.find("role");
                    const Value* from = request.find("path");
                    if (role == nullptr || !role->is_string() || from == nullptr ||
                        !from->is_string())
                        return error_response(400, "role and path are required");
                    const std::vector<ModelAsset> catalog = model_assets(root);
                    const ModelAsset* asset = nullptr;
                    for (const ModelAsset& candidate : catalog)
                        if (std::string(candidate.role) == role->text()) asset = &candidate;
                    if (asset == nullptr) return error_response(400, "unknown asset");
                    const fs::path source(from->text());
                    std::error_code probe;
                    if (!fs::is_regular_file(source, probe))
                        return error_response(400, "that file does not exist");
                    fs::create_directories(asset->path.parent_path(), probe);
                    fs::copy_file(source, asset->path, fs::copy_options::overwrite_existing,
                                  probe);
                    if (probe)
                        return error_response(500, "cannot copy the file: " + probe.message());
                    log_line("model imported: " + std::string(asset->role) + " from " +
                             source.generic_string());
                    open = false;
                } else if (action == "download") {
                    const Value* role = request.find("role");
                    const Value* url = request.find("url");
                    const Value* digest = request.find("sha256");
                    if (role == nullptr || !role->is_string() || url == nullptr ||
                        !url->is_string() || digest == nullptr || !digest->is_string())
                        return error_response(400, "role, url and sha256 are required");
                    const std::string text = digest->text();
                    bool hex = text.size() == 64;
                    for (const unsigned char character : text)
                        if (!std::isxdigit(character)) hex = false;
                    if (!hex) return error_response(400, "sha256 must be 64 hex characters");
                    const std::string link = url->text();
                    if (link.rfind("https://", 0) != 0 && link.rfind("http://", 0) != 0)
                        return error_response(400, "url must be http or https");
                    {
                        std::lock_guard<std::mutex> lock(g_model_download.mutex);
                        if (g_model_download.status == "running")
                            return error_response(409, "a download is already running");
                    }
                    const std::vector<ModelAsset> catalog = model_assets(root);
                    const ModelAsset* asset = nullptr;
                    for (const ModelAsset& candidate : catalog)
                        if (std::string(candidate.role) == role->text()) asset = &candidate;
                    if (asset == nullptr) return error_response(400, "unknown asset");
                    start_model_download(asset->path, asset->role, link, text);
                    open = false;
                } else if (action == "verify") {
                    open = false;
                } else if (!action.empty()) {
                    return error_response(400, "unknown action");
                }
            }
            if (action == "verify" || action == "import") {
                // A digest per file, remembered in its receipt so a replaced or
                // truncated model shows up as unverified instead of trusted.
                for (const ModelAsset& asset : model_assets(root)) {
                    project::Stat stamp;
                    if (!project::file_stat(asset.path.generic_string(), stamp)) continue;
                    std::string digest_error;
                    const std::string digest =
                        project::sha256(asset.path.generic_string(), digest_error);
                    if (digest.empty())
                        return error_response(500, "cannot read " +
                                                       std::string(asset.role));
                    std::string write_error;
                    if (!write_receipt(asset.path, digest, stamp, write_error))
                        return error_response(500, write_error);
                }
                log_line("models verified");
            }
            fs::create_directories(models, code);
            if (code) return error_response(500, "cannot create the models folder");
            if (open) {
                if (!platform::open_external(models.generic_string()))
                    return error_response(500, "cannot open the models folder");
            }
        }
        Value document = Value::object();
        document.set("folder", models.generic_string());
        document.set("assets", describe_assets(root));
        document.set("download", model_download_document());
        // Which host the downloader will actually ask: a mirror is the working default on this
        // network and `HF_ENDPOINT` overrides it, so the answer belongs where a failed download
        // is first looked for.
        document.set("hf_endpoint", Value(huggingface_endpoint()));
        return json_response(std::move(document));
    }
    if (path.rfind("/api/", 0) == 0) return error_response(404, "unknown endpoint");
    return serve_static(root, path);
}

std::string percent_encode(const std::string& text) {
    std::string out;
    char buffer[4];
    for (const unsigned char character : text) {
        if ((character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
            (character >= '0' && character <= '9') || character == '/' || character == '-' ||
            character == '_' || character == '.' || character == '~' || character == ':') {
            out.push_back(static_cast<char>(character));
        } else {
            std::snprintf(buffer, sizeof(buffer), "%%%02X", character);
            out += buffer;
        }
    }
    return out;
}

// One uploaded clip becomes one project: `projects/<slug>/input.mp4` plus the
// manifest the stages read.
bool project_slug(const std::string& raw, std::string& out) {
    if (raw.empty() || raw.size() > 64) return false;
    for (const char character : raw) {
        const bool allowed = (character >= 'a' && character <= 'z') ||
                             (character >= '0' && character <= '9') || character == '_' ||
                             character == '-';
        if (!allowed) return false;
    }
    out = raw;
    return true;
}

// Why a clip could not be imported: the English text every client can show, and
// the i18n key plus placeholders the page prefers over it.
struct ImportFailure {
    std::string message;
    std::string code;
    Value params = Value::object();
};

// A clip whose pixel format the Windows decoder cannot take is converted once,
// here, so every stage and the page's own preview stream the same file. The
// upload itself is kept beside it, because 10-bit to 8-bit is lossy and the
// original is the only copy of what the user handed over.
bool convert_clip(const fs::path& clip, const std::string& profile, ImportFailure& failure) {
    failure.code = "import.unsupportedClip";
    failure.params.set("profile", Value(profile));
    std::string ffmpeg;
    if (!transcode::locate(ffmpeg)) {
        failure.message +=
            "; re-encode it to 8-bit 4:2:0 H.264 and upload that, or install ffmpeg "
            "(or set MOCAP_FFMPEG) so the import can convert it";
        return false;
    }
    failure.code = "import.convertFailed";
    std::error_code code;
    const fs::path source = clip.parent_path() / "input-source.mp4";
    fs::rename(clip, source, code);
    if (code) {
        failure.message += "; cannot move the upload aside: " + code.message();
        failure.params.set("reason", Value("cannot move the upload aside: " + code.message()));
        return false;
    }
    std::string reason;
    if (!transcode::to_8bit_h264(ffmpeg, source.generic_string(), clip.generic_string(), reason)) {
        fs::remove(clip, code);
        fs::rename(source, clip, code);
        failure.message += "; " + reason;
        failure.params.set("reason", Value(reason));
        return false;
    }
    log_line("clip converted to 8-bit H.264 with " + ffmpeg + "; the upload is kept as " +
             source.filename().generic_string());
    return true;
}

Value create_project(const fs::path& root, const std::string& slug, const fs::path& clip,
                     const std::string& original, ImportFailure& failure) {
    (void)root;
    video::Reader reader;
    if (!reader.open(clip.generic_string(), failure.message)) {
        if (!reader.needs_reencode() ||
            !convert_clip(clip, reader.unplayable_profile(), failure))
            return Value();
        if (!reader.open(clip.generic_string(), failure.message)) return Value();
    }
    // The declared count is a container estimate and can be one frame long. Fix it here, where it
    // is first written, by counting what the decoder hands out — bounded, because the count is only
    // worth a second decode pass on a clip somebody is going to reconstruct anyway.
    int64_t frames = reader.frames();
    if (frames > 0 && frames <= 3000) {
        int64_t counted = 0;
        std::string count_error;
        if (reader.count_frames(counted, count_error) && counted > 0 && counted != frames) {
            log_line("clip frames: the container said " + std::to_string(frames) +
                     ", the decoder hands out " + std::to_string(counted));
            frames = counted;
        }
    }
    Value state = Value::object();
    state.set("version", Value(int64_t{1}));
    state.set("name", Value(original.empty() ? slug : original));
    state.set("frames", Value(frames));
    state.set("fps", Value(reader.fps()));
    state.set("width", Value(reader.width()));
    state.set("height", Value(reader.height()));
    Value pipeline = Value::object();
    pipeline.set("model", Value("flowhmr"));
    state.set("pipeline", std::move(pipeline));
    state.set("correction", Value::object());
    if (!project::atomic_json((clip.parent_path() / "project.json").generic_string(), state,
                              failure.message))
        return Value();
    return state;
}

// Streams the request body into `projects/<slug>/input.mp4` and answers with the
// new project. `head` is whatever of the body already arrived with the headers.
Response upload_clip(const fs::path& root, const std::string& target, SOCKET client,
                     const std::string& head, size_t content_length) {
    // A client that sent a body and is refused must still be able to read the
    // answer: closing with unread bytes on the socket turns the response into a
    // connection reset, so every early exit drains what is left first.
    const auto refuse = [&](int status, const char* message) {
        size_t left = content_length > head.size() ? content_length - head.size() : 0;
        char discard[64 * 1024];
        while (left > 0) {
            const int received = ::recv(client, discard,
                                        static_cast<int>((std::min)(left, sizeof(discard))), 0);
            if (received <= 0) break;
            left -= static_cast<size_t>(received);
        }
        return error_response(status, message);
    };
    if (content_length == 0) return refuse(400, "empty upload");
    if (content_length > kMaxUploadBytes) return refuse(413, "clip is too large");
    const size_t query = target.find("?name=");
    std::string slug;
    if (query == std::string::npos ||
        !project_slug(target.substr(query + 6, target.find('&', query) - query - 6), slug))
        return refuse(400, "name must be lowercase letters, digits, - or _");
    const size_t source_at = target.find("&source=");
    std::string original;
    if (source_at != std::string::npos) {
        original = target.substr(source_at + 8);
        if (const size_t ampersand = original.find('&'); ampersand != std::string::npos)
            original.resize(ampersand);
        // The browser percent-encodes the file name in the URL; the project keeps
        // the readable name.
        original = url_decode(original);
    }
    const fs::path folder = root / "projects" / slug;
    std::error_code code;
    if (fs::exists(folder, code)) return refuse(409, "that project already exists");
    fs::create_directories(folder, code);
    if (code) return refuse(500, "cannot create the project directory");
    const fs::path temporary = folder / "input.mp4.partial";
    std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
    if (!stream) return refuse(500, "cannot write the clip");
    size_t written = 0;
    if (!head.empty()) {
        const size_t take = (std::min)(head.size(), content_length);
        stream.write(head.data(), static_cast<std::streamsize>(take));
        written = take;
    }
    char buffer[256 * 1024];
    while (written < content_length && stream) {
        const int received = ::recv(client, buffer, sizeof(buffer), 0);
        if (received <= 0) break;
        const size_t take =
            (std::min)(static_cast<size_t>(received), content_length - written);
        stream.write(buffer, static_cast<std::streamsize>(take));
        written += take;
    }
    stream.close();
    if (written != content_length) {
        fs::remove(temporary, code);
        return error_response(400, "the upload was interrupted");
    }
    fs::rename(temporary, folder / "input.mp4", code);
    if (code) {
        fs::remove(temporary, code);
        return error_response(500, "cannot store the clip");
    }
    ImportFailure failure;
    if (create_project(root, slug, folder / "input.mp4", original, failure).is_null()) {
        // Nothing was written for this project, so the folder that was made for
        // it would only show up as an entry that cannot play or be reconstructed.
        fs::remove_all(folder, code);
        const std::string message =
            failure.message.empty() ? "the clip could not be read" : failure.message;
        if (failure.code.empty()) return error_response(422, message);
        return error_response(422, message, failure.code, failure.params);
    }
    return json_response(describe_project(root, folder), 201);
}

// Hands a file body to the socket in bounded chunks with one reused buffer, so
// neither the memory nor the read-ahead grows with the file. A write that fails
// means the client is gone, and the reads stop at that chunk instead of walking
// the rest of a 2 GB export.
void stream_body(SOCKET client, const Stream& stream) {
    constexpr size_t kChunk = 256 * 1024;
    std::vector<char> chunk(kChunk);
    long long left = stream.length;
    while (left > 0) {
        const size_t want = static_cast<size_t>(
            std::min<long long>(left, static_cast<long long>(kChunk)));
        const long long got = stream.file->read(chunk.data(), want);
        if (got <= 0) break;
        if (!write_all(client, chunk.data(), static_cast<size_t>(got))) break;
        left -= got;
    }
}

// A character file chosen in the page's file picker: a browser cannot hand the import stage a path
// on this machine, so the bytes are streamed into the library's `characters/.incoming/` and the
// import then runs on that path like any other source. Same shape as `upload_clip` — stream,
// never buffer, and drain the socket on every refusal so the page can read the answer.
Response upload_character(const fs::path& root, const std::string& target, SOCKET client,
                          const std::string& head, size_t content_length) {
    const auto refuse = [&](int status, const char* message) {
        size_t left = content_length > head.size() ? content_length - head.size() : 0;
        char discard[64 * 1024];
        while (left > 0) {
            const int received = ::recv(client, discard,
                                        static_cast<int>((std::min)(left, sizeof(discard))), 0);
            if (received <= 0) break;
            left -= static_cast<size_t>(received);
        }
        return error_response(status, message);
    };
    if (content_length == 0) return refuse(400, "empty upload");
    if (content_length > (512ull << 20)) return refuse(413, "the character file is too large");
    const std::string marker = "/characters?";
    const size_t at = target.find(marker);
    if (target.rfind("/api/characters", 0) != 0 || at == std::string::npos)
        return refuse(400, "not a character upload");
    const size_t query = target.find("name=");
    // `at` is the `/characters?` marker, so a `name=` before it belongs to some other query.
    if (query == std::string::npos || query < at) return refuse(400, "name is missing");
    const size_t begin = query + 5;
    const size_t end = target.find('&', begin);
    const std::string name = url_decode(target.substr(begin, end == std::string::npos
                                                             ? std::string::npos
                                                             : end - begin));
    // A bare file name only: one with a separator would write outside the project.
    const fs::path safe = fs::path(name).filename();
    if (safe.empty() || safe.generic_string() != name)
        return refuse(400, "the name must be a file name");
    std::string extension = safe.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    bool allowed = false;
    for (const char* candidate : {".fbx", ".pmx", ".vrm", ".glb", ".gltf", ".blend", ".zip"})
        allowed = allowed || extension == candidate;
    if (!allowed)
        return refuse(400, "choose an .fbx, .pmx, .vrm, .glb, .gltf, .blend or .zip file");
    const fs::path incoming = root / "characters" / ".incoming" / safe;
    std::error_code code;
    fs::create_directories(incoming.parent_path(), code);
    if (code) return refuse(500, "cannot create the upload folder");
    std::ofstream stream(incoming, std::ios::binary | std::ios::trunc);
    if (!stream) return refuse(500, "cannot write the upload");
    size_t written = 0;
    if (!head.empty()) {
        const size_t take = (std::min)(head.size(), content_length);
        stream.write(head.data(), static_cast<std::streamsize>(take));
        written = take;
    }
    char chunk[64 * 1024];
    while (written < content_length) {
        const int received = ::recv(
            client, chunk,
            static_cast<int>((std::min)(content_length - written, sizeof(chunk))), 0);
        if (received <= 0) break;
        stream.write(chunk, received);
        written += static_cast<size_t>(received);
    }
    stream.close();
    if (written != content_length) {
        fs::remove(incoming, code);
        return error_response(400, "the upload was cut short");
    }
    // The name and the size, never the path: where the file landed is the server's business,
    // and the import is asked for by name.
    Value answer = Value::object();
    answer.set("name", Value(safe.generic_string()));
    answer.set("bytes", Value(static_cast<int64_t>(written)));
    return json_response(std::move(answer));
}

void handle_client(SOCKET client, const fs::path& root) {
    std::string request;
    char buffer[8192];
    while (request.size() < kMaxRequestBytes) {
        const int received = ::recv(client, buffer, sizeof(buffer), 0);
        if (received <= 0) break;
        request.append(buffer, static_cast<size_t>(received));
        if (request.find("\r\n\r\n") != std::string::npos) break;
    }
    std::string method = "GET";
    std::string target = "/";
    {
        std::istringstream line(request);
        std::string version;
        line >> method >> target >> version;
    }
    std::string body;
    Response response;
    {
        const size_t split = request.find("\r\n\r\n");
        const size_t content_length = [&request, split]() -> size_t {
            std::string lower = request.substr(0, split == std::string::npos ? request.size() : split);
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
            const size_t at = lower.find("content-length:");
            if (at == std::string::npos) return 0;
            return static_cast<size_t>(std::atoll(lower.c_str() + at + 15));
        }();
        if (method == "POST" && (target == "/api/projects" ||
                                 target.rfind("/api/projects?", 0) == 0)) {
            // A clip is streamed straight to disk, never buffered in memory.
            const std::string head =
                split == std::string::npos ? std::string() : request.substr(split + 4);
            response = upload_clip(root, target, client, head, content_length);
        } else if (method == "POST" && target.rfind("/api/characters?", 0) == 0) {
            // `POST /api/characters?name=<file>` is the page's file picker: the
            // bytes stream to the library's `characters/.incoming/` and the JSON
            // import then names that path.
            const std::string head =
                split == std::string::npos ? std::string() : request.substr(split + 4);
            response = upload_character(root, target, client, head, content_length);
        } else {
            if (split != std::string::npos) {
                body = request.substr(split + 4);
                while (body.size() < content_length && request.size() < kMaxRequestBytes) {
                    const int received = ::recv(client, buffer, sizeof(buffer), 0);
                    if (received <= 0) break;
                    body.append(buffer, static_cast<size_t>(received));
                }
                if (body.size() > content_length) body.resize(content_length);
            }
            // Media playback seeks, so the clip route has to honour byte ranges;
            // the validators let a second visit skip a file it already holds.
            const Conditionals asked = [&request, split]() {
                const std::string head =
                    request.substr(0, split == std::string::npos ? request.size() : split);
                std::string lower = head;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                               [](unsigned char character) {
                                   return static_cast<char>(std::tolower(character));
                               });
                const auto value = [&head, &lower](const std::string& name) -> std::string {
                    const size_t at = lower.find("\r\n" + name + ":");
                    if (at == std::string::npos) return {};
                    const size_t start = at + 2 + name.size() + 1;
                    const size_t stop = lower.find("\r\n", start);
                    const std::string text =
                        head.substr(start, (stop == std::string::npos ? head.size() : stop) - start);
                    const size_t first = text.find_first_not_of(" \t");
                    if (first == std::string::npos) return {};
                    const size_t last = text.find_last_not_of(" \t");
                    return text.substr(first, last - first + 1);
                };
                return Conditionals{value("range"), value("if-none-match"), value("if-range")};
            }();
            response = route(root, method, target, body, asked);
        }
    }
    // A request the page makes and swallows leaves no trace: the page's own `catch` hides it and
    // nothing else writes it down. Four-hundreds are recorded here, which is how a resource that
    // quietly stopped answering becomes visible.
    if (response.status >= 400)
        log_line(method + " " + target + " -> " + std::to_string(response.status));
    std::ostringstream head;
    head << "HTTP/1.1 " << response.status << " " << status_text(response.status) << "\r\n"
         << "Content-Type: " << response.content_type << "\r\n"
         << "Content-Length: " << response.content_length() << "\r\n"
         << "Connection: close\r\n";
    for (const auto& header : response.headers)
        head << header.first << ": " << header.second << "\r\n";
    head << "\r\n";
    const std::string head_text = head.str();
    if (write_all(client, head_text.data(), head_text.size()) && method != "HEAD") {
        if (response.stream != nullptr) stream_body(client, *response.stream);
        else if (!response.body.empty())
            write_all(client, response.body.data(), response.body.size());
    }
    // A body that was only a transport for a temporary file goes now, after the
    // send, whether it finished or the client left in the middle.
    if (response.stream != nullptr && response.stream->remove_after) {
        std::error_code ignored;
        fs::remove(response.stream->path, ignored);
    }
    ::shutdown(client, SD_SEND);
    ::closesocket(client);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--port" && index + 1 < argc) {
            options.port = std::stoi(argv[++index]);
            options.port_given = true;
        }
        else if (argument == "--root" && index + 1 < argc)
            options.root = argv[++index];
        else if (argument == "--open") {
            options.open_browser = true;
            options.open_given = true;
        }
        else if (argument == "--correction-args" && index + 1 < argc)
            ++index;  // developer switch, handled in main
        else if (argument == "--export-args" && index + 1 < argc)
            ++index;  // developer switch, handled in main
        else if (argument == "--flowhmr-args" && index + 1 < argc)
            ++index;  // developer switch, handled in main
        else if (argument == "--tools" && index + 1 < argc)
            options.tools = argv[++index];
        else if (argument == "--help") {
            std::printf("usage: mocap_server [--port %d] [--open] [--root <app root>]\n",
                        kDefaultPort);
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown option %s\n", argument.c_str());
            std::exit(2);
        }
    }
    return options;
}

}  // namespace

// A closed console or a hard kill otherwise leaves the inference services
// running; they hold several GB of VRAM, and the next start then fails to load
// its models. Joining a kill-on-close job makes every descendant die with this
// process, however it goes away. The handle is deliberately never closed:
// closing it is itself the signal that kills the job.
void inherit_lifetime() {
#ifdef _WIN32
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job == nullptr) return;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits,
                                 sizeof(limits)) ||
        !AssignProcessToJobObject(job, GetCurrentProcess())) {
        CloseHandle(job);
        return;
    }
    static HANDLE held = job;
    (void)held;
#endif
    // On Linux every child leads its own process group and dies with its parent
    // (PR_SET_PDEATHSIG), so there is nothing to join here.
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    // Before anything can write to a socket: a client that hangs up mid-response
    // must fail that one request, not end the process.
    platform::ignore_broken_pipe();
    inherit_lifetime();
    const Options options = parse_options(argc, argv);
    const fs::path root = discover_root(options.root);
    // The installation's own settings come from one file; keys the outside world
    // already set keep their value, so a service manager can override any of them.
    std::string env_error;
    const std::string env_path = dotenv::load(root.generic_string(), env_error);
    g_tools = options.tools.empty() ? services::engine_dir(root.generic_string()) + "/"
                                    : options.tools;
    // Developer switch: print what the correction stage would be given.
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], "--correction-args") == 0) {
            const fs::path project(argv[index + 1]);
            std::string error;
            const std::vector<std::string> arguments = correction_arguments(
                root, project, (project / "flow_prediction.npz").generic_string(),
                (project / "corrected_initial.npz").generic_string(), error);
            if (arguments.empty()) {
                std::printf("error=%s\n", error.c_str());
                return 1;
            }
            for (size_t position = 0; position < arguments.size(); ++position)
                std::printf("%s%s", position ? " " : "", arguments[position].c_str());
            std::printf("\n");
            return 0;
        }
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], "--export-args") == 0) {
            const fs::path project(argv[index + 1]);
            std::string error;
            const std::vector<std::string> arguments = export_arguments(
                root, project, (project / "corrected_initial.npz").generic_string(),
                (project / "motion.bvh").generic_string(), error);
            if (arguments.empty()) {
                std::printf("error=%s\n", error.c_str());
                return 1;
            }
            for (size_t position = 0; position < arguments.size(); ++position)
                std::printf("%s%s", position ? " " : "", arguments[position].c_str());
            std::printf("\n");
            return 0;
        }
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], "--flowhmr-args") == 0) {
            const fs::path project(argv[index + 1]);
            std::printf("--project %s --root %s --gpu --person %d\n",
                        project.generic_string().c_str(), root.generic_string().c_str(),
                        active_person(project));
            return 0;
        }

#ifdef _WIN32
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0) {
        std::fprintf(stderr, "error: cannot start Winsock\n");
        return 1;
    }
#endif
    // Everything the process does goes to the console and to this run's own file.
    const std::string log_path = log_open(root);
    log_line(std::string("RGB MoCap ") + kVersion);
    log_line("root=" + root.generic_string());
    log_line("tools=" + g_tools);
    log_line(log_path.empty() ? "log: the log folder is not writable"
                              : "log=" + log_path);
    if (!env_error.empty())
        log_line("env: " + env_error);
    else if (!env_path.empty())
        log_line("env=" + env_path);
    // Per-project characters move into the shared library before anything can
    // request one; idempotent, and failures are logged and retried next start.
    share_library(root);
    // The API has no authentication, so where it listens is a deployment decision and
    // anything outside loopback has to be allowed explicitly.
    std::string listen_address = dotenv::text("MOCAP_LISTEN", "127.0.0.1");
    if (listen_address == "localhost") listen_address = "127.0.0.1";
    if (listen_address == "*") listen_address = "0.0.0.0";
    in_addr bound{};
    if (::inet_pton(AF_INET, listen_address.c_str(), &bound) != 1) {
        const std::string message = "MOCAP_LISTEN must be an IPv4 address, got \"" +
                                    listen_address + "\"";
        std::fprintf(stderr, "error: %s\n", message.c_str());
        log_line("error: " + message);
        return 1;
    }
    // The address is the operator's decision and it is enough on its own; the API
    // has no authentication, so leaving loopback is worth saying out loud once.
    const bool loopback = dotenv::is_loopback(listen_address);
    if (!loopback)
        log_line("warning: listening on " + listen_address +
                 " without authentication; keep it on a network you trust, or put a "
                 "proxy in front of it");
    const int port = options.port_given
                         ? options.port
                         : static_cast<int>(dotenv::number("MOCAP_PORT", options.port));
    const bool open_browser =
        options.open_given ? options.open_browser : dotenv::flag("MOCAP_OPEN_BROWSER", false);
    const SOCKET listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listener == INVALID_SOCKET) {
        std::fprintf(stderr, "error: cannot create socket\n");
        return 1;
    }
#ifdef _WIN32
    BOOL exclusive = TRUE;
    ::setsockopt(listener, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                 reinterpret_cast<const char*>(&exclusive), sizeof(exclusive));
#else
    // On Linux SO_REUSEADDR only lets a restart take a socket still in TIME_WAIT;
    // it does not let two live listeners share the port.
    int reuse = 1;
    ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR,
                 reinterpret_cast<const char*>(&reuse), sizeof(reuse));
#endif
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<unsigned short>(port));
    address.sin_addr = bound;
    if (::bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        std::fprintf(stderr, "error: cannot listen on %s:%d\n", listen_address.c_str(), port);
        ::closesocket(listener);
        return 1;
    }
    if (::listen(listener, 16) != 0) {
        std::fprintf(stderr, "error: cannot listen\n");
        ::closesocket(listener);
        return 1;
    }
    // Port 0 asks the OS for a free one, which is what running two windows at once
    // needs; the socket is the only place the chosen number exists.
    int bound_port = port;
    {
        sockaddr_in actual{};
        socket_length length = sizeof(actual);
        if (::getsockname(listener, reinterpret_cast<sockaddr*>(&actual), &length) == 0)
            bound_port = ntohs(actual.sin_port);
    }
    // A wildcard bind has no address of its own, so print the one a browser can use.
    const std::string shown = listen_address == "0.0.0.0" ? "127.0.0.1" : listen_address;
    const std::string url = "http://" + shown + ":" + std::to_string(bound_port) + "/";
    g_listen_port.store(bound_port);
    g_listen_address.store(bound.s_addr);
    std::printf("MOCAP_SERVER_URL=%s\n", url.c_str());
    std::fflush(stdout);
    log_line("listen=" + listen_address + ":" + std::to_string(bound_port) +
             (loopback ? " (loopback)" : " (network)"));
    if (listen_address == "0.0.0.0") {
        std::string reachable;
        for (const std::string& address : local_addresses())
            reachable += (reachable.empty() ? "" : ", ") + address + ":" +
                         std::to_string(bound_port);
        if (!reachable.empty()) log_line("reachable at " + reachable);
    }
    log_line("MOCAP_SERVER_URL=" + url);
    log_line("ready; close this window or press Ctrl+C to stop");
    if (open_browser) platform::open_external(url);
    // The job queue has one consumer for the whole session.
    std::thread(job_worker).detach();

    while (true) {
        sockaddr_in client_address{};
        socket_length length = sizeof(client_address);
        const SOCKET client = ::accept(listener, reinterpret_cast<sockaddr*>(&client_address),
                                       &length);
        if (g_shutdown.load()) {
            if (client != INVALID_SOCKET) ::closesocket(client);
            break;
        }
        if (client == INVALID_SOCKET) continue;
        // One bad request answers with an error or nothing at all; it never takes
        // the server down with it.
        std::thread([client, root]() {
            try {
                handle_client(client, root);
            } catch (const std::exception& failure) {
                log_line(std::string("request failed: ") + failure.what());
            } catch (...) {
                log_line("request failed");
            }
        }).detach();
    }
    log_line("stopped");
    // The answer to the request that asked for this is still on its way out.
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    ::closesocket(listener);
    // Leave without unwinding: the job worker is parked in `g_queue_signal`'s wait, and glibc's
    // pthread_cond_destroy blocks until that waiter is gone, so returning from main deadlocks the
    // process here (Windows' equivalent destroy is a no-op, which is why this only showed there).
    // A server asked to stop should stop now; every log line is flushed as it is written, and the
    // OS reclaims the rest.
    std::fflush(nullptr);
    std::_Exit(0);
}
