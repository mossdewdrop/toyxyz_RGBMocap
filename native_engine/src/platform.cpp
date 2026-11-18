#include "platform.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <system_error>
#include <unordered_map>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#else
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace platform {
namespace {

namespace fs = std::filesystem;

#ifdef _WIN32

std::string narrow(const std::wstring& text) {
    if (text.empty()) return {};
    const int size =
        WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (size <= 1) return {};
    std::string out(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, out.data(), size, nullptr, nullptr);
    out.resize(static_cast<size_t>(size - 1));
    return out;
}

std::wstring widen(const std::string& text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
    if (size <= 1) return {};
    std::wstring out(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, out.data(), size);
    out.resize(static_cast<size_t>(size - 1));
    return out;
}

// A private environment block so the child gets our PATH without us changing ours.
std::vector<wchar_t> build_environment(const std::string& path_value) {
    std::vector<std::wstring> entries;
    if (LPWCH block = GetEnvironmentStringsW()) {
        for (const wchar_t* item = block; *item; item += std::wcslen(item) + 1) {
            std::wstring line(item);
            if (line.rfind(L"PATH=", 0) == 0) continue;
            entries.push_back(std::move(line));
        }
        FreeEnvironmentStringsW(block);
    }
    entries.push_back(L"PATH=" + widen(path_value));
    std::vector<wchar_t> out;
    for (const std::wstring& entry : entries) {
        out.insert(out.end(), entry.begin(), entry.end());
        out.push_back(L'\0');
    }
    out.push_back(L'\0');
    return out;
}

std::wstring command_line(const std::string& executable,
                          const std::vector<std::string>& arguments) {
    const auto quoted = [](const std::string& text) {
        std::wstring out = L"\"";
        // Windows tools take either separator for a path, so paths are handed over
        // in the form the rest of the tree uses. A URL is not a path: rewriting its
        // slashes makes `curl` reject it with "found a backslash where a forward
        // slash was expected".
        const bool url = text.find("://") != std::string::npos;
        int backslashes = 0;
        for (const wchar_t character : widen(text)) {
            const wchar_t value = (character == L'/' && !url) ? L'\\' : character;
            if (value == L'\\') {
                ++backslashes;
                out += value;
                continue;
            }
            if (value == L'"') {
                out.append(static_cast<size_t>(backslashes), L'\\');
                out += L'\\';
            }
            backslashes = 0;
            out += value;
        }
        out.append(static_cast<size_t>(backslashes), L'\\');
        out += L'"';
        return out;
    };
    std::wstring line = quoted(executable);
    for (const std::string& argument : arguments) line += L" " + quoted(argument);
    return line;
}

bool write_all(HANDLE handle, const void* data, size_t size) {
    const char* bytes = static_cast<const char*>(data);
    while (size) {
        DWORD written = 0;
        if (!WriteFile(handle, bytes, static_cast<DWORD>(size), &written, nullptr) || !written)
            return false;
        bytes += written;
        size -= written;
    }
    return true;
}

bool read_all(HANDLE handle, void* data, size_t size) {
    char* bytes = static_cast<char*>(data);
    while (size) {
        DWORD read = 0;
        if (!ReadFile(handle, bytes, static_cast<DWORD>(size), &read, nullptr) || !read)
            return false;
        bytes += read;
        size -= read;
    }
    return true;
}

HANDLE open_log(const std::string& path, bool append) {
    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    // A stage that was just cancelled may still be closing its handle, so the
    // open is shared and retried instead of failing the next stage.
    HANDLE handle = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 20; ++attempt) {
        handle = CreateFileW(widen(path).c_str(), GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &security,
                             append ? OPEN_ALWAYS : CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                             nullptr);
        if (handle != INVALID_HANDLE_VALUE) break;
        Sleep(150);
    }
    if (handle != INVALID_HANDLE_VALUE && append) SetFilePointer(handle, 0, nullptr, FILE_END);
    return handle;
}

#else  // POSIX

std::vector<char*> to_argv(const std::string& executable,
                           const std::vector<std::string>& arguments) {
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(executable.c_str()));
    for (const std::string& argument : arguments)
        argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);
    return argv;
}

// The child's environment: ours, with the library path replaced rather than
// extended, exactly like the Windows PATH block.
std::vector<std::string> build_environment(const std::string& library_path) {
    std::vector<std::string> entries;
    for (char** item = environ; item != nullptr && *item != nullptr; ++item) {
        const std::string line(*item);
        if (!library_path.empty() && line.rfind("LD_LIBRARY_PATH=", 0) == 0) continue;
        entries.push_back(line);
    }
    if (!library_path.empty()) entries.push_back("LD_LIBRARY_PATH=" + library_path);
    return entries;
}

int open_log(const std::string& path, bool append) {
    if (path.empty()) return ::open("/dev/null", O_WRONLY);
    const int flags = O_WRONLY | O_CREAT | O_CLOEXEC | (append ? O_APPEND : O_TRUNC);
    return ::open(path.c_str(), flags, 0644);
}

struct Reaped {
    std::mutex guard;
    std::unordered_map<long long, int> status;
};

Reaped& reaped() {
    static Reaped table;
    return table;
}

// The executable as exec wants it: a bare name is resolved on PATH.
std::string resolve(const std::string& executable) {
    if (executable.find('/') != std::string::npos) return executable;
    const std::string found = find_on_path(executable);
    return found.empty() ? executable : found;
}

// Starts one child. `stdin_fd` and `stdout_fd` are the parent's ends when the
// caller asked for pipes; `log_path` takes stderr (or both streams).
bool start(const std::string& executable, const std::vector<std::string>& arguments,
           const std::string& log_path, const std::string& library_path, bool pipe_stdin,
           bool pipe_stdout, bool append, Pipe& child, std::string& error) {
    int stdin_pipe[2] = {-1, -1};
    int stdout_pipe[2] = {-1, -1};
    if (pipe_stdin && pipe2(stdin_pipe, O_CLOEXEC) != 0) {
        error = "cannot create pipes";
        return false;
    }
    if (pipe_stdout && pipe2(stdout_pipe, O_CLOEXEC) != 0) {
        if (pipe_stdin) {
            ::close(stdin_pipe[0]);
            ::close(stdin_pipe[1]);
        }
        error = "cannot create pipes";
        return false;
    }
    // A frame is several megabytes, and the default 64 KiB pipe turns one write
    // into a hundred blocking round trips. Best effort: the kernel caps this at
    // /proc/sys/fs/pipe-max-size, and a refusal just leaves the default.
    for (int fd : {stdin_pipe[1], stdout_pipe[0]})
        if (fd >= 0) (void)!fcntl(fd, F_SETPIPE_SZ, 1 << 20);
    const int log_fd = open_log(log_path, append);
    if (log_fd < 0) {
        if (pipe_stdin) {
            ::close(stdin_pipe[0]);
            ::close(stdin_pipe[1]);
        }
        if (pipe_stdout) {
            ::close(stdout_pipe[0]);
            ::close(stdout_pipe[1]);
        }
        error = "cannot open the log";
        return false;
    }

    const std::string path = resolve(executable);
    std::vector<char*> argv = to_argv(path, arguments);
    std::vector<std::string> environment = build_environment(library_path);
    std::vector<char*> envp;
    envp.reserve(environment.size() + 1);
    for (std::string& entry : environment) envp.push_back(entry.data());
    envp.push_back(nullptr);

    const pid_t pid = fork();
    if (pid < 0) {
        error = "cannot fork";
        ::close(log_fd);
        if (pipe_stdin) {
            ::close(stdin_pipe[0]);
            ::close(stdin_pipe[1]);
        }
        if (pipe_stdout) {
            ::close(stdout_pipe[0]);
            ::close(stdout_pipe[1]);
        }
        return false;
    }
    if (pid == 0) {
        // Its own process group, so a stopped stage takes its services with it.
        setpgid(0, 0);
        // A stage that is killed outright must not leave its services behind.
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (pipe_stdin) {
            dup2(stdin_pipe[0], STDIN_FILENO);
            ::close(stdin_pipe[0]);
            ::close(stdin_pipe[1]);
        } else {
            const int null_fd = ::open("/dev/null", O_RDONLY);
            if (null_fd >= 0) {
                dup2(null_fd, STDIN_FILENO);
                ::close(null_fd);
            }
        }
        if (pipe_stdout) {
            dup2(stdout_pipe[1], STDOUT_FILENO);
            ::close(stdout_pipe[0]);
            ::close(stdout_pipe[1]);
        }
        // A child whose output is streamed has no log file: its stderr joins the
        // same pipe, the way the Windows version does.
        if (pipe_stdout && log_path.empty()) {
            dup2(STDOUT_FILENO, STDERR_FILENO);
        } else {
            dup2(log_fd, STDERR_FILENO);
            if (!pipe_stdout) dup2(log_fd, STDOUT_FILENO);
        }
        ::close(log_fd);
        execve(argv[0], argv.data(), envp.data());
        // Nothing left to report with; the exit code says the exec failed.
        _exit(127);
    }
    setpgid(pid, pid);  // also from the parent, whichever runs first
    ::close(log_fd);
    child.process = reinterpret_cast<void*>(static_cast<long long>(pid));
    if (pipe_stdin) {
        ::close(stdin_pipe[0]);
        child.to_child = reinterpret_cast<void*>(static_cast<long long>(stdin_pipe[1]));
    }
    if (pipe_stdout) {
        ::close(stdout_pipe[1]);
        child.from_child = reinterpret_cast<void*>(static_cast<long long>(stdout_pipe[0]));
    }
    return true;
}

long long as_pid(Handle handle) { return static_cast<long long>(reinterpret_cast<intptr_t>(handle)); }

#endif

}  // namespace

std::string self_dir() {
#ifdef _WIN32
    wchar_t buffer[MAX_PATH] = {0};
    if (GetModuleFileNameW(nullptr, buffer, MAX_PATH))
        return fs::path(buffer).parent_path().generic_string();
    return fs::current_path().generic_string();
#else
    char buffer[4096] = {0};
    const ssize_t size = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    if (size > 0) return fs::path(std::string(buffer, static_cast<size_t>(size))).parent_path().generic_string();
    return fs::current_path().generic_string();
#endif
}

std::string exe(const std::string& base) {
#ifdef _WIN32
    return base + ".exe";
#else
    return base;
#endif
}

std::string temp_dir() {
#ifdef _WIN32
    char buffer[MAX_PATH] = {0};
    if (GetTempPathA(MAX_PATH, buffer) == 0) return ".";
    return std::string(buffer);
#else
    const char* directory = std::getenv("TMPDIR");
    if (directory != nullptr && *directory != '\0') return std::string(directory);
    return "/tmp";
#endif
}

bool set_env(const std::string& key, const std::string& value) {
#ifdef _WIN32
    return SetEnvironmentVariableW(widen(key).c_str(), widen(value).c_str()) != 0;
#else
    return ::setenv(key.c_str(), value.c_str(), 1) == 0;
#endif
}

void unset_env(const std::string& key) {
#ifdef _WIN32
    SetEnvironmentVariableW(widen(key).c_str(), nullptr);
#else
    ::unsetenv(key.c_str());
#endif
}

std::string env(const std::string& key) {
#ifdef _WIN32
    char buffer[32768] = {0};
    const DWORD size = GetEnvironmentVariableA(key.c_str(), buffer, sizeof(buffer));
    if (size == 0 || size >= sizeof(buffer)) return {};
    return std::string(buffer, size);
#else
    const char* value = std::getenv(key.c_str());
    return value == nullptr ? std::string() : std::string(value);
#endif
}

std::string find_on_path(const std::string& name) {
    std::error_code code;
#ifdef _WIN32
    const std::wstring wanted = widen(exe(name));
    wchar_t found[32768];
    const DWORD size = SearchPathW(nullptr, wanted.c_str(), nullptr, 32768, found, nullptr);
    if (size > 0 && size < 32768) return narrow(std::wstring(found, size));
    return {};
#else
    const std::string value = env("PATH");
    size_t start = 0;
    while (start <= value.size()) {
        const size_t end = value.find(':', start);
        const std::string folder =
            value.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!folder.empty()) {
            const fs::path candidate = fs::path(folder) / name;
            if (fs::is_regular_file(candidate, code)) return candidate.generic_string();
        }
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return {};
#endif
}

#ifdef _WIN32
std::wstring ort_path(const std::string& path) { return widen(path); }
#else
std::string ort_path(const std::string& path) { return path; }
#endif

namespace {

// The CUDA driver is there whenever the GPU execution provider works, but it is
// not a build dependency: the two copies are looked up once, on first use.
struct DriverCopies {
    using ToDevice = int (*)(unsigned long long device, const void* host, size_t bytes);
    using FromDevice = int (*)(void* host, unsigned long long device, size_t bytes);

    ToDevice to_device = nullptr;
    FromDevice from_device = nullptr;
};

const DriverCopies& driver_copies() {
    static const DriverCopies copies = [] {
        DriverCopies made;
#ifdef _WIN32
        const HMODULE library = LoadLibraryA("nvcuda.dll");
        if (library == nullptr) return made;
        made.to_device = reinterpret_cast<DriverCopies::ToDevice>(
            GetProcAddress(library, "cuMemcpyHtoD_v2"));
        made.from_device = reinterpret_cast<DriverCopies::FromDevice>(
            GetProcAddress(library, "cuMemcpyDtoH_v2"));
#else
        void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (library == nullptr) library = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
        if (library == nullptr) return made;
        made.to_device =
            reinterpret_cast<DriverCopies::ToDevice>(dlsym(library, "cuMemcpyHtoD_v2"));
        made.from_device =
            reinterpret_cast<DriverCopies::FromDevice>(dlsym(library, "cuMemcpyDtoH_v2"));
#endif
        return made;
    }();
    return copies;
}

}  // namespace

bool device_copy_to(void* device, const void* host, size_t bytes) {
    const DriverCopies& copies = driver_copies();
    if (copies.to_device == nullptr) return false;
    return copies.to_device(reinterpret_cast<unsigned long long>(device), host, bytes) == 0;
}

bool device_copy_from(void* host, const void* device, size_t bytes) {
    const DriverCopies& copies = driver_copies();
    if (copies.from_device == nullptr) return false;
    return copies.from_device(host, reinterpret_cast<unsigned long long>(device), bytes) == 0;
}

bool open_external(const std::string& target) {
#ifdef _WIN32
    const auto launched = reinterpret_cast<intptr_t>(ShellExecuteW(
        nullptr, L"open", widen(target).c_str(), nullptr, nullptr, SW_SHOWNORMAL));
    return launched > 32;
#else
    // No desktop is guaranteed on a server; a failure here is not an error the
    // caller has to act on.
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        setpgid(0, 0);
        const int null_fd = ::open("/dev/null", O_RDWR);
        if (null_fd >= 0) {
            dup2(null_fd, STDIN_FILENO);
            dup2(null_fd, STDOUT_FILENO);
            dup2(null_fd, STDERR_FILENO);
            ::close(null_fd);
        }
        execlp("xdg-open", "xdg-open", target.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    return true;
#endif
}

void binary_stdio() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

void ignore_broken_pipe() {
#ifndef _WIN32
    // A browser that abandons a clip request while the response is still being
    // written is ordinary traffic; without this the whole server dies there.
    signal(SIGPIPE, SIG_IGN);
#endif
}

bool spawn_piped(const std::string& executable, const std::vector<std::string>& arguments,
                 const std::string& log_path, const std::string& library_path, Pipe& child,
                 std::string& error) {
    // Writing into a child that has already exited is an error to report, not a
    // reason for the parent to die.
    ignore_broken_pipe();
#ifdef _WIN32
    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE child_stdin_read = nullptr, parent_write = nullptr;
    HANDLE child_stdout_write = nullptr, parent_read = nullptr;
    if (!CreatePipe(&child_stdin_read, &parent_write, &security, 0) ||
        !CreatePipe(&parent_read, &child_stdout_write, &security, 0)) {
        error = "cannot create pipes";
        return false;
    }
    SetHandleInformation(parent_write, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(parent_read, HANDLE_FLAG_INHERIT, 0);

    HANDLE log_handle = INVALID_HANDLE_VALUE;
    if (!log_path.empty()) {
        log_handle = CreateFileW(widen(log_path).c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                                 &security, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }

    std::wstring command = command_line(executable, arguments);
    std::vector<wchar_t> environment_block = build_environment(library_path);

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = child_stdin_read;
    startup.hStdOutput = child_stdout_write;
    startup.hStdError = log_handle == INVALID_HANDLE_VALUE ? child_stdout_write : log_handle;
    PROCESS_INFORMATION information{};
    // The block is UTF-16, so CreateProcess needs to be told that explicitly.
    const BOOL created = CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
                                        environment_block.data(), nullptr, &startup,
                                        &information);
    CloseHandle(child_stdin_read);
    CloseHandle(child_stdout_write);
    if (log_handle != INVALID_HANDLE_VALUE) CloseHandle(log_handle);
    if (!created) {
        const DWORD code = GetLastError();
        CloseHandle(parent_write);
        CloseHandle(parent_read);
        error = "cannot start " + fs::path(executable).filename().string() + " (Win32 " +
                std::to_string(code) + ")";
        return false;
    }
    CloseHandle(information.hThread);
    child.process = information.hProcess;
    child.to_child = parent_write;
    child.from_child = parent_read;
    return true;
#else
    return start(executable, arguments, log_path, library_path, true, true, false, child, error);
#endif
}

bool spawn_logged(const std::string& executable, const std::vector<std::string>& arguments,
                  const std::string& log_path, bool append, const std::string& library_path,
                  Handle& child, std::string& error) {
#ifdef _WIN32
    HANDLE handle = open_log(log_path, append);
    if (handle == INVALID_HANDLE_VALUE) {
        error = "cannot open the job log";
        return false;
    }
    std::wstring command = command_line(executable, arguments);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = nullptr;
    startup.hStdOutput = handle;
    startup.hStdError = handle;
    PROCESS_INFORMATION information{};
    const BOOL created = CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW, nullptr, nullptr, &startup, &information);
    CloseHandle(handle);
    if (!created) {
        error = "cannot start " + fs::path(executable).filename().string() + " (Win32 " +
                std::to_string(GetLastError()) + ")";
        return false;
    }
    CloseHandle(information.hThread);
    child = information.hProcess;
    return true;
#else
    Pipe pipe;
    if (!start(executable, arguments, log_path, library_path, false, false, append, pipe, error))
        return false;
    child = pipe.process;
    return true;
#endif
}

bool run_capture(const std::string& executable, const std::vector<std::string>& arguments,
                 const std::string& log_path, std::string& output, int& status,
                 std::string& error) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES attributes{};
    attributes.nLength = sizeof(attributes);
    attributes.bInheritHandle = TRUE;
    HANDLE reading = nullptr;
    HANDLE writing = nullptr;
    if (!CreatePipe(&reading, &writing, &attributes, 0)) {
        error = "cannot create the process pipe";
        return false;
    }
    SetHandleInformation(reading, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    startup.wShowWindow = SW_HIDE;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = writing;
    startup.hStdError = writing;
    PROCESS_INFORMATION process{};
    std::wstring line = command_line(executable, arguments);
    const BOOL started = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process);
    if (!started) {
        error = "cannot start the process (" + std::to_string(GetLastError()) + ")";
        CloseHandle(reading);
        CloseHandle(writing);
        return false;
    }
    CloseHandle(writing);
    std::ofstream log;
    if (!log_path.empty()) log.open(log_path, std::ios::binary | std::ios::trunc);

    // Draining before the wait keeps a chatty child from blocking on a full pipe.
    char buffer[4096];
    DWORD got = 0;
    while (ReadFile(reading, buffer, sizeof(buffer), &got, nullptr) && got > 0) {
        output.append(buffer, got);
        if (log) log.write(buffer, got);
        if (output.size() > 8192) output.erase(0, output.size() - 8192);
    }
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hProcess);
    CloseHandle(process.hThread);
    CloseHandle(reading);
    status = static_cast<int>(code);
    return true;
#else
    Pipe pipe;
    if (!start(executable, arguments, "", "", false, true, false, pipe, error)) return false;
    std::ofstream log;
    if (!log_path.empty()) log.open(log_path, std::ios::binary | std::ios::trunc);
    char buffer[4096];
    for (;;) {
        const ssize_t got = ::read(static_cast<int>(reinterpret_cast<intptr_t>(pipe.from_child)),
                                   buffer, sizeof(buffer));
        if (got <= 0) break;
        output.append(buffer, static_cast<size_t>(got));
        if (log) log.write(buffer, got);
        if (output.size() > 8192) output.erase(0, output.size() - 8192);
    }
    close_pipe(pipe);
    if (!wait(pipe.process, -1)) {
        error = "the process could not be watched";
        return false;
    }
    status = exit_code(pipe.process);
    close_handle(pipe.process);
    return true;
#endif
}

bool write(Pipe& child, const void* data, size_t size) {
#ifdef _WIN32
    if (child.to_child == nullptr) return false;
    return write_all(static_cast<HANDLE>(child.to_child), data, size);
#else
    if (child.to_child == nullptr) return false;
    const int fd = static_cast<int>(reinterpret_cast<intptr_t>(child.to_child));
    const char* bytes = static_cast<const char*>(data);
    while (size) {
        const ssize_t written = ::write(fd, bytes, size);
        if (written <= 0) return false;
        bytes += written;
        size -= static_cast<size_t>(written);
    }
    return true;
#endif
}

bool read(Pipe& child, void* data, size_t size) {
#ifdef _WIN32
    if (child.from_child == nullptr) return false;
    return read_all(static_cast<HANDLE>(child.from_child), data, size);
#else
    if (child.from_child == nullptr) return false;
    const int fd = static_cast<int>(reinterpret_cast<intptr_t>(child.from_child));
    char* bytes = static_cast<char*>(data);
    while (size) {
        const ssize_t got = ::read(fd, bytes, size);
        if (got <= 0) return false;
        bytes += got;
        size -= static_cast<size_t>(got);
    }
    return true;
#endif
}

int read_some(Pipe& child, void* data, size_t size) {
    if (child.from_child == nullptr) return -1;
#ifdef _WIN32
    DWORD got = 0;
    if (!ReadFile(static_cast<HANDLE>(child.from_child), data, static_cast<DWORD>(size), &got,
                  nullptr))
        return -1;
    return static_cast<int>(got);
#else
    const int fd = static_cast<int>(reinterpret_cast<intptr_t>(child.from_child));
    const ssize_t got = ::read(fd, data, size);
    return got < 0 ? -1 : static_cast<int>(got);
#endif
}

void close_write(Pipe& child) {    if (child.to_child == nullptr) return;
#ifdef _WIN32
    CloseHandle(static_cast<HANDLE>(child.to_child));
#else
    ::close(static_cast<int>(reinterpret_cast<intptr_t>(child.to_child)));
#endif
    child.to_child = nullptr;
}

void close_pipe(Pipe& child) {
    close_write(child);
    if (child.from_child != nullptr) {
#ifdef _WIN32
        CloseHandle(static_cast<HANDLE>(child.from_child));
#else
        ::close(static_cast<int>(reinterpret_cast<intptr_t>(child.from_child)));
#endif
        child.from_child = nullptr;
    }
}

bool wait(Handle child, int timeout_ms) {
    if (child == nullptr) return true;
#ifdef _WIN32
    const DWORD waited = WaitForSingleObject(static_cast<HANDLE>(child),
                                             timeout_ms < 0 ? INFINITE : static_cast<DWORD>(timeout_ms));
    return waited == WAIT_OBJECT_0;
#else
    const long long pid = as_pid(child);
    for (;;) {
        int status = 0;
        const pid_t got = waitpid(static_cast<pid_t>(pid), &status, WNOHANG);
        if (got == static_cast<pid_t>(pid)) {
            std::lock_guard<std::mutex> lock(reaped().guard);
            reaped().status[pid] = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
            return true;
        }
        if (got < 0) return true;  // already reaped or gone
        if (timeout_ms == 0) return false;
        if (timeout_ms < 0) {
            usleep(5000);
            continue;
        }
        static const int kSliceMs = 20;
        if (timeout_ms <= kSliceMs) {
            usleep(static_cast<useconds_t>(timeout_ms) * 1000);
            timeout_ms = 0;
        } else {
            usleep(kSliceMs * 1000);
            timeout_ms -= kSliceMs;
        }
    }
#endif
}

int exit_code(Handle child) {
    if (child == nullptr) return 1;
#ifdef _WIN32
    DWORD code = 1;
    GetExitCodeProcess(static_cast<HANDLE>(child), &code);
    return static_cast<int>(code);
#else
    const long long pid = as_pid(child);
    std::lock_guard<std::mutex> lock(reaped().guard);
    const auto found = reaped().status.find(pid);
    return found == reaped().status.end() ? 1 : found->second;
#endif
}

void terminate(Handle child, bool group) {
    if (child == nullptr) return;
#ifdef _WIN32
    // The owner still holds the handle and is waiting on it, so the stop goes
    // through a duplicate: closing the owner's handle here would race the wait.
    HANDLE copy = nullptr;
    if (DuplicateHandle(GetCurrentProcess(), static_cast<HANDLE>(child), GetCurrentProcess(),
                        &copy, PROCESS_TERMINATE, FALSE, 0)) {
        TerminateProcess(copy, 1);
        CloseHandle(copy);
    }
#else
    const pid_t pid = static_cast<pid_t>(as_pid(child));
    if (group) {
        kill(-pid, SIGTERM);
        usleep(200 * 1000);
        kill(-pid, SIGKILL);
    } else {
        kill(pid, SIGTERM);
    }
#endif
}

void close_handle(Handle child) {
    if (child == nullptr) return;
#ifdef _WIN32
    CloseHandle(static_cast<HANDLE>(child));
#else
    // Reap if the owner never waited, so the child does not stay a zombie.
    const long long pid = as_pid(child);
    bool known = false;
    {
        std::lock_guard<std::mutex> lock(reaped().guard);
        known = reaped().status.find(pid) != reaped().status.end();
        if (known) reaped().status.erase(pid);
    }
    if (!known) {
        int status = 0;
        waitpid(static_cast<pid_t>(pid), &status, WNOHANG);
    }
#endif
}

#ifdef _WIN32
bool SequentialFile::open(const std::string& path, unsigned long long offset,
                          std::string& error) {
    close();
    // Share everything: the page may ask for the same export the encoder is
    // finishing, and a reader that locks the file would turn that into an error.
    HANDLE handle = CreateFileW(widen(path).c_str(), GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        error = "cannot open " + path + " (code " + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER at{};
    at.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(handle, at, nullptr, FILE_BEGIN)) {
        error = "cannot seek " + path + " (code " + std::to_string(GetLastError()) + ")";
        CloseHandle(handle);
        return false;
    }
    handle_ = handle;
    open_ = true;
    return true;
}

long long SequentialFile::read(void* data, size_t size) {
    if (!open_) return -1;
    DWORD got = 0;
    if (!ReadFile(static_cast<HANDLE>(handle_), data, static_cast<DWORD>(size), &got, nullptr))
        return -1;
    return static_cast<long long>(got);
}

void SequentialFile::close() {
    if (handle_ != nullptr) CloseHandle(static_cast<HANDLE>(handle_));
    handle_ = nullptr;
    open_ = false;
}
#else
bool SequentialFile::open(const std::string& path, unsigned long long offset,
                          std::string& error) {
    close();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        error = "cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    // A hint, not a requirement: an old kernel or a filesystem without the call
    // returns an error and the read still works.
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    if (offset != 0 && ::lseek(fd, static_cast<off_t>(offset), SEEK_SET) < 0) {
        error = "cannot seek " + path + ": " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    fd_ = fd;
    open_ = true;
    return true;
}

long long SequentialFile::read(void* data, size_t size) {
    if (!open_) return -1;
    for (;;) {
        const ssize_t got = ::read(fd_, data, size);
        if (got < 0 && errno == EINTR) continue;
        return static_cast<long long>(got);
    }
}

void SequentialFile::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    open_ = false;
}
#endif

}  // namespace platform
