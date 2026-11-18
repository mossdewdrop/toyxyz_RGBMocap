// The few things that differ between the Windows and Linux builds.
//
// The engine is one code base: the maths, the pipeline and the server are the
// same everywhere. What cannot be is the way a child process is started, where
// the executable lives, and which dynamic library path a service needs. Those
// live here, so every other file stays platform-neutral.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace platform {

// The folder holding this executable.
std::string self_dir();
// `base`, with the host's executable suffix: "mocap_server" -> "mocap_server.exe"
// on Windows, unchanged elsewhere.
std::string exe(const std::string& base);
std::string temp_dir();

bool set_env(const std::string& key, const std::string& value);
void unset_env(const std::string& key);
std::string env(const std::string& key);
// Absolute path of `name` on PATH, or empty when it is not there.
std::string find_on_path(const std::string& name);
// Hands a file, folder or URL to the desktop; false when nothing could start.
bool open_external(const std::string& target);

// The path type ONNX Runtime takes: wide characters on Windows, UTF-8 elsewhere.
#ifdef _WIN32
std::wstring ort_path(const std::string& path);
#else
std::string ort_path(const std::string& path);
#endif

// Copies between host memory and a device pointer that came from the ONNX
// Runtime CUDA allocator. The driver library is resolved at run time, so the
// build still needs no CUDA toolkit. False when the copy could not run.
bool device_copy_to(void* device, const void* host, size_t bytes);
bool device_copy_from(void* host, const void* device, size_t bytes);

// stdin/stdout are binary by default on POSIX; the framed services need them to
// be binary on Windows too.
void binary_stdio();

// A write to a socket or pipe whose reader has gone away must fail, not kill the
// process: Windows returns an error from the call, POSIX raises SIGPIPE, whose
// default action is to terminate. Call this once at start-up.
void ignore_broken_pipe();

// A child process. On Windows the value is the process HANDLE, on POSIX the pid.
using Handle = void*;

// A child with framed pipes on stdin and stdout; its stderr goes to `log_path`
// (empty means discard).
struct Pipe {
    Handle process = nullptr;
    Handle to_child = nullptr;    // our end of the child's stdin
    Handle from_child = nullptr;  // our end of the child's stdout
};

// `library_path` is what the child has to find its shared libraries with: PATH
// on Windows, LD_LIBRARY_PATH on POSIX. Empty leaves the inherited value alone.
bool spawn_piped(const std::string& executable, const std::vector<std::string>& arguments,
                 const std::string& log_path, const std::string& library_path, Pipe& child,
                 std::string& error);

// A child whose stdout and stderr both go to `log_path`.
bool spawn_logged(const std::string& executable, const std::vector<std::string>& arguments,
                  const std::string& log_path, bool append, const std::string& library_path,
                  Handle& child, std::string& error);

// Runs one command to completion, collecting what it printed. `status` is its
// exit code when the call succeeds.
bool run_capture(const std::string& executable, const std::vector<std::string>& arguments,
                 const std::string& log_path, std::string& output, int& status,
                 std::string& error);

bool write(Pipe& child, const void* data, size_t size);
bool read(Pipe& child, void* data, size_t size);
// Reads what is available: the count received, 0 at the end of the stream, -1 on
// error. For a child whose output is streamed rather than framed.
int read_some(Pipe& child, void* data, size_t size);
void close_write(Pipe& child);
void close_pipe(Pipe& child);

// True when the child has exited (or could no longer be watched).
bool wait(Handle child, int timeout_ms);
int exit_code(Handle child);
// Asks the child to stop; `group` also takes down what it started. Safe to call
// from another thread while the owner is still waiting on the same child.
void terminate(Handle child, bool group);
void close_handle(Handle child);

// A file read front to back without loading it: the cache manager is told so
// (FILE_FLAG_SEQUENTIAL_SCAN on Windows, posix_fadvise elsewhere), which is what
// lets a response stream to a socket while staying inside the page cache instead
// of a private buffer.
class SequentialFile {
public:
    SequentialFile() = default;
    ~SequentialFile() { close(); }
    SequentialFile(const SequentialFile&) = delete;
    SequentialFile& operator=(const SequentialFile&) = delete;

    bool open(const std::string& path, unsigned long long offset, std::string& error);
    // Bytes read, 0 at the end of the file, -1 when the read itself failed.
    long long read(void* data, size_t size);
    void close();

private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    bool open_ = false;
};

}  // namespace platform
