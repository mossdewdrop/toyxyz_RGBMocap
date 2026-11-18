// Runs the clip decoder a few frames ahead of the consumer.
//
// Decoding a 1080p frame costs several milliseconds, and every GPU stage is a
// strict request/response round trip, so decoding inline leaves the card idle
// while it waits. One thread decodes ahead into a small ring; the consumer takes
// each frame in order and hands the slot back.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "video.h"

namespace video {

class FrameQueue {
public:
    static constexpr int kDepth = 8;

    FrameQueue(Reader& reader, int64_t first, int frames, size_t frame_bytes)
        : reader_(reader), first_(first), mutex_(), slots_(kDepth) {
        for (auto& slot : slots_) slot.assign(frame_bytes, 0);
        worker_ = std::thread([this, frames] { produce(frames); });
    }

    FrameQueue(const FrameQueue&) = delete;
    FrameQueue& operator=(const FrameQueue&) = delete;

    ~FrameQueue() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        ready_.notify_all();
        space_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    // Blocks until `index` is decoded; null when the decoder failed, with the
    // decoder's own message in `error`.
    const std::vector<uint8_t>* get(int index, std::string& error) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return stop_ || decoded_ > index || failed_ >= 0; });
        if (failed_ >= 0) {
            error = failure_;
            return nullptr;
        }
        return &slots_[static_cast<size_t>(index) % kDepth];
    }

    // Frees the slot `get` returned so the decoder can reuse it.
    void release(int index) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            delivered_ = index + 1;
        }
        space_.notify_all();
    }

private:
    void produce(int frames) {
        for (int index = 0; index < frames; ++index) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                space_.wait(lock, [&] { return stop_ || index - delivered_ < kDepth; });
                if (stop_) return;
            }
            std::string error;
            if (!reader_.read(first_ + index, 1, slots_[static_cast<size_t>(index) % kDepth], error)) {
                std::lock_guard<std::mutex> lock(mutex_);
                failed_ = index;
                failure_ = error;
                ready_.notify_all();
                return;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                decoded_ = index + 1;
            }
            ready_.notify_all();
        }
    }

    Reader& reader_;
    int64_t first_;
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable space_;
    std::vector<std::vector<uint8_t>> slots_;
    int decoded_ = 0;    // frames [0, decoded_) are ready
    int delivered_ = 0;  // frames [0, delivered_) have been handed back
    int failed_ = -1;
    bool stop_ = false;
    std::string failure_;
};

}  // namespace video
