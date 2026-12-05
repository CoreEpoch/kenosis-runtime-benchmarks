// Copyright 2026 Core Epoch LLC. Licensed under the Apache License, Version 2.0.
// Unified-protocol benchmark & accuracy driver for whisper.cpp (v1.9.6).
//
// Protocol: fresh process -> load model once -> warmup passes -> timed runs on
// the exact same 16 kHz PCM16 WAV (English, greedy beam=1 / best_of=1,
// no_timestamps, no_context, temperature=0.0). Reports JSON to stdout.

#include "whisper.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

static double peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, pmc.cb)) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            if (iss >> kb) {
                return kb / 1024.0;
            }
        }
    }
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
    return 0.0;
#endif
}

static bool read_wav_16k_mono(const std::string & path, std::vector<float> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open WAV: %s\n", path.c_str());
        return false;
    }
    const std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char *>(buf.data()), sz)) {
        return false;
    }
    if (buf.size() < 44 || std::memcmp(buf.data(), "RIFF", 4) != 0 ||
        std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        std::fprintf(stderr, "Invalid WAV header: %s\n", path.c_str());
        return false;
    }

    auto u16 = [&](size_t off) -> uint16_t {
        return static_cast<uint16_t>(buf[off] | (buf[off + 1] << 8));
    };
    auto u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(buf[off]) | (static_cast<uint32_t>(buf[off + 1]) << 8) |
               (static_cast<uint32_t>(buf[off + 2]) << 16) |
               (static_cast<uint32_t>(buf[off + 3]) << 24);
    };

    uint16_t audio_fmt = 1;
    uint16_t channels = 1;
    uint32_t sample_rate = 0;
    uint16_t bits = 16;
    const uint8_t * data_ptr = nullptr;
    size_t data_len = 0;

    size_t off = 12;
    while (off + 8 <= buf.size()) {
        const uint32_t csz = u32(off + 4);
        const size_t body = off + 8;
        const size_t body_end = std::min(body + static_cast<size_t>(csz), buf.size());
        if (std::memcmp(buf.data() + off, "fmt ", 4) == 0 && body + 16 <= body_end) {
            audio_fmt = u16(body);
            channels = u16(body + 2);
            sample_rate = u32(body + 4);
            bits = u16(body + 14);
        } else if (std::memcmp(buf.data() + off, "data", 4) == 0) {
            data_ptr = buf.data() + body;
            data_len = body_end - body;
            break;
        }
        off = body + static_cast<size_t>(csz) + (csz & 1u);
    }

    if (!data_ptr || sample_rate != 16000) {
        std::fprintf(stderr, "Expected 16kHz WAV with data chunk, got sr=%u\n", sample_rate);
        return false;
    }

    const size_t ch = channels > 0 ? channels : 1;
    out.clear();
    if (audio_fmt == 1 && bits == 16) {
        const size_t n = data_len / (2 * ch);
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            float s = 0.0f;
            for (size_t c = 0; c < ch; ++c) {
                const size_t idx = (i * ch + c) * 2;
                int16_t v = static_cast<int16_t>(data_ptr[idx] | (data_ptr[idx + 1] << 8));
                s += static_cast<float>(v) / 32768.0f;
            }
            out[i] = s / static_cast<float>(ch);
        }
        return true;
    }
    if (audio_fmt == 3 && bits == 32) {
        const size_t n = data_len / (4 * ch);
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            float s = 0.0f;
            for (size_t c = 0; c < ch; ++c) {
                float v = 0.0f;
                std::memcpy(&v, data_ptr + (i * ch + c) * 4, 4);
                s += v;
            }
            out[i] = s / static_cast<float>(ch);
        }
        return true;
    }
    std::fprintf(stderr, "Unsupported WAV format=%u bits=%u\n", audio_fmt, bits);
    return false;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string collect_text(struct whisper_context * ctx) {
    const int n_seg = whisper_full_n_segments(ctx);
    std::string res;
    for (int i = 0; i < n_seg; ++i) {
        const char * t = whisper_full_get_segment_text(ctx, i);
        if (t) {
            res += t;
        }
    }
    // Trim leading/trailing ASCII whitespace.
    size_t a = 0;
    while (a < res.size() && (res[a] == ' ' || res[a] == '\t' || res[a] == '\n' || res[a] == '\r')) {
        ++a;
    }
    size_t b = res.size();
    while (b > a && (res[b - 1] == ' ' || res[b - 1] == '\t' || res[b - 1] == '\n' || res[b - 1] == '\r')) {
        --b;
    }
    return res.substr(a, b - a);
}

static std::string g_timing_log;
static void timing_log_cb(enum ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
    if (text) {
        g_timing_log += text;
    }
}

static double parse_ms_after(const std::string & log, const std::string & key) {
    size_t pos = log.find(key);
    if (pos == std::string::npos) {
        return 0.0;
    }
    pos += key.size();
    while (pos < log.size() && (log[pos] == ' ' || log[pos] == '=' || log[pos] == '\t')) {
        ++pos;
    }
    return std::atof(log.c_str() + pos);
}

static double median_of(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string wav_path;
    std::string eval_wavs_path;
    int threads = 4;
    int warmup = 1;
    int runs = 3;
    bool flash_attn = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--wav" && i + 1 < argc) {
            wav_path = argv[++i];
        } else if (a == "--eval-wavs" && i + 1 < argc) {
            eval_wavs_path = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (a == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (a == "--runs" && i + 1 < argc) {
            runs = std::atoi(argv[++i]);
        } else if (a == "--no-flash-attn") {
            flash_attn = false;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (model_path.empty() || (wav_path.empty() && eval_wavs_path.empty())) {
        std::fprintf(stderr, "Usage: wcpp_bench --model <bin> (--wav <wav> | --eval-wavs <list>) [--threads N] [--warmup 1] [--runs 3]\n");
        return 2;
    }

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    cparams.flash_attn = flash_attn;
    struct whisper_context * ctx = whisper_init_from_file_with_params(model_path.c_str(), cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to load whisper model: %s\n", model_path.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    struct whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.n_threads = threads;
    wparams.language = "en";
    wparams.detect_language = false;
    wparams.translate = false;
    wparams.no_context = true;
    wparams.no_timestamps = true;
    wparams.single_segment = false;
    wparams.print_special = false;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.greedy.best_of = 1;
    wparams.temperature = 0.0f;
    wparams.temperature_inc = 0.0f;

    const char * sysinfo = whisper_print_system_info();
    std::string sysinfo_s = sysinfo ? sysinfo : "";

    if (!eval_wavs_path.empty()) {
        std::ifstream lf(eval_wavs_path);
        if (!lf) {
            std::fprintf(stderr, "Failed to open eval-wavs list: %s\n", eval_wavs_path.c_str());
            whisper_free(ctx);
            return 1;
        }
        std::vector<std::string> texts;
        std::string line;
        std::vector<float> pcm;
        while (std::getline(lf, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            if (!read_wav_16k_mono(line, pcm)) {
                whisper_free(ctx);
                return 1;
            }
            if (whisper_full(ctx, wparams, pcm.data(), static_cast<int>(pcm.size())) != 0) {
                std::fprintf(stderr, "whisper_full failed on %s\n", line.c_str());
                whisper_free(ctx);
                return 1;
            }
            texts.push_back(collect_text(ctx));
        }
        const double rss = peak_rss_mb();
        std::ostringstream os;
        os << std::fixed << std::setprecision(2);
        os << "{\"load_ms\":" << load_ms
           << ",\"threads\":" << threads
           << ",\"flash_attn\":" << (flash_attn ? "true" : "false")
           << ",\"peak_rss_mb\":" << std::setprecision(1) << rss
           << ",\"system_info\":\"" << json_escape(sysinfo_s) << "\""
           << ",\"texts\":[";
        for (size_t i = 0; i < texts.size(); ++i) {
            if (i > 0) os << ",";
            os << "\"" << json_escape(texts[i]) << "\"";
        }
        os << "]}";
        std::cout << os.str() << "\n";
        whisper_free(ctx);
        return 0;
    }

    std::vector<float> pcm;
    std::string last_text;
    for (int w = 0; w < warmup; ++w) {
        if (!read_wav_16k_mono(wav_path, pcm)) {
            whisper_free(ctx);
            return 1;
        }
        if (whisper_full(ctx, wparams, pcm.data(), static_cast<int>(pcm.size())) != 0) {
            std::fprintf(stderr, "whisper_full warmup failed\n");
            whisper_free(ctx);
            return 1;
        }
        last_text = collect_text(ctx);
    }

    std::vector<double> tot_ms_v;
    std::vector<double> enc_ms_v;
    std::vector<double> dec_ms_v;
    std::vector<double> mel_ms_v;
    tot_ms_v.reserve(runs);
    enc_ms_v.reserve(runs);
    dec_ms_v.reserve(runs);
    mel_ms_v.reserve(runs);

    for (int r = 0; r < runs; ++r) {
        whisper_reset_timings(ctx);
        auto s0 = Clock::now();
        if (!read_wav_16k_mono(wav_path, pcm)) {
            whisper_free(ctx);
            return 1;
        }
        if (whisper_full(ctx, wparams, pcm.data(), static_cast<int>(pcm.size())) != 0) {
            std::fprintf(stderr, "whisper_full run failed\n");
            whisper_free(ctx);
            return 1;
        }
        last_text = collect_text(ctx);
        const double tot = std::chrono::duration<double, std::milli>(Clock::now() - s0).count();
        g_timing_log.clear();
        whisper_log_set(timing_log_cb, nullptr);
        whisper_print_timings(ctx);
        whisper_log_set(nullptr, nullptr);
        const double mel = parse_ms_after(g_timing_log, "mel time =");
        const double enc = parse_ms_after(g_timing_log, "encode time =");
        const double dec = parse_ms_after(g_timing_log, "decode time =") +
                           parse_ms_after(g_timing_log, "batchd time =") +
                           parse_ms_after(g_timing_log, "prompt time =") +
                           parse_ms_after(g_timing_log, "sample time =");
        tot_ms_v.push_back(tot);
        enc_ms_v.push_back(enc);
        dec_ms_v.push_back(dec);
        mel_ms_v.push_back(mel);
    }

    const double rss = peak_rss_mb();
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "{\"load_ms\":" << load_ms
       << ",\"threads\":" << threads
       << ",\"flash_attn\":" << (flash_attn ? "true" : "false")
       << ",\"mel_ms\":" << median_of(mel_ms_v)
       << ",\"enc_ms\":" << median_of(enc_ms_v)
       << ",\"dec_ms\":" << median_of(dec_ms_v)
       << ",\"total_ms\":" << median_of(tot_ms_v)
       << ",\"runs_ms\":[";
    for (size_t i = 0; i < tot_ms_v.size(); ++i) {
        if (i > 0) os << ",";
        os << tot_ms_v[i];
    }
    os << "],\"peak_rss_mb\":" << std::setprecision(1) << rss
       << ",\"system_info\":\"" << json_escape(sysinfo_s) << "\""
       << ",\"text\":\"" << json_escape(last_text) << "\"}";
    std::cout << os.str() << "\n";

    whisper_free(ctx);
    return 0;
}
