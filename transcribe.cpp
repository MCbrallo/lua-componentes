// Lua's speech-to-text program: whisper.cpp (MIT) behind a minimal line protocol. One command per line on stdin, fields
// separated by tabs, and one JSON answer per line on stdout. It stays open with the model loaded, because Lua asks for many
// short chunks. Text and paths travel as UTF-8, so non-ASCII user folders work.
//   cards                                                    -> {"cards":[{"n":0,"name":"...","mb":6144,"kind":"dedicated"}]}
//   model <path> <device, -1 for the CPU> <threads> <heads>  -> {"model":true}
//   audio <path to 16 kHz float32 samples>                   -> {"audio":seconds}
//   chunk <from> <to> <language> <beam> <prompt> [audio_ctx] -> {"pieces":[["text",p,t0,t1,t_dtw], ...],"silence":p}
// The text of a piece can be half a UTF-8 character: it is sent byte by byte and Lua joins it.
#include "whisper.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <fcntl.h>
#include <io.h>
static FILE * open_utf8(const std::string & r) {
    int n = MultiByteToWideChar(CP_UTF8, 0, r.c_str(), -1, nullptr, 0); std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, r.c_str(), -1, &w[0], n); return _wfopen(w.c_str(), L"rb");
}
#else
static FILE * open_utf8(const std::string & r) { return fopen(r.c_str(), "rb"); }
#endif

static std::string js(const char * s) {                 // every byte as one character
    std::string o = "\""; char b[8];
    for (; *s; ++s) { unsigned char c = (unsigned char) *s; if (c == '"' || c == '\\') { o += '\\'; o += (char) c; } else if (c < 32 || c > 126) { snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o += (char) c; }
    return o + "\"";
}
static void say(const std::string & s) { fwrite(s.data(), 1, s.size(), stdout); fputc('\n', stdout); fflush(stdout); }
static void fail(const std::string & s) { say("{\"error\":" + js(s.c_str()) + "}"); }
static std::string last_error;
static void quiet_log(enum ggml_log_level level, const char * t, void *) { if (level == GGML_LOG_LEVEL_ERROR) { last_error = t; while (!last_error.empty() && last_error.back() == '\n') last_error.pop_back(); } }

static const std::map<std::string, whisper_alignment_heads_preset> HEADS = {
    {"base", WHISPER_AHEADS_BASE}, {"small", WHISPER_AHEADS_SMALL}, {"medium", WHISPER_AHEADS_MEDIUM}, {"large-v3", WHISPER_AHEADS_LARGE_V3}, {"large-v3-turbo", WHISPER_AHEADS_LARGE_V3_TURBO}};

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY); _setmode(_fileno(stdin), _O_BINARY);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    whisper_log_set(quiet_log, nullptr); ggml_log_set(quiet_log, nullptr);
    ggml_backend_load_all();
    whisper_context * ctx = nullptr; std::vector<float> x; std::string l; int threads = 4;
    while (std::getline(std::cin, l)) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        std::vector<std::string> p; size_t a = 0;
        for (;;) { size_t b = l.find('\t', a); p.push_back(l.substr(a, b == std::string::npos ? b : b - a)); if (b == std::string::npos) break; a = b + 1; }
        last_error.clear();
        if (p[0] == "cards") {
            std::string o; int n = 0;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i); auto t = ggml_backend_dev_type(d);
                if (t != GGML_BACKEND_DEVICE_TYPE_GPU && t != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
                size_t free_mem = 0, total = 0; ggml_backend_dev_memory(d, &free_mem, &total);
                o += std::string(n ? "," : "") + "{\"n\":" + std::to_string(n) + ",\"name\":" + js(ggml_backend_dev_description(d)) + ",\"mb\":" + std::to_string(total >> 20)
                   + ",\"kind\":\"" + (t == GGML_BACKEND_DEVICE_TYPE_IGPU ? "integrated" : "dedicated") + "\"}"; ++n;
            }
            say("{\"cards\":[" + o + "]}");
        } else if (p[0] == "model" && p.size() >= 5) {
            if (ctx) { whisper_free(ctx); ctx = nullptr; }
            whisper_context_params c = whisper_context_default_params(); int g = atoi(p[2].c_str());
            c.use_gpu = g >= 0; c.gpu_device = g < 0 ? 0 : g; threads = std::max(1, atoi(p[3].c_str()));
            auto h = HEADS.find(p[4]); c.dtw_token_timestamps = h != HEADS.end();
            if (c.dtw_token_timestamps) { c.dtw_aheads_preset = h->second; c.flash_attn = false; }        // word timings come from attention, which flash attention does not expose
            else c.flash_attn = true;
            ctx = whisper_init_from_file_with_params(p[1].c_str(), c);
            if (ctx) say("{\"model\":true}"); else fail("Could not open the model. " + last_error);
        } else if (p[0] == "audio" && p.size() >= 2) {
            FILE * f = open_utf8(p[1]); if (!f) { fail("Could not open the audio"); continue; }
            x.clear(); std::vector<float> t(1 << 20); size_t n; while ((n = fread(t.data(), 4, t.size(), f)) > 0) x.insert(x.end(), t.begin(), t.begin() + n);
            fclose(f); say("{\"audio\":" + std::to_string(x.size() / 16000.0) + "}");
        } else if (p[0] == "chunk" && p.size() >= 6) {
            if (!ctx) { fail("No model loaded"); continue; }
            double d0 = atof(p[1].c_str()), d1 = atof(p[2].c_str());
            size_t i0 = std::min(x.size(), (size_t) (std::max(0.0, d0) * 16000)), i1 = std::min(x.size(), (size_t) (std::max(0.0, d1) * 16000));
            if (i1 <= i0) { say("{\"pieces\":[],\"silence\":1}"); continue; }
            std::vector<float> y(x.begin() + i0, x.begin() + i1); if (y.size() < 17600) y.resize(17600, 0.0f);           // whisper ignores anything shorter than 1 s
            int beam = atoi(p[4].c_str());
            whisper_full_params w = whisper_full_default_params(beam > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
            w.n_threads = threads; w.no_context = true; w.token_timestamps = true; w.print_progress = w.print_realtime = w.print_timestamps = w.print_special = false;
            w.language = p[3].c_str(); w.initial_prompt = p[5].empty() ? nullptr : p[5].c_str(); w.carry_initial_prompt = true; w.suppress_nst = true;          // no "[music]" or "♪" tokens
            if (p.size() > 6) w.audio_ctx = atoi(p[6].c_str());          // 1500 means 30 s; less makes short chunks faster
            if (beam > 1) w.beam_search.beam_size = beam; else w.greedy.best_of = 1;
            int r = whisper_full(ctx, w, y.data(), (int) y.size());
            if (r) { fail("Could not transcribe a chunk. " + last_error); continue; }
            std::string o; float silence = 0; int eot = whisper_token_eot(ctx), ns = whisper_full_n_segments(ctx); bool first = false; char b[128];
            for (int s = 0; s < ns; ++s) {
                silence = std::max(silence, whisper_full_get_segment_no_speech_prob(ctx, s));
                for (int k = 0; k < whisper_full_n_tokens(ctx, s); ++k) {
                    whisper_token_data t = whisper_full_get_token_data(ctx, s, k); if (t.id >= eot) continue;
                    snprintf(b, sizeof b, ",%.3f,%.2f,%.2f,%.2f]", t.p, i0 / 16000.0 + t.t0 / 100.0, i0 / 16000.0 + t.t1 / 100.0, t.t_dtw < 0 ? -1.0 : i0 / 16000.0 + t.t_dtw / 100.0);
                    o += std::string(first ? ",[" : "[") + js(whisper_full_get_token_text(ctx, s, k)) + b; first = true;
                }
            }
            snprintf(b, sizeof b, "],\"silence\":%.3f}", silence); say("{\"pieces\":[" + o + b);
        } else fail("Unknown command");
    }
    if (ctx) whisper_free(ctx);
    return 0;
}
