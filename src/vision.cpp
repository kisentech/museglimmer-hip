#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <jpeglib.h>
#include <png.h>
#include <setjmp.h>

#include "museglimmer/hip_utils.hpp"
#include "museglimmer/safetensors.hpp"
#include "museglimmer/vision.hpp"

namespace museglimmer {

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline __half bf16_to_f16(uint16_t b) {
    return __float2half_rn(bf16_to_f32(b));
}

// Replicates llama.cpp/tools/mtmd/mtmd-image.cpp `muse_glimmer_grid_size`
void compute_grid_size(int img_w, int img_h, int patch_hw, int max_tokens, int & out_w, int & out_h) {
    double i_nph = static_cast<double>(img_h) / patch_hw;
    double i_npw = static_cast<double>(img_w) / patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = { static_cast<int>(std::floor(i_nph)), static_cast<int>(std::ceil(i_nph)) };
    const int ws[2] = { static_cast<int>(std::floor(i_npw)), static_cast<int>(std::ceil(i_npw)) };
    const double target_ar = static_cast<double>(img_h) / static_cast<double>(img_w);
    int best_nph = -1, best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a], npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
            const double d = std::fabs(static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
            const int n_tok = nph * npw;
            const int best_tok = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tok > best_tok)) {
                best_nph = nph; best_npw = npw; best_d = d;
            }
        }
    }
    if (best_nph < 0) {
        best_nph = std::max(1, static_cast<int>(std::lround(i_nph)));
        best_npw = std::max(1, static_cast<int>(std::lround(i_npw)));
    }
    out_w = best_npw * patch_hw;
    out_h = best_nph * patch_hw;
}

inline double sinc(double x) {
    if (std::fabs(x) < 1e-8) return 1.0;
    constexpr double pi = 3.14159265358979323846;
    const double px = pi * x;
    return std::sin(px) / px;
}

inline double lanczos3(double x) {
    const double ax = std::fabs(x);
    if (ax >= 3.0) return 0.0;
    return sinc(x) * sinc(x / 3.0);
}

// Separable 2-pass Lanczos-3 RGB resize (matching llama.cpp RESIZE_ALGO_LANCZOS)
void resize_rgb_lanczos3(const uint8_t * src, int sw, int sh, uint8_t * dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, static_cast<size_t>(sw) * sh * 3);
        return;
    }
    // Horizontal pass -> float [sh, dw, 3]
    std::vector<float> tmp(static_cast<size_t>(sh) * dw * 3, 0.0f);
    const double x_scale = static_cast<double>(sw) / dw;
    const double x_filt = std::max(1.0, x_scale);
    const double x_rad = 3.0 * x_filt;

    struct Tap { int idx; float w; };
    std::vector<std::vector<Tap>> x_taps(dw);
    for (int dx = 0; dx < dw; ++dx) {
        const double center = (dx + 0.5) * x_scale - 0.5;
        const int i0 = std::max(0, static_cast<int>(std::floor(center - x_rad)));
        const int i1 = std::min(sw - 1, static_cast<int>(std::ceil(center + x_rad)));
        double sum = 0.0;
        for (int sx = i0; sx <= i1; ++sx) {
            const double w = lanczos3((sx - center) / x_filt);
            if (w != 0.0) { x_taps[dx].push_back({ sx, static_cast<float>(w) }); sum += w; }
        }
        if (sum > 0.0) {
            for (auto & t : x_taps[dx]) t.w = static_cast<float>(t.w / sum);
        }
    }
    for (int sy = 0; sy < sh; ++sy) {
        const uint8_t * srow = src + static_cast<size_t>(sy) * sw * 3;
        float * trow = tmp.data() + static_cast<size_t>(sy) * dw * 3;
        for (int dx = 0; dx < dw; ++dx) {
            float r = 0, g = 0, b = 0;
            for (const auto & t : x_taps[dx]) {
                const uint8_t * p = srow + t.idx * 3;
                r += p[0] * t.w; g += p[1] * t.w; b += p[2] * t.w;
            }
            trow[dx * 3 + 0] = r; trow[dx * 3 + 1] = g; trow[dx * 3 + 2] = b;
        }
    }

    // Vertical pass -> uint8 [dh, dw, 3]
    const double y_scale = static_cast<double>(sh) / dh;
    const double y_filt = std::max(1.0, y_scale);
    const double y_rad = 3.0 * y_filt;
    std::vector<Tap> yt;
    for (int dy = 0; dy < dh; ++dy) {
        yt.clear();
        const double center = (dy + 0.5) * y_scale - 0.5;
        const int i0 = std::max(0, static_cast<int>(std::floor(center - y_rad)));
        const int i1 = std::min(sh - 1, static_cast<int>(std::ceil(center + y_rad)));
        double sum = 0.0;
        for (int sy = i0; sy <= i1; ++sy) {
            const double w = lanczos3((sy - center) / y_filt);
            if (w != 0.0) { yt.push_back({ sy, static_cast<float>(w) }); sum += w; }
        }
        if (sum > 0.0) {
            for (auto & t : yt) t.w = static_cast<float>(t.w / sum);
        }
        uint8_t * drow = dst + static_cast<size_t>(dy) * dw * 3;
        for (int dx = 0; dx < dw; ++dx) {
            float r = 0, g = 0, b = 0;
            for (const auto & t : yt) {
                const float * p = tmp.data() + (static_cast<size_t>(t.idx) * dw + dx) * 3;
                r += p[0] * t.w; g += p[1] * t.w; b += p[2] * t.w;
            }
            auto cl = [](float v) -> uint8_t {
                int iv = static_cast<int>(std::lround(v));
                return static_cast<uint8_t>(std::max(0, std::min(255, iv)));
            };
            drow[dx * 3 + 0] = cl(r); drow[dx * 3 + 1] = cl(g); drow[dx * 3 + 2] = cl(b);
        }
    }
}

struct JpegErrMgr {
    jpeg_error_mgr pub;
    jmp_buf setjmp_buf;
};
void jpeg_err_exit(j_common_ptr cinfo) {
    auto * myerr = reinterpret_cast<JpegErrMgr *>(cinfo->err);
    longjmp(myerr->setjmp_buf, 1);
}

struct PngReaderState {
    const uint8_t * data;
    size_t size;
    size_t pos;
};
void png_read_mem(png_structp png_ptr, png_bytep out, png_size_t len) {
    auto * st = static_cast<PngReaderState *>(png_get_io_ptr(png_ptr));
    if (st->pos + len > st->size) png_error(png_ptr, "PNG truncated");
    std::memcpy(out, st->data + st->pos, len);
    st->pos += len;
}

} // namespace

VisionEncoder::~VisionEncoder() {
    free_all();
}

void VisionEncoder::free_all() {
    if (dev_id_ >= 0) {
        (void)hipSetDevice(dev_id_);
    }
    auto f = [](auto *& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    f(w_tmp_f16_); f(x_buf_); f(x_alt_); f(norm_buf_); f(norm_f16_);
    f(q_buf_); f(k_buf_); f(v_buf_); f(attn_buf_); f(ffn_buf_);
    f(shuf_buf_); f(ad1_buf_); f(ad2_buf_); f(out_buf_);
    f(d_perm_); f(d_pos_w_); f(d_pos_h_); f(d_win_off_); f(d_win_end_);
    cap_tok_ = 0; cap_out_ = 0;

    for (void * p : allocations_) (void)hipFree(p);
    allocations_.clear();
    layers_.clear();
    ln_pre_w_ = ln_pre_b_ = ln_post_w_ = ln_post_b_ = nullptr;
    mm_fc1_w_ = mm_fc2_w_ = mm_proj_w_ = nullptr;
    own_stager_.destroy();
    if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
    loaded_ = false;
}

bool VisionEncoder::decode_image_bytes(const std::vector<uint8_t> & bytes,
                                       std::vector<uint8_t> & rgb, int & w, int & h, std::string & err) {
    if (bytes.size() < 8) { err = "image too small"; return false; }

    constexpr uint64_t kMaxImagePixels = 128000000ULL; // 128 MP (16k x 8k)
    constexpr uint64_t kMaxImageDim    = 65536ULL;

    // PNG signature check
    if (bytes[0] == 0x89 && bytes[1] == 0x50 && bytes[2] == 0x4E && bytes[3] == 0x47) {
        png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        if (!png) { err = "png_create_read_struct failed"; return false; }
        png_infop info = png_create_info_struct(png);
        if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); err = "png_create_info_struct failed"; return false; }
        std::vector<png_bytep> rows; // declared before setjmp so longjmp does not skip its destructor
        if (setjmp(png_jmpbuf(png))) {
            png_destroy_read_struct(&png, &info, nullptr);
            err = "libpng decode failed";
            return false;
        }
        PngReaderState st{ bytes.data(), bytes.size(), 0 };
        png_set_read_fn(png, &st, png_read_mem);
        png_read_info(png, info);
        const uint64_t pw = static_cast<uint64_t>(png_get_image_width(png, info));
        const uint64_t ph = static_cast<uint64_t>(png_get_image_height(png, info));
        if (pw == 0 || ph == 0 || pw > kMaxImageDim || ph > kMaxImageDim || pw * ph > kMaxImagePixels) {
            png_destroy_read_struct(&png, &info, nullptr);
            err = "image dimensions exceed 128 MP limit";
            return false;
        }
        w = static_cast<int>(pw);
        h = static_cast<int>(ph);
        png_byte color_type = png_get_color_type(png, info);
        png_byte bit_depth  = png_get_bit_depth(png, info);
        if (bit_depth == 16) png_set_strip_16(png);
        if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
        if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
        if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
        if (color_type == PNG_COLOR_TYPE_RGB_ALPHA || color_type == PNG_COLOR_TYPE_GRAY_ALPHA ||
            png_get_valid(png, info, PNG_INFO_tRNS)) png_set_strip_alpha(png);
        if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
        png_read_update_info(png, info);
        rgb.resize(static_cast<size_t>(w) * h * 3);
        rows.resize(static_cast<size_t>(h));
        for (int y = 0; y < h; ++y) rows[y] = rgb.data() + static_cast<size_t>(y) * w * 3;
        png_read_image(png, rows.data());
        png_destroy_read_struct(&png, &info, nullptr);
        return true;
    }

    // JPEG signature check
    if (bytes[0] == 0xFF && bytes[1] == 0xD8) {
        jpeg_decompress_struct cinfo{};
        JpegErrMgr jerr{};
        cinfo.err = jpeg_std_error(&jerr.pub);
        jerr.pub.error_exit = jpeg_err_exit;
        if (setjmp(jerr.setjmp_buf)) {
            jpeg_destroy_decompress(&cinfo);
            err = "libjpeg decode failed";
            return false;
        }
        jpeg_create_decompress(&cinfo);
        jpeg_mem_src(&cinfo, bytes.data(), bytes.size());
        jpeg_read_header(&cinfo, TRUE);
        const uint64_t jw = static_cast<uint64_t>(cinfo.image_width);
        const uint64_t jh = static_cast<uint64_t>(cinfo.image_height);
        if (jw == 0 || jh == 0 || jw > kMaxImageDim || jh > kMaxImageDim || jw * jh > kMaxImagePixels) {
            jpeg_destroy_decompress(&cinfo);
            err = "image dimensions exceed 128 MP limit";
            return false;
        }
        cinfo.out_color_space = JCS_RGB;
        jpeg_start_decompress(&cinfo);
        w = static_cast<int>(cinfo.output_width);
        h = static_cast<int>(cinfo.output_height);
        rgb.resize(static_cast<size_t>(w) * h * 3);
        while (cinfo.output_scanline < cinfo.output_height) {
            JSAMPROW row = rgb.data() + static_cast<size_t>(cinfo.output_scanline) * w * 3;
            jpeg_read_scanlines(&cinfo, &row, 1);
        }
        jpeg_finish_decompress(&cinfo);
        jpeg_destroy_decompress(&cinfo);
        return true;
    }

    err = "unsupported image format (only PNG/JPEG supported)";
    return false;
}

bool VisionEncoder::load(const std::string & model_dir, int dev_id, int32_t max_image_tokens, std::string & err) {
    free_all();
    dev_id_ = dev_id;
    max_image_tokens_ = max_image_tokens;
    HIP_CHECK(hipSetDevice(dev_id_));
    HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));

    auto t0 = std::chrono::steady_clock::now();
    SafetensorsModel st;
    if (!st.open(model_dir, err)) return false;

    auto up_raw = [&](const void * src, size_t nbytes) -> void * {
        void * p = nullptr;
        HIP_CHECK(hipMalloc(&p, nbytes));
        HIP_CHECK(hipMemcpy(p, src, nbytes, hipMemcpyHostToDevice));
        allocations_.push_back(p);
        return p;
    };

    auto up_bf16_f32 = [&](const std::string & name) -> float * {
        const TensorEntry * ti = st.find(name);
        if (!ti) { err = "missing vision tensor: " + name; return nullptr; }
        if (ti->dtype != TensorDtype::BF16) { err = "expected BF16 vision tensor: " + name; return nullptr; }
        const auto * src = static_cast<const uint16_t *>(st.data_ptr(*ti));
        std::vector<float> tmp(ti->numel());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_f32(src[i]);
        return static_cast<float *>(up_raw(tmp.data(), tmp.size() * sizeof(float)));
    };

    auto up_bf16_f16 = [&](const std::string & name) -> __half * {
        const TensorEntry * ti = st.find(name);
        if (!ti) { err = "missing vision tensor: " + name; return nullptr; }
        if (ti->dtype != TensorDtype::BF16) { err = "expected BF16 vision tensor: " + name; return nullptr; }
        const auto * src = static_cast<const uint16_t *>(st.data_ptr(*ti));
        std::vector<__half> tmp(ti->numel());
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_f16(src[i]);
        return static_cast<__half *>(up_raw(tmp.data(), tmp.size() * sizeof(__half)));
    };

    auto load_q4 = [&](const std::string & prefix, VisionQ4Linear & out) -> bool {
        const TensorEntry * tp = st.find(prefix + ".weight_packed");
        const TensorEntry * ts = st.find(prefix + ".weight_scale");
        const TensorEntry * tm = st.find(prefix + ".weight_min");
        if (!tp || !ts || !tm) { err = "missing Q4_1 vision tensor: " + prefix; return false; }
        if (tp->dtype != TensorDtype::U8 || ts->dtype != TensorDtype::F16 || tm->dtype != TensorDtype::F16) {
            err = "unexpected Q4_1 vision dtype: " + prefix;
            return false;
        }
        out.rows = static_cast<int32_t>(tp->shape[0]);
        out.cols = static_cast<int32_t>(tp->shape[1] * 2);
        out.packed  = static_cast<uint8_t *>(up_raw(st.data_ptr(*tp), tp->nbytes));
        out.scale   = static_cast<__half *>(up_raw(st.data_ptr(*ts), ts->nbytes));
        out.min_val = static_cast<__half *>(up_raw(st.data_ptr(*tm), tm->nbytes));
        return true;
    };

    auto load_q8 = [&](const std::string & prefix, VisionQ8Linear & out) -> bool {
        const TensorEntry * tw = st.find(prefix + ".weight");
        const TensorEntry * ts = st.find(prefix + ".weight_scale");
        if (!tw || !ts) { err = "missing Q8_0 vision tensor: " + prefix; return false; }
        if (tw->dtype != TensorDtype::I8 || ts->dtype != TensorDtype::F16) {
            err = "unexpected Q8_0 vision dtype: " + prefix;
            return false;
        }
        out.rows = static_cast<int32_t>(tw->shape[0]);
        out.cols = static_cast<int32_t>(tw->shape[1]);
        out.weight = static_cast<int8_t *>(up_raw(st.data_ptr(*tw), tw->nbytes));
        out.scale  = static_cast<__half *>(up_raw(st.data_ptr(*ts), ts->nbytes));
        return true;
    };

    // Host copy of patch_embedder.patch_embedding.weight [1536, 1176 = pt=2 * 3 * 14 * 14]
    // Sum temporal slabs 0 and 1 for still images (matches llama.cpp/conversion/muse_glimmer.py).
    {
        const TensorEntry * ti = st.find("model.vision_tower.patch_embedder.patch_embedding.weight");
        if (!ti) { err = "missing patch_embedding.weight"; return false; }
        const auto * src = static_cast<const uint16_t *>(st.data_ptr(*ti));
        constexpr int D = VisionConfig::kHiddenSize;
        constexpr int S = 3 * VisionConfig::kPatchSize * VisionConfig::kPatchSize; // 588
        h_patch_w_.resize(static_cast<size_t>(D) * S);
        for (int o = 0; o < D; ++o) {
            const uint16_t * s0 = src + static_cast<size_t>(o) * (2 * S);
            const uint16_t * s1 = s0 + S;
            float * dst = h_patch_w_.data() + static_cast<size_t>(o) * S;
            for (int i = 0; i < S; ++i) dst[i] = bf16_to_f32(s0[i]) + bf16_to_f32(s1[i]);
        }
    }
    {
        const TensorEntry * ti = st.find("model.vision_tower.patch_embedder.position_embedding_table.weight");
        if (!ti) { err = "missing position_embedding_table.weight"; return false; }
        const auto * src = static_cast<const uint16_t *>(st.data_ptr(*ti));
        h_pos_table_.resize(ti->numel());
        for (size_t i = 0; i < h_pos_table_.size(); ++i) h_pos_table_[i] = bf16_to_f32(src[i]);
    }

    ln_pre_w_  = up_bf16_f32("model.vision_tower.ln_pre.weight");
    ln_pre_b_  = up_bf16_f32("model.vision_tower.ln_pre.bias");
    ln_post_w_ = up_bf16_f32("model.vision_tower.ln_post.weight");
    ln_post_b_ = up_bf16_f32("model.vision_tower.ln_post.bias");
    mm_fc1_w_  = up_bf16_f16("model.vision_adapter.fc1.weight");
    mm_fc2_w_  = up_bf16_f16("model.vision_adapter.fc2.weight");
    mm_proj_w_ = up_bf16_f16("model.vision_projection.weight");
    if (!ln_pre_w_ || !ln_pre_b_ || !ln_post_w_ || !ln_post_b_ || !mm_fc1_w_ || !mm_fc2_w_ || !mm_proj_w_) return false;

    layers_.resize(VisionConfig::kNumLayers);
    for (int l = 0; l < VisionConfig::kNumLayers; ++l) {
        const std::string p = "model.vision_tower.layers." + std::to_string(l);
        auto & lw = layers_[l];
        lw.norm1_w = up_bf16_f32(p + ".norm1.weight");
        lw.norm1_b = up_bf16_f32(p + ".norm1.bias");
        lw.norm2_w = up_bf16_f32(p + ".norm2.weight");
        lw.norm2_b = up_bf16_f32(p + ".norm2.bias");
        if (!load_q4(p + ".attn.q_proj", lw.q) ||
            !load_q4(p + ".attn.k_proj", lw.k) ||
            !load_q8(p + ".attn.v_proj", lw.v) ||
            !load_q4(p + ".attn.proj",   lw.proj) ||
            !load_q4(p + ".mlp.fc1",     lw.fc1) ||
            !load_q8(p + ".mlp.fc2",     lw.fc2)) return false;
        lw.q_b    = up_bf16_f32(p + ".attn.q_proj.bias");
        lw.k_b    = up_bf16_f32(p + ".attn.k_proj.bias");
        lw.v_b    = up_bf16_f32(p + ".attn.v_proj.bias");
        lw.proj_b = up_bf16_f32(p + ".attn.proj.bias");
        lw.fc1_b  = up_bf16_f32(p + ".mlp.fc1.bias");
        lw.fc2_b  = up_bf16_f32(p + ".mlp.fc2.bias");
        if (!lw.norm1_w || !lw.norm2_w || !lw.q_b || !lw.k_b || !lw.v_b || !lw.proj_b || !lw.fc1_b || !lw.fc2_b) return false;
    }

    st.close();
    // Pre-allocate shared weight dequant buffer (largest: 8960 * 1536 = 13.76M fp16 = 26.25 MiB)
    HIP_CHECK(hipMalloc(&w_tmp_f16_, static_cast<size_t>(VisionConfig::kFfnSize) * VisionConfig::kHiddenSize * sizeof(__half)));
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t fb = 0, tb = 0;
    HIP_CHECK(hipMemGetInfo(&fb, &tb));
    std::printf("Loaded Vision encoder (50 layers ViT-G/14) on GPU %d in %.2f s | max_img_tok=%d | GPU%d free=%zu MiB\n",
                dev_id_, load_s, max_image_tokens_, dev_id_, fb / (1024 * 1024));
    loaded_ = true;
    return true;
}

void VisionEncoder::ensure_scratch(int32_t n_tok, int32_t n_out) {
    if (n_tok <= cap_tok_ && n_out <= cap_out_) return;
    HIP_CHECK_THROW(hipSetDevice(dev_id_));
    auto f = [](auto *& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    f(x_buf_); f(x_alt_); f(norm_buf_); f(norm_f16_);
    f(q_buf_); f(k_buf_); f(v_buf_); f(attn_buf_); f(ffn_buf_);
    f(shuf_buf_); f(ad1_buf_); f(ad2_buf_); f(out_buf_);
    f(d_perm_); f(d_pos_w_); f(d_pos_h_); f(d_win_off_); f(d_win_end_);
    cap_tok_ = 0;
    cap_out_ = 0;

    const int32_t new_tok = n_tok;
    const int32_t new_out = n_out;
    constexpr int D = VisionConfig::kHiddenSize;
    constexpr int F = VisionConfig::kFfnSize;
    HIP_CHECK_THROW(hipMalloc(&x_buf_,     static_cast<size_t>(new_tok) * D * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&x_alt_,     static_cast<size_t>(new_tok) * D * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&norm_buf_,  static_cast<size_t>(new_tok) * D * sizeof(float)));
    const size_t nf16 = std::max(static_cast<size_t>(new_tok) * F, static_cast<size_t>(new_out) * VisionConfig::kOutDim);
    HIP_CHECK_THROW(hipMalloc(&norm_f16_,  nf16 * sizeof(__half)));
    HIP_CHECK_THROW(hipMalloc(&q_buf_,     static_cast<size_t>(new_tok) * D * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&k_buf_,     static_cast<size_t>(new_tok) * D * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&v_buf_,     static_cast<size_t>(new_tok) * D * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&attn_buf_,  static_cast<size_t>(new_tok) * D * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&ffn_buf_,   static_cast<size_t>(new_tok) * F * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&shuf_buf_,  static_cast<size_t>(new_out) * VisionConfig::kOutDim * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&ad1_buf_,   static_cast<size_t>(new_out) * VisionConfig::kAdapterDim * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&ad2_buf_,   static_cast<size_t>(new_out) * VisionConfig::kAdapterDim * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&out_buf_,   static_cast<size_t>(new_out) * VisionConfig::kLlmDim * sizeof(float)));
    HIP_CHECK_THROW(hipMalloc(&d_perm_,    static_cast<size_t>(new_tok) * sizeof(int32_t)));
    HIP_CHECK_THROW(hipMalloc(&d_pos_w_,   static_cast<size_t>(new_tok) * sizeof(int32_t)));
    HIP_CHECK_THROW(hipMalloc(&d_pos_h_,   static_cast<size_t>(new_tok) * sizeof(int32_t)));
    HIP_CHECK_THROW(hipMalloc(&d_win_off_, static_cast<size_t>(new_tok) * sizeof(int32_t)));
    HIP_CHECK_THROW(hipMalloc(&d_win_end_, static_cast<size_t>(new_tok) * sizeof(int32_t)));
    cap_tok_ = new_tok;
    cap_out_ = new_out;
}

bool VisionEncoder::encode_image_rgb(const uint8_t * rgb, int w, int h,
                                     std::vector<float> & out_embd, int32_t & out_n_tokens, std::string & err) {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    if (w <= 0 || h <= 0) { err = "invalid image dimensions"; return false; }

    auto t0 = std::chrono::steady_clock::now();
    constexpr int P  = VisionConfig::kPatchSize;   // 14
    constexpr int DS = VisionConfig::kMergeSize;   // 2
    constexpr int D  = VisionConfig::kHiddenSize;  // 1536
    constexpr int F  = VisionConfig::kFfnSize;     // 8960
    constexpr int S  = 3 * P * P;                  // 588
    constexpr int PG = VisionConfig::kPosGridSide; // 32

    int rw = 0, rh = 0;
    compute_grid_size(w, h, P * DS, max_image_tokens_, rw, rh);
    std::vector<uint8_t> resized(static_cast<size_t>(rw) * rh * 3);
    resize_rgb_lanczos3(rgb, w, h, resized.data(), rw, rh);

    const int grid_w = rw / P;
    const int grid_h = rh / P;
    const int n_tok  = grid_w * grid_h;
    const int n_out  = (grid_w / DS) * (grid_h / DS);
    out_n_tokens = n_out;

    // 1. Patchify on host -> normalize (pixel / 127.5 - 1.0) -> CHW patch linear via GPU WMMA.
    std::vector<__half> patches_f16(static_cast<size_t>(n_tok) * S);
    for (int py = 0; py < grid_h; ++py) {
        for (int px = 0; px < grid_w; ++px) {
            __half * dst = patches_f16.data() + static_cast<size_t>(py * grid_w + px) * S;
            for (int c = 0; c < 3; ++c) {
                for (int y = 0; y < P; ++y) {
                    const uint8_t * srow = resized.data() + static_cast<size_t>(py * P + y) * rw * 3 + px * P * 3;
                    for (int x = 0; x < P; ++x) {
                        const float v = static_cast<float>(srow[x * 3 + c]) * (2.0f / 255.0f) - 1.0f;
                        dst[(c * P + y) * P + x] = __float2half_rn(v);
                    }
                }
            }
        }
    }

    // 2. Bilinear resize of learned 32x32 pos_emb -> [grid_h, grid_w, D] (align_corners=false, swap_pos_wh=false for 1.5)
    std::vector<float> pos_emb(static_cast<size_t>(n_tok) * D);
    for (int gy = 0; gy < grid_h; ++gy) {
        const float fy = (grid_h == 1) ? 0.0f : (gy + 0.5f) * static_cast<float>(PG) / grid_h - 0.5f;
        const int y0 = std::max(0, std::min(PG - 1, static_cast<int>(std::floor(fy))));
        const int y1 = std::max(0, std::min(PG - 1, y0 + 1));
        const float wy = std::max(0.0f, std::min(1.0f, fy - std::floor(fy)));
        for (int gx = 0; gx < grid_w; ++gx) {
            const float fx = (grid_w == 1) ? 0.0f : (gx + 0.5f) * static_cast<float>(PG) / grid_w - 0.5f;
            const int x0 = std::max(0, std::min(PG - 1, static_cast<int>(std::floor(fx))));
            const int x1 = std::max(0, std::min(PG - 1, x0 + 1));
            const float wx = std::max(0.0f, std::min(1.0f, fx - std::floor(fx)));

            const float * p00 = h_pos_table_.data() + static_cast<size_t>(y0 * PG + x0) * D;
            const float * p01 = h_pos_table_.data() + static_cast<size_t>(y0 * PG + x1) * D;
            const float * p10 = h_pos_table_.data() + static_cast<size_t>(y1 * PG + x0) * D;
            const float * p11 = h_pos_table_.data() + static_cast<size_t>(y1 * PG + x1) * D;
            float * dst = pos_emb.data() + static_cast<size_t>(gy * grid_w + gx) * D;
            const float w00 = (1 - wy) * (1 - wx), w01 = (1 - wy) * wx, w10 = wy * (1 - wx), w11 = wy * wx;
            for (int d = 0; d < D; ++d) dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
        }
    }

    // 3. Build window permutations, 1-indexed RoPE positions, window bounds, and pixel-shuffle gather
    constexpr int WIN = VisionConfig::kWindowSize; // 32
    const int nwin_h = (grid_h + WIN - 1) / WIN;
    const int nwin_w = (grid_w + WIN - 1) / WIN;
    std::vector<int32_t> sp_perm, win_off(n_tok), win_end(n_tok);
    sp_perm.reserve(n_tok);
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            const int w0 = static_cast<int>(sp_perm.size());
            for (int hh = 0; hh < WIN; ++hh) {
                for (int ww = 0; ww < WIN; ++ww) {
                    const int gy = wy * WIN + hh;
                    const int gx = wx * WIN + ww;
                    if (gy < grid_h && gx < grid_w) sp_perm.push_back(gy * grid_w + gx);
                }
            }
            const int w1 = static_cast<int>(sp_perm.size());
            for (int i = w0; i < w1; ++i) { win_off[i] = w0; win_end[i] = w1; }
        }
    }
    std::vector<int32_t> rpos_w(n_tok), rpos_h(n_tok), inv_perm(n_tok);
    for (int i = 0; i < n_tok; ++i) {
        const int orig = sp_perm[i];
        rpos_w[i] = (orig % grid_w) + 1;
        rpos_h[i] = (orig / grid_w) + 1;
        inv_perm[orig] = i;
    }
    std::vector<int32_t> ds_perm;
    ds_perm.reserve(n_tok);
    for (int oy = 0; oy < grid_h / DS; ++oy)
        for (int ox = 0; ox < grid_w / DS; ++ox)
            for (int ry = 0; ry < DS; ++ry)
                for (int rx = 0; rx < DS; ++rx)
                    ds_perm.push_back((oy * DS + ry) * grid_w + (ox * DS + rx));

    // 4. Upload to GPU & execute 50 ViT layers + pixel shuffle + adapter + vision_projection
    HIP_CHECK_THROW(hipSetDevice(dev_id_));
    ensure_scratch(n_tok, n_out);

    PinnedStager * stager = ext_stager_;
    if (!stager) {
        if (!own_stager_.is_initialized()) own_stager_.init(dev_id_, 4ull * 1024 * 1024);
        stager = &own_stager_;
    }

    // Patch linear via GPU WMMA (reuses w_tmp_f16_ and norm_f16_)
    std::vector<__half> patch_w_f16(h_patch_w_.size());
    for (size_t i = 0; i < h_patch_w_.size(); ++i) patch_w_f16[i] = __float2half_rn(h_patch_w_[i]);
    stager->upload(stream_, norm_f16_, patches_f16.data(), patches_f16.size() * sizeof(__half));
    stager->upload(stream_, w_tmp_f16_, patch_w_f16.data(), patch_w_f16.size() * sizeof(__half));
    launch_vit_gemm_f16_wmma(norm_f16_, w_tmp_f16_, nullptr, x_alt_, n_tok, D, S, stream_);

    // Add pos_emb (upload into q_buf_ temporarily)
    stager->upload(stream_, q_buf_, pos_emb.data(), pos_emb.size() * sizeof(float));
    launch_vit_add_inplace(x_alt_, q_buf_, static_cast<int64_t>(n_tok) * D, stream_);

    // Permute into window-grouped order
    stager->upload(stream_, d_perm_, sp_perm.data(), n_tok * sizeof(int32_t));
    stager->upload(stream_, d_pos_w_, rpos_w.data(), n_tok * sizeof(int32_t));
    stager->upload(stream_, d_pos_h_, rpos_h.data(), n_tok * sizeof(int32_t));
    stager->upload(stream_, d_win_off_, win_off.data(), n_tok * sizeof(int32_t));
    stager->upload(stream_, d_win_end_, win_end.data(), n_tok * sizeof(int32_t));
    launch_vit_gather_rows(x_alt_, d_perm_, x_buf_, n_tok, D, stream_);

    // ln_pre (matches llama.cpp build_vit: pre_ln applied before blocks)
    launch_vit_layernorm(x_buf_, ln_pre_w_, ln_pre_b_, x_buf_, n_tok, D, VisionConfig::kLnEps, stream_);

    auto lin_q4 = [&](const VisionQ4Linear & wq, const __half * a_f16, const float * bias, float * dst) {
        launch_dequant_q4_1_to_f16(wq.packed, wq.scale, wq.min_val, w_tmp_f16_, wq.rows, wq.cols, stream_);
        launch_vit_gemm_f16_wmma(a_f16, w_tmp_f16_, bias, dst, n_tok, wq.rows, wq.cols, stream_);
    };
    auto lin_q8 = [&](const VisionQ8Linear & wq, const __half * a_f16, const float * bias, float * dst) {
        launch_dequant_q8_0_to_f16(wq.weight, wq.scale, w_tmp_f16_, wq.rows, wq.cols, stream_);
        launch_vit_gemm_f16_wmma(a_f16, w_tmp_f16_, bias, dst, n_tok, wq.rows, wq.cols, stream_);
    };

    for (int l = 0; l < VisionConfig::kNumLayers; ++l) {
        const auto & lw = layers_[l];
        const bool is_glob = VisionConfig::is_global_layer(l);

        // Attention sublayer
        launch_vit_layernorm(x_buf_, lw.norm1_w, lw.norm1_b, norm_buf_, n_tok, D, VisionConfig::kLnEps, stream_);
        launch_f32_to_f16(norm_buf_, norm_f16_, static_cast<int64_t>(n_tok) * D, stream_);
        lin_q4(lw.q, norm_f16_, lw.q_b, q_buf_);
        lin_q4(lw.k, norm_f16_, lw.k_b, k_buf_);
        lin_q8(lw.v, norm_f16_, lw.v_b, v_buf_);

        launch_vit_rope_2d_hf(q_buf_, k_buf_, d_pos_w_, d_pos_h_, n_tok, VisionConfig::kNumHeads, VisionConfig::kHeadDim, VisionConfig::kRopeTheta, stream_);
        launch_vit_attention(q_buf_, k_buf_, v_buf_, d_win_off_, d_win_end_, attn_buf_, n_tok, VisionConfig::kNumHeads, VisionConfig::kHeadDim, is_glob, stream_);

        launch_f32_to_f16(attn_buf_, norm_f16_, static_cast<int64_t>(n_tok) * D, stream_);
        lin_q4(lw.proj, norm_f16_, lw.proj_b, norm_buf_);
        launch_vit_add_inplace(x_buf_, norm_buf_, static_cast<int64_t>(n_tok) * D, stream_);

        // MLP sublayer
        launch_vit_layernorm(x_buf_, lw.norm2_w, lw.norm2_b, norm_buf_, n_tok, D, VisionConfig::kLnEps, stream_);
        launch_f32_to_f16(norm_buf_, norm_f16_, static_cast<int64_t>(n_tok) * D, stream_);
        lin_q4(lw.fc1, norm_f16_, lw.fc1_b, ffn_buf_);
        launch_vit_gelu_erf(ffn_buf_, static_cast<int64_t>(n_tok) * F, stream_);
        launch_f32_to_f16(ffn_buf_, norm_f16_, static_cast<int64_t>(n_tok) * F, stream_);
        lin_q8(lw.fc2, norm_f16_, lw.fc2_b, norm_buf_);
        launch_vit_add_inplace(x_buf_, norm_buf_, static_cast<int64_t>(n_tok) * D, stream_);
    }

    // ln_post + un-permute back to raster grid order
    launch_vit_layernorm(x_buf_, ln_post_w_, ln_post_b_, x_buf_, n_tok, D, VisionConfig::kLnEps, stream_);
    stager->upload(stream_, d_perm_, inv_perm.data(), n_tok * sizeof(int32_t));
    launch_vit_gather_rows(x_buf_, d_perm_, x_alt_, n_tok, D, stream_);

    // pixel-shuffle downsample [n_tok, 1536] -> [n_out, 6144]
    stager->upload(stream_, d_perm_, ds_perm.data(), n_tok * sizeof(int32_t));
    launch_vit_pixel_shuffle(x_alt_, d_perm_, shuf_buf_, n_out, D, DS, stream_);

    // adapter fc1 (6144->4096) -> gelu_erf -> fc2 (4096->4096) -> gelu_erf -> vision_projection (4096->6656)
    launch_f32_to_f16(shuf_buf_, norm_f16_, static_cast<int64_t>(n_out) * VisionConfig::kOutDim, stream_);
    launch_vit_gemm_f16_wmma(norm_f16_, mm_fc1_w_, nullptr, ad1_buf_, n_out, VisionConfig::kAdapterDim, VisionConfig::kOutDim, stream_);
    launch_vit_gelu_erf(ad1_buf_, static_cast<int64_t>(n_out) * VisionConfig::kAdapterDim, stream_);

    launch_f32_to_f16(ad1_buf_, norm_f16_, static_cast<int64_t>(n_out) * VisionConfig::kAdapterDim, stream_);
    launch_vit_gemm_f16_wmma(norm_f16_, mm_fc2_w_, nullptr, ad2_buf_, n_out, VisionConfig::kAdapterDim, VisionConfig::kAdapterDim, stream_);
    launch_vit_gelu_erf(ad2_buf_, static_cast<int64_t>(n_out) * VisionConfig::kAdapterDim, stream_);

    launch_f32_to_f16(ad2_buf_, norm_f16_, static_cast<int64_t>(n_out) * VisionConfig::kAdapterDim, stream_);
    launch_vit_gemm_f16_wmma(norm_f16_, mm_proj_w_, nullptr, out_buf_, n_out, VisionConfig::kLlmDim, VisionConfig::kAdapterDim, stream_);

    out_embd.resize(static_cast<size_t>(n_out) * VisionConfig::kLlmDim);
    stager->download(stream_, out_embd.data(), out_buf_, out_embd.size() * sizeof(float));
    stager->wait_all();
    HIP_CHECK_THROW(hipStreamSynchronize(stream_));

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[vision] %dx%d -> %dx%d (%d patches -> %d tok) encoded in %.1f ms\n",
                w, h, rw, rh, n_tok, n_out, ms);
    return true;
}

} // namespace museglimmer
