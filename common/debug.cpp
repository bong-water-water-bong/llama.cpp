#include "debug.h"

#include "common.h"
#include "log.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <regex>
#include <string>
#include <vector>

struct common_debug_cb_user_data::impl {
    std::vector<uint8_t>    data;
    std::vector<std::regex> tensor_filters;
    bool                    abort_on_nan{false};
};

common_debug_cb_user_data::common_debug_cb_user_data() : pimpl(std::make_unique<impl>()) {}
common_debug_cb_user_data::~common_debug_cb_user_data() = default;

common_debug_cb_user_data::common_debug_cb_user_data(common_params & params, const std::vector<std::string> & filter_patterns, bool abort_on_nan)
    : pimpl(std::make_unique<impl>())
{
    for (const auto & pattern : filter_patterns) {
        try {
            std::string anchored_pattern = "^" + pattern;
            pimpl->tensor_filters.emplace_back(anchored_pattern, std::regex::optimize);
        } catch (const std::regex_error & e) {
            throw std::runtime_error("Invalid regex pattern '" + pattern + "': " + e.what());
        }
    }
    pimpl->abort_on_nan = abort_on_nan;

    params.cb_eval           = common_debug_cb_eval;
    params.cb_eval_user_data = this;
}

static std::string common_ggml_ne_string(const ggml_tensor * t) {
    std::string str;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        str += std::to_string(t->ne[i]);
        if (i + 1 < GGML_MAX_DIMS) {
            str += ", ";
        }
    }
    return str;
}

static float common_ggml_get_float_value(const uint8_t * data,
                           ggml_type       type,
                           const size_t *  nb,
                           size_t          i0,
                           size_t          i1,
                           size_t          i2,
                           size_t          i3) {
    size_t i = i3 * nb[3] + i2 * nb[2] + i1 * nb[1] + i0 * nb[0];
    float  v;
    if (type == GGML_TYPE_F16) {
        v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[i]);
    } else if (type == GGML_TYPE_F32) {
        v = *(const float *) &data[i];
    } else if (type == GGML_TYPE_I64) {
        v = (float) *(const int64_t *) &data[i];
    } else if (type == GGML_TYPE_I32) {
        v = (float) *(const int32_t *) &data[i];
    } else if (type == GGML_TYPE_I16) {
        v = (float) *(const int16_t *) &data[i];
    } else if (type == GGML_TYPE_I8) {
        v = (float) *(const int8_t *) &data[i];
    } else if (type == GGML_TYPE_BF16) {
        v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) &data[i]);
    } else {
        GGML_ABORT("fatal error");
    }
    return v;
}

#define INDENT "    "

static void common_debug_print_tensor(uint8_t * data, ggml_type type, const int64_t * ne, const size_t * nb, int64_t n, bool abort_on_nan) {
    GGML_ASSERT(n > 0);
    float sum = 0;
    for (int64_t i3 = 0; i3 < ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < ne[0]; i0++) {
                    const float v = common_ggml_get_float_value(data, type, nb, i0, i1, i2, i3);
                    sum += v;
                }
            }
        }
    }
    for (int64_t i3 = 0; i3 < ne[3]; i3++) {
        LOG(INDENT "[\n");
        for (int64_t i2 = 0; i2 < ne[2]; i2++) {
            if (i2 == n && ne[2] > 2 * n) {
                LOG(INDENT INDENT "..., \n");
                i2 = ne[2] - n;
            }
            LOG(INDENT INDENT "[\n");
            for (int64_t i1 = 0; i1 < ne[1]; i1++) {
                if (i1 == n && ne[1] > 2 * n) {
                    LOG(INDENT INDENT INDENT "..., \n");
                    i1 = ne[1] - n;
                }
                LOG(INDENT INDENT INDENT "[");
                for (int64_t i0 = 0; i0 < ne[0]; i0++) {
                    if (i0 == n && ne[0] > 2 * n) {
                        LOG("   ..., ");
                        i0 = ne[0] - n;
                    }
                    const float v = common_ggml_get_float_value(data, type, nb, i0, i1, i2, i3);
                    LOG("%12.4f", v);
                    if (i0 < ne[0] - 1) {
                        LOG(", ");
                    }
                }
                LOG("  ],\n");
            }
            LOG(INDENT INDENT "],\n");
        }
        LOG(INDENT "]\n");
        LOG(INDENT "sum = %f\n", sum);
    }

    if (abort_on_nan) {
        if (std::isnan(sum)) {
            LOG("encountered NaN - aborting\n");
            exit(0);
        }
    }
}

/**
 * GGML operations callback during the graph execution.
 *
 * @param t current tensor
 * @param ask when ask is true, the scheduler wants to know if we are interested in data from this tensor
 *            if we return true, a follow-up call will be made with ask=false in which we can do the actual collection.
 *            see ggml_backend_sched_eval_callback
 * @param user_data user data to pass at each call back
 * @return true to receive data or continue the graph, false otherwise
 */
// LOOMGLM5 (local diagnostic, not for upstream): per-node dump for backend-vs-backend comparison.
// GGML_DUMP_DIR=<dir> writes one CSV row per node (sum, sumsq, fnv1a of raw bytes).
// GGML_DUMP_FULL=<regex> also writes each matching node as full f32 little-endian to <dir>/<seq>.f32.
static FILE * g_lm5_csv = nullptr;
static unsigned long long g_lm5_seq = 0;
static long long g_lm5_full_bytes = 0; // GGML_DUMP_FULL budget, so a 7587-node dump cannot fill /data
static void lm5_dump_node(const struct ggml_tensor * t, const uint8_t * data) {
    const char * dir = getenv("GGML_DUMP_DIR");
    if (!g_lm5_csv) {
        std::string p = std::string(dir) + "/nodes.csv";
        g_lm5_csv = fopen(p.c_str(), "w");
        if (g_lm5_csv) {
            fprintf(g_lm5_csv, "seq,name,op,type,ne0,ne1,ne2,ne3,nb0,nb1,nb2,nb3,offs,sum,sumsq,hash\n");
            setvbuf(g_lm5_csv, nullptr, _IOFBF, 1 << 20);
        }
    }
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < ggml_nbytes(t); ++i) { h ^= data[i]; h *= 1099511628211ULL; }
    const bool numeric = !ggml_is_quantized(t->type);
    double sum = 0.0, sumsq = 0.0;
    if (numeric) {
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const double v = common_ggml_get_float_value(data, t->type, t->nb, i0, i1, i2, i3);
            sum += v; sumsq += v * v;
        }
    }
    const char * full = getenv("GGML_DUMP_FULL");
    long long full_budget = 512LL * 1024 * 1024;
    if (const char * mb = getenv("GGML_DUMP_FULL_MB")) { full_budget = atoll(mb) * 1024LL * 1024LL; }
    if (full && full[0] && numeric && g_lm5_full_bytes < full_budget && std::regex_search(t->name, std::regex(full))) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/%llu.f32", dir, g_lm5_seq);
        FILE * f = fopen(path, "wb");
        if (f) {
            std::vector<float> row(t->ne[0]);
            for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    row[i0] = common_ggml_get_float_value(data, t->type, t->nb, i0, i1, i2, i3);
                }
                fwrite(row.data(), sizeof(float), row.size(), f);
            }
            fclose(f);
            g_lm5_full_bytes += (long long) row.size() * (long long) sizeof(float) * t->ne[1] * t->ne[2] * t->ne[3];
            if (g_lm5_full_bytes >= full_budget) {
                fprintf(stderr, "ggml_dump: full-dump budget of %lld MB reached at seq %llu, further nodes write CSV only\n",
                        full_budget / (1024 * 1024), g_lm5_seq);
            }
        }
    }
    if (g_lm5_csv) {
        std::string name = t->name;
        for (auto & c : name) if (c == 0x2c) c = 0x3b;
        // nb and view_offs are what tell two same-named VIEWs apart (offsets 0/4/8 into the 24-row
        // hc_mixes buffer); without them a name-keyed comparison pairs different tensors.
        fprintf(g_lm5_csv, "%llu,%s,%s,%s,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%.9g,%.9g,%llu\n",
                g_lm5_seq, name.c_str(), ggml_op_name(t->op), ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                (long long) t->nb[0], (long long) t->nb[1], (long long) t->nb[2], (long long) t->nb[3],
                (long long) t->view_offs, sum, sumsq, h);
    }
    ++g_lm5_seq;
}

bool common_debug_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    if (t == nullptr) {
        return true;
    }
    auto * cb_data = (common_debug_cb_user_data *) user_data;
    auto * pimpl = cb_data->pimpl.get();

    const struct ggml_tensor * src0 = t->src[0];
    const struct ggml_tensor * src1 = t->src[1];

    if (ask) {
        return true;  // Always retrieve data
    }

    // A backend can hand us a tensor whose sources it has already released -- the HRX runtime frees
    // fused intermediates while the graph runs -- so never format a name or a shape from a pointer
    // that has no buffer behind it. Measured: this callback segfaulted in common_ggml_ne_string()
    // at node 2144 of a 7587-node graph with src1 unbuffered.
    const bool src0_ok = src0 != nullptr && src0->buffer != nullptr;
    const bool src1_ok = src1 != nullptr && src1->buffer != nullptr;

    bool matches_filter = pimpl->tensor_filters.empty();

    if (!matches_filter) {
        for (const auto & filter : pimpl->tensor_filters) {
            if (std::regex_search(t->name, filter)) {
                matches_filter = true;
                break;
            }
        }
    }

    char src1_str[128] = { 0 };
    if (src1_ok) {
        snprintf(src1_str, sizeof(src1_str), "%s{%s}", src1->name, common_ggml_ne_string(src1).c_str());
    }

    if (matches_filter) {
        LOG("%s: %24s = (%s) %10s(%s{%s}, %s}) = {%s}\n", __func__, t->name, ggml_type_name(t->type),
            ggml_op_desc(t), src0_ok ? src0->name : "?",
            src0_ok ? common_ggml_ne_string(src0).c_str() : "?",
            src1_ok ? src1_str : "", common_ggml_ne_string(t).c_str());
    }

    if (t->buffer == nullptr) {
        return true;  // nothing to read from, and asking the scheduler to stop would abort the run
    }
    const bool is_host = ggml_backend_buffer_is_host(t->buffer);

    if (!is_host) {
        auto n_bytes = ggml_nbytes(t);
        pimpl->data.resize(n_bytes);
        ggml_backend_tensor_get(t, pimpl->data.data(), 0, n_bytes);
    }

    if (!ggml_is_quantized(t->type) && matches_filter) {
        uint8_t * data = is_host ? (uint8_t *) t->data : pimpl->data.data();
        common_debug_print_tensor(data, t->type, t->ne, t->nb, 3, pimpl->abort_on_nan);
    }

    if (getenv("GGML_DUMP_DIR") != nullptr) {
        lm5_dump_node(t, is_host ? (const uint8_t *) t->data : pimpl->data.data());
    }

    return true;
}
