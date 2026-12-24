// coupled_des_3tier.cpp — Clean-room 3-Tier (Hospital ED Offload -> Ambulance -> Fire) C++20 DES engine.
// Features: SplitMix64 multi-stream CRN (fire / med / ed), zero mutable globals, 4-ary heap,
// O(1) lazy utilization integrals, finite M/G/c_ed hospital offload boarding & ramping queue,
// non-preemptive ALS/BLS priority queue, endogenous handoff lock-in, recall, and Coupled-SCOR.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

namespace {

constexpr int MAX_STATIONS = 512;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline double uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline double exp1() {
        double u = uniform();
        if (u < 1e-15) u = 1e-15;
        return -std::log(u);
    }
};

enum EvType : uint8_t {
    EV_ARR_FIRE = 0,
    EV_ARR_MED = 1,
    EV_REL_FIRE = 2,
    EV_REL_MED = 3,
    EV_CHECK_RECALL = 4,
    EV_MED_ARRIVE_ED = 5,
    EV_REL_ED_BAY = 6,
    EV_ARR_ED_BG = 7,
    EV_ARR_PERT = 8,
};

struct Event {
    double t;
    uint32_t obj_id;
    uint32_t tag; // low 4 bits = EvType, upper 28 bits = gen
    inline EvType type() const { return static_cast<EvType>(tag & 15U); }
    inline uint32_t gen() const { return tag >> 4; }
    bool operator>(const Event& o) const {
        if (t != o.t) return t > o.t;
        if (obj_id != o.obj_id) return obj_id > o.obj_id;
        return tag > o.tag;
    }
};

inline uint32_t make_tag(EvType tp, uint32_t g) {
    return (static_cast<uint32_t>(tp) & 15U) | (g << 4);
}

struct AliasTable {
    int n = 0;
    std::vector<double> prob;
    std::vector<int> alias;
    void build(const float* weights, int len) {
        n = len;
        prob.assign(n, 1.0);
        alias.assign(n, 0);
        if (n <= 0) return;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += std::max(0.0f, weights[i]);
        std::vector<double> scaled(n);
        if (sum > 0.0) {
            for (int i = 0; i < n; ++i) scaled[i] = std::max(0.0f, weights[i]) * n / sum;
        } else {
            for (int i = 0; i < n; ++i) scaled[i] = 1.0;
        }
        std::vector<int> small, large;
        small.reserve(n);
        large.reserve(n);
        for (int i = 0; i < n; ++i) {
            if (scaled[i] < 1.0) small.push_back(i);
            else large.push_back(i);
        }
        while (!small.empty() && !large.empty()) {
            int l = small.back(); small.pop_back();
            int g = large.back(); large.pop_back();
            prob[l] = scaled[l];
            alias[l] = g;
            scaled[g] = (scaled[g] + scaled[l]) - 1.0;
            if (scaled[g] < 1.0) small.push_back(g);
            else large.push_back(g);
        }
        while (!large.empty()) { prob[large.back()] = 1.0; large.pop_back(); }
        while (!small.empty()) { prob[small.back()] = 1.0; small.pop_back(); }
    }
    inline int sample(SplitMix64& rng) const {
        if (n <= 1) return 0;
        uint64_t r = rng.next_u64();
        int col = static_cast<int>((r & 0xFFFFFFFFULL) % static_cast<uint64_t>(n));
        double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
        return (u < prob[col]) ? col : alias[col];
    }
};

struct MinHeap4 {
    std::vector<Event> a;
    MinHeap4() { a.reserve(8192); }
    inline bool empty() const { return a.empty(); }
    inline const Event& top() const { return a[0]; }
    inline void push(const Event& e) {
        size_t i = a.size();
        a.push_back(e);
        while (i > 0) {
            size_t p = (i - 1) >> 2;
            if (!(a[p] > a[i])) break;
            std::swap(a[p], a[i]);
            i = p;
        }
    }
    inline Event pop_top() {
        Event out = a[0];
        size_t n = a.size() - 1;
        if (n > 0) {
            a[0] = a[n];
            a.pop_back();
            size_t i = 0;
            while (true) {
                size_t c = (i << 2) + 1;
                if (c >= n) break;
                size_t best = c;
                size_t end = std::min(n, c + 4);
                for (size_t j = c + 1; j < end; ++j) {
                    if (a[best] > a[j]) best = j;
                }
                if (!(a[i] > a[best])) break;
                std::swap(a[i], a[best]);
                i = best;
            }
        } else {
            a.pop_back();
        }
        return out;
    }
};

struct WaitingFireSlot {
    double arrival_t;
    int32_t zone;
    uint8_t is_first;
    uint64_t call_id;
};

struct WaitingMedCall {
    double arrival_t;
    double t_fire_arr;
    uint64_t call_id;
    uint32_t fire_occ_id;
    int32_t zone;
    uint8_t is_als;
    uint8_t svi_bin;
    uint8_t wsvi_bin;
    uint8_t has_fire;
};

struct FireOcc {
    int32_t station;
    uint32_t gen;
    double base_release_t;
    uint64_t med_call_id;
    bool active;
};

struct MedOcc {
    int32_t station;
    double hosp_arr_t;
    bool active;
};

struct WaitingEdRamp {
    double hosp_arr_t;
    uint32_t med_occ_id;
    uint8_t is_ems;
};

struct EdOcc {
    uint32_t med_occ_id;
    uint8_t is_ems;
    bool active;
};

inline double nhpp_next_arrival(
    double t_now,
    double base_rate,
    const float* diurnal_24,
    bool is_flat,
    double scale,
    SplitMix64& rng,
    double t_horizon
) {
    if (base_rate <= 0.0 || scale <= 0.0) return t_horizon + 1e9;
    if (is_flat) {
        double t_next = t_now + rng.exp1() / (base_rate * scale);
        return (t_next < t_horizon) ? t_next : (t_horizon + 1e9);
    }
    double rem = rng.exp1();
    double t = t_now;
    for (int step = 0; step < 2000; ++step) {
        if (t >= t_horizon) return t_horizon + 1e9;
        int hour_idx = static_cast<int>(std::floor(t)) % 24;
        if (hour_idx < 0) hour_idx += 24;
        double rate = base_rate * static_cast<double>(diurnal_24[hour_idx]) * scale;
        double next_h = std::floor(t) + 1.0;
        double dt = next_h - t;
        if (rate > 0.0) {
            double haz = rate * dt;
            if (rem <= haz) {
                return t + rem / rate;
            }
            rem -= haz;
        }
        t = next_h;
    }
    return t_horizon + 1e9;
}

inline double sample_pool(const float* pool, int n, SplitMix64& rng) {
    if (n <= 0) return 0.25;
    int idx = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(n));
    return static_cast<double>(pool[idx]);
}

inline double clinical_survival(double tau_hr, double alpha_als_per_min) {
    double tau_min = tau_hr * 60.0;
    double x = std::max(0.0, tau_min - 1.0);
    return std::exp(-alpha_als_per_min * x);
}

} // namespace

extern "C" {

struct SimConfig3Tier {
    int32_t K;
    int32_t S_f;
    int32_t S_m;
    int32_t policy;              // 0=Sep, 1=PartialFR, 2=FullFR, 3=FireMedic, 4=Guardrail, 5=Coupled-SCOR
    int32_t loss_mode;           // 0=Queue, 1=Loss
    int32_t enable_handoff_lockin;
    int32_t enable_recall;
    int32_t pure_ctmc_service;   // 1 => bypass turnout+travel+ED (exact M/M/c parity mode)
    int32_t use_3tier_ed;        // 1 => explicit Tier-3 Hospital ED bay queue
    int32_t ed_bays;             // number of hospital offload bays C_ED
    int32_t amb_als_reserve;
    int32_t guardrail_min_free_f;

    double T_warmup;
    double T_sim;
    uint64_t seed;

    double Lambda_f;
    double Lambda_m;
    double Lambda_ma;
    double Lambda_mb;
    double stress_f;
    double stress_m;
    double srv_scale_f;
    double srv_scale_m;

    double ed_bg_rate_hr;        // exogenous non-EMS ED boarding arrivals/hr
    double ed_srv_scale;         // scale multiplier on ED offload duration pool
    double ed_trans_prob;        // probability medical transport requires ED offload
    double t_turnout_f;
    double t_turnout_m;
    double handoff_lockin_hr;
    double recall_cancel_prob;

    double alpha_als_per_min;
    double bls_clinical_weight;
    double lambda_eq;
    double scor_shadow_scale;
    double scor_local_alpha;

    int32_t n_turn_f;
    int32_t n_turn_m;
    int32_t n_srv_ff;
    int32_t n_srv_fm;
    int32_t n_srv_ma_pre;        // pre-hospital (scene+transport) ALS pool
    int32_t n_srv_mb_pre;        // pre-hospital BLS pool
    int32_t n_ed_offload;        // hospital ED offload pool (hospital_dttm -> available_dttm)
    int32_t pert_station_idx;    // optional micro-perturbation station (-1 disabled)
    double pert_extra_rate_hr;   // optional Poisson extra FR-equivalent arrival rate/hr at pert_station_idx
};

struct SimInputs3Tier {
    const int32_t* cap_f;
    const int32_t* cap_m;
    const int32_t* pref_sf;
    const int32_t* pref_sm;
    const float* t_sf_zone;
    const float* t_sm_zone;
    const float* diurnal_f;
    const float* diurnal_m;
    const float* frac_j_f;
    const float* frac_j_ma;
    const float* frac_j_mb;
    const float* fire_engine_pmf;
    const float* zone_svi;
    const float* shadow_pi_f;
    const uint8_t* trained_f;
    const float* turn_pool_f;
    const float* turn_pool_m;
    const float* srv_pool_ff;
    const float* srv_pool_fm;
    const float* srv_pool_ma_pre;
    const float* srv_pool_mb_pre;
    const float* ed_offload_pool;
};

struct SimResult3Tier {
    int64_t n_fire_calls;
    int64_t n_fire_blocked;
    int64_t n_als_calls;
    int64_t n_bls_calls;
    int64_t n_med_blocked;
    int64_t n_fr_dispatched;
    int64_t n_fr_recalled;
    int64_t n_fr_pinned;
    int64_t n_ed_ems_arrivals;

    double fire_resp_mean_hr;
    double fire_resp_p90_hr;
    double fire_gt6m_frac;
    double fire_gt8m_frac;
    double fire_wait_mean_hr;
    double rho_f;
    double fire_locked_unit_hr_frac;

    double als_first_resp_mean_hr;
    double als_first_resp_p90_hr;
    double als_amb_resp_mean_hr;
    double als_gt8m_frac;
    double bls_first_resp_mean_hr;
    double med_wait_mean_hr;
    double med_held_gt5m_frac;
    double rho_m;

    // Explicit Tier-3 ED offload metrics
    double rho_ed;
    double ed_wall_wait_mean_min;
    double ed_offload_total_mean_min;
    double ed_wall_gt30m_frac;
    double amb_cycle_total_mean_min;

    double als_survival_mean;
    double als_svi_low_resp_min;
    double als_svi_high_resp_min;
    double svi_equity_gap_min;
    double fire_svi_low_gt6m_pct;
    double fire_svi_high_gt6m_pct;
    double fire_svi_low_resp_min;
    double fire_svi_high_resp_min;
    double als_svi_low_surv;
    double als_svi_high_surv;

    int64_t n_als_queued_end;
    int64_t n_bls_queued_end;
    int64_t n_fire_queued_end;
    int32_t unit_conservation_ok;
    double wall_ms;

    double als_svi_wq1_resp_min;
    double als_svi_wq4_resp_min;
    double fire_svi_wq1_gt6m_pct;
    double fire_svi_wq4_gt6m_pct;
};

int32_t run_coupled_des_3tier(
    const SimConfig3Tier* cfg,
    const SimInputs3Tier* inp,
    SimResult3Tier* out,
    double* station_busy_hr_f_out,
    int64_t* station_fr_disp_out
) {
    if (!cfg || !inp || !out) return -1;
    if (cfg->S_f <= 0 || cfg->S_f > MAX_STATIONS || cfg->S_m <= 0 || cfg->S_m > MAX_STATIONS || cfg->K <= 0) {
        return -2;
    }

    const int K = cfg->K;
    const int Sf = cfg->S_f;
    const int Sm = cfg->S_m;
    const double Tw = std::max(0.0, cfg->T_warmup);
    const double Tm = std::max(1e-6, cfg->T_sim);
    const double Tend = Tw + Tm;

    std::memset(out, 0, sizeof(SimResult3Tier));
    auto t_wall0 = std::chrono::steady_clock::now();

    // Dedicated independent arrival vs service/ED streams for exact policy invariance
    SplitMix64 rng_arr_f(cfg->seed ^ 0x243F6A8885A308D3ULL);
    SplitMix64 rng_arr_m(cfg->seed ^ 0x13198A2E03707344ULL);
    SplitMix64 rng_fire(cfg->seed ^ 0xA0761D6478BD642FULL);
    SplitMix64 rng_med(cfg->seed ^ 0xE7037ED1A0B428DBULL);
    SplitMix64 rng_ed(cfg->seed ^ 0x517CC1B727220A95ULL);

    bool flat_f = true, flat_m = true;
    for (int h = 0; h < 24; ++h) {
        if (std::abs(inp->diurnal_f[h] - 1.0f) > 1e-6f) flat_f = false;
        if (std::abs(inp->diurnal_m[h] - 1.0f) > 1e-6f) flat_m = false;
    }

    AliasTable alias_f, alias_ma, alias_mb, alias_pmf;
    alias_f.build(inp->frac_j_f, K);
    alias_ma.build(inp->frac_j_ma, K);
    alias_mb.build(inp->frac_j_mb, K);
    alias_pmf.build(inp->fire_engine_pmf, 6);

    // Within-city SVI quartiles (Q1 <= 25th pct, Q4 >= 75th pct)
    std::vector<uint8_t> wsvi_bin_zone(K, 1);
    if (K >= 4) {
        std::vector<double> sv_sorted(K);
        for (int j = 0; j < K; ++j) sv_sorted[j] = static_cast<double>(inp->zone_svi[j]);
        std::sort(sv_sorted.begin(), sv_sorted.end());
        if (sv_sorted.back() > sv_sorted.front() + 1e-6) {
            auto q_lin = [&](double p) -> double {
                double idx = p * static_cast<double>(K - 1);
                size_t lo = static_cast<size_t>(std::floor(idx));
                size_t hi = std::min(static_cast<size_t>(K - 1), lo + 1);
                double frac = idx - static_cast<double>(lo);
                return sv_sorted[lo] * (1.0 - frac) + sv_sorted[hi] * frac;
            };
            double wq25 = q_lin(0.25), wq75 = q_lin(0.75);
            for (int j = 0; j < K; ++j) {
                double v = static_cast<double>(inp->zone_svi[j]);
                if (v <= wq25 + 1e-9) wsvi_bin_zone[j] = 0;
                else if (v >= wq75 - 1e-9) wsvi_bin_zone[j] = 2;
            }
        }
    }

    const int nbr_k = std::min(5, Sf);
    std::vector<int32_t> nbr_sf;
    if (cfg->policy == 5) {
        nbr_sf.assign(Sf * 5, -1);
        std::vector<int32_t> st_home_z(Sf, 0);
        for (int s = 0; s < Sf; ++s) {
            int best_z = 0;
            float best_t = inp->t_sf_zone[s * K];
            for (int j = 1; j < K; ++j) {
                if (inp->t_sf_zone[s * K + j] < best_t) {
                    best_t = inp->t_sf_zone[s * K + j];
                    best_z = j;
                }
            }
            st_home_z[s] = best_z;
        }
        std::vector<std::pair<float, int>> tmp(Sf);
        for (int s = 0; s < Sf; ++s) {
            int zh = st_home_z[s];
            for (int u = 0; u < Sf; ++u) {
                tmp[u] = {inp->t_sf_zone[u * K + zh], u};
            }
            std::partial_sort(tmp.begin(), tmp.begin() + nbr_k, tmp.end());
            for (int r = 0; r < nbr_k; ++r) nbr_sf[s * 5 + r] = tmp[r].second;
        }
    }

    std::vector<double> nearest_amb_hr(K, 0.25);
    for (int j = 0; j < K; ++j) {
        int s0 = inp->pref_sm[j * Sm];
        nearest_amb_hr[j] = static_cast<double>(inp->t_sm_zone[s0 * K + j]);
    }

    std::vector<int32_t> free_f(Sf), free_m(Sm);
    std::vector<double> st_busy_hr_f(Sf, 0.0), st_last_upd_f(Sf, 0.0);
    std::vector<int32_t> st_busy_cnt_f(Sf, 0);
    std::vector<int64_t> st_fr_disp(Sf, 0);

    int32_t total_cap_f = 0, total_free_f = 0, total_free_trained_f = 0;
    for (int s = 0; s < Sf; ++s) {
        free_f[s] = std::max(0, inp->cap_f[s]);
        total_cap_f += free_f[s];
        total_free_f += free_f[s];
        if (inp->trained_f[s]) total_free_trained_f += free_f[s];
    }
    int32_t total_cap_m = 0, total_free_m = 0;
    for (int s = 0; s < Sm; ++s) {
        free_m[s] = std::max(0, inp->cap_m[s]);
        total_cap_m += free_m[s];
        total_free_m += free_m[s];
    }

    const bool use_ed = (cfg->use_3tier_ed != 0 && cfg->ed_bays > 0 && cfg->pure_ctmc_service == 0);
    const int32_t total_cap_ed = use_ed ? std::max(1, cfg->ed_bays) : 0;
    int32_t total_free_ed = total_cap_ed;

    double mean_fm_srv = 0.0;
    for (int i = 0; i < cfg->n_srv_fm; ++i) mean_fm_srv += inp->srv_pool_fm[i];
    mean_fm_srv = (cfg->n_srv_fm > 0 ? mean_fm_srv / cfg->n_srv_fm : 0.25) * cfg->srv_scale_f;

    double mean_ma_pre = 0.0;
    for (int i = 0; i < cfg->n_srv_ma_pre; ++i) mean_ma_pre += inp->srv_pool_ma_pre[i];
    mean_ma_pre = (cfg->n_srv_ma_pre > 0 ? mean_ma_pre / cfg->n_srv_ma_pre : 0.65) * cfg->srv_scale_m;

    double mean_ed_srv = 0.0;
    for (int i = 0; i < cfg->n_ed_offload; ++i) mean_ed_srv += inp->ed_offload_pool[i];
    mean_ed_srv = (cfg->n_ed_offload > 0 ? mean_ed_srv / cfg->n_ed_offload : 0.45) * cfg->ed_srv_scale;

    MinHeap4 pq;
    std::vector<FireOcc> fire_occs;
    std::vector<MedOcc> med_occs;
    std::vector<EdOcc> ed_occs;
    fire_occs.reserve(16384);
    med_occs.reserve(65536);
    ed_occs.reserve(65536);

    std::queue<WaitingFireSlot> fire_q;
    std::queue<WaitingMedCall> als_q, bls_q;
    std::queue<WaitingEdRamp> ed_ramp_q;

    double last_int_t = 0.0;
    double area_busy_f = 0.0, area_busy_m = 0.0, area_busy_ed = 0.0;
    double locked_unit_hr = 0.0;
    double ewma_als_wait_hr = 0.0;
    double ewma_bls_wait_hr = 0.0;
    double ewma_ed_wait_hr = 0.0;

    std::vector<double> fire_resp_samples, als_first_samples;
    fire_resp_samples.reserve(16384);
    als_first_samples.reserve(32768);

    double fire_resp_sum = 0.0, fire_wait_sum = 0.0;
    int64_t fire_resp_cnt = 0, fire_gt6m = 0, fire_gt8m = 0;
    double als_first_sum = 0.0, als_amb_sum = 0.0, als_surv_sum = 0.0;
    int64_t als_resp_cnt = 0, als_amb_cnt = 0, als_gt8m = 0;
    double bls_first_sum = 0.0;
    int64_t bls_resp_cnt = 0;
    double med_wait_sum = 0.0, amb_cycle_sum = 0.0;
    int64_t med_wait_cnt = 0, med_held_gt5m = 0, amb_cycle_cnt = 0;
    double ed_wall_wait_sum = 0.0, ed_total_sum = 0.0;
    int64_t ed_ems_cnt = 0, ed_wall_gt30m = 0;
    double svi_low_sum = 0.0, svi_high_sum = 0.0;
    double svi_low_surv_sum = 0.0, svi_high_surv_sum = 0.0;
    int64_t svi_low_cnt = 0, svi_high_cnt = 0;
    double f_svi_low_sum = 0.0, f_svi_high_sum = 0.0;
    int64_t f_svi_low_cnt = 0, f_svi_high_cnt = 0, f_svi_low_gt6 = 0, f_svi_high_gt6 = 0;
    double svi_wq1_sum = 0.0, svi_wq4_sum = 0.0;
    int64_t svi_wq1_cnt = 0, svi_wq4_cnt = 0;
    int64_t f_svi_wq1_cnt = 0, f_svi_wq4_cnt = 0, f_svi_wq1_gt6 = 0, f_svi_wq4_gt6 = 0;
    SplitMix64 rng_pert(cfg->seed ^ 0xCAFEBABE12345678ULL);
    const bool use_pert = (cfg->pert_station_idx >= 0 && cfg->pert_station_idx < Sf && cfg->pert_extra_rate_hr > 0.0);

    uint64_t seq_counter = 1;
    uint64_t call_id_counter = 1;

    auto update_integrals = [&](double t_new) {
        if (t_new > last_int_t) {
            double a = std::max(last_int_t, Tw);
            double b = std::min(t_new, Tend);
            if (b > a) {
                double dt = b - a;
                area_busy_f += static_cast<double>(total_cap_f - total_free_f) * dt;
                area_busy_m += static_cast<double>(total_cap_m - total_free_m) * dt;
                if (use_ed) {
                    area_busy_ed += static_cast<double>(total_cap_ed - total_free_ed) * dt;
                }
            }
            last_int_t = t_new;
        }
    };

    auto flush_station_f = [&](int s, double now_t) {
        double prev = st_last_upd_f[s];
        if (now_t > prev) {
            double a = std::max(prev, Tw);
            double b = std::min(now_t, Tend);
            if (b > a && st_busy_cnt_f[s] > 0) {
                st_busy_hr_f[s] += static_cast<double>(st_busy_cnt_f[s]) * (b - a);
            }
            st_last_upd_f[s] = now_t;
        }
    };

    auto pick_fire_station = [&](int zone, bool require_trained) -> int {
        if (require_trained) {
            if (total_free_trained_f <= 0) return -1;
        } else {
            if (total_free_f <= 0) return -1;
        }
        const int32_t* row = &inp->pref_sf[zone * Sf];
        for (int r = 0; r < Sf; ++r) {
            int s = row[r];
            if (free_f[s] > 0 && (!require_trained || inp->trained_f[s])) return s;
        }
        return -1;
    };

    auto pick_med_station = [&](int zone, bool is_als) -> int {
        if (total_free_m <= 0) return -1;
        if (!is_als && total_free_m <= cfg->amb_als_reserve) return -1;
        const int32_t* row = &inp->pref_sm[zone * Sm];
        for (int r = 0; r < Sm; ++r) {
            int s = row[r];
            if (free_m[s] > 0) return s;
        }
        return -1;
    };

    auto local_free_fire_around = [&](int s_center) -> int {
        int cnt = 0;
        for (int r = 0; r < nbr_k; ++r) {
            int s = nbr_sf[s_center * 5 + r];
            if (s >= 0) cnt += free_f[s];
        }
        return cnt;
    };

    auto dispatch_fire_unit_to_fire = [&](int s, int zone, double arr_t, double now_t, bool is_first) {
        flush_station_f(s, now_t);
        free_f[s]--;
        total_free_f--;
        if (inp->trained_f[s]) total_free_trained_f--;
        st_busy_cnt_f[s]++;

        double wait_hr = now_t - arr_t;
        double turn = (cfg->n_turn_f > 0) ? sample_pool(inp->turn_pool_f, cfg->n_turn_f, rng_fire) : cfg->t_turnout_f;
        double trav = static_cast<double>(inp->t_sf_zone[s * K + zone]);
        double srv = cfg->pure_ctmc_service
            ? (rng_fire.exp1() * (cfg->n_srv_ff > 0 ? static_cast<double>(inp->srv_pool_ff[0]) : 0.25) * cfg->srv_scale_f)
            : (sample_pool(inp->srv_pool_ff, cfg->n_srv_ff, rng_fire) * cfg->srv_scale_f);
        double resp_hr = wait_hr + (cfg->pure_ctmc_service ? 0.0 : (turn + trav));
        double rel_t = now_t + (cfg->pure_ctmc_service ? srv : (turn + trav + srv));

        if (is_first && arr_t >= Tw) {
            fire_resp_sum += resp_hr;
            fire_wait_sum += wait_hr;
            fire_resp_cnt++;
            fire_resp_samples.push_back(resp_hr);
            if (resp_hr > 6.0 / 60.0) fire_gt6m++;
            if (resp_hr > 8.0 / 60.0) fire_gt8m++;
            double z_svi = static_cast<double>(inp->zone_svi[zone]);
            if (z_svi < 0.25) {
                f_svi_low_sum += resp_hr * 60.0;
                f_svi_low_cnt++;
                if (resp_hr > 6.0 / 60.0) f_svi_low_gt6++;
            } else if (z_svi >= 0.75) {
                f_svi_high_sum += resp_hr * 60.0;
                f_svi_high_cnt++;
                if (resp_hr > 6.0 / 60.0) f_svi_high_gt6++;
            }
            if (wsvi_bin_zone[zone] == 0) {
                f_svi_wq1_cnt++;
                if (resp_hr > 6.0 / 60.0) f_svi_wq1_gt6++;
            } else if (wsvi_bin_zone[zone] == 2) {
                f_svi_wq4_cnt++;
                if (resp_hr > 6.0 / 60.0) f_svi_wq4_gt6++;
            }
        }

        uint32_t occ_id = static_cast<uint32_t>(fire_occs.size());
        fire_occs.push_back(FireOcc{s, 1, rel_t, 0, true});
        pq.push(Event{rel_t, occ_id, make_tag(EV_REL_FIRE, 1)});
    };

    auto start_ed_bay_service = [&](double now_t, double arr_t, uint32_t med_occ_id, uint8_t is_ems) {
        total_free_ed--;
        double ed_srv = sample_pool(inp->ed_offload_pool, cfg->n_ed_offload, rng_ed) * cfg->ed_srv_scale;
        if (cfg->ed_srv_scale <= 0.0) ed_srv = 0.01;
        double rel_ed_t = now_t + ed_srv;
        double wall_w_hr = now_t - arr_t;
        if (is_ems && arr_t >= Tw) {
            out->n_ed_ems_arrivals++;
            ed_ems_cnt++;
            ed_wall_wait_sum += wall_w_hr;
            ed_total_sum += (rel_ed_t - arr_t);
            if ((rel_ed_t - arr_t) > 0.50) ed_wall_gt30m++;
            ewma_ed_wait_hr = 0.90 * ewma_ed_wait_hr + 0.10 * wall_w_hr;
        }
        uint32_t e_id = static_cast<uint32_t>(ed_occs.size());
        ed_occs.push_back(EdOcc{med_occ_id, is_ems, true});
        pq.push(Event{rel_ed_t, e_id, make_tag(EV_REL_ED_BAY, 1)});
    };

    auto dispatch_med_unit = [&](int sm, const WaitingMedCall& mc, double now_t, bool from_queue) {
        free_m[sm]--;
        total_free_m--;
        double wait_hr = now_t - mc.arrival_t;
        if (mc.is_als) ewma_als_wait_hr = 0.90 * ewma_als_wait_hr + 0.10 * wait_hr;
        else ewma_bls_wait_hr = 0.90 * ewma_bls_wait_hr + 0.10 * wait_hr;

        double turn = (cfg->n_turn_m > 0) ? sample_pool(inp->turn_pool_m, cfg->n_turn_m, rng_med) : cfg->t_turnout_m;
        double trav = static_cast<double>(inp->t_sm_zone[sm * K + mc.zone]);
        double srv_pre = cfg->pure_ctmc_service
            ? (rng_med.exp1() * (mc.is_als ? mean_ma_pre : 0.5))
            : ((mc.is_als ? sample_pool(inp->srv_pool_ma_pre, cfg->n_srv_ma_pre, rng_med)
                          : sample_pool(inp->srv_pool_mb_pre, cfg->n_srv_mb_pre, rng_med)) * cfg->srv_scale_m);
        double t_amb_arr = now_t + (cfg->pure_ctmc_service ? 0.0 : (turn + trav));

        uint32_t m_occ_id = static_cast<uint32_t>(med_occs.size());
        med_occs.push_back(MedOcc{sm, now_t, true});

        if (use_ed && (rng_ed.uniform() < cfg->ed_trans_prob)) {
            double hosp_arr_t = now_t + turn + trav + srv_pre;
            pq.push(Event{hosp_arr_t, m_occ_id, make_tag(EV_MED_ARRIVE_ED, 1)});
        } else {
            double amb_rel_t = now_t + (cfg->pure_ctmc_service ? srv_pre : (turn + trav + srv_pre));
            pq.push(Event{amb_rel_t, m_occ_id, make_tag(EV_REL_MED, 1)});
        }

        double amb_only_resp_hr = t_amb_arr - mc.arrival_t;
        double eff_first_resp_hr = amb_only_resp_hr;
        if (mc.has_fire && mc.t_fire_arr < t_amb_arr) {
            eff_first_resp_hr = mc.t_fire_arr - mc.arrival_t;
        }

        if (from_queue && mc.has_fire) {
            FireOcc& fo = fire_occs[mc.fire_occ_id];
            if (fo.active && fo.med_call_id == mc.call_id) {
                double t_f_arr = mc.t_fire_arr;
                if (cfg->enable_recall && (t_amb_arr < t_f_arr - (30.0 / 3600.0)) && (now_t < t_f_arr)) {
                    double cancel_t = std::max(now_t, t_amb_arr);
                    if (rng_med.uniform() < cfg->recall_cancel_prob) {
                        fo.gen++;
                        pq.push(Event{cancel_t, mc.fire_occ_id, make_tag(EV_CHECK_RECALL, fo.gen)});
                    }
                } else if (cfg->enable_handoff_lockin) {
                    double new_rel = std::max(fo.base_release_t, t_amb_arr + cfg->handoff_lockin_hr);
                    if (new_rel > fo.base_release_t + 1e-9) {
                        double added = new_rel - fo.base_release_t;
                        fo.base_release_t = new_rel;
                        fo.gen++;
                        pq.push(Event{new_rel, mc.fire_occ_id, make_tag(EV_REL_FIRE, fo.gen)});
                        if (mc.arrival_t >= Tw) {
                            out->n_fr_pinned++;
                            locked_unit_hr += added;
                        }
                    }
                }
            }
        }

        if (mc.arrival_t >= Tw) {
            med_wait_sum += wait_hr;
            med_wait_cnt++;
            if (wait_hr > 5.0 / 60.0) med_held_gt5m++;

            if (mc.is_als) {
                als_first_sum += eff_first_resp_hr;
                als_amb_sum += amb_only_resp_hr;
                als_resp_cnt++;
                als_amb_cnt++;
                als_first_samples.push_back(eff_first_resp_hr);
                if (eff_first_resp_hr > 8.0 / 60.0) als_gt8m++;
                double surv_call = clinical_survival(eff_first_resp_hr, cfg->alpha_als_per_min);
                als_surv_sum += surv_call;
                if (mc.svi_bin == 0) {
                    svi_low_sum += eff_first_resp_hr * 60.0;
                    svi_low_surv_sum += surv_call;
                    svi_low_cnt++;
                } else if (mc.svi_bin == 2) {
                    svi_high_sum += eff_first_resp_hr * 60.0;
                    svi_high_surv_sum += surv_call;
                    svi_high_cnt++;
                }
                if (mc.wsvi_bin == 0) {
                    svi_wq1_sum += eff_first_resp_hr * 60.0;
                    svi_wq1_cnt++;
                } else if (mc.wsvi_bin == 2) {
                    svi_wq4_sum += eff_first_resp_hr * 60.0;
                    svi_wq4_cnt++;
                }
            } else {
                bls_first_sum += eff_first_resp_hr;
                bls_resp_cnt++;
            }
        }
    };

    auto try_dispatch_fr_fire = [&](WaitingMedCall& mc, double now_t, bool amb_dispatched, double t_amb_est) {
        if (cfg->policy == 0) return;
        const bool is_als = (mc.is_als != 0);
        if (cfg->policy == 1 && !is_als) return;
        if (cfg->policy == 3 && !is_als && amb_dispatched) return;
        if (cfg->policy == 4 && total_free_f <= cfg->guardrail_min_free_f) return;

        bool req_trained = (cfg->policy == 5 || cfg->policy == 1 || cfg->policy == 2 || cfg->policy == 3);
        int sf = pick_fire_station(mc.zone, req_trained);
        if (sf < 0) return;

        double turn_f = (cfg->n_turn_f > 0) ? sample_pool(inp->turn_pool_f, cfg->n_turn_f, rng_med) : cfg->t_turnout_f;
        double trav_f = static_cast<double>(inp->t_sf_zone[sf * K + mc.zone]);
        double t_f_arr = now_t + (cfg->pure_ctmc_service ? 0.0 : (turn_f + trav_f));
        double tau_f_hr = t_f_arr - now_t;
        double tau_amb_hr = std::max(0.0, t_amb_est - now_t);

        if (cfg->policy == 4 && amb_dispatched && t_f_arr >= t_amb_est) return;

        if (cfg->policy == 5) {
            if (amb_dispatched && tau_f_hr >= tau_amb_hr) return;
            double v_amb = clinical_survival(tau_amb_hr, cfg->alpha_als_per_min);
            double v_f = clinical_survival(std::min(tau_f_hr, tau_amb_hr), cfg->alpha_als_per_min);
            double sev_w = is_als ? 1.0 : cfg->bls_clinical_weight;
            double svi = static_cast<double>(inp->zone_svi[mc.zone]);
            double eq_w = std::max(0.1, 1.0 + cfg->lambda_eq * (svi - 0.5));
            double delta_v = eq_w * sev_w * std::max(0.0, v_f - v_amb);

            double pred_lock_hr = tau_f_hr + std::max(
                mean_fm_srv,
                (cfg->enable_handoff_lockin ? std::max(0.0, tau_amb_hr - tau_f_hr) + cfg->handoff_lockin_hr : 0.0)
            );

            int k_loc = local_free_fire_around(sf);
            double frac_free_f = static_cast<double>(total_free_f) / std::max(1, total_cap_f);
            double base_pi = static_cast<double>(inp->shadow_pi_f[sf]);
            double loc_factor = std::exp(cfg->scor_local_alpha * std::max(0.0, 1.0 / std::max(k_loc, 1) - 0.2));
            double shadow_cost = cfg->scor_shadow_scale * base_pi * loc_factor / std::max(frac_free_f, 0.05);

            if (delta_v <= shadow_cost * pred_lock_hr) {
                return;
            }
        }

        flush_station_f(sf, now_t);
        free_f[sf]--;
        total_free_f--;
        if (inp->trained_f[sf]) total_free_trained_f--;
        st_busy_cnt_f[sf]++;
        if (now_t >= Tw) {
            out->n_fr_dispatched++;
            st_fr_disp[sf]++;
        }

        double srv_fm = sample_pool(inp->srv_pool_fm, cfg->n_srv_fm, rng_med) * cfg->srv_scale_f;
        double base_rel = cfg->pure_ctmc_service ? (now_t + srv_fm) : (t_f_arr + srv_fm);
        if (amb_dispatched) {
            if (cfg->enable_recall && (t_amb_est < t_f_arr - (30.0 / 3600.0)) && rng_med.uniform() < cfg->recall_cancel_prob) {
                base_rel = std::max(now_t, t_amb_est);
                if (now_t >= Tw) out->n_fr_recalled++;
            } else if (cfg->enable_handoff_lockin) {
                double locked_rel = std::max(base_rel, t_amb_est + cfg->handoff_lockin_hr);
                double lock_add = locked_rel - base_rel;
                base_rel = locked_rel;
                if (lock_add > 1e-9 && now_t >= Tw) {
                    out->n_fr_pinned++;
                    locked_unit_hr += lock_add;
                }
            }
        }

        uint32_t occ_id = static_cast<uint32_t>(fire_occs.size());
        fire_occs.push_back(FireOcc{sf, 1, base_rel, mc.call_id, true});
        pq.push(Event{base_rel, occ_id, make_tag(EV_REL_FIRE, 1)});

        mc.has_fire = 1;
        mc.t_fire_arr = t_f_arr;
        mc.fire_occ_id = occ_id;
    };

    double t_first_f = nhpp_next_arrival(0.0, cfg->Lambda_f, inp->diurnal_f, flat_f, cfg->stress_f, rng_arr_f, Tend);
    double t_first_m = nhpp_next_arrival(0.0, cfg->Lambda_m, inp->diurnal_m, flat_m, cfg->stress_m, rng_arr_m, Tend);
    if (t_first_f < Tend) pq.push(Event{t_first_f, 0, make_tag(EV_ARR_FIRE, 0)});
    if (t_first_m < Tend) pq.push(Event{t_first_m, 0, make_tag(EV_ARR_MED, 0)});
    if (use_ed && cfg->ed_bg_rate_hr > 0.0) {
        double t_ed0 = rng_ed.exp1() / cfg->ed_bg_rate_hr;
        if (t_ed0 < Tend) pq.push(Event{t_ed0, 0, make_tag(EV_ARR_ED_BG, 0)});
    }
    if (use_pert) {
        double t_p0 = rng_pert.exp1() / cfg->pert_extra_rate_hr;
        if (t_p0 < Tend) pq.push(Event{t_p0, 0, make_tag(EV_ARR_PERT, 0)});
    }

    const double p_als = (cfg->Lambda_m > 0.0) ? (cfg->Lambda_ma / cfg->Lambda_m) : 0.25;

    while (!pq.empty()) {
        if (pq.top().t > Tend) break;
        Event ev = pq.pop_top();
        update_integrals(ev.t);
        double now_t = ev.t;
        EvType ev_type = ev.type();

        if (ev_type == EV_ARR_FIRE) {
            int zone = alias_f.sample(rng_arr_f);
            int k_req = alias_pmf.sample(rng_arr_f) + 1;
            k_req = std::min(k_req, total_cap_f);
            uint64_t cid = call_id_counter++;
            if (now_t >= Tw) out->n_fire_calls++;

            if (total_free_f == 0 && cfg->loss_mode == 1) {
                if (now_t >= Tw) out->n_fire_blocked++;
            } else {
                int disp = 0;
                while (disp < k_req && total_free_f > 0) {
                    int sf = pick_fire_station(zone, false);
                    if (sf < 0) break;
                    dispatch_fire_unit_to_fire(sf, zone, now_t, now_t, disp == 0);
                    disp++;
                }
                if (disp < k_req && cfg->loss_mode == 0) {
                    for (int r = disp; r < k_req; ++r) {
                        fire_q.push(WaitingFireSlot{now_t, zone, static_cast<uint8_t>(r == 0 ? 1 : 0), cid});
                    }
                }
            }
            double next_f = nhpp_next_arrival(now_t, cfg->Lambda_f, inp->diurnal_f, flat_f, cfg->stress_f, rng_arr_f, Tend);
            if (next_f < Tend) pq.push(Event{next_f, static_cast<uint32_t>(seq_counter++), make_tag(EV_ARR_FIRE, 0)});

        } else if (ev_type == EV_ARR_MED) {
            bool is_als = (rng_arr_m.uniform() < p_als);
            int zone = is_als ? alias_ma.sample(rng_arr_m) : alias_mb.sample(rng_arr_m);
            uint64_t cid = call_id_counter++;
            if (now_t >= Tw) {
                if (is_als) out->n_als_calls++;
                else out->n_bls_calls++;
            }

            double svi = static_cast<double>(inp->zone_svi[zone]);
            uint8_t svi_bin = (svi < 0.25) ? 0 : ((svi >= 0.75) ? 2 : 1);
            WaitingMedCall mc{
                now_t, std::numeric_limits<double>::infinity(), cid, 0,
                zone, static_cast<uint8_t>(is_als ? 1 : 0), svi_bin, wsvi_bin_zone[zone], 0
            };

            int sm = pick_med_station(zone, is_als);
            bool amb_dispatched = false;
            double t_amb_est = now_t + cfg->t_turnout_m + nearest_amb_hr[zone];

            if (sm >= 0) {
                amb_dispatched = true;
                double trav_m = static_cast<double>(inp->t_sm_zone[sm * K + zone]);
                t_amb_est = now_t + cfg->t_turnout_m + trav_m;
            } else {
                double q_eff = static_cast<double>(als_q.size() + (is_als ? 0 : bls_q.size()) + 1);
                double mean_m_cycle = mean_ma_pre + (use_ed ? cfg->ed_trans_prob * (mean_ed_srv + ewma_ed_wait_hr) : 0.0);
                double mu_tot_hr = std::max(1.0, static_cast<double>(total_cap_m) / std::max(0.1, mean_m_cycle));
                double ewma_w = is_als ? ewma_als_wait_hr : ewma_bls_wait_hr;
                double w_hat = std::max(ewma_w, q_eff / mu_tot_hr);
                t_amb_est += w_hat;
            }

            try_dispatch_fr_fire(mc, now_t, amb_dispatched, t_amb_est);

            if (sm >= 0) {
                dispatch_med_unit(sm, mc, now_t, false);
            } else {
                if (cfg->loss_mode == 1) {
                    if (now_t >= Tw) out->n_med_blocked++;
                } else {
                    if (is_als) als_q.push(mc);
                    else bls_q.push(mc);
                }
            }
            double next_m = nhpp_next_arrival(now_t, cfg->Lambda_m, inp->diurnal_m, flat_m, cfg->stress_m, rng_arr_m, Tend);
            if (next_m < Tend) pq.push(Event{next_m, static_cast<uint32_t>(seq_counter++), make_tag(EV_ARR_MED, 0)});

        } else if (ev_type == EV_REL_FIRE || ev_type == EV_CHECK_RECALL) {
            FireOcc& fo = fire_occs[ev.obj_id];
            if (!fo.active || fo.gen != ev.gen()) continue;
            fo.active = false;
            if (ev_type == EV_CHECK_RECALL && now_t >= Tw) {
                out->n_fr_recalled++;
            }
            int sf = fo.station;
            flush_station_f(sf, now_t);
            free_f[sf]++;
            total_free_f++;
            if (inp->trained_f[sf]) total_free_trained_f++;
            st_busy_cnt_f[sf]--;

            if (!fire_q.empty()) {
                WaitingFireSlot wf = fire_q.front();
                fire_q.pop();
                dispatch_fire_unit_to_fire(sf, wf.zone, wf.arrival_t, now_t, wf.is_first != 0);
            }

        } else if (ev_type == EV_MED_ARRIVE_ED) {
            uint32_t m_occ_id = ev.obj_id;
            if (total_free_ed > 0) {
                start_ed_bay_service(now_t, now_t, m_occ_id, 1);
            } else {
                ed_ramp_q.push(WaitingEdRamp{now_t, m_occ_id, 1});
            }

        } else if (ev_type == EV_ARR_ED_BG) {
            if (total_free_ed > 0) {
                start_ed_bay_service(now_t, now_t, 0, 0);
            } else if (ed_ramp_q.size() < 4096) {
                ed_ramp_q.push(WaitingEdRamp{now_t, 0, 0});
            }
            if (use_ed && cfg->ed_bg_rate_hr > 0.0) {
                double next_bg = now_t + rng_ed.exp1() / cfg->ed_bg_rate_hr;
                if (next_bg < Tend) pq.push(Event{next_bg, static_cast<uint32_t>(seq_counter++), make_tag(EV_ARR_ED_BG, 0)});
            }

        } else if (ev_type == EV_REL_ED_BAY) {
            EdOcc& eo = ed_occs[ev.obj_id];
            if (!eo.active) continue;
            eo.active = false;
            total_free_ed++;
            uint32_t rel_med_id = eo.med_occ_id;
            uint8_t was_ems = eo.is_ems;

            if (!ed_ramp_q.empty()) {
                WaitingEdRamp wr = ed_ramp_q.front();
                ed_ramp_q.pop();
                start_ed_bay_service(now_t, wr.hosp_arr_t, wr.med_occ_id, wr.is_ems);
            }

            if (was_ems) {
                MedOcc& mo = med_occs[rel_med_id];
                if (mo.active) {
                    mo.active = false;
                    if (mo.hosp_arr_t >= Tw) {
                        amb_cycle_sum += (now_t - mo.hosp_arr_t) * 60.0;
                        amb_cycle_cnt++;
                    }
                    int sm = mo.station;
                    free_m[sm]++;
                    total_free_m++;
                    if (!als_q.empty()) {
                        WaitingMedCall mc = als_q.front();
                        als_q.pop();
                        dispatch_med_unit(sm, mc, now_t, true);
                    } else if (!bls_q.empty() && total_free_m > cfg->amb_als_reserve) {
                        WaitingMedCall mc = bls_q.front();
                        bls_q.pop();
                        dispatch_med_unit(sm, mc, now_t, true);
                    }
                }
            }

        } else if (ev_type == EV_REL_MED) {
            MedOcc& mo = med_occs[ev.obj_id];
            if (!mo.active) continue;
            mo.active = false;
            if (mo.hosp_arr_t >= Tw) {
                amb_cycle_sum += (now_t - mo.hosp_arr_t) * 60.0;
                amb_cycle_cnt++;
            }
            int sm = mo.station;
            free_m[sm]++;
            total_free_m++;

            if (!als_q.empty()) {
                WaitingMedCall mc = als_q.front();
                als_q.pop();
                dispatch_med_unit(sm, mc, now_t, true);
            } else if (!bls_q.empty() && total_free_m > cfg->amb_als_reserve) {
                WaitingMedCall mc = bls_q.front();
                bls_q.pop();
                dispatch_med_unit(sm, mc, now_t, true);
            }
        } else if (ev_type == EV_ARR_PERT) {
            int ps = cfg->pert_station_idx;
            if (ps >= 0 && ps < Sf && free_f[ps] > 0) {
                flush_station_f(ps, now_t);
                free_f[ps]--;
                total_free_f--;
                if (inp->trained_f[ps]) total_free_trained_f--;
                st_busy_cnt_f[ps]++;
                double srv_p = sample_pool(inp->srv_pool_fm, cfg->n_srv_fm, rng_pert) * cfg->srv_scale_f;
                uint32_t occ_id = static_cast<uint32_t>(fire_occs.size());
                fire_occs.push_back(FireOcc{ps, 1, now_t + srv_p, 0, true});
                pq.push(Event{now_t + srv_p, occ_id, make_tag(EV_REL_FIRE, 1)});
            }
            if (use_pert) {
                double nx_p = now_t + rng_pert.exp1() / cfg->pert_extra_rate_hr;
                if (nx_p < Tend) pq.push(Event{nx_p, static_cast<uint32_t>(seq_counter++), make_tag(EV_ARR_PERT, 0)});
            }
        }
    }

    update_integrals(Tend);
    for (int s = 0; s < Sf; ++s) flush_station_f(s, Tend);

    int32_t sum_f = total_free_f, sum_m = total_free_m;
    for (const auto& fo : fire_occs) if (fo.active) sum_f++;
    for (const auto& mo : med_occs) if (mo.active) sum_m++;
    out->n_als_queued_end = static_cast<int64_t>(als_q.size());
    out->n_bls_queued_end = static_cast<int64_t>(bls_q.size());
    out->n_fire_queued_end = static_cast<int64_t>(fire_q.size());
    out->unit_conservation_ok = (sum_f == total_cap_f && sum_m == total_cap_m) ? 1 : 0;

    auto pct90 = [](std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        size_t k = static_cast<size_t>(std::floor(0.90 * (v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + k, v.end());
        return v[k];
    };

    out->fire_resp_mean_hr = fire_resp_cnt > 0 ? fire_resp_sum / fire_resp_cnt : 0.0;
    out->fire_resp_p90_hr = pct90(fire_resp_samples);
    out->fire_gt6m_frac = fire_resp_cnt > 0 ? static_cast<double>(fire_gt6m) / fire_resp_cnt : 0.0;
    out->fire_gt8m_frac = fire_resp_cnt > 0 ? static_cast<double>(fire_gt8m) / fire_resp_cnt : 0.0;
    out->fire_wait_mean_hr = fire_resp_cnt > 0 ? fire_wait_sum / fire_resp_cnt : 0.0;
    out->rho_f = area_busy_f / (Tm * std::max(1, total_cap_f));
    out->fire_locked_unit_hr_frac = area_busy_f > 0.0 ? locked_unit_hr / area_busy_f : 0.0;

    out->als_first_resp_mean_hr = als_resp_cnt > 0 ? als_first_sum / als_resp_cnt : 0.0;
    out->als_first_resp_p90_hr = pct90(als_first_samples);
    out->als_amb_resp_mean_hr = als_amb_cnt > 0 ? als_amb_sum / als_amb_cnt : 0.0;
    out->als_gt8m_frac = als_resp_cnt > 0 ? static_cast<double>(als_gt8m) / als_resp_cnt : 0.0;
    out->bls_first_resp_mean_hr = bls_resp_cnt > 0 ? bls_first_sum / bls_resp_cnt : 0.0;
    out->med_wait_mean_hr = med_wait_cnt > 0 ? med_wait_sum / med_wait_cnt : 0.0;
    out->med_held_gt5m_frac = med_wait_cnt > 0 ? static_cast<double>(med_held_gt5m) / med_wait_cnt : 0.0;
    out->rho_m = area_busy_m / (Tm * std::max(1, total_cap_m));

    out->rho_ed = use_ed ? (area_busy_ed / (Tm * std::max(1, total_cap_ed))) : 0.0;
    out->ed_wall_wait_mean_min = ed_ems_cnt > 0 ? (ed_wall_wait_sum / ed_ems_cnt) * 60.0 : 0.0;
    out->ed_offload_total_mean_min = ed_ems_cnt > 0 ? (ed_total_sum / ed_ems_cnt) * 60.0 : 0.0;
    out->ed_wall_gt30m_frac = ed_ems_cnt > 0 ? static_cast<double>(ed_wall_gt30m) / ed_ems_cnt : 0.0;
    out->amb_cycle_total_mean_min = amb_cycle_cnt > 0 ? (amb_cycle_sum / amb_cycle_cnt) : 0.0;

    out->als_survival_mean = als_resp_cnt > 0 ? als_surv_sum / als_resp_cnt : 0.0;
    out->als_svi_low_resp_min = svi_low_cnt > 0 ? svi_low_sum / svi_low_cnt : 0.0;
    out->als_svi_high_resp_min = svi_high_cnt > 0 ? svi_high_sum / svi_high_cnt : 0.0;
    out->svi_equity_gap_min = (svi_low_cnt > 0 && svi_high_cnt > 0) ? (out->als_svi_high_resp_min - out->als_svi_low_resp_min) : 0.0;
    out->fire_svi_low_gt6m_pct = f_svi_low_cnt > 0 ? 100.0 * static_cast<double>(f_svi_low_gt6) / f_svi_low_cnt : 0.0;
    out->fire_svi_high_gt6m_pct = f_svi_high_cnt > 0 ? 100.0 * static_cast<double>(f_svi_high_gt6) / f_svi_high_cnt : 0.0;
    out->fire_svi_low_resp_min = f_svi_low_cnt > 0 ? f_svi_low_sum / f_svi_low_cnt : 0.0;
    out->fire_svi_high_resp_min = f_svi_high_cnt > 0 ? f_svi_high_sum / f_svi_high_cnt : 0.0;
    out->als_svi_low_surv = svi_low_cnt > 0 ? svi_low_surv_sum / svi_low_cnt : 0.0;
    out->als_svi_high_surv = svi_high_cnt > 0 ? svi_high_surv_sum / svi_high_cnt : 0.0;
    out->als_svi_wq1_resp_min = svi_wq1_cnt > 0 ? svi_wq1_sum / svi_wq1_cnt : 0.0;
    out->als_svi_wq4_resp_min = svi_wq4_cnt > 0 ? svi_wq4_sum / svi_wq4_cnt : 0.0;
    out->fire_svi_wq1_gt6m_pct = f_svi_wq1_cnt > 0 ? 100.0 * static_cast<double>(f_svi_wq1_gt6) / f_svi_wq1_cnt : 0.0;
    out->fire_svi_wq4_gt6m_pct = f_svi_wq4_cnt > 0 ? 100.0 * static_cast<double>(f_svi_wq4_gt6) / f_svi_wq4_cnt : 0.0;

    if (station_busy_hr_f_out) {
        for (int s = 0; s < Sf; ++s) station_busy_hr_f_out[s] = st_busy_hr_f[s];
    }
    if (station_fr_disp_out) {
        for (int s = 0; s < Sf; ++s) station_fr_disp_out[s] = st_fr_disp[s];
    }
    auto t_wall1 = std::chrono::steady_clock::now();
    out->wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    return 0;
}

} // extern "C"
