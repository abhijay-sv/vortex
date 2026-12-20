// Imported from the VPTCU reference model (vptcu repo, sim/model.cpp @29b460e); keep bit-exact with its RTL.
// model.cpp - VPTCU model: formats, edge units, brick scheduler, PEs, final merge, trace.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "exact.h"
#include "vptcu.h"

namespace vptcu {

static int clog2(int x) {
  int r = 0;
  while ((1 << r) < x) ++r;
  return r;
}
int Config::T() const { return W - 1 - clog2(kmax()); }

// ---------------------------------------------------------------------------------------------
// Formats
// ---------------------------------------------------------------------------------------------
namespace {
struct FmtBase {
  int id;
  const char* name;
  const char* desc;
  bool is_int, is_signed, mx;
  Special sp;
  int e, m, bias, bits, cw;
};
// IDs follow Vortex's VX_tcu_pkg where Vortex has the format; 6, 7, 12, 13, 14 are new.
const FmtBase kFmts[] = {
    {0, "fp32", "E8M23", false, false, false, SP_IEEE, 8, 23, 127, 32, 32},
    {1, "tf32", "E8M10", false, false, false, SP_IEEE, 8, 10, 127, 19, 32},
    {2, "fp16", "E5M10", false, false, false, SP_IEEE, 5, 10, 15, 16, 16},
    {3, "bf16", "E8M7", false, false, false, SP_IEEE, 8, 7, 127, 16, 16},
    {4, "fp8", "E4M3", false, false, false, SP_FN, 4, 3, 7, 8, 8},
    {5, "bf8", "E5M2", false, false, false, SP_IEEE, 5, 2, 15, 8, 8},
    {6, "fp6", "E2M3", false, false, false, SP_NONE, 2, 3, 1, 6, 8},
    {7, "bf6", "E3M2", false, false, false, SP_NONE, 3, 2, 3, 6, 8},
    {8, "mxfp8", "E4M3+E8M0", false, false, true, SP_FN, 4, 3, 7, 8, 8},
    {9, "mxbf8", "E5M2+E8M0", false, false, true, SP_IEEE, 5, 2, 15, 8, 8},
    {10, "mxfp4", "E2M1+E8M0", false, false, true, SP_NONE, 2, 1, 1, 4, 4},
    {12, "fp4", "E2M1", false, false, false, SP_NONE, 2, 1, 1, 4, 4},
    {13, "mxfp6", "E2M3+E8M0", false, false, true, SP_NONE, 2, 3, 1, 6, 8},
    {14, "mxbf6", "E3M2+E8M0", false, false, true, SP_NONE, 3, 2, 3, 6, 8},
    {17, "int8", "INT8", true, true, false, SP_NONE, 0, 0, 0, 8, 8},
    {18, "uint8", "UINT8", true, false, false, SP_NONE, 0, 0, 0, 8, 8},
    {19, "int4", "INT4", true, true, false, SP_NONE, 0, 0, 0, 4, 4},
    {20, "uint4", "UINT4", true, false, false, SP_NONE, 0, 0, 0, 4, 4},
};
struct Alias { const char* a; const char* name; };
const Alias kAliases[] = {{"e4m3", "fp8"}, {"e5m2", "bf8"}, {"e2m3", "fp6"},
                          {"e3m2", "bf6"}, {"e2m1", "fp4"}, {"i8", "int8"},
                          {"u8", "uint8"}, {"i4", "int4"},  {"u4", "uint4"}};
}  // namespace

Fmt get_fmt(int id, const Config& cfg) {
  Fmt f;
  f.id = id;
  for (const auto& b : kFmts) {
    if (b.id != id) continue;
    f.ok = true;
    f.name = b.name;
    f.desc = b.desc;
    f.is_int = b.is_int;
    f.is_signed = b.is_signed;
    f.mx = b.mx;
    f.special = b.sp;
    f.ebits = b.e;
    f.mbits = b.m;
    f.bias = b.bias;
    f.bits = b.bits;
    f.cw = b.cw;
    int sigbits = b.is_int ? b.bits : b.m + 1;
    f.nd = (sigbits + 3) / 4;
    f.emax = b.is_int ? 0 : (b.sp == SP_IEEE ? (1 << b.e) - 2 : (1 << b.e) - 1);
    // Lift: if shifting the significand by its largest exponent offset still fits in its
    // digits, do it at the edge and send deficit 0 (FP4 E2M1 becomes the integers 0..12).
    f.lift = !b.is_int && (b.m + 1) + (f.emax - 1) <= 4 * f.nd;
    // Static anchor if the largest possible shift keeps every brick inside the window.
    f.stat = b.is_int || f.lift || (f.emax - 1) + 4 * (f.nd - 1) <= cfg.smax();
  }
  return f;
}

int fmt_by_name(const std::string& s) {
  std::string n = s;
  for (const auto& a : kAliases)
    if (n == a.a) n = a.name;
  for (const auto& b : kFmts)
    if (n == b.name) return b.id;
  return -1;
}

std::vector<int> all_fmt_ids() {
  std::vector<int> v;
  for (const auto& b : kFmts) v.push_back(b.id);
  return v;
}

double fmt_value(const Fmt& f, uint32_t x, int scale) {
  x &= (f.bits == 32) ? 0xFFFFFFFFu : ((1u << f.bits) - 1);
  if (f.is_int) {
    if (f.is_signed && ((x >> (f.bits - 1)) & 1)) return (double)x - (double)(1ull << f.bits);
    return (double)x;
  }
  int emask = (1 << f.ebits) - 1, mmask = (1 << f.mbits) - 1;
  bool s = (x >> (f.ebits + f.mbits)) & 1;
  int E = (x >> f.mbits) & emask, F = x & mmask;
  double v;
  if (f.special == SP_IEEE && E == emask)
    v = F ? NAN : INFINITY;
  else if (f.special == SP_FN && E == emask && F == mmask)
    v = NAN;
  else
    v = std::ldexp((double)(E ? (F | (1 << f.mbits)) : F), (E ? E : 1) - f.bias - f.mbits);
  if (f.mx) v = (scale == 0xFF) ? NAN : std::ldexp(v, scale - 127);
  return s ? -v : v;
}

uint32_t fmt_encode(const Fmt& f, double v) {
  if (f.is_int) {
    double lo = f.is_signed ? -std::ldexp(1, f.bits - 1) : 0;
    double hi = f.is_signed ? std::ldexp(1, f.bits - 1) - 1 : std::ldexp(1, f.bits) - 1;
    long long r = (long long)std::nearbyint(std::min(std::max(v, lo), hi));
    return (uint32_t)r & ((1u << f.bits) - 1);
  }
  uint32_t emask = (1u << f.ebits) - 1, mmask = (1u << f.mbits) - 1;
  uint32_t sbit = 1u << (f.ebits + f.mbits);
  uint64_t maxcode = f.special == SP_IEEE ? ((uint64_t)(emask - 1) << f.mbits) | mmask
                     : f.special == SP_FN ? ((uint64_t)emask << f.mbits) | (mmask - 1)
                                          : ((uint64_t)emask << f.mbits) | mmask;
  uint32_t s = std::signbit(v) ? sbit : 0;
  if (std::isnan(v)) {
    if (f.special == SP_IEEE) return (emask << f.mbits) | (1u << (f.mbits - 1));
    if (f.special == SP_FN) return (emask << f.mbits) | mmask;
    return (uint32_t)maxcode;  // no NaN encoding: saturate
  }
  double a = std::fabs(v);
  if (a == 0) return s;
  uint64_t code;
  if (std::isinf(a)) {
    code = maxcode + 1;
  } else {
    int emin = 1 - f.bias;
    int ex = std::max(std::ilogb(a), emin);
    uint64_t q = (uint64_t)std::nearbyint(std::ldexp(a, f.mbits - ex));  // RNE
    if (q >> (f.mbits + 1)) {
      q >>= 1;
      ++ex;
    }
    uint64_t E = (q >> f.mbits) ? (uint64_t)(ex + f.bias) : 0;
    code = (E << f.mbits) | (q & mmask);
  }
  if (code > maxcode) code = f.special == SP_IEEE ? ((uint64_t)emask << f.mbits) : maxcode;
  return s | (uint32_t)code;
}

int step_k(const Config& cfg, const Fmt& fa, const Fmt& fb) {
  return cfg.TC_K * 32 / std::max(fa.cw, fb.cw);
}

int num_passes(const Config& cfg, int K, int ndA, int ndB) {
  return (K * ndA * ndB + cfg.NB - 1) / cfg.NB;
}

// ---------------------------------------------------------------------------------------------
// Design B: edge unit
// ---------------------------------------------------------------------------------------------
EdgeOut edge_decode(const Fmt& f, const std::vector<uint32_t>& raw, int K, int scale) {
  EdgeOut o;
  o.el.resize(K);
  uint32_t bmask = (f.bits == 32) ? 0xFFFFFFFFu : ((1u << f.bits) - 1);
  uint32_t emask = (1u << f.ebits) - 1, mmask = (1u << f.mbits) - 1;
  bool scale_nan = f.mx && scale == 0xFF;
  for (int k = 0; k < K; ++k) {
    uint32_t x = (k < (int)raw.size()) ? raw[k] & bmask : 0;
    Elem& e = o.el[k];
    if (f.is_int) {
      bool neg = f.is_signed && ((x >> (f.bits - 1)) & 1);
      e.s = neg;
      e.sig = neg ? ((~x + 1) & bmask) : x;  // INT8 -128 -> magnitude 128
      e.eeff = 0;
    } else {
      uint32_t E = (x >> f.mbits) & emask, F = x & mmask;
      e.s = (x >> (f.ebits + f.mbits)) & 1;
      e.eeff = E ? (int)E : 1;
      e.sig = E ? (F | (1u << f.mbits)) : F;
      if (f.special == SP_IEEE && E == emask) {
        e.nan = F != 0;
        e.inf = F == 0;
      }
      if (f.special == SP_FN && E == emask && F == mmask) e.nan = true;
    }
    if (scale_nan) e.nan = true;
    e.zero = e.sig == 0;
  }
  // Anchor: the format's largest exponent (static, exact window) or the largest exponent on
  // this row/column (dynamic). Either way the PE just shifts by deficitA + deficitB.
  o.ref = f.emax;
  if (!f.stat) {
    o.ref = 0;
    for (const auto& e : o.el) o.ref = std::max(o.ref, e.eeff);
  }
  for (auto& e : o.el) {
    e.def = (f.is_int || f.lift) ? 0 : std::max(0, o.ref - e.eeff);
    if (f.lift) e.sig <<= (e.eeff - 1);
  }
  int x0 = f.is_int ? 0 : f.lift ? 1 - f.bias - f.mbits : o.ref - f.bias - f.mbits;
  o.X = x0 + 4 * f.nd + (f.mx ? scale - 127 : 0);
  return o;
}

// ---------------------------------------------------------------------------------------------
// Design A: brick schedule and digit selection
// ---------------------------------------------------------------------------------------------
// Brick-ops are numbered k-major: t = (k*ndA + i)*ndB + j. Pass p gives brick b op p*NB+b.
std::vector<Slot> schedule(const Config& cfg, int pass, int K, int ndA, int ndB) {
  std::vector<Slot> s(cfg.NB);
  int per = ndA * ndB;
  for (int b = 0; b < cfg.NB; ++b) {
    int t = pass * cfg.NB + b, r = t % per;
    s[b] = {t / per, r / ndB, r % ndB, t < K * per};
  }
  return s;
}

// The edge picks, for every brick slot, the digit this row/column contributes, the shift
// (deficit + 4 per digit above it), and the sign. All PEs on that row/column share it.
std::vector<Digit> edge_digits(const Fmt& f, const EdgeOut& e, const std::vector<Slot>& sch,
                               bool side_a) {
  std::vector<Digit> d(sch.size());
  for (size_t b = 0; b < sch.size(); ++b) {
    if (!sch[b].v) continue;
    const Elem& x = e.el[sch[b].k];
    int di = side_a ? sch[b].i : sch[b].j;
    d[b].dig = (x.sig >> (4 * di)) & 0xF;
    d[b].sh = x.def + 4 * (f.nd - 1 - di);
    d[b].s = x.s;
  }
  return d;
}

// ---------------------------------------------------------------------------------------------
// PE
// ---------------------------------------------------------------------------------------------
// A brick's 8-bit product goes just under bit T, then right by its shift; bits below bit 0
// are dropped (only possible in dynamic-anchor mode).
uint64_t brick_place(const Config& cfg, int prod, int sh) {
  if (sh >= cfg.W) return 0;
  return ((uint64_t)prod << (cfg.T() - 8)) >> sh;
}

int pe_trim(const Config& cfg, const Fmt& fa, const Fmt& fb, const EdgeOut& a, const EdgeOut& b) {
  if (!cfg.trim || (fa.stat && fb.stat)) return 0;
  int g = -1;
  for (size_t k = 0; k < a.el.size(); ++k)
    if (!a.el[k].zero && !b.el[k].zero) {
      int d = a.el[k].def + b.el[k].def;
      g = (g < 0 || d < g) ? d : g;
    }
  return g < 0 ? 0 : g;
}

int64_t pe_pass_sum(const Config& cfg, const std::vector<Digit>& a,
                    const std::vector<Digit>& b, int g) {
  int64_t sum = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    int sh = std::max(0, a[i].sh + b[i].sh - g);  // only zero products can go negative
    int64_t p = (int64_t)brick_place(cfg, a[i].dig * b[i].dig, sh);
    sum += (a[i].s ^ b[i].s) ? -p : p;
  }
  return sum;
}

static void pe_specials(const EdgeOut& a, const EdgeOut& b, bool& nan, bool& pinf, bool& ninf) {
  nan = pinf = ninf = false;
  for (size_t k = 0; k < a.el.size(); ++k) {
    const Elem &x = a.el[k], &y = b.el[k];
    if (x.nan || y.nan || (x.inf && y.zero) || (x.zero && y.inf))
      nan = true;
    else if (x.inf || y.inf)
      (x.s ^ y.s ? ninf : pinf) = true;
  }
}

// ---------------------------------------------------------------------------------------------
// Design C: final merge. D = round_nearest_even(acc * 2^xs + C), one rounding.
// ---------------------------------------------------------------------------------------------
uint32_t final_merge(bool out_int, int64_t acc, int xs, uint32_t c, bool p_nan, bool p_pinf,
                     bool p_ninf) {
  if (out_int) return (uint32_t)((int64_t)(int32_t)c + (acc >> -xs));
  bool c_s = c >> 31, c_max = ((c >> 23) & 0xFF) == 0xFF, c_f = c & 0x7FFFFF;
  bool pinf = p_pinf || (c_max && !c_f && !c_s);
  bool ninf = p_ninf || (c_max && !c_f && c_s);
  if (p_nan || (c_max && c_f) || (pinf && ninf)) return 0x7FC00000u;
  if (pinf) return 0x7F800000u;
  if (ninf) return 0xFF800000u;
  if (acc == 0) return c;
  BigFix f;
  f.add((uint64_t)(acc < 0 ? -acc : acc), xs, acc < 0);
  f.add_fp32(c);
  return f.zero() ? 0 : f.to_fp32();
}

// ---------------------------------------------------------------------------------------------
// Trace helpers
// ---------------------------------------------------------------------------------------------
namespace {
std::string sf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
std::string sf(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  return buf;
}
std::string hexw(uint64_t v, int bits) { return sf("0x%0*llx", (bits + 3) / 4, (unsigned long long)v); }
std::string num(double v) { return sf("%.9g", v); }
float f32(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
std::string digits_str(uint32_t sig, int nd) {
  std::string s;
  for (int i = nd - 1; i >= 0; --i) s += sf("%x%s", (sig >> (4 * i)) & 0xF, i ? " " : "");
  return s;
}
std::string out_str(bool out_int, uint32_t d) {
  return out_int ? sf("%d", (int32_t)d) : num(f32(d));
}
const char* rule =
    "--------------------------------------------------------------------------------------";

void trace_fmt(std::ostream& os, const Config& cfg, const char* side, const Fmt& f) {
  os << sf("  %s %-6s %-10s", side, f.name, f.desc);
  if (f.is_int)
    os << sf("%d-bit int, magnitude %db -> %d digit(s); anchor static: EXACT\n", f.bits, f.bits,
             f.nd);
  else if (f.lift)
    os << sf("sig %db -> %d digit(s); LIFT (sig << (E-1) fits in the digit): EXACT, deficits 0\n",
             f.mbits + 1, f.nd);
  else if (f.stat)
    os << sf("sig %db -> %d digit(s); static anchor REF=%d: EXACT (max shift %d <= %d)\n",
             f.mbits + 1, f.nd, f.emax, f.emax - 1 + 4 * (f.nd - 1), cfg.smax());
  else
    os << sf("sig %db -> %d digit(s); dynamic anchor (max shift %d > %d): ALIGN\n", f.mbits + 1,
             f.nd, f.emax - 1 + 4 * (f.nd - 1), cfg.smax());
}

void trace_edge(std::ostream& os, const char* what, int idx, int fanout, const Fmt& f,
                const EdgeOut& e, const std::vector<uint32_t>& raw, int scale, int kshow) {
  os << sf("[design B] %s edge %d (feeds %d PE%s): ", what, idx, fanout, fanout > 1 ? "s" : "");
  std::string sc = f.mx ? sf(" + (scale %d - 127)", scale) : "";
  if (f.is_int)
    os << sf("X = 4*nd = %d\n", e.X);
  else if (f.lift)
    os << sf("X = 1 - bias - mbits + 4*nd%s = 1 - %d - %d + %d%s = %d\n", sc.c_str(), f.bias,
             f.mbits, 4 * f.nd, f.mx ? sf(" %c %d", scale < 127 ? '-' : '+', std::abs(scale - 127)).c_str() : "", e.X);
  else
    os << sf("REF = %d (%s)  X = REF - bias - mbits + 4*nd%s = %d - %d - %d + %d%s = %d\n", e.ref,
             f.stat ? "static: format max" : "dynamic: max exponent here", sc.c_str(), e.ref,
             f.bias, f.mbits, 4 * f.nd, f.mx ? sf(" %c %d", scale < 127 ? '-' : '+', std::abs(scale - 127)).c_str() : "", e.X);
  os << "     k          value  bits         s  Eeff  sig       def  digits (msd..lsd)\n";
  int K = (int)e.el.size(), shown = (kshow < 0 || kshow > K) ? K : kshow;
  for (int k = 0; k < shown; ++k) {
    const Elem& x = e.el[k];
    uint32_t r = k < (int)raw.size() ? raw[k] : 0;
    std::string v = num(fmt_value(f, r, scale));
    os << sf("    %2d %14s  %-11s  %c  %4d  %-8s %4d  %s%s\n", k, v.c_str(),
             hexw(r, f.bits).c_str(), x.s ? '-' : '+', x.eeff, hexw(x.sig, 4 * f.nd).c_str(),
             x.def, digits_str(x.sig, f.nd).c_str(),
             x.nan ? "  NaN" : x.inf ? "  Inf" : "");
  }
  if (shown < K) os << sf("    %d..%d: zero padding (the step always covers K=%d elements)\n", shown, K - 1, K);
}
}  // namespace

// ---------------------------------------------------------------------------------------------
// One tensor-core step: D[m][n] = C[m][n] + sum_k A[m][k] * B[n][k]
// ---------------------------------------------------------------------------------------------
StepOut run_step(const Config& cfg, const StepIn& in, const Trace* tr) {
  Fmt fa = get_fmt(in.fa, cfg), fb = get_fmt(in.fb, cfg);
  if (!fa.ok || !fb.ok) throw std::runtime_error("unsupported format id");
  const int M = (int)in.A.size(), N = (int)in.B.size();
  const int K = step_k(cfg, fa, fb), P = num_passes(cfg, K, fa.nd, fb.nd), T = cfg.T();
  const bool out_int = fa.is_int && fb.is_int;
  std::ostream* os = tr ? tr->os : nullptr;
  auto show_pe = [&](int m, int n) { return os && (tr->all_pe || (m == tr->pm && n == tr->pn)); };

  for (const auto& r : in.A)
    if ((int)r.size() > K) throw std::runtime_error(sf("A row has more than K=%d elements", K));
  for (const auto& c : in.B)
    if ((int)c.size() > K) throw std::runtime_error(sf("B column has more than K=%d elements", K));

  if (os) {
    *os << rule << "\n"
        << sf("VPTCU step   A: %s   B: %s   grid %dx%d PEs   out: %s\n", fa.name, fb.name, M, N,
              out_int ? "int32" : "fp32")
        << sf("  TC_K=%d words -> K=%d elements per PE per step, NB=%d bricks/PE, window W=%d "
              "(products top at bit T=%d)\n",
              cfg.TC_K, K, cfg.NB, cfg.W, T)
        << rule << "\n[descriptors]\n";
    trace_fmt(*os, cfg, "A", fa);
    trace_fmt(*os, cfg, "B", fb);
    *os << sf("[design A] each product = %d x %d digits = %d brick-op(s); %d products -> %d "
              "brick-ops / %d bricks = %d pass(es)\n",
              fa.nd, fb.nd, fa.nd * fb.nd, K, K * fa.nd * fb.nd, cfg.NB, P)
        << sf("           latency = 1 (latch + edge) + %d (passes) + 1 (final) = %d cycles; "
              "brick utilization %.0f%%\n",
              P, P + 2, 100.0 * K * fa.nd * fb.nd / (P * cfg.NB));
  }

  // Design B: one edge per A row and per B column.
  std::vector<EdgeOut> ea(M), eb(N);
  for (int m = 0; m < M; ++m) ea[m] = edge_decode(fa, in.A[m], K, in.sa[m]);
  for (int n = 0; n < N; ++n) eb[n] = edge_decode(fb, in.B[n], K, in.sb[n]);
  if (os) {
    *os << rule << "\n";
    for (int m = 0; m < M; ++m)
      trace_edge(*os, "A row", m, N, fa, ea[m], in.A[m], in.sa[m], tr->kshow);
    for (int n = 0; n < N; ++n)
      trace_edge(*os, "B col", n, M, fb, eb[n], in.B[n], in.sb[n], tr->kshow);
  }

  // PE re-anchor (only for dynamic-anchor formats) and window exponent per PE.
  std::vector<std::vector<int>> g(M, std::vector<int>(N)), xs(M, std::vector<int>(N));
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      g[m][n] = pe_trim(cfg, fa, fb, ea[m], eb[n]);
      xs[m][n] = ea[m].X + eb[n].X - g[m][n] - T;
    }

  // Design A: passes over the brick array; PEs accumulate into their windows.
  std::vector<std::vector<int64_t>> acc(M, std::vector<int64_t>(N, 0));
  std::vector<std::string> pe_log(M * N);
  for (int p = 0; p < P; ++p) {
    auto sch = schedule(cfg, p, K, fa.nd, fb.nd);
    std::vector<std::vector<Digit>> da(M), db(N);
    for (int m = 0; m < M; ++m) da[m] = edge_digits(fa, ea[m], sch, true);
    for (int n = 0; n < N; ++n) db[n] = edge_digits(fb, eb[n], sch, false);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        int64_t s = pe_pass_sum(cfg, da[m], db[n], g[m][n]);
        acc[m][n] += s;
        if (!show_pe(m, n)) continue;
        int used = 0;
        std::string& L = pe_log[m * N + n];
        for (const auto& x : sch) used += x.v;
        L += sf(" pass %d: bricks 0..%d busy, %d idle\n", p, used - 1, cfg.NB - used);
        if (tr->bricks) {
          L += g[m][n] ? sf("   brick   k  i  j  a  b  prod  sA  sB  sA+sB-%d  placed (48b)       term\n", g[m][n])
                       : "   brick   k  i  j  a  b  prod  sA  sB  sh   placed (48b)       term\n";
          int hidden = 0;
          for (int b = 0; b < cfg.NB; ++b) {
            if (!sch[b].v) continue;
            if (tr->kshow >= 0 && sch[b].k >= tr->kshow) {
              ++hidden;
              continue;
            }
            const Digit &x = da[m][b], &y = db[n][b];
            int prod = x.dig * y.dig, sh = std::max(0, x.sh + y.sh - g[m][n]);
            uint64_t pl = brick_place(cfg, prod, sh);
            L += sf("   %5d  %2d  %d  %d  %x  %x  %4d  %2d  %2d  %*d  %s  %c%s\n", b, sch[b].k,
                    sch[b].i, sch[b].j, x.dig, y.dig, prod, x.sh, y.sh, g[m][n] ? 8 : 3, sh,
                    hexw(pl, cfg.W).c_str(), (x.s ^ y.s) ? '-' : '+',
                    (prod && !pl) ? "  (below window: dropped)" : "");
          }
          if (hidden) L += sf("   (%d more bricks multiply zero padding)\n", hidden);
        }
        L += sf("   pass sum %c%s   acc = %s%s  (= %s)\n", s < 0 ? '-' : '+',
                hexw(s < 0 ? -s : s, cfg.W).c_str(), acc[m][n] < 0 ? "-" : "",
                hexw(acc[m][n] < 0 ? -acc[m][n] : acc[m][n], cfg.W).c_str(),
                num(std::ldexp((double)acc[m][n], xs[m][n])).c_str());
      }
  }

  // Design C: merge C, round once.
  StepOut out;
  out.K = K;
  out.passes = P;
  out.cycles = P + 2;
  out.D.assign(M, std::vector<uint32_t>(N, 0));
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      bool nan, pinf, ninf;
      pe_specials(ea[m], eb[n], nan, pinf, ninf);
      uint32_t c = in.C[m][n];
      out.D[m][n] = final_merge(out_int, acc[m][n], xs[m][n], c, nan, pinf, ninf);
      if (!show_pe(m, n)) continue;
      bool exact = fa.stat && fb.stat;
      int X = ea[m].X + eb[n].X;
      *os << rule << "\n" << sf("[PE (%d,%d)] edge anchor XA+XB = %d + %d = %d\n", m, n, ea[m].X, eb[n].X, X);
      if (exact)
        *os << "   re-anchor: off (both sides use exact windows)\n";
      else if (!cfg.trim)
        *os << "   re-anchor: disabled (--notrim): products may sit far below the anchor\n";
      else
        *os << sf("   re-anchor: g = min_k(defA+defB) over nonzero products = %d -> anchor %d\n",
                  g[m][n], X - g[m][n]);
      *os << sf("   window bit 0 weighs 2^(%d - %d) = 2^%d\n", X - g[m][n], T, xs[m][n])
          << pe_log[m * N + n];
      *os << "[design C] final merge\n"
          << sf("   S = acc * 2^%d = %s   (%s)\n", xs[m][n],
                num(std::ldexp((double)acc[m][n], xs[m][n])).c_str(),
                exact ? "exact windows: S is the exact dot product"
                      : "dynamic anchor: bits below window bit 0 were truncated");
      if (nan || pinf || ninf || !std::isfinite(f32(c)))
        *os << sf("   special value (from per-product Inf/NaN/zero flags or C): D = %s, the window "
                  "is ignored   [0x%08x]\n", num(f32(out.D[m][n])).c_str(), out.D[m][n]);
      else if (out_int)
        *os << sf("   D = C + (acc >> %d) = %d + %lld = %d\n", -xs[m][n], (int32_t)c,
                  (long long)(acc[m][n] >> -xs[m][n]), (int32_t)out.D[m][n]);
      else
        *os << sf("   D = RNE_fp32(S + C) = RNE(%s + %s) = %s   [0x%08x]\n",
                  num(std::ldexp((double)acc[m][n], xs[m][n])).c_str(), num(f32(c)).c_str(),
                  num(f32(out.D[m][n])).c_str(), out.D[m][n]);
      uint32_t ref = reference(cfg, in, m, n);
      *os << sf("   exact reference (infinite precision, one rounding): %s [0x%08x]  %s\n",
                out_str(out_int, ref).c_str(), ref,
                ref == out.D[m][n] ? "MATCH" : (exact ? "MISMATCH (bug!)" : "differs (truncation)"));
    }

  if (os) {
    *os << rule << "\nD =\n";
    for (int m = 0; m < M; ++m) {
      *os << "  [";
      for (int n = 0; n < N; ++n) *os << sf(" %14s", out_str(out_int, out.D[m][n]).c_str());
      *os << " ]\n";
    }
    *os << sf("cycles: %d (1 latch/edge + %d pass + 1 final)\n", out.cycles, P);
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Exact reference, independent of edges/bricks: decode each element straight from its bits.
// ---------------------------------------------------------------------------------------------
namespace {
struct Exact { bool s = false, zero = true; uint64_t sig = 0; int e = 0; int64_t ival = 0; };
Exact decode_exact(const Fmt& f, uint32_t x, int scale) {
  Exact r;
  x &= (f.bits == 32) ? 0xFFFFFFFFu : ((1u << f.bits) - 1);
  if (f.is_int) {
    r.ival = (int64_t)fmt_value(f, x);
    r.s = r.ival < 0;
    r.sig = (uint64_t)(r.ival < 0 ? -r.ival : r.ival);
  } else {
    uint32_t E = (x >> f.mbits) & ((1u << f.ebits) - 1), F = x & ((1u << f.mbits) - 1);
    r.s = (x >> (f.ebits + f.mbits)) & 1;
    r.sig = E ? (F | (1u << f.mbits)) : F;
    r.e = (E ? (int)E : 1) - f.bias - f.mbits + (f.mx ? scale - 127 : 0);
  }
  r.zero = r.sig == 0;
  return r;
}
}  // namespace

uint32_t reference(const Config& cfg, const StepIn& in, int m, int n) {
  Fmt fa = get_fmt(in.fa, cfg), fb = get_fmt(in.fb, cfg);
  int K = step_k(cfg, fa, fb);
  auto el = [](const std::vector<uint32_t>& v, int k) { return k < (int)v.size() ? v[k] : 0u; };
  uint32_t c = in.C[m][n];
  if (fa.is_int && fb.is_int) {
    int64_t s = (int32_t)c;
    for (int k = 0; k < K; ++k)
      s += decode_exact(fa, el(in.A[m], k), 0).ival * decode_exact(fb, el(in.B[n], k), 0).ival;
    return (uint32_t)s;
  }
  // Specials straight from IEEE double arithmetic.
  bool nan = std::isnan(f32(c)), pinf = f32(c) == INFINITY, ninf = f32(c) == -INFINITY;
  for (int k = 0; k < K; ++k) {
    double p = fmt_value(fa, el(in.A[m], k), in.sa[m]) * fmt_value(fb, el(in.B[n], k), in.sb[n]);
    if (std::isnan(p)) nan = true;
    if (p == INFINITY) pinf = true;
    if (p == -INFINITY) ninf = true;
  }
  if (nan || (pinf && ninf)) return 0x7FC00000u;
  if (pinf) return 0x7F800000u;
  if (ninf) return 0xFF800000u;
  BigFix f;
  bool any = false;
  for (int k = 0; k < K; ++k) {
    Exact a = decode_exact(fa, el(in.A[m], k), in.sa[m]);
    Exact b = decode_exact(fb, el(in.B[n], k), in.sb[n]);
    if (a.zero || b.zero) continue;
    f.add(a.sig * b.sig, a.e + b.e, a.s ^ b.s);
    any = true;
  }
  if (!any || f.zero()) return c;  // exact product sum is zero: D = C, bit for bit
  f.add_fp32(c);
  return f.zero() ? 0 : f.to_fp32();
}

}  // namespace vptcu
