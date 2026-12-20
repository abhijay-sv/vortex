// vptcu.h - C++ model of the VPTCU tensor core.
//
//   Design A (NibbleLattice): the only multiplier is an unsigned 4x4 "brick". Every operand is
//            split into 4-bit digits; a product of an a-digit and b-digit number uses a*b bricks,
//            spread over as many passes as needed.
//   Design B (Exponent-Factored Grid): one edge unit per A row and per B column decodes the
//            format, picks an anchor exponent, and sends each element as digits + a small
//            deficit. PEs only add two shifts; they have no exponent or format logic.
//   Design C (ExactWindow): each PE sums into a 48-bit window. Narrow formats use a static
//            anchor so the window is exact; wide formats anchor to the row/column maximum.
//            C is added once at the end with a single round-to-nearest-even.
//
// The model mirrors the RTL in ../rtl module by module, so its results are bit-exact with it.
#pragma once
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace vptcu {

struct Config {
  int M = 2, N = 2;  // PE grid: rows of A x columns of B
  int TC_K = 4;      // 32-bit words of A and of B consumed per PE per step
  int NB = 64;       // 4x4 bricks per PE
  int W = 48;        // accumulator window width
  bool trim = true;  // PE re-anchor for dynamic-anchor formats (see pe_trim)
  int kmax() const { return 8 * TC_K; }       // most elements per step (4-bit formats)
  int T() const;                               // window bit just above the largest product
  int smax() const { return (T() - 8) / 2; }  // largest per-side shift that stays exact
};

enum Special { SP_NONE = 0, SP_IEEE = 1, SP_FN = 2 };  // Inf/NaN encoding style

// Format descriptor. The base fields are what a programmable format CSR would hold; the
// derived fields are computed from them (fmt_rom() in rtl/vptcu_pkg.sv does the same).
struct Fmt {
  int id = -1;
  const char* name = "?";
  const char* desc = "?";
  bool ok = false, is_int = false, is_signed = false, mx = false;
  Special special = SP_NONE;
  int ebits = 0, mbits = 0, bias = 0;
  int bits = 0;  // width of one element's bit pattern
  int cw = 0;    // container width inside a 32-bit register word
  // derived
  int nd = 0;          // 4-bit digits per significand
  int emax = 0;        // largest finite biased exponent
  bool lift = false;   // significand pre-shifted inside its digits, so the deficit is always 0
  bool stat = false;   // static anchor: the window is exact for this format
};

Fmt get_fmt(int id, const Config& cfg);
int fmt_by_name(const std::string& name);  // -1 if unknown
std::vector<int> all_fmt_ids();
double fmt_value(const Fmt& f, uint32_t bits, int scale = 127);
uint32_t fmt_encode(const Fmt& f, double v);  // round to nearest even, saturating
int step_k(const Config& cfg, const Fmt& fa, const Fmt& fb);  // elements per PE per step
int num_passes(const Config& cfg, int K, int ndA, int ndB);

// ---- Design B: edge unit ----
struct Elem {
  bool s = false, nan = false, inf = false, zero = true;
  int eeff = 0;      // biased exponent, subnormal/zero -> 1
  uint32_t sig = 0;  // significand integer (after lift)
  int def = 0;       // deficit below the anchor
};
struct EdgeOut {
  std::vector<Elem> el;
  int ref = 0;  // reference exponent: format's emax (static) or largest eeff (dynamic)
  int X = 0;    // anchor: element value = sig * 2^(X - 4*nd - def)
};
EdgeOut edge_decode(const Fmt& f, const std::vector<uint32_t>& raw, int K, int scale);

// ---- Design A: brick schedule (one scheduler per tensor core) and digit slots ----
struct Slot { int k = 0, i = 0, j = 0; bool v = false; };
std::vector<Slot> schedule(const Config& cfg, int pass, int K, int ndA, int ndB);
struct Digit { int dig = 0, sh = 0; bool s = false; };  // sh <= 254 + 20, 9 bits
std::vector<Digit> edge_digits(const Fmt& f, const EdgeOut& e, const std::vector<Slot>& sch,
                               bool side_a);

// ---- PE: bricks, per-brick shift into the window, adder tree ----
// Re-anchor: the edge anchor XA+XB is only an upper bound on the largest product exponent.
// g = min over nonzero products of (defA + defB) is how far the largest product actually sits
// below it; subtracting g from every shift aligns to the true maximum. Applied only when a side
// uses a dynamic anchor (exact-window formats never lose bits).
int pe_trim(const Config& cfg, const Fmt& fa, const Fmt& fb, const EdgeOut& a, const EdgeOut& b);
uint64_t brick_place(const Config& cfg, int prod, int sh);
int64_t pe_pass_sum(const Config& cfg, const std::vector<Digit>& a, const std::vector<Digit>& b,
                    int g);

// ---- Design C: merge C and round once ----
uint32_t final_merge(bool out_int, int64_t acc, int xs, uint32_t c, bool p_nan, bool p_pinf,
                     bool p_ninf);

struct StepIn {
  int fa = 0, fb = 0;
  std::vector<std::vector<uint32_t>> A;  // M rows, up to K elements each (zero padded)
  std::vector<std::vector<uint32_t>> B;  // N columns, up to K elements each
  std::vector<int> sa, sb;               // E8M0 block scale per row / column (127 = 1.0)
  std::vector<std::vector<uint32_t>> C;  // M x N, fp32 bits (int32 if both formats are int)
};
struct StepOut {
  std::vector<std::vector<uint32_t>> D;
  int K = 0, passes = 0, cycles = 0;
};
struct Trace {
  std::ostream* os = nullptr;
  int pm = 0, pn = 0;   // PE to show in detail
  bool all_pe = false;  // show every PE in detail
  bool bricks = true;   // print one line per active brick
  int kshow = -1;       // elements k >= kshow are zero padding: summarize them (-1: show all)
};
StepOut run_step(const Config& cfg, const StepIn& in, const Trace* tr = nullptr);

// Exact dot product plus C with a single rounding, computed independently of the model.
uint32_t reference(const Config& cfg, const StepIn& in, int m, int n);

}  // namespace vptcu
