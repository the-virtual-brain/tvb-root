// Standalone pure-C++17 unit tests for TVB C++17 CDE Engine & Diagnostics
// (tvb_linalg.hpp, tvb_cde.hpp, tvb_infer.hpp).
// Zero Python / nanobind / external test-framework dependencies.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "tvb/ml.hpp"
#include "tvb/sbi/tvb_infer.hpp"
#include "tvb/core/tvb_linalg.hpp"
#include "tvb/fit/tvb_priors.hpp"

namespace {

struct TestCase {
  const char *name;
  void (*fn)();
};

std::vector<TestCase> &registry() {
  static std::vector<TestCase> r;
  return r;
}

int g_failures = 0;

struct TestRegistrar {
  TestRegistrar(const char *name, void (*fn)()) {
    registry().push_back({name, fn});
  }
};

void record_failure(const char *expr, const char *file, int line) {
  std::cerr << "  FAIL " << file << ":" << line << ": " << expr << "\n";
  ++g_failures;
}

#define CHECK(cond)                                         \
  do {                                                      \
    if (!(cond)) record_failure(#cond, __FILE__, __LINE__); \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                             \
  do {                                                                    \
    const double _va = static_cast<double>(a);                            \
    const double _vb = static_cast<double>(b);                            \
    if (!(std::isfinite(_va) && std::isfinite(_vb) &&                     \
          std::fabs(_va - _vb) <= (tol))) {                               \
      std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << ": "       \
                << #a << " (" << _va << ") != " << #b << " (" << _vb      \
                << ") within " << (tol) << "\n";                          \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

#define CHECK_THROWS(expr, ExcType)                                       \
  do {                                                                    \
    bool _caught = false;                                                 \
    try {                                                                 \
      (void)(expr);                                                       \
    } catch (const ExcType &) {                                           \
      _caught = true;                                                     \
    } catch (const std::exception &e) {                                   \
      std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << ": "       \
                << #expr << " threw unexpected exception: " << e.what()   \
                << "\n";                                                  \
      ++g_failures;                                                       \
      _caught = true;                                                     \
    }                                                                     \
    if (!_caught) {                                                       \
      record_failure("expected throw " #ExcType " from " #expr, __FILE__, \
                     __LINE__);                                           \
    }                                                                     \
  } while (0)

#define TEST(name)                                      \
  static void test_##name();                            \
  static TestRegistrar reg_##name(#name, &test_##name); \
  static void test_##name()

using namespace tvb::cde;
using namespace tvb::infer;

// Helper to verify analytical parameter, theta, and x gradients against
// central finite differences in double precision.
template <typename Est>
void verify_estimator_gradients_fd(Est &est, const double *theta,
                                   const double *x, int64_t N, int x_width,
                                   double tol = 1e-5, double h = 1e-6) {
  std::vector<double *> params;
  std::vector<size_t> sizes;
  est.collect_params(params, sizes);

  std::vector<std::vector<double>> grad_bufs(params.size());
  std::vector<double *> grad_ptrs(params.size());
  for (size_t ti = 0; ti < params.size(); ++ti) {
    grad_bufs[ti].assign(sizes[ti], 0.0);
    grad_ptrs[ti] = grad_bufs[ti].data();
  }

  const double loss0 = est.loss_and_grad_flat(theta, x, N, grad_ptrs);
  CHECK(std::isfinite(loss0));

  double max_param_err = 0.0;
  for (size_t ti = 0; ti < params.size(); ++ti) {
    double *w = params[ti];
    for (size_t k = 0; k < sizes[ti]; ++k) {
      const double orig = w[k];
      w[k] = orig + h;
      const double lp = est.eval_loss_flat(theta, x, N);
      w[k] = orig - h;
      const double lm = est.eval_loss_flat(theta, x, N);
      w[k] = orig;
      const double fd = (lp - lm) / (2.0 * h);
      const double err = std::fabs(grad_bufs[ti][k] - fd);
      if (err > max_param_err) max_param_err = err;
    }
  }
  CHECK(max_param_err < tol);

  // Check d(log_prob)/d(theta) and d(log_prob)/d(x).
  const int D = est.param_dim();
  std::vector<double> th_mut(theta, theta + static_cast<size_t>(N) * D);
  std::vector<double> x_mut(x, x + static_cast<size_t>(N) * x_width);
  std::vector<double> lp0(static_cast<size_t>(N));
  std::vector<double> gth(static_cast<size_t>(N) * D);
  std::vector<double> gx(static_cast<size_t>(N) * x_width);
  est.log_prob_and_grad_theta_x(th_mut.data(),
                                x_mut.empty() ? nullptr : x_mut.data(), N,
                                lp0.data(), gth.data(),
                                gx.empty() ? nullptr : gx.data());

  std::vector<double> lp_p(static_cast<size_t>(N)),
      lp_m(static_cast<size_t>(N));
  double max_th_err = 0.0;
  for (int64_t r = 0; r < N; ++r) {
    for (int d = 0; d < D; ++d) {
      const size_t idx = static_cast<size_t>(r) * D + d;
      const double orig = th_mut[idx];
      th_mut[idx] = orig + h;
      est.log_prob(th_mut.data(), x_mut.empty() ? nullptr : x_mut.data(), N,
                   lp_p.data());
      th_mut[idx] = orig - h;
      est.log_prob(th_mut.data(), x_mut.empty() ? nullptr : x_mut.data(), N,
                   lp_m.data());
      th_mut[idx] = orig;
      const double fd = (lp_p[static_cast<size_t>(r)] -
                         lp_m[static_cast<size_t>(r)]) /
                        (2.0 * h);
      max_th_err = std::max(max_th_err, std::fabs(gth[idx] - fd));
    }
  }
  CHECK(max_th_err < tol);

  double max_x_err = 0.0;
  for (int64_t r = 0; r < N; ++r) {
    for (int f = 0; f < x_width; ++f) {
      const size_t idx = static_cast<size_t>(r) * x_width + f;
      const double orig = x_mut[idx];
      x_mut[idx] = orig + h;
      est.log_prob(th_mut.data(), x_mut.data(), N, lp_p.data());
      x_mut[idx] = orig - h;
      est.log_prob(th_mut.data(), x_mut.data(), N, lp_m.data());
      x_mut[idx] = orig;
      const double fd = (lp_p[static_cast<size_t>(r)] -
                         lp_m[static_cast<size_t>(r)]) /
                        (2.0 * h);
      max_x_err = std::max(max_x_err, std::fabs(gx[idx] - fd));
    }
  }
  CHECK(max_x_err < tol);
}

// ===========================================================================
// 1. tvb_linalg kernels
// ===========================================================================

TEST(linalg_gemm_trsv_layernorm_and_eigen) {
  PhiloxRng rng(123u, 1u);
  // Test sizes crossing blocking boundaries (BM=32, BN=32/64, BK=64).
  const int M = 41, N = 37, K = 71;
  std::vector<double> A(static_cast<size_t>(M) * K);
  std::vector<double> B_nn(static_cast<size_t>(K) * N);
  std::vector<double> B_nt(static_cast<size_t>(N) * K);
  std::vector<double> A_tn(static_cast<size_t>(K) * M);
  std::vector<double> bias(static_cast<size_t>(N));
  for (double &v : A) v = rng.normal();
  for (double &v : B_nn) v = rng.normal();
  for (double &v : B_nt) v = rng.normal();
  for (double &v : A_tn) v = rng.normal();
  for (double &v : bias) v = rng.normal();

  std::vector<double> C_init(static_cast<size_t>(M) * N);
  for (double &v : C_init) v = rng.normal();

  // gemm_nn
  {
    std::vector<double> C = C_init;
    linalg::gemm_nn<double>(M, N, K, A.data(), K, B_nn.data(), N, C.data(), N,
                            0.7, 0.3, bias.data());
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < N; ++j) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += A[static_cast<size_t>(i) * K + k] *
                 B_nn[static_cast<size_t>(k) * N + j];
        }
        const double ref =
            0.7 * acc + 0.3 * C_init[static_cast<size_t>(i) * N + j] + bias[j];
        CHECK_NEAR(C[static_cast<size_t>(i) * N + j], ref, 1e-11);
      }
    }
  }

  // gemm_tn
  {
    std::vector<double> C = C_init;
    linalg::gemm_tn<double>(M, N, K, A_tn.data(), M, B_nn.data(), N, C.data(),
                            N, 1.2, -0.5, bias.data());
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < N; ++j) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += A_tn[static_cast<size_t>(k) * M + i] *
                 B_nn[static_cast<size_t>(k) * N + j];
        }
        const double ref =
            1.2 * acc - 0.5 * C_init[static_cast<size_t>(i) * N + j] + bias[j];
        CHECK_NEAR(C[static_cast<size_t>(i) * N + j], ref, 1e-11);
      }
    }
  }

  // gemm_nt
  {
    std::vector<double> C = C_init;
    linalg::gemm_nt<double>(M, N, K, A.data(), K, B_nt.data(), K, C.data(), N,
                            -0.8, 0.4, bias.data());
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < N; ++j) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += A[static_cast<size_t>(i) * K + k] *
                 B_nt[static_cast<size_t>(j) * K + k];
        }
        const double ref =
            -0.8 * acc + 0.4 * C_init[static_cast<size_t>(i) * N + j] + bias[j];
        CHECK_NEAR(C[static_cast<size_t>(i) * N + j], ref, 1e-11);
      }
    }
  }

  // trsv_upper: L * x = rhs
  {
    const int D = 6;
    std::vector<double> L(static_cast<size_t>(D) * D, 0.0);
    for (int i = 0; i < D; ++i) {
      L[static_cast<size_t>(i) * D + i] = 0.5 + std::fabs(rng.normal());
      for (int j = i + 1; j < D; ++j) {
        L[static_cast<size_t>(i) * D + j] = rng.normal();
      }
    }
    std::vector<double> rhs(static_cast<size_t>(D)), x(static_cast<size_t>(D));
    for (double &v : rhs) v = rng.normal();
    linalg::trsv_upper<double>(D, L.data(), rhs.data(), x.data());
    for (int i = 0; i < D; ++i) {
      double ax = 0.0;
      for (int j = i; j < D; ++j) {
        ax += L[static_cast<size_t>(i) * D + j] * x[static_cast<size_t>(j)];
      }
      CHECK_NEAR(ax, rhs[static_cast<size_t>(i)], 1e-12);
    }
    // Check singular diagonal throws.
    L[0] = 0.0;
    CHECK_THROWS(linalg::trsv_upper<double>(D, L.data(), rhs.data(), x.data()),
                 std::runtime_error);
  }

  // layer_norm forward / backward vs central finite differences
  {
    const int Nr = 7, D = 11;
    std::vector<double> x(static_cast<size_t>(Nr) * D);
    std::vector<double> g(static_cast<size_t>(D)), b(static_cast<size_t>(D));
    std::vector<double> w_out(static_cast<size_t>(Nr) * D);
    for (double &v : x) v = rng.normal();
    for (double &v : g) v = 0.5 + rng.normal() * 0.2;
    for (double &v : b) v = rng.normal() * 0.2;
    for (double &v : w_out) v = rng.normal();

    std::vector<double> y(x.size()), xhat(x.size()), rstd(static_cast<size_t>(Nr));
    linalg::layer_norm_forward<double>(Nr, D, x.data(), g.data(), b.data(), 1e-5,
                                       y.data(), xhat.data(), rstd.data());
    std::vector<double> bx(x.size()), dg(static_cast<size_t>(D)),
        db(static_cast<size_t>(D));
    linalg::layer_norm_backward<double>(Nr, D, w_out.data(), xhat.data(),
                                        rstd.data(), g.data(), bx.data(),
                                        dg.data(), db.data());

    auto scalar_obj = [&](const std::vector<double> &xv,
                          const std::vector<double> &gv,
                          const std::vector<double> &bv) {
      std::vector<double> yv(xv.size()), xhv(xv.size()), rv(static_cast<size_t>(Nr));
      linalg::layer_norm_forward<double>(Nr, D, xv.data(), gv.data(), bv.data(),
                                         1e-5, yv.data(), xhv.data(), rv.data());
      double s = 0.0;
      for (size_t i = 0; i < yv.size(); ++i) s += yv[i] * w_out[i];
      return s;
    };
    const double h = 1e-6;
    for (size_t i = 0; i < x.size(); ++i) {
      std::vector<double> xp = x, xm = x;
      xp[i] += h;
      xm[i] -= h;
      const double fd = (scalar_obj(xp, g, b) - scalar_obj(xm, g, b)) / (2 * h);
      CHECK_NEAR(bx[i], fd, 1e-7);
    }
    for (size_t j = 0; j < g.size(); ++j) {
      std::vector<double> gp = g, gm = g, bp = b, bm = b;
      gp[j] += h;
      gm[j] -= h;
      bp[j] += h;
      bm[j] -= h;
      CHECK_NEAR(dg[j],
                 (scalar_obj(x, gp, b) - scalar_obj(x, gm, b)) / (2 * h), 1e-7);
      CHECK_NEAR(db[j],
                 (scalar_obj(x, g, bp) - scalar_obj(x, g, bm)) / (2 * h), 1e-7);
    }
  }

  // symmetric_jacobi_eigen_desc
  {
    const int D = 5;
    std::vector<double> H(static_cast<size_t>(D) * D, 0.0);
    for (int i = 0; i < D; ++i) {
      for (int j = i; j < D; ++j) {
        double s = 0.0;
        for (int k = 0; k < D; ++k) {
          s += A[static_cast<size_t>(i) * K + k] *
               A[static_cast<size_t>(j) * K + k];
        }
        H[static_cast<size_t>(i) * D + j] = s;
        H[static_cast<size_t>(j) * D + i] = s;
      }
    }
    std::vector<double> evals(static_cast<size_t>(D));
    std::vector<double> evecs(static_cast<size_t>(D) * D);
    linalg::symmetric_jacobi_eigen_desc(D, H.data(), evals.data(),
                                        evecs.data());
    for (int j = 0; j + 1 < D; ++j) CHECK(evals[j] >= evals[j + 1]);
    for (int i = 0; i < D; ++i) {
      for (int j = 0; j < D; ++j) {
        double rec = 0.0;
        double ortho = 0.0;
        for (int k = 0; k < D; ++k) {
          rec += evecs[static_cast<size_t>(i) * D + k] *
                 evals[static_cast<size_t>(k)] *
                 evecs[static_cast<size_t>(j) * D + k];
          ortho += evecs[static_cast<size_t>(k) * D + i] *
                   evecs[static_cast<size_t>(k) * D + j];
        }
        CHECK_NEAR(rec, H[static_cast<size_t>(i) * D + j], 1e-10);
        CHECK_NEAR(ortho, (i == j ? 1.0 : 0.0), 1e-11);
      }
    }
  }
}

// ===========================================================================
// 2. Analytical Gradients vs Finite Differences (MDN, MAF, NSF, AttnMAF)
// ===========================================================================

TEST(mdn_gradients_match_finite_differences) {
  PhiloxRng rng(7u, 1u);
  const int64_t N = 12;
  for (const std::vector<int> &hdims :
       {std::vector<int>{10, 8}, std::vector<int>{}}) {
    for (int D : {1, 3}) {
      const int F = 2;
      MdnEstimator<double> mdn(D, F, 4, hdims);
      mdn.init_weights(99u);
      // Perturb weights to non-zero output values so offdiag/diag are active.
      std::vector<double *> ps;
      std::vector<size_t> szs;
      mdn.collect_params(ps, szs);
      for (size_t ti = 0; ti < ps.size(); ++ti) {
        for (size_t k = 0; k < szs[ti]; ++k) ps[ti][k] = rng.normal() * 0.3;
      }
      std::vector<double> th(static_cast<size_t>(N) * D),
          x(static_cast<size_t>(N) * F);
      for (double &v : th) v = rng.normal();
      for (double &v : x) v = rng.normal();
      verify_estimator_gradients_fd(mdn, th.data(), x.data(), N, F, 1e-5);
    }
  }
}

TEST(maf_gradients_match_finite_differences) {
  PhiloxRng rng(17u, 1u);
  const int64_t N = 12;
  for (int cu : {0, 6}) {
    for (int D : {1, 3}) {
      const int F = 2;
      MafEstimator<double> maf(D, F, 3, {8, 8}, cu, 7.0, PermuteKind::Random);
      maf.init_weights(42u);
      std::vector<double *> ps;
      std::vector<size_t> szs;
      maf.collect_params(ps, szs);
      for (size_t ti = 0; ti < ps.size(); ++ti) {
        for (size_t k = 0; k < szs[ti]; ++k) ps[ti][k] = rng.normal() * 0.25;
      }
      std::vector<double> th(static_cast<size_t>(N) * D),
          x(static_cast<size_t>(N) * F);
      for (double &v : th) v = rng.normal();
      for (double &v : x) v = rng.normal();
      verify_estimator_gradients_fd(maf, th.data(), x.data(), N, F, 1e-5);
    }
  }
}

TEST(nsf_rqs_inverse_and_gradients_match_finite_differences) {
  // 1. Direct 1D spline round-trip across [-6, 6] (interior + tails)
  PhiloxRng rng(29u, 1u);
  const rqs_detail::RqsParams1D<double> cfg{4.0, 7, 1e-3, 1e-3, 1e-3};
  std::vector<double> raw(static_cast<size_t>(3 * cfg.K - 1));
  for (double &v : raw) v = rng.normal() * 1.2;
  std::vector<double> pw, ph, W, H, xk, yk, dk, sig_s;
  for (int i = 0; i <= 120; ++i) {
    const double x = -6.0 + 0.1 * i;
    double y = 0.0, ld = 0.0;
    int bin = -1;
    rqs_detail::rqs_forward_scalar(x, raw.data(), cfg, y, ld, bin, pw, ph, W, H,
                                   xk, yk, dk, sig_s);
    const double x_rec = rqs_detail::rqs_inverse_scalar(
        y, raw.data(), cfg, pw, ph, W, H, xk, yk, dk, sig_s);
    CHECK_NEAR(x_rec, x, 1e-11);
  }

  // 2. Full NsfEstimator parameter, theta, and x gradients vs FD
  const int64_t N = 10;
  for (int cu : {0, 6}) {
    for (int D : {1, 3}) {
      const int F = 2;
      NsfEstimator<double> nsf(D, F, 3, {8, 8}, cu, 5, 3.5, PermuteKind::Random);
      nsf.init_weights(55u);
      std::vector<double *> ps;
      std::vector<size_t> szs;
      nsf.collect_params(ps, szs);
      for (size_t ti = 0; ti < ps.size(); ++ti) {
        for (size_t k = 0; k < szs[ti]; ++k) ps[ti][k] = rng.normal() * 0.2;
      }
      std::vector<double> th(static_cast<size_t>(N) * D),
          x(static_cast<size_t>(N) * F);
      for (double &v : th) v = rng.normal() * 1.5;
      for (double &v : x) v = rng.normal();
      verify_estimator_gradients_fd(nsf, th.data(), x.data(), N, F, 1e-5);
    }
  }
}

TEST(attn_maf_gradients_softmax_bias_and_linear) {
  PhiloxRng rng(71u, 1u);
  const int64_t N = 6;
  const int D = 2;
  const int TS = 4;
  const int FT = 3;

  std::vector<double> th(static_cast<size_t>(N) * D);
  std::vector<double> x_seq(static_cast<size_t>(N) * TS * FT);
  for (double &v : th) v = rng.normal();
  for (double &v : x_seq) v = rng.normal();

  std::vector<double> bias(static_cast<size_t>(TS) * TS);
  for (double &v : bias) v = rng.normal();

  // Softmax attention with 2 blocks and structural attn_bias (tests e_bias_scale sum!)
  {
    AttnMafEstimator<double> est(D, TS, FT, /*d_model=*/8, /*n_heads=*/2,
                                 /*enc_blocks=*/2, /*ffn_mult=*/2,
                                 /*flow_blocks=*/2, {8}, AttnType::Softmax,
                                 bias, 1);
    est.init_weights(101u);
    std::vector<double *> ps;
    std::vector<size_t> szs;
    est.collect_params(ps, szs);
    for (size_t ti = 0; ti < ps.size(); ++ti) {
      for (size_t k = 0; k < szs[ti]; ++k) ps[ti][k] = rng.normal() * 0.2;
    }
    verify_estimator_gradients_fd(est, th.data(), x_seq.data(), N, TS * FT,
                                  1e-5);
  }

  // Linear attention (elu+1 kernel)
  {
    AttnMafEstimator<double> est(D, TS, FT, /*d_model=*/8, /*n_heads=*/2,
                                 /*enc_blocks=*/2, /*ffn_mult=*/2,
                                 /*flow_blocks=*/2, {8}, AttnType::Linear);
    est.init_weights(102u);
    std::vector<double *> ps;
    std::vector<size_t> szs;
    est.collect_params(ps, szs);
    for (size_t ti = 0; ti < ps.size(); ++ti) {
      for (size_t k = 0; k < szs[ti]; ++k) ps[ti][k] = rng.normal() * 0.2;
    }
    verify_estimator_gradients_fd(est, th.data(), x_seq.data(), N, TS * FT,
                                  1e-5);
  }
}

// ===========================================================================
// 3. 2D Numerical Quadrature Integral == 1.0
// ===========================================================================

template <typename Est>
double integrate_2d_cde(const Est &est, double x_val) {
  const int M = 181;
  const double lo = -8.5, hi = 8.5;
  const double step = (hi - lo) / (M - 1);
  std::vector<double> grid(static_cast<size_t>(M) * M * 2);
  std::vector<double> x(static_cast<size_t>(M) * M, x_val);
  std::vector<double> lp(static_cast<size_t>(M) * M);
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < M; ++j) {
      const size_t idx = static_cast<size_t>(i) * M + j;
      grid[idx * 2 + 0] = lo + i * step;
      grid[idx * 2 + 1] = lo + j * step;
    }
  }
  est.log_prob(grid.data(), x.data(), static_cast<int64_t>(M) * M, lp.data());
  double total = 0.0;
  for (int i = 0; i < M; ++i) {
    const double wi = (i == 0 || i == M - 1) ? 0.5 : 1.0;
    for (int j = 0; j < M; ++j) {
      const double wj = (j == 0 || j == M - 1) ? 0.5 : 1.0;
      total += wi * wj * std::exp(lp[static_cast<size_t>(i) * M + j]);
    }
  }
  return total * step * step;
}

TEST(density_2d_quadrature_normalization) {
  PhiloxRng rng(313u, 1u);
  auto scramble = [&](auto &est) {
    est.init_weights(7u);
    std::vector<double *> ps;
    std::vector<size_t> szs;
    est.collect_params(ps, szs);
    for (size_t ti = 0; ti < ps.size(); ++ti) {
      for (size_t k = 0; k < szs[ti]; ++k) ps[ti][k] = rng.normal() * 0.25;
    }
  };

  {
    MdnEstimator<double> mdn(2, 1, 4, {12, 12});
    scramble(mdn);
    CHECK_NEAR(integrate_2d_cde(mdn, 0.5), 1.0, 0.01);
  }
  {
    MafEstimator<double> maf(2, 1, 3, {12, 12}, 6);
    scramble(maf);
    CHECK_NEAR(integrate_2d_cde(maf, -0.3), 1.0, 0.01);
  }
  {
    NsfEstimator<double> nsf(2, 1, 3, {12, 12}, 6, 6, 4.0);
    scramble(nsf);
    CHECK_NEAR(integrate_2d_cde(nsf, 0.7), 1.0, 0.01);
  }

  // Transformed NpePosterior with BoxUniform[-2, 3] x Gamma(3.0, 2.0)
  {
    ProductPrior prior;
    prior.dims = {
        PriorSpec1D::box_uniform(-2.0, 3.0, "a"),
        PriorSpec1D::gamma(3.0, 2.0, "b"),
    };
    const int64_t N = 400;
    std::vector<double> th(static_cast<size_t>(N) * 2);
    prior.sample_batch(N, 888u, th.data());
    std::vector<double> x(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
      x[static_cast<size_t>(i)] =
          th[static_cast<size_t>(i) * 2] + th[static_cast<size_t>(i) * 2 + 1] +
          0.3 * rng.normal();
    }
    NpePosterior post;
    EstimatorParams ep;
    ep.n_blocks = 3;
    ep.hidden_dims = {16, 16};
    ep.ensemble_size = 2;
    TrainConfig tcfg;
    tcfg.n_epochs = 40;
    tcfg.batch_size = 64;
    tcfg.learning_rate = 3e-3;
    post.fit(prior, th.data(), x.data(), N, 1, CdeKind::NSF, ep, tcfg);

    // 2D quadrature over [-2, 3] x (0, 6]
    const int M1 = 121, M2 = 121;
    const double h1 = 5.0 / (M1 - 1);
    const double h2 = (6.0 - 1e-4) / (M2 - 1);
    std::vector<double> grid(static_cast<size_t>(M1) * M2 * 2);
    std::vector<double> lp(static_cast<size_t>(M1) * M2);
    for (int i = 0; i < M1; ++i) {
      for (int j = 0; j < M2; ++j) {
        const size_t idx = static_cast<size_t>(i) * M2 + j;
        grid[idx * 2 + 0] = -2.0 + i * h1;
        grid[idx * 2 + 1] = 1e-4 + j * h2;
      }
    }
    const double x_obs = 1.5;
    post.log_prob(grid.data(), &x_obs, static_cast<int64_t>(M1) * M2, true,
                  lp.data());
    double integral = 0.0;
    for (int i = 0; i < M1; ++i) {
      const double wi = (i == 0 || i == M1 - 1) ? 0.5 : 1.0;
      for (int j = 0; j < M2; ++j) {
        const double wj = (j == 0 || j == M2 - 1) ? 0.5 : 1.0;
        const double lpv = lp[static_cast<size_t>(i) * M2 + j];
        if (std::isfinite(lpv)) integral += wi * wj * std::exp(lpv);
      }
    }
    integral *= h1 * h2;
    CHECK_NEAR(integral, 1.0, 0.02);

    // Reject out-of-support points cleanly with -inf.
    const double bad_pts[4] = {-2.5, 1.0, 0.5, -0.1};
    double bad_lp[2] = {0.0, 0.0};
    post.log_prob(bad_pts, &x_obs, 2, true, bad_lp);
    CHECK(bad_lp[0] == -std::numeric_limits<double>::infinity());
    CHECK(bad_lp[1] == -std::numeric_limits<double>::infinity());
  }
}

// ===========================================================================
// 4. Bimodal Recovery & Early Stopping
// ===========================================================================

TEST(bimodal_recovery_and_early_stopping) {
  PhiloxRng rng(501u, 1u);
  const int64_t N = 1500;
  std::vector<float> th(static_cast<size_t>(N));
  std::vector<float> x(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) {
    const double xv = 0.5 + 1.5 * rng.uniform01();
    const double sign = (rng.uniform01() < 0.5) ? -1.0 : 1.0;
    const double yv = sign * 1.5 * xv + 0.15 * rng.normal();
    x[static_cast<size_t>(i)] = static_cast<float>(xv);
    th[static_cast<size_t>(i)] = static_cast<float>(yv);
  }
  // Inject a non-finite row to verify finite filtering in fit().
  th[0] = std::numeric_limits<float>::quiet_NaN();

  TrainConfig cfg;
  cfg.n_epochs = 80;
  cfg.batch_size = 128;
  cfg.learning_rate = 5e-3;
  cfg.validation_fraction = 0.15;
  cfg.patience = 12;
  cfg.seed = 42u;

  const float x_q = 1.2f;  // modes at +/- 1.8
  auto check_bimodal_samples = [](const std::vector<float> &smp) {
    int pos_cnt = 0, neg_cnt = 0;
    double abs_mean = 0.0;
    for (float v : smp) {
      if (v > 0.8f) ++pos_cnt;
      if (v < -0.8f) ++neg_cnt;
      abs_mean += std::fabs(static_cast<double>(v));
    }
    abs_mean /= static_cast<double>(smp.size());
    CHECK(pos_cnt > 150 && neg_cnt > 150);
    CHECK_NEAR(abs_mean, 1.8, 0.35);
  };

  {
    MdnEstimator<float> mdn(1, 1, 4, {24, 24});
    const auto hist = mdn.fit(th.data(), x.data(), N, cfg);
    CHECK(!hist.loss_history.empty());
    CHECK(!hist.val_loss_history.empty());
    std::vector<float> smp(600);
    mdn.sample(&x_q, 1, 600, 1u, smp.data());
    check_bimodal_samples(smp);
  }
  {
    NsfEstimator<float> nsf(1, 1, 3, {24, 24}, 12, 8, 5.0);
    TrainConfig nsf_cfg = cfg;
    nsf_cfg.n_epochs = 120;
    nsf.fit(th.data(), x.data(), N, nsf_cfg);
    std::vector<float> smp(600);
    nsf.sample(&x_q, 1, 600, 3u, smp.data());
    check_bimodal_samples(smp);
  }
  // 2D conditional bimodal distribution for MAF (a 1D affine MAF is unimodal,
  // whereas 2D MAF couples dimensions to capture two separated modes!).
  {
    const int64_t N2 = 1500;
    std::vector<float> th2(static_cast<size_t>(N2) * 2);
    std::vector<float> x2(static_cast<size_t>(N2));
    for (int64_t i = 0; i < N2; ++i) {
      const double xv = 0.5 + 1.5 * rng.uniform01();
      const double sign = (rng.uniform01() < 0.5) ? -1.0 : 1.0;
      x2[static_cast<size_t>(i)] = static_cast<float>(xv);
      th2[static_cast<size_t>(i) * 2 + 0] =
          static_cast<float>(sign * 1.2 + 0.2 * rng.normal());
      th2[static_cast<size_t>(i) * 2 + 1] =
          static_cast<float>(sign * 1.5 * xv + 0.15 * rng.normal());
    }
    MafEstimator<float> maf2(2, 1, 5, {24, 24}, 12);
    TrainConfig mcfg = cfg;
    mcfg.n_epochs = 120;
    maf2.fit(th2.data(), x2.data(), N2, mcfg);
    std::vector<float> smp2(600 * 2);
    maf2.sample(&x_q, 1, 600, 2u, smp2.data());
    int q_pp = 0, q_nn = 0;
    for (int s = 0; s < 600; ++s) {
      if (smp2[static_cast<size_t>(s) * 2 + 0] > 0.5f &&
          smp2[static_cast<size_t>(s) * 2 + 1] > 0.8f) {
        ++q_pp;
      }
      if (smp2[static_cast<size_t>(s) * 2 + 0] < -0.5f &&
          smp2[static_cast<size_t>(s) * 2 + 1] < -0.8f) {
        ++q_nn;
      }
    }
    CHECK(q_pp > 150 && q_nn > 150);
  }

  // Early stopping check with tiny patience on over-parameterized noise
  TrainConfig es_cfg;
  es_cfg.n_epochs = 200;
  es_cfg.batch_size = 32;
  es_cfg.learning_rate = 1e-2;
  es_cfg.validation_fraction = 0.25;
  es_cfg.patience = 3;
  es_cfg.seed = 77u;
  MdnEstimator<float> mdn_es(1, 1, 6, {32, 32});
  const auto es_hist = mdn_es.fit(th.data(), x.data(), 120, es_cfg);
  CHECK(static_cast<int>(es_hist.loss_history.size()) < 200);
  CHECK(es_hist.best_epoch >= 0);
  double min_v = std::numeric_limits<double>::infinity();
  for (double v : es_hist.val_loss_history) min_v = std::min(min_v, v);
  CHECK_NEAR(es_hist.best_val_loss, min_v, 1e-12);
}

// ===========================================================================
// 5. NpePosterior Ensembles, Physical Gradients, Active Subspace & Serde
// ===========================================================================

TEST(npe_ensemble_grad_active_subspace_and_serde) {
  PhiloxRng rng(909u, 1u);
  ProductPrior prior;
  prior.dims = {
      PriorSpec1D::box_uniform(-2.0, 2.0, "theta1"),
      PriorSpec1D::box_uniform(-2.0, 2.0, "theta2"),
  };

  // Ridge model: x = theta1 + theta2 + 0.1 * eps => sensitive along [1, 1]/sqrt(2)
  const int64_t N = 1200;
  std::vector<double> th(static_cast<size_t>(N) * 2);
  // Domain separation changed prior_key(seed); use seed=1234u whose interior ridge draws avoid the +/-2 logit wall.
  prior.sample_batch(N, 1234u, th.data());
  std::vector<double> x(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) {
    x[static_cast<size_t>(i)] =
        th[static_cast<size_t>(i) * 2] + th[static_cast<size_t>(i) * 2 + 1] +
        0.1 * rng.normal();
  }

  NpePosterior post;
  EstimatorParams ep;
  ep.n_components = 4;
  ep.hidden_dims = {24, 24};
  ep.ensemble_size = 3;
  TrainConfig tcfg;
  tcfg.n_epochs = 80;
  tcfg.batch_size = 128;
  tcfg.learning_rate = 5e-3;
  tcfg.patience = 10;
  tcfg.seed = 12u;
  tcfg.n_threads = 2;

  post.fit(prior, th.data(), x.data(), N, 1, CdeKind::MDN, ep, tcfg);
  CHECK(post.ensemble_size() == 3);

  // Verify NpePosterior physical grad_log_prob vs central finite difference.
  const double x_obs = 0.5;
  const double th_test[4] = {0.2, 0.3, -0.4, 0.9};
  double g_an[4] = {};
  double lp0[2] = {};
  post.grad_log_prob(th_test, &x_obs, 2, true, g_an, lp0);
  const double h = 1e-4;
  for (int r = 0; r < 2; ++r) {
    for (int d = 0; d < 2; ++d) {
      double tp[2] = {th_test[r * 2 + 0], th_test[r * 2 + 1]};
      double tm[2] = {th_test[r * 2 + 0], th_test[r * 2 + 1]};
      tp[d] += h;
      tm[d] -= h;
      double lpp = 0.0, lpm = 0.0;
      post.log_prob(tp, &x_obs, 1, true, &lpp);
      post.log_prob(tm, &x_obs, 1, true, &lpm);
      const double fd = (lpp - lpm) / (2.0 * h);
      CHECK_NEAR(g_an[r * 2 + d], fd, 5e-3);  // float32 model weights
    }
  }

  // Active subspace ridge recovery
  std::vector<double> smp(400 * 2);
  post.sample(&x_obs, 1, 400, 99u, smp.data());
  std::vector<double> H, evals, evecs;
  post.active_subspace_matrix(&x_obs, smp.data(), 400, H, evals, evecs);
  CHECK(evals[0] > 5.0 * evals[1]);
  const double v0_0 = evecs[0 * 2 + 0];
  const double v0_1 = evecs[1 * 2 + 0];
  const double dot_ridge =
      std::fabs(v0_0 * (1.0 / std::sqrt(2.0)) + v0_1 * (1.0 / std::sqrt(2.0)));
  CHECK(dot_ridge > 0.97);

  // TVBN v1 binary serialization round-trip + corruption checks
  const auto bytes = post.to_bytes();
  const NpePosterior loaded = NpePosterior::from_bytes(bytes.data(), bytes.size());
  CHECK(loaded.ensemble_size() == 3);
  double lp_loaded[2] = {};
  loaded.log_prob(th_test, &x_obs, 2, true, lp_loaded);
  CHECK_NEAR(lp_loaded[0], lp0[0], 1e-12);
  CHECK_NEAR(lp_loaded[1], lp0[1], 1e-12);

  // Corrupt TVBN tests
  CHECK_THROWS(NpePosterior::from_bytes(bytes.data(), 6u), std::runtime_error);
  CHECK_THROWS(NpePosterior::from_bytes(bytes.data(), 10u), std::invalid_argument);
  auto bad_magic = bytes;
  bad_magic[0] = 'X';
  CHECK_THROWS(NpePosterior::from_bytes(bad_magic.data(), bad_magic.size()),
               std::runtime_error);
  auto bad_ver = bytes;
  bad_ver[4] = 99u;
  CHECK_THROWS(NpePosterior::from_bytes(bad_ver.data(), bad_ver.size()),
               std::runtime_error);
  auto trailing = bytes;
  trailing.push_back(0xAAu);
  CHECK_THROWS(NpePosterior::from_bytes(trailing.data(), trailing.size()),
               std::runtime_error);

  // Also check TVBC round-trip & corruption on AttnMafEstimator & NsfEstimator
  NsfEstimator<float> nsf(2, 1, 2, {8}, 4, 4, 3.0);
  nsf.init_weights(7u);
  const auto cbytes = nsf.to_bytes();
  const auto nsf2 = CdeModel<float>::from_bytes(cbytes.data(), cbytes.size());
  CHECK(nsf2.kind() == CdeKind::NSF);
  float th_f[2] = {0.2f, -0.3f}, x_f = 0.1f, lp_c1 = 0.0f, lp_c2 = 0.0f;
  nsf.log_prob(th_f, &x_f, 1, &lp_c1);
  nsf2.log_prob(th_f, &x_f, 1, &lp_c2);
  CHECK_NEAR(lp_c1, lp_c2, 1e-12);
  auto c_trunc = cbytes;
  c_trunc.pop_back();
  CHECK_THROWS(CdeModel<float>::from_bytes(c_trunc.data(), c_trunc.size()),
               std::runtime_error);
  auto c_trail = cbytes;
  c_trail.push_back(0x01u);
  CHECK_THROWS(CdeModel<float>::from_bytes(c_trail.data(), c_trail.size()),
               std::runtime_error);

  AttnMafEstimator<float> amaf(2, 3, 2, 4, 2, 1, 2, 2, {8}, AttnType::Softmax,
                               std::vector<float>(9, 0.1f), 1);
  amaf.init_weights(5u);
  const auto abytes = amaf.to_bytes();
  const auto amaf2 = AttnMafEstimator<float>::from_bytes(abytes.data(),
                                                         abytes.size());
  std::vector<float> seq(6, 0.25f);
  float alp1 = 0.0f, alp2 = 0.0f;
  amaf.log_prob(th_f, seq.data(), 1, &alp1);
  amaf2.log_prob(th_f, seq.data(), 1, &alp2);
  CHECK_NEAR(alp1, alp2, 1e-12);
}

// ===========================================================================
// 6. Parallel Calibration & MCMC Diagnostics (SBC, HPD, Coverage, R-hat, ESS)
// ===========================================================================

TEST(diagnostics_parallel_sbc_hpd_coverage_and_mcmc) {
  PhiloxRng rng(707u, 1u);
  ProductPrior prior;
  prior.dims = {PriorSpec1D::box_uniform(-3.0, 3.0, "theta")};

  const int64_t N = 1500;
  std::vector<double> th(static_cast<size_t>(N));
  prior.sample_batch(N, 123u, th.data());
  std::vector<double> x(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) {
    x[static_cast<size_t>(i)] =
        th[static_cast<size_t>(i)] + 0.4 * rng.normal();
  }

  NpePosterior post;
  EstimatorParams ep;
  ep.n_blocks = 3;
  ep.hidden_dims = {20, 20};
  TrainConfig tcfg;
  tcfg.n_epochs = 70;
  tcfg.batch_size = 128;
  tcfg.learning_rate = 5e-3;
  tcfg.seed = 9u;
  post.fit(prior, th.data(), x.data(), N, 1, CdeKind::MAF, ep, tcfg);

  const int64_t n_cal = 120;
  std::vector<double> th_cal(static_cast<size_t>(n_cal));
  prior.sample_batch(n_cal, 456u, th_cal.data());
  std::vector<double> x_cal(static_cast<size_t>(n_cal));
  for (int64_t i = 0; i < n_cal; ++i) {
    x_cal[static_cast<size_t>(i)] =
        th_cal[static_cast<size_t>(i)] + 0.4 * rng.normal();
  }

  // Deterministic SBC ranks across n_threads=1 vs n_threads=4
  const auto r1 = sbc_ranks_parallel(post, th_cal.data(), x_cal.data(), n_cal,
                                     99, 77u, 1);
  const auto r4 = sbc_ranks_parallel(post, th_cal.data(), x_cal.data(), n_cal,
                                     99, 77u, 4);
  CHECK(r1 == r4);

  const double levels[2] = {0.5, 0.9};
  const auto ccov =
      central_coverage_from_ranks(r1.data(), n_cal, 1, 99, levels, 2);
  CHECK_NEAR(ccov[0], 0.5, 0.15);
  CHECK_NEAR(ccov[1], 0.9, 0.12);

  const auto hcov = hpd_coverage_parallel(post, th_cal.data(), x_cal.data(),
                                          n_cal, levels, 2, 99, 78u, 2);
  CHECK_NEAR(hcov[0], 0.5, 0.15);
  CHECK_NEAR(hcov[1], 0.9, 0.12);

  // Shrinkage & z-score on analytical draws
  std::vector<double> fake_draws(5000);
  for (double &v : fake_draws) v = 2.0 + 0.5 * rng.normal();
  const double th_true = 2.0, pstd = 2.0;
  std::vector<double> shr, zs;
  shrinkage_zscore(fake_draws.data(), &th_true, &pstd, 1, 5000, 1, shr, zs);
  CHECK_NEAR(shr[0], 1.0 - 0.25 / 4.0, 0.03);
  CHECK(std::fabs(zs[0]) < 0.08);

  // R-hat and ESS on AR(1) and shifted/scaled chains
  const int C = 4, T = 2000;
  std::vector<double> chains(static_cast<size_t>(C) * T, 0.0);
  for (int c = 0; c < C; ++c) {
    for (int t = 1; t < T; ++t) {
      chains[static_cast<size_t>(c) * T + t] =
          0.9 * chains[static_cast<size_t>(c) * T + t - 1] + rng.normal();
    }
  }
  const auto rh_ok = rhat(chains.data(), C, T, 1);
  const auto eb_ok = ess_bulk(chains.data(), C, T, 1);
  const auto et_ok = ess_tail(chains.data(), C, T, 1);
  CHECK(rh_ok[0] < 1.03);
  const double expected_ess = C * T * (1.0 - 0.9) / (1.0 + 0.9);
  CHECK_NEAR(eb_ok[0], expected_ess, 0.35 * expected_ess);
  CHECK(et_ok[0] > 100.0);

  auto shifted = chains;
  for (int t = 0; t < T; ++t) shifted[static_cast<size_t>(t)] += 8.0;
  CHECK(rhat(shifted.data(), C, T, 1)[0] > 1.3);

  auto scaled = chains;
  for (int t = 0; t < T; ++t) scaled[static_cast<size_t>(t)] *= 4.0;
  CHECK(rhat(scaled.data(), C, T, 1)[0] > 1.1);
}

TEST(step1_cde_hardening_serde_and_exception_safety) {
  using namespace tvb::cde;
  using namespace tvb::infer;

  // 1) Invalid fit(hidden_dims={32, -1}) leaves estimator untrained & uncorrupted.
  std::vector<float> th_tiny{0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f};
  std::vector<float> x_tiny{1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, -1.0f, 0.0f,
                            0.2f, 0.3f, -0.2f, 0.4f, 0.5f, -0.1f, -0.4f, 0.6f};
  TrainConfig bad_cfg;
  bad_cfg.hidden_dims = {32, -1};
  bad_cfg.n_epochs = 2;
  bad_cfg.batch_size = 4;

  {
    MdnEstimator<float> mdn(1, 2, 2, {16});
    CHECK(!mdn.is_trained());
    CHECK_THROWS(mdn.fit(th_tiny.data(), x_tiny.data(), 8, bad_cfg),
                 std::invalid_argument);
    CHECK(!mdn.is_trained());
    CHECK(mdn.hidden_dims() == std::vector<int>{16});
    // Also verify invalid set_hidden_dims on an already-trained estimator preserves weights/dims.
    mdn.init_weights(7u);
    CHECK(mdn.is_trained());
    CHECK_THROWS(mdn.set_hidden_dims({32, -1}), std::invalid_argument);
    CHECK(mdn.is_trained());
    CHECK(mdn.hidden_dims() == std::vector<int>{16});
    mdn.set_hidden_dims({12});
    CHECK(!mdn.is_trained());
  }
  {
    MafEstimator<float> maf(2, 2, 2, {16}, 4);
    std::vector<float> th2(16u, 0.1f);
    CHECK_THROWS(maf.fit(th2.data(), x_tiny.data(), 8, bad_cfg),
                 std::invalid_argument);
    CHECK(!maf.is_trained());
    CHECK(maf.hidden_dims() == std::vector<int>{16});
  }
  {
    NsfEstimator<float> nsf(2, 2, 2, {16}, 4, 4);
    std::vector<float> th2(16u, 0.1f);
    CHECK_THROWS(nsf.fit(th2.data(), x_tiny.data(), 8, bad_cfg),
                 std::invalid_argument);
    CHECK(!nsf.is_trained());
    CHECK(nsf.hidden_dims() == std::vector<int>{16});
  }
  {
    AttnMafEstimator<float> amaf(2, 2, 2, 8, 2, 1, 2, 2, {16});
    std::vector<float> th2(16u, 0.1f);
    std::vector<float> x_seq(32u, 0.2f);
    CHECK_THROWS(amaf.fit(th2.data(), x_seq.data(), 8, bad_cfg),
                 std::invalid_argument);
    CHECK(!amaf.is_trained());
  }

  // 2) TVBC & TVBN adversarial header, overflow, state, and kind checks.
  auto patch_i32 = [](std::vector<uint8_t> &b, size_t off, int32_t v) {
    uint32_t u = static_cast<uint32_t>(v);
    for (int i = 0; i < 4; ++i) b[off + static_cast<size_t>(i)] = static_cast<uint8_t>((u >> (8 * i)) & 0xFFu);
  };
  auto patch_u32 = [](std::vector<uint8_t> &b, size_t off, uint32_t u) {
    for (int i = 0; i < 4; ++i) b[off + static_cast<size_t>(i)] = static_cast<uint8_t>((u >> (8 * i)) & 0xFFu);
  };

  MdnEstimator<float> mdn_ok(1, 2, 2, {8});
  mdn_ok.init_weights(11u);
  const auto mdn_bytes = mdn_ok.to_bytes();
  {
    auto bad = mdn_bytes;
    patch_i32(bad, 12u, 70000);  // param_dim > 65536
    CHECK_THROWS(CdeModel<float>::from_bytes(bad.data(), bad.size()),
                 std::runtime_error);
  }
  {
    auto bad = mdn_bytes;
    patch_i32(bad, 20u, 1);  // unexpected seq_len for MDN
    CHECK_THROWS(CdeModel<float>::from_bytes(bad.data(), bad.size()),
                 std::runtime_error);
  }
  {
    auto bad = mdn_bytes;
    patch_i32(bad, 36u, 70000);  // mdn.K > 65536
    CHECK_THROWS(CdeModel<float>::from_bytes(bad.data(), bad.size()),
                 std::runtime_error);
  }

  AttnMafEstimator<float> amaf_ok(2, 2, 3, 8, 2, 1, 2, 2, {8});
  amaf_ok.init_weights(13u);
  const auto amaf_bytes = amaf_ok.to_bytes();
  {
    // Mutate nested flow TVBC header is_trained=0 while outer is_trained=1.
    auto bad = amaf_bytes;
    size_t nested_off = 0u;
    for (size_t i = 36u; i + 36u <= bad.size(); ++i) {
      if (bad[i] == 'T' && bad[i + 1] == 'V' && bad[i + 2] == 'B' &&
          bad[i + 3] == 'C') {
        nested_off = i;
        break;
      }
    }
    CHECK(nested_off > 0u);
    patch_u32(bad, nested_off + 32u, 0u);
    CHECK_THROWS(CdeModel<float>::from_bytes(bad.data(), bad.size()),
                 std::runtime_error);
  }
  {
    auto bad = amaf_bytes;
    patch_i32(bad, 16u, 999);  // feature_dim != seq_len * token_dim
    CHECK_THROWS(CdeModel<float>::from_bytes(bad.data(), bad.size()),
                 std::runtime_error);
  }

  // Synthesize TVBN blobs for Standardizer & NpePosterior::from_bytes hardening.
  auto make_tvbn_blob = [](const ProductPrior &pr, const Standardizer &sc,
                           uint32_t ens_sz, int64_t n_train,
                           const std::vector<std::vector<uint8_t>> &members) {
    std::vector<uint8_t> out;
    out.push_back('T');
    out.push_back('V');
    out.push_back('B');
    out.push_back('N');
    serde_detail::append_u32(out, 1u);
    pr.serialize_into(out);
    sc.serialize_into(out);
    serde_detail::append_u32(out, ens_sz);
    serde_detail::append_i64(out, n_train);
    for (const auto &mb : members) {
      serde_detail::append_u64(out, static_cast<uint64_t>(mb.size()));
      out.insert(out.end(), mb.begin(), mb.end());
    }
    return out;
  };

  ProductPrior pr1;
  pr1.dims = {PriorSpec1D::normal(0.0, 1.0, "p", ParamTransformKind::Identity)};
  Standardizer sc1;
  sc1.param_dim = 1;
  sc1.feature_dim = 2;
  sc1.theta_mean = {0.0};
  sc1.theta_std = {1.0};
  sc1.x_mean = {0.0, 0.0};
  sc1.x_std = {1.0, 1.0};

  // n_train <= 0 rejected
  {
    auto b = make_tvbn_blob(pr1, sc1, 1u, 0, {mdn_bytes});
    CHECK_THROWS(NpePosterior::from_bytes(b.data(), b.size()),
                 std::runtime_error);
  }
  // untrained member rejected
  {
    MdnEstimator<float> mdn_un(1, 2, 2, {8});
    auto b = make_tvbn_blob(pr1, sc1, 1u, 10, {mdn_un.to_bytes()});
    CHECK_THROWS(NpePosterior::from_bytes(b.data(), b.size()),
                 std::runtime_error);
  }
  // mixed CdeKind members rejected
  {
    MafEstimator<float> maf1(1, 2, 2, {8}, 0);
    maf1.init_weights(3u);
    auto b = make_tvbn_blob(pr1, sc1, 2u, 10, {mdn_bytes, maf1.to_bytes()});
    CHECK_THROWS(NpePosterior::from_bytes(b.data(), b.size()),
                 std::runtime_error);
  }
  // token_mode=false with AttnMAF rejected
  {
    ProductPrior pr2;
    pr2.dims = {PriorSpec1D::normal(0.0, 1.0, "a", ParamTransformKind::Identity),
                PriorSpec1D::normal(0.0, 1.0, "b", ParamTransformKind::Identity)};
    Standardizer sc_nt;
    sc_nt.param_dim = 2;
    sc_nt.feature_dim = 6;
    sc_nt.token_mode = false;
    sc_nt.theta_mean = {0.0, 0.0};
    sc_nt.theta_std = {1.0, 1.0};
    sc_nt.x_mean.assign(6u, 0.0);
    sc_nt.x_std.assign(6u, 1.0);
    auto b1 = make_tvbn_blob(pr2, sc_nt, 1u, 10, {amaf_bytes});
    CHECK_THROWS(NpePosterior::from_bytes(b1.data(), b1.size()),
                 std::runtime_error);

    // token_mode=true with non-AttnMAF rejected
    Standardizer sc_tok = sc_nt;
    sc_tok.token_mode = true;
    sc_tok.seq_len = 2;
    sc_tok.token_dim = 3;
    sc_tok.x_mean = {0.0, 0.0, 0.0};
    sc_tok.x_std = {1.0, 1.0, 1.0};
    MafEstimator<float> maf6(2, 6, 2, {8}, 0);
    maf6.init_weights(5u);
    auto b2 = make_tvbn_blob(pr2, sc_tok, 1u, 10, {maf6.to_bytes()});
    CHECK_THROWS(NpePosterior::from_bytes(b2.data(), b2.size()),
                 std::runtime_error);

    // token_mode=true with seq_len/token_dim swapped (3,2 vs 2,3) rejected
    Standardizer sc_swap = sc_tok;
    sc_swap.seq_len = 3;
    sc_swap.token_dim = 2;
    sc_swap.x_mean = {0.0, 0.0};
    sc_swap.x_std = {1.0, 1.0};
    auto b3 = make_tvbn_blob(pr2, sc_swap, 1u, 10, {amaf_bytes});
    CHECK_THROWS(NpePosterior::from_bytes(b3.data(), b3.size()),
                 std::runtime_error);

    // Invalid Standardizer fields (negative min_std, NaN theta_mean, non-zero seq_len when !token_mode)
    Standardizer sc_bad = sc_nt;
    sc_bad.min_std = -1.0;
    auto b4 = make_tvbn_blob(pr2, sc_bad, 1u, 10, {maf6.to_bytes()});
    CHECK_THROWS(NpePosterior::from_bytes(b4.data(), b4.size()),
                 std::runtime_error);

    Standardizer sc_bad2 = sc_nt;
    sc_bad2.theta_mean[0] = std::numeric_limits<double>::quiet_NaN();
    auto b5 = make_tvbn_blob(pr2, sc_bad2, 1u, 10, {maf6.to_bytes()});
    CHECK_THROWS(NpePosterior::from_bytes(b5.data(), b5.size()),
                 std::runtime_error);

    Standardizer sc_bad3 = sc_nt;
    sc_bad3.seq_len = 2;
    auto b6 = make_tvbn_blob(pr2, sc_bad3, 1u, 10, {maf6.to_bytes()});
    CHECK_THROWS(NpePosterior::from_bytes(b6.data(), b6.size()),
                 std::runtime_error);
  }
}

TEST(step1_numerics_attention_ensemble_and_diagnostics) {
  using namespace tvb::cde;
  using namespace tvb::infer;

  // 1) parallel_for_index worker exception rethrow.
  CHECK_THROWS(infer_detail::parallel_for_index(
                   16, 4,
                   [](int64_t i) {
                     if (i == 5) throw std::runtime_error("worker_boom");
                   }),
               std::runtime_error);

  // 2) AttnEncoder<float> AttnType::Linear with extreme negative tokens (-30f, -60f)
  //    must produce finite outputs and finite gradients in forward + backward.
  {
    AttnEncoder<float> enc(4, 3, 8, 2, 1, 2, AttnType::Linear);
    PhiloxRng rng(91u, 1u);
    enc.init(rng);
    for (float val : {-30.0f, -60.0f}) {
      std::vector<float> tokens(2u * 4u * 3u, val);
      std::vector<float> ctx(2u * 8u, 0.0f);
      AttnEncoder<float>::Cache cache;
      enc.forward(2, tokens.data(), ctx.data(), cache);
      for (float c : ctx) CHECK(std::isfinite(c));

      std::vector<float *> pptrs;
      std::vector<size_t> psizes;
      enc.collect_params(pptrs, psizes);
      std::vector<std::vector<float>> gbuf(pptrs.size());
      std::vector<float *> gptrs(pptrs.size());
      for (size_t i = 0; i < pptrs.size(); ++i) {
        gbuf[i].assign(psizes[i], 0.0f);
        gptrs[i] = gbuf[i].data();
      }
      std::vector<float> bar_ctx(2u * 8u, 1.0f);
      std::vector<float> bar_tok(tokens.size(), 0.0f);
      enc.backward(cache, bar_ctx.data(), gptrs, bar_tok.data(), true);
      for (float g : bar_tok) CHECK(std::isfinite(g));
      for (const auto &gv : gbuf) {
        for (float g : gv) CHECK(std::isfinite(g));
      }
    }
  }

  // 3) -inf rows in log_softmax_rows, softmax_rows, MdnEstimator backward, and Jacobi NaN safety.
  {
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> in{-inf, -inf, -inf, 0.0f, 1.0f, -inf};
    std::vector<float> lp(6u), p(6u);
    linalg::log_softmax_rows<float>(2, 3, in.data(), lp.data(), p.data());
    CHECK_NEAR(p[0], 1.0f / 3.0f, 1e-6);
    CHECK_NEAR(p[1], 1.0f / 3.0f, 1e-6);
    CHECK_NEAR(p[2], 1.0f / 3.0f, 1e-6);
    CHECK(p[5] == 0.0f);

    std::vector<float> p2(6u);
    linalg::softmax_rows<float>(2, 3, in.data(), p2.data());
    CHECK_NEAR(p2[0], 1.0f / 3.0f, 1e-6);
    CHECK(std::isfinite(p2[3]) && p2[5] == 0.0f);

    // MdnEstimator extreme outlier theta -> all components log_joint = -inf -> no NaN in grads!
    MdnEstimator<float> mdn(1, 1, 3, {8});
    mdn.init_weights(17u);
    float th_far = 1e15f;
    float x_zero = 0.0f;
    float lp_out = 0.0f, gth_out = 0.0f;
    mdn.log_prob_and_grad_theta(&th_far, &x_zero, 1, &lp_out, &gth_out);
    CHECK(!std::isnan(gth_out));

    // symmetric_jacobi_eigen_desc on NaN matrix must not invoke UB or crash comparator.
    double nan_v = std::numeric_limits<double>::quiet_NaN();
    double A[9] = {nan_v, 0.1, 0.2, 0.1, 2.0, 0.3, 0.2, 0.3, 1.0};
    double evals[3]{}, evecs[9]{};
    linalg::symmetric_jacobi_eigen_desc(3, A, evals, evecs);
    CHECK(std::isnan(evals[2]));
  }

  // 4) Ensemble M=4, n_samples=1 uniformity across seeds (fixes rem bias).
  {
    const double centers[4] = {-9.0, -3.0, 3.0, 9.0};
    std::vector<std::vector<uint8_t>> mblobs(4u);
    for (int m = 0; m < 4; ++m) {
      MdnEstimator<float> est(1, 1, 1, {8});
      std::vector<float> th(48u, static_cast<float>(centers[m]));
      std::vector<float> xv(48u, 0.0f);
      TrainConfig cfg;
      cfg.n_epochs = 120;
      cfg.batch_size = 48;
      cfg.learning_rate = 0.05;
      cfg.patience = 120;
      cfg.seed = 100u + static_cast<uint64_t>(m);
      est.fit(th.data(), xv.data(), 48, cfg);
      mblobs[static_cast<size_t>(m)] = est.to_bytes();
    }
    std::vector<uint8_t> tvbn;
    tvbn.push_back('T');
    tvbn.push_back('V');
    tvbn.push_back('B');
    tvbn.push_back('N');
    serde_detail::append_u32(tvbn, 1u);
    ProductPrior pr;
    pr.dims = {PriorSpec1D::normal(0.0, 1.0, "p", ParamTransformKind::Identity)};
    pr.serialize_into(tvbn);
    Standardizer sc;
    sc.param_dim = 1;
    sc.feature_dim = 1;
    sc.theta_mean = {0.0};
    sc.theta_std = {1.0};
    sc.x_mean = {0.0};
    sc.x_std = {1.0};
    sc.serialize_into(tvbn);
    serde_detail::append_u32(tvbn, 4u);
    serde_detail::append_i64(tvbn, 48);
    for (const auto &mb : mblobs) {
      serde_detail::append_u64(tvbn, static_cast<uint64_t>(mb.size()));
      tvbn.insert(tvbn.end(), mb.begin(), mb.end());
    }
    auto post = NpePosterior::from_bytes(tvbn.data(), tvbn.size());

    // NpePosterior::grad_log_prob with extreme theta -> lse == -inf fallback to finite grad / zero NaN.
    double th_ext = 1e15;
    double x0 = 0.0, g_ext = 0.0;
    post.grad_log_prob(&th_ext, &x0, 1, true, &g_ext);
    CHECK(!std::isnan(g_ext));

    int counts[4] = {0, 0, 0, 0};
    for (uint64_t seed = 0u; seed < 64u; ++seed) {
      double draw = 0.0;
      post.sample(&x0, 1, 1, seed, &draw);
      int best_m = 0;
      double best_d = std::fabs(draw - centers[0]);
      for (int m = 1; m < 4; ++m) {
        const double dm = std::fabs(draw - centers[m]);
        if (dm < best_d) {
          best_d = dm;
          best_m = m;
        }
      }
      counts[best_m] += 1;
    }
    for (int m = 0; m < 4; ++m) CHECK(counts[m] > 0);
  }

  // 5) rhat/ess_bulk/ess_tail with n_draws < 4, finite bulk + NaN tail, and shrinkage_zscore clamping.
  {
    std::vector<double> ch_short(2u * 3u, 1.0);
    for (int nd = 1; nd <= 3; ++nd) {
      CHECK(std::isnan(rhat(ch_short.data(), 2, nd, 1)[0]));
      CHECK(std::isnan(ess_bulk(ch_short.data(), 2, nd, 1)[0]));
      CHECK(std::isnan(ess_tail(ch_short.data(), 2, nd, 1)[0]));
    }
    CHECK_THROWS(rhat(ch_short.data(), 2, 0, 1), std::invalid_argument);
    CHECK_THROWS(ess_bulk(nullptr, 2, 4, 1), std::invalid_argument);
    CHECK_THROWS(ess_tail(ch_short.data(), 0, 4, 1), std::invalid_argument);

    // Symmetric two-value chains: |x - med| is identically 1.0 (tail NaN), while bulk split halves vary.
    std::vector<double> ch_bt{
        -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0,
        -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0};
    const auto r_bt = rhat(ch_bt.data(), 2, 8, 1);
    CHECK(std::isfinite(r_bt[0]));

    // Short split chains (N=8 -> n=4) must keep initial positive pair (max_t=1), not collapse tau=0.
    std::vector<double> ch_pos8(4u * 8u);
    for (int c = 0; c < 4; ++c) {
      for (int d = 0; d < 8; ++d) ch_pos8[static_cast<size_t>(c) * 8u + static_cast<size_t>(d)] = d + 0.1 * c;
    }
    const auto eb_pos8 = ess_bulk(ch_pos8.data(), 4, 8, 1);
    CHECK(eb_pos8[0] < 20.0);

    // Zero posterior variance and zero prior std must clamp cleanly to 1e-12.
    std::vector<double> const_samps(5u, 2.0);
    double th_true = 2.0, pstd = 0.0;
    std::vector<double> shr, zs;
    shrinkage_zscore(const_samps.data(), &th_true, &pstd, 1, 5, 1, shr, zs);
    CHECK(std::isfinite(shr[0]) && std::isfinite(zs[0]));
    CHECK_NEAR(zs[0], 0.0, 1e-12);
    CHECK_THROWS(shrinkage_zscore(nullptr, &th_true, &pstd, 1, 5, 1, shr, zs),
                 std::invalid_argument);
    double lvl = 0.9;
    CHECK_THROWS(central_coverage(const_samps.data(), nullptr, 1, 5, 1, &lvl, 1),
                 std::invalid_argument);
    CHECK_THROWS(central_coverage_from_ranks(nullptr, 1, 1, 5, &lvl, 1),
                 std::invalid_argument);
  }

  // 6) rqs_backward_scalar boundary knot safety (xi = 0 and xi = 1).
  {
    rqs_detail::RqsParams1D<double> cfg;
    cfg.K = 4;
    cfg.tail_bound = 2.0;
    std::vector<double> raw(static_cast<size_t>(3 * cfg.K - 1), 0.0);
    std::vector<double> braw(raw.size(), 0.0);
    std::vector<double> pw, ph, W, H, xk, yk, dk, sig_s;
    for (double x_b : {-2.0, -1.0, 0.0, 1.0, 2.0}) {
      double bx = 0.0;
      rqs_detail::rqs_backward_scalar(x_b, raw.data(), cfg, 1.0, 0.5, bx,
                                      braw.data(), pw, ph, W, H, xk, yk, dk,
                                      sig_s);
      CHECK(std::isfinite(bx));
      for (double v : braw) CHECK(std::isfinite(v));
    }
  }
}

// ===========================================================================
// 7. Tier 1b + 1c: Float64 Priors, Physical NLL, Runtime AttnBias & Single-Pass Cal
// ===========================================================================

TEST(priors_f64_validation_and_batched_methods) {
  // 1) Float32 vs Float64 interval validation.
  CHECK_THROWS(
      PriorSpec1D::truncated_normal(0.0, 1.0, 1e8, 1e8 + 1e-3, "tn_f32_fail",
                                    ParamTransformKind::Identity, true),
      std::invalid_argument);
  CHECK_THROWS(
      PriorSpec1D::box_uniform(1.0, 1.0 + 1e-12, "u_f32_fail",
                               ParamTransformKind::Identity, true),
      std::invalid_argument);

  const PriorSpec1D tn_f64 = PriorSpec1D::truncated_normal(
      0.0, 1.0, 1e8, 1e8 + 1e-3, "tn_f64", ParamTransformKind::Identity, false);
  tn_f64.validate(false);
  CHECK_THROWS(tn_f64.validate(true), std::invalid_argument);
  CHECK_THROWS(tn_f64.validate_f32_support(), std::invalid_argument);

  ProductPrior pp_f64;
  pp_f64.dims = {tn_f64};
  pp_f64.validate(false);
  CHECK_THROWS(pp_f64.validate_f32_support(), std::invalid_argument);

  std::vector<double> draws_f64(16);
  pp_f64.sample_batch(16, 42u, draws_f64.data());
  for (double v : draws_f64) {
    CHECK(std::isfinite(v));
    CHECK(v > 1e8 && v < 1e8 + 1e-3);
    CHECK(std::isfinite(tn_f64.log_prob(v)));
  }

  std::vector<float> draws_f32(16);
  CHECK_THROWS(pp_f64.sample_batch(16, 42u, draws_f32.data()),
               std::invalid_argument);

  const auto ser = pp_f64.serialize();
  const auto pp_roundtrip = ProductPrior::deserialize(ser.data(), ser.size());
  CHECK(pp_roundtrip.dim() == 1);
  std::vector<double> draws_f64_rt(16);
  pp_roundtrip.sample_batch(16, 42u, draws_f64_rt.data());
  for (size_t i = 0; i < 16u; ++i) CHECK(draws_f64[i] == draws_f64_rt[i]);

  // 2) Batched ProductPrior methods & edge cases across all 5 families x 3 transforms.
  ProductPrior pp;
  pp.dims = {
      PriorSpec1D::box_uniform(-1.5, 2.5, "u", ParamTransformKind::Identity),
      PriorSpec1D::gamma(2.5, 1.5, "g", ParamTransformKind::Exp),
      PriorSpec1D::log_normal(-0.3, 0.5, "ln", ParamTransformKind::Softplus),
      PriorSpec1D::normal(0.4, 0.8, "n", ParamTransformKind::Identity),
      PriorSpec1D::truncated_normal(0.5, 0.7, -1.0, 2.0, "tn",
                                    ParamTransformKind::Softplus),
  };
  const int D = pp.dim();
  const int64_t N = 4;
  // Row 0: interior
  // Row 1: BoxUniform closed boundary (-1.5) -> in_support(strict=false)=1, strict=true=0
  // Row 2: Gamma boundary (0.0) -> in_support=0
  // Row 3: high Softplus (> 32.0) on Normal(38.0) tested separately; here interior
  std::vector<double> th = {
      0.5, 1.2, 0.9, 0.2, 0.4,
      -1.5, 1.1, 0.8, -0.3, 1.5,
      0.2, 0.0, 1.0, 0.1, 0.3,
      2.1, 2.4, 35.0, -1.2, 1.9,
  };
  std::vector<uint8_t> m_loose(N), m_strict(N);
  pp.in_support_batch(N, th.data(), m_loose.data(), false);
  pp.in_support_batch(N, th.data(), m_strict.data(), true);
  CHECK(m_loose[0] == 1u && m_strict[0] == 1u);
  CHECK(m_loose[1] == 1u && m_strict[1] == 0u);
  CHECK(m_loose[2] == 0u && m_strict[2] == 0u);
  CHECK(m_loose[3] == 1u && m_strict[3] == 1u);

  std::vector<double> lp(N), glp(N * D), du(N * D), ladj(N), dladj(N * D),
      phys(N * D), u_vec(N * D);
  pp.log_prob_batch(N, th.data(), lp.data());
  pp.grad_log_prob_batch(N, th.data(), glp.data());
  pp.du_dtheta_batch(N, th.data(), du.data());
  pp.log_abs_det_jacobian_batch(N, th.data(), ladj.data());
  pp.d_log_abs_det_jacobian_dtheta_batch(N, th.data(), dladj.data());
  pp.apply_transform_batch(N, th.data(), phys.data());

  // Out-of-support row checks matching priors.py
  CHECK(std::isfinite(lp[0]));
  CHECK(std::isfinite(lp[1]));
  CHECK(lp[2] == -std::numeric_limits<double>::infinity());
  CHECK(std::isnan(glp[1 * D + 0]));
  CHECK(std::isfinite(glp[1 * D + 1]));
  CHECK(std::isnan(ladj[1]));
  CHECK(std::isnan(ladj[2]));
  CHECK(std::isnan(du[2 * D + 1]));
  CHECK(std::isnan(dladj[2 * D + 1]));

  // Row 3 softplus > 32.0 check
  CHECK_NEAR(phys[3 * D + 2], 35.0, 1e-12);
  CHECK_NEAR(phys[0 * D + 1], std::exp(th[1]), 1e-12);
  CHECK_NEAR(phys[0 * D + 2], std::log1p(std::exp(th[2])), 1e-12);

  // FD verification on interior Row 0
  const double h = 1e-6;
  std::vector<double> row0(th.begin(), th.begin() + D);
  pp.to_unconstrained_batch(1, row0.data(), u_vec.data());
  double ladj_sum_ref = 0.0;
  for (int j = 0; j < D; ++j) {
    ladj_sum_ref += std::log(du[j]);
    std::vector<double> tp = row0, tm = row0;
    tp[static_cast<size_t>(j)] += h;
    tm[static_cast<size_t>(j)] -= h;
    double lpp = 0.0, lpm = 0.0;
    pp.log_prob_batch(1, tp.data(), &lpp);
    pp.log_prob_batch(1, tm.data(), &lpm);
    CHECK_NEAR(glp[j], (lpp - lpm) / (2.0 * h), 1e-6);

    std::vector<double> up(D), um(D);
    pp.to_unconstrained_batch(1, tp.data(), up.data());
    pp.to_unconstrained_batch(1, tm.data(), um.data());
    CHECK_NEAR(du[j], (up[j] - um[j]) / (2.0 * h), 1e-6);

    double jp = 0.0, jm = 0.0;
    pp.log_abs_det_jacobian_batch(1, tp.data(), &jp);
    pp.log_abs_det_jacobian_batch(1, tm.data(), &jm);
    CHECK_NEAR(dladj[j], (jp - jm) / (2.0 * h), 1e-6);
  }
  CHECK_NEAR(ladj[0], ladj_sum_ref, 1e-12);
}

TEST(prior_physical_nll_and_grad_fd) {
  const ParamTransformKind transforms[3] = {
      ParamTransformKind::Identity,
      ParamTransformKind::Exp,
      ParamTransformKind::Softplus,
  };

  auto check_fd = [](const PriorSpec1D &sp, double phys, double weight) {
    double nll = 0.0, grad = 0.0;
    sp.physical_nll_and_grad(phys, weight, nll, grad);
    CHECK(std::isfinite(nll) && std::isfinite(grad));
    const double h = (phys > 20.0) ? 1e-5 : 1e-6;
    double nll_p = 0.0, nll_m = 0.0, g_tmp = 0.0;
    sp.physical_nll_and_grad(phys + h, weight, nll_p, g_tmp);
    sp.physical_nll_and_grad(phys - h, weight, nll_m, g_tmp);
    const double fd = (nll_p - nll_m) / (2.0 * h);
    CHECK_NEAR(grad, fd, 1e-5);
  };

  // Moderate regime across all 5 families x 3 transforms
  for (ParamTransformKind tk : transforms) {
    const std::vector<std::pair<PriorSpec1D, double>> cases = {
        {PriorSpec1D::box_uniform(-1.5, 2.5, "u", tk), 0.7},
        {PriorSpec1D::gamma(2.5, 1.5, "g", tk), 1.2},
        {PriorSpec1D::log_normal(-0.3, 0.5, "ln", tk), 0.9},
        {PriorSpec1D::normal(0.4, 0.8, "n", tk), 0.2},
        {PriorSpec1D::truncated_normal(0.5, 0.7, -1.0, 2.0, "tn", tk), 0.3},
    };
    for (const auto &[sp, theta] : cases) {
      const double phys = sp.apply_transform(theta);
      check_fd(sp, phys, 1.7);
    }
  }

  // High softplus regime (phys > 35.0) across all 5 families
  const std::vector<std::pair<PriorSpec1D, double>> hi_cases = {
      {PriorSpec1D::box_uniform(34.0, 45.0, "u_hi", ParamTransformKind::Softplus), 38.0},
      {PriorSpec1D::gamma(40.0, 1.0, "g_hi", ParamTransformKind::Softplus), 38.0},
      {PriorSpec1D::log_normal(std::log(38.0), 0.2, "ln_hi", ParamTransformKind::Softplus), 38.0},
      {PriorSpec1D::normal(50.0, 10.0, "n_hi", ParamTransformKind::Softplus), 80.0},
      {PriorSpec1D::truncated_normal(38.0, 2.0, 34.0, 45.0, "tn_hi", ParamTransformKind::Softplus), 38.0},
  };
  for (const auto &[sp, phys] : hi_cases) {
    check_fd(sp, phys, 1.25);
  }

  // Out-of-support, non-finite, and weight == 0.0 edge cases
  const PriorSpec1D u_exp =
      PriorSpec1D::box_uniform(-1.0, 1.0, "u_exp", ParamTransformKind::Exp);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  for (double bad_phys : {-1.0, 0.0, std::exp(-1.0), std::exp(1.0), inf, -inf, nan_v}) {
    double nll = 0.0, grad = 1.0;
    u_exp.physical_nll_and_grad(bad_phys, 1.5, nll, grad);
    CHECK(nll == inf && grad == 0.0);
    // weight == 0.0 at OOB MUST return (+inf, 0.0), never NaN
    u_exp.physical_nll_and_grad(bad_phys, 0.0, nll, grad);
    CHECK(nll == inf && grad == 0.0);
  }
  // weight == 0.0 at valid point returns (0.0, 0.0)
  {
    double nll = 1.0, grad = 1.0;
    u_exp.physical_nll_and_grad(1.0, 0.0, nll, grad);
    CHECK(nll == 0.0 && grad == 0.0);
  }
  // Invalid weight throws
  {
    double nll = 0.0, grad = 0.0;
    CHECK_THROWS(u_exp.physical_nll_and_grad(1.0, -0.1, nll, grad),
                 std::invalid_argument);
    CHECK_THROWS(u_exp.physical_nll_and_grad(1.0, inf, nll, grad),
                 std::invalid_argument);
  }
}

TEST(attn_maf_runtime_bias_and_npe_bias) {
  PhiloxRng rng(991u, 1u);
  const int64_t N = 5;
  const int D = 2;
  const int TS = 4;
  const int FT = 3;
  const int H = 2;

  std::vector<double> th(static_cast<size_t>(N) * D);
  std::vector<double> x_seq(static_cast<size_t>(N) * TS * FT);
  for (double &v : th) v = rng.normal();
  for (double &v : x_seq) v = rng.normal();

  std::vector<double> bias_1h(static_cast<size_t>(TS) * TS);
  std::vector<double> bias_mh(static_cast<size_t>(H) * TS * TS);
  for (double &v : bias_1h) v = rng.normal();
  for (double &v : bias_mh) v = rng.normal();

  auto scramble = [&](AttnMafEstimator<double> &est, uint64_t seed) {
    est.init_weights(seed);
    std::vector<double *> ps;
    std::vector<size_t> szs;
    est.collect_params(ps, szs);
    for (size_t ti = 0; ti < ps.size(); ++ti) {
      for (size_t k = 0; k < szs[ti]; ++k) ps[ti][k] = rng.normal() * 0.25;
    }
    // Keep Softmax per-block per-head bias_scale near 1.0 so runtime bias
    // differences remain well above 1e-4 despite 0.25x weight scrambling.
    std::vector<double *> enc_p;
    std::vector<size_t> enc_s;
    const_cast<AttnEncoder<double> &>(est.encoder())
        .collect_params(enc_p, enc_s);
    if (!enc_p.empty() &&
        est.encoder().attn_type() == AttnType::Softmax &&
        est.encoder().n_blocks() > 0) {
      for (size_t k = 0; k < enc_s.back(); ++k) {
        enc_p.back()[k] = 1.0 + 0.25 * rng.normal();
      }
    }
  };

  auto check_fd_theta_x = [&](const AttnMafEstimator<double> &est,
                              const double *ob, int ob_heads) {
    std::vector<double> th_mut = th;
    std::vector<double> x_mut = x_seq;
    std::vector<double> lp0(static_cast<size_t>(N));
    std::vector<double> gth(static_cast<size_t>(N) * D);
    std::vector<double> gx(static_cast<size_t>(N) * TS * FT);
    est.log_prob_and_grad_theta_x(th_mut.data(), x_mut.data(), N, lp0.data(),
                                  gth.data(), gx.data(), ob, ob_heads);

    const double h = 1e-6;
    std::vector<double> lpp(static_cast<size_t>(N)), lpm(static_cast<size_t>(N));
    double max_th_err = 0.0;
    for (int64_t r = 0; r < N; ++r) {
      for (int d = 0; d < D; ++d) {
        const size_t idx = static_cast<size_t>(r) * D + d;
        const double orig = th_mut[idx];
        th_mut[idx] = orig + h;
        est.log_prob(th_mut.data(), x_mut.data(), N, lpp.data(), ob, ob_heads);
        th_mut[idx] = orig - h;
        est.log_prob(th_mut.data(), x_mut.data(), N, lpm.data(), ob, ob_heads);
        th_mut[idx] = orig;
        const double fd =
            (lpp[static_cast<size_t>(r)] - lpm[static_cast<size_t>(r)]) /
            (2.0 * h);
        max_th_err = std::max(max_th_err, std::fabs(gth[idx] - fd));
      }
    }
    CHECK(max_th_err < 1e-5);

    double max_x_err = 0.0;
    for (int64_t r = 0; r < N; ++r) {
      for (int f = 0; f < TS * FT; ++f) {
        const size_t idx = static_cast<size_t>(r) * TS * FT + f;
        const double orig = x_mut[idx];
        x_mut[idx] = orig + h;
        est.log_prob(th_mut.data(), x_mut.data(), N, lpp.data(), ob, ob_heads);
        x_mut[idx] = orig - h;
        est.log_prob(th_mut.data(), x_mut.data(), N, lpm.data(), ob, ob_heads);
        x_mut[idx] = orig;
        const double fd =
            (lpp[static_cast<size_t>(r)] - lpm[static_cast<size_t>(r)]) /
            (2.0 * h);
        max_x_err = std::max(max_x_err, std::fabs(gx[idx] - fd));
      }
    }
    CHECK(max_x_err < 1e-5);
  };

  // 1) Estimator WITHOUT construction-time attn_bias
  {
    AttnMafEstimator<double> est(D, TS, FT, 8, H, 2, 2, 2, {8},
                                 AttnType::Softmax);
    scramble(est, 12u);

    std::vector<double> lp_none(N), lp_1h(N), lp_mh(N), lp_none2(N);
    est.log_prob(th.data(), x_seq.data(), N, lp_none.data());
    est.log_prob(th.data(), x_seq.data(), N, lp_1h.data(), bias_1h.data(), 1);
    est.log_prob(th.data(), x_seq.data(), N, lp_mh.data(), bias_mh.data(), H);
    est.log_prob(th.data(), x_seq.data(), N, lp_none2.data());
    CHECK(std::fabs(lp_none[0] - lp_1h[0]) > 1e-4);
    CHECK(std::fabs(lp_1h[0] - lp_mh[0]) > 1e-4);
    for (int64_t i = 0; i < N; ++i) CHECK_NEAR(lp_none[i], lp_none2[i], 1e-12);

    check_fd_theta_x(est, bias_mh.data(), H);

    std::vector<double> s_none(10 * D), s_bias(10 * D);
    est.sample(x_seq.data(), 1, 10, 55u, s_none.data());
    est.sample(x_seq.data(), 1, 10, 55u, s_bias.data(), bias_mh.data(), H);
    for (double v : s_bias) CHECK(std::isfinite(v));
    CHECK(std::fabs(s_none[0] - s_bias[0]) > 1e-4);
  }

  // 2) Estimator WITH construction-time attn_bias overridden at runtime
  {
    AttnMafEstimator<double> est(D, TS, FT, 8, H, 2, 2, 2, {8},
                                 AttnType::Softmax, bias_1h, 1);
    scramble(est, 13u);

    std::vector<double> lp_ctor(N), lp_eq(N), lp_rt(N), lp_ctor2(N);
    est.log_prob(th.data(), x_seq.data(), N, lp_ctor.data());
    est.log_prob(th.data(), x_seq.data(), N, lp_eq.data(), bias_1h.data(), 1);
    est.log_prob(th.data(), x_seq.data(), N, lp_rt.data(), bias_mh.data(), H);
    est.log_prob(th.data(), x_seq.data(), N, lp_ctor2.data());
    for (int64_t i = 0; i < N; ++i) {
      CHECK_NEAR(lp_ctor[i], lp_eq[i], 1e-12);
      CHECK_NEAR(lp_ctor[i], lp_ctor2[i], 1e-12);
    }
    CHECK(std::fabs(lp_ctor[0] - lp_rt[0]) > 1e-4);
    check_fd_theta_x(est, bias_mh.data(), H);
  }

  // 3) fit(..., override_bias) + serde round-trip on AttnMafEstimator<float>
  {
    AttnMafEstimator<float> est(D, TS, FT, 8, H, 1, 2, 2, {8}, AttnType::Softmax);
    std::vector<float> th_f(static_cast<size_t>(N) * 4 * D);
    std::vector<float> x_f(static_cast<size_t>(N) * 4 * TS * FT);
    std::vector<float> b_f(bias_mh.size());
    for (float &v : th_f) v = static_cast<float>(rng.normal());
    for (float &v : x_f) v = static_cast<float>(rng.normal());
    for (size_t i = 0; i < b_f.size(); ++i) b_f[i] = static_cast<float>(bias_mh[i]);

    TrainConfig cfg;
    cfg.n_epochs = 4;
    cfg.batch_size = 10;
    cfg.validation_fraction = 0.2;
    cfg.seed = 21u;
    est.fit(th_f.data(), x_f.data(), N * 4, cfg, b_f.data(), H);
    CHECK(est.is_trained());
    CHECK(est.attn_bias_heads() == H);

    const auto blob = est.to_bytes();
    const auto loaded = AttnMafEstimator<float>::from_bytes(blob.data(), blob.size());
    float lp1 = 0.0f, lp2 = 0.0f;
    est.log_prob(th_f.data(), x_f.data(), 1, &lp1);
    loaded.log_prob(th_f.data(), x_f.data(), 1, &lp2);
    CHECK_NEAR(lp1, lp2, 1e-6);
  }

  // 4) log_prob_and_grad_theta consistency & error checks for Linear / non-AttnMAF
  {
    AttnMafEstimator<double> est_pos(D, TS, FT, 8, H, 1, 2, 2, {8},
                                     AttnType::Softmax);
    est_pos.init_weights(33u);
    std::vector<double> lp_a(N), gth_a(N * D);
    std::vector<double> lp_b(N), gth_b(N * D), gx_b(N * TS * FT);
    est_pos.log_prob_and_grad_theta(th.data(), x_seq.data(), N, lp_a.data(),
                                    gth_a.data(), bias_1h.data(), 1);
    est_pos.log_prob_and_grad_theta_x(th.data(), x_seq.data(), N, lp_b.data(),
                                      gth_b.data(), gx_b.data(), bias_1h.data(),
                                      1);
    for (int64_t i = 0; i < N; ++i) {
      CHECK(std::fabs(lp_a[i] - lp_b[i]) < 1e-12);
      for (int d = 0; d < D; ++d) {
        CHECK(std::fabs(gth_a[i * D + d] - gth_b[i * D + d]) < 1e-12);
      }
    }

    AttnMafEstimator<double> est_lin(D, TS, FT, 8, H, 1, 2, 2, {8},
                                     AttnType::Linear);
    est_lin.init_weights(31u);
    std::vector<double> lp(N), gth(N * D), gx(N * TS * FT), smp(4 * D);
    CHECK_THROWS(est_lin.log_prob(th.data(), x_seq.data(), N, lp.data(),
                                  bias_1h.data(), 1),
                 std::invalid_argument);
    CHECK_THROWS(est_lin.log_prob_and_grad_theta(
                     th.data(), x_seq.data(), N, lp.data(), gth.data(),
                     bias_1h.data(), 1),
                 std::invalid_argument);
    CHECK_THROWS(est_lin.log_prob_and_grad_theta_x(
                     th.data(), x_seq.data(), N, lp.data(), gth.data(),
                     gx.data(), bias_1h.data(), 1),
                 std::invalid_argument);
    CHECK_THROWS(est_lin.sample(x_seq.data(), 1, 4, 1u, smp.data(),
                                bias_1h.data(), 1),
                 std::invalid_argument);

    MafEstimator<double> maf_raw(D, TS * FT, 2, {8});
    maf_raw.init_weights(32u);
    CdeModel<double> maf_model(std::move(maf_raw));
    CHECK_THROWS(maf_model.log_prob(th.data(), x_seq.data(), N, lp.data(),
                                    bias_1h.data(), 1),
                 std::invalid_argument);
    CHECK_THROWS(maf_model.log_prob_and_grad_theta(
                     th.data(), x_seq.data(), N, lp.data(), gth.data(),
                     bias_1h.data(), 1),
                 std::invalid_argument);
    CHECK_THROWS(maf_model.log_prob_and_grad_theta_x(
                     th.data(), x_seq.data(), N, lp.data(), gth.data(),
                     gx.data(), bias_1h.data(), 1),
                 std::invalid_argument);
    CHECK_THROWS(maf_model.sample(x_seq.data(), 1, 4, 1u, smp.data(),
                                  bias_1h.data(), 1),
                 std::invalid_argument);
  }

  // 5) NpePosterior ensemble + runtime attn_bias FD + sbc_ranks/hpd_coverage/eval_cal_core
  {
    ProductPrior prior;
    prior.dims = {
        PriorSpec1D::box_uniform(-2.0, 2.0, "a"),
        PriorSpec1D::normal(0.0, 1.0, "b"),
    };
    const int64_t N_tr = 36;
    std::vector<double> th_tr(static_cast<size_t>(N_tr) * D);
    prior.sample_batch(N_tr, 101u, th_tr.data());
    std::vector<double> x_tr(static_cast<size_t>(N_tr) * TS * FT);
    for (double &v : x_tr) v = rng.normal();

    NpePosterior post;
    EstimatorParams ep;
    ep.seq_len = TS;
    ep.token_dim = FT;
    ep.d_model = 8;
    ep.n_heads = H;
    ep.enc_n_blocks = 1;
    ep.n_blocks = 2;
    ep.hidden_dims = {8};
    ep.ensemble_size = 2;
    TrainConfig tcfg;
    tcfg.n_epochs = 4;
    tcfg.batch_size = 18;
    tcfg.seed = 15u;
    post.fit(prior, th_tr.data(), x_tr.data(), N_tr, TS * FT, CdeKind::AttnMAF,
             ep, tcfg);

    const double th_q[2] = {0.3, -0.4};
    std::vector<double> x_q(static_cast<size_t>(TS) * FT);
    for (double &v : x_q) v = rng.normal();

    double lp_no = 0.0, lp_b = 0.0;
    post.log_prob(th_q, x_q.data(), 1, true, &lp_no);
    post.log_prob(th_q, x_q.data(), 1, true, &lp_b, bias_mh.data(), H);
    CHECK(std::isfinite(lp_no) && std::isfinite(lp_b));
    CHECK(std::fabs(lp_no - lp_b) > 1e-5);

    double g_an[2] = {}, lp_sc = 0.0;
    post.log_prob_and_score(th_q, x_q.data(), 1, true, &lp_sc, g_an,
                            bias_mh.data(), H);
    CHECK_NEAR(lp_sc, lp_b, 1e-12);
    const double h = 1e-4;
    for (int d = 0; d < D; ++d) {
      double tp[2] = {th_q[0], th_q[1]}, tm[2] = {th_q[0], th_q[1]};
      tp[d] += h;
      tm[d] -= h;
      double lpp = 0.0, lpm = 0.0;
      post.log_prob(tp, x_q.data(), 1, true, &lpp, bias_mh.data(), H);
      post.log_prob(tm, x_q.data(), 1, true, &lpm, bias_mh.data(), H);
      CHECK_NEAR(g_an[d], (lpp - lpm) / (2.0 * h), 5e-3);
    }

    std::vector<double> smp_b(20 * D);
    post.sample(x_q.data(), 1, 20, 7u, smp_b.data(), bias_mh.data(), H);
    std::vector<double> H_mat, evals, evecs;
    post.active_subspace_matrix(x_q.data(), smp_b.data(), 20, H_mat, evals,
                                evecs, bias_mh.data(), H);
    CHECK(evals[0] >= evals[1]);

    const double lvls[2] = {0.5, 0.9};
    const double pstd[2] = {4.0 / std::sqrt(12.0), 1.0};
    const auto r_b = sbc_ranks_parallel(post, th_tr.data(), x_tr.data(), 6, 12,
                                        33u, 2, bias_mh.data(), H);
    const auto cal_b = evaluate_calibration_core(
        post, th_tr.data(), x_tr.data(), 6, lvls, 2, 12, pstd, 33u, 2,
        bias_mh.data(), H);
    CHECK(cal_b.sbc_ranks == r_b);
  }
}

TEST(evaluate_calibration_core_consistency) {
  PhiloxRng rng(404u, 1u);
  ProductPrior prior;
  prior.dims = {
      PriorSpec1D::box_uniform(-2.0, 2.0, "a"),
      PriorSpec1D::gamma(2.5, 1.5, "b"),
  };
  const int D = prior.dim();
  const int64_t N_tr = 300;
  std::vector<double> th_tr(static_cast<size_t>(N_tr) * D);
  prior.sample_batch(N_tr, 1001u, th_tr.data());
  std::vector<double> x_tr(static_cast<size_t>(N_tr) * 2);
  for (int64_t i = 0; i < N_tr; ++i) {
    x_tr[static_cast<size_t>(i) * 2 + 0] =
        th_tr[static_cast<size_t>(i) * D + 0] + 0.3 * rng.normal();
    x_tr[static_cast<size_t>(i) * 2 + 1] =
        th_tr[static_cast<size_t>(i) * D + 1] + 0.3 * rng.normal();
  }

  NpePosterior post;
  EstimatorParams ep;
  ep.n_blocks = 2;
  ep.hidden_dims = {16, 16};
  TrainConfig tcfg;
  tcfg.n_epochs = 25;
  tcfg.batch_size = 64;
  tcfg.learning_rate = 5e-3;
  tcfg.seed = 44u;
  post.fit(prior, th_tr.data(), x_tr.data(), N_tr, 2, CdeKind::MAF, ep, tcfg);

  const int64_t n_cal = 24;
  const int64_t n_samples = 45;
  std::vector<double> th_cal(static_cast<size_t>(n_cal) * D);
  prior.sample_batch(n_cal, 2002u, th_cal.data());
  std::vector<double> x_cal(static_cast<size_t>(n_cal) * 2);
  for (int64_t i = 0; i < n_cal; ++i) {
    x_cal[static_cast<size_t>(i) * 2 + 0] =
        th_cal[static_cast<size_t>(i) * D + 0] + 0.3 * rng.normal();
    x_cal[static_cast<size_t>(i) * 2 + 1] =
        th_cal[static_cast<size_t>(i) * D + 1] + 0.3 * rng.normal();
  }

  const double levels[2] = {0.5, 0.9};
  const double prior_std[2] = {4.0 / std::sqrt(12.0), std::sqrt(2.5) / 1.5};
  const uint64_t cal_seed = 777u;

  const auto res1 = evaluate_calibration_core(
      post, th_cal.data(), x_cal.data(), n_cal, levels, 2, n_samples, prior_std,
      cal_seed, 1);
  const auto res4 = evaluate_calibration_core(
      post, th_cal.data(), x_cal.data(), n_cal, levels, 2, n_samples, prior_std,
      cal_seed, 4);

  CHECK(res1.sbc_ranks == res4.sbc_ranks);
  CHECK(res1.central_coverage == res4.central_coverage);
  CHECK(res1.hpd_coverage == res4.hpd_coverage);
  CHECK(res1.shrinkage == res4.shrinkage);
  CHECK(res1.zscore == res4.zscore);

  const auto ranks_ref = sbc_ranks_parallel(
      post, th_cal.data(), x_cal.data(), n_cal, n_samples, cal_seed, 2);
  CHECK(res1.sbc_ranks == ranks_ref);

  const auto cc_ref = central_coverage_from_ranks(
      ranks_ref.data(), n_cal, D, n_samples, levels, 2);
  CHECK(res1.central_coverage == cc_ref);

  // Reconstruct the exact row_seed = philox4x32_sweep_key(seed, i + 1) draws
  // and verify bit-identical shrinkage & zscore against shrinkage_zscore().
  std::vector<double> all_draws(static_cast<size_t>(n_cal) * n_samples * D);
  for (int64_t i = 0; i < n_cal; ++i) {
    const uint64_t row_seed =
        tvb::philox4x32_sweep_key(cal_seed, static_cast<uint64_t>(i) + 1ull);
    post.sample(x_cal.data() + static_cast<size_t>(i) * 2, 1, n_samples,
                row_seed, all_draws.data() + static_cast<size_t>(i) * n_samples * D);
  }
  std::vector<double> shr_ref, zs_ref;
  shrinkage_zscore(all_draws.data(), th_cal.data(), prior_std, n_cal, n_samples,
                   D, shr_ref, zs_ref);
  CHECK(res1.shrinkage.size() == shr_ref.size());
  for (size_t k = 0; k < shr_ref.size(); ++k) {
    CHECK_NEAR(res1.shrinkage[k], shr_ref[k], 1e-14);
    CHECK_NEAR(res1.zscore[k], zs_ref[k], 1e-14);
  }
}

TEST(causal_neg_inf_attn_bias_and_fit_rollback) {
  PhiloxRng rng(1201u, 1u);
  const int64_t N = 4;
  const int D = 2;
  const int TS = 4;
  const int FT = 3;
  const int H = 2;

  auto make_causal_bias = [&](int n_bias_heads, double step_slope) {
    std::vector<double> b(static_cast<size_t>(n_bias_heads) * TS * TS, 0.0);
    const double ninf = -std::numeric_limits<double>::infinity();
    for (int h = 0; h < n_bias_heads; ++h) {
      for (int i = 0; i < TS; ++i) {
        for (int j = 0; j < TS; ++j) {
          const size_t idx = (static_cast<size_t>(h) * TS + i) * TS + j;
          b[idx] = (j > i) ? ninf : (step_slope * static_cast<double>((h + 1) * (i - j)));
        }
      }
    }
    return b;
  };

  std::vector<double> th(static_cast<size_t>(N) * D);
  std::vector<double> x_seq(static_cast<size_t>(N) * TS * FT);
  for (double &v : th) v = rng.normal();
  for (double &v : x_seq) v = rng.normal();

  const auto causal_1h = make_causal_bias(1, -0.25);
  const auto causal_mh = make_causal_bias(H, -0.35);

  // 1) Causal -inf mask with bias_scale_ == 0 and negative bias_scale_ + FD
  {
    AttnMafEstimator<double> est(D, TS, FT, 8, H, 1, 2, 2, {8},
                                 AttnType::Softmax, causal_1h, 1);
    est.init_weights(71u);
    std::vector<double *> ps;
    std::vector<size_t> szs;
    est.collect_params(ps, szs);
    for (size_t ti = 0; ti < ps.size(); ++ti) {
      for (size_t k = 0; k < szs[ti]; ++k) ps[ti][k] = rng.normal() * 0.2;
    }

    std::vector<double *> enc_p;
    std::vector<size_t> enc_s;
    const_cast<AttnEncoder<double> &>(est.encoder())
        .collect_params(enc_p, enc_s);
    const size_t exp_bs =
        static_cast<size_t>(est.encoder().n_blocks()) * static_cast<size_t>(H);
    CHECK(!enc_p.empty() && enc_s.back() == exp_bs);
    double *bscale_ptr = enc_p.back();

    // Test bscale == 0.0: -inf must stay -inf (never 0 * -inf = NaN),
    // upper-triangular probs must be exactly 0, and all FD grads (including
    // dbias_scale across +/-h) must match cleanly.
    std::fill(bscale_ptr, bscale_ptr + exp_bs, 0.0);
    {
      typename AttnEncoder<double>::Cache ec;
      std::vector<double> ctx(static_cast<size_t>(N) * 8);
      est.encoder().forward(N, x_seq.data(), ctx.data(), ec);
      for (double v : ctx) CHECK(std::isfinite(v));
      const auto &probs = ec.blocks[0].probs;
      for (int64_t n = 0; n < N; ++n) {
        for (int head = 0; head < H; ++head) {
          for (int i = 0; i < TS; ++i) {
            double row_sum = 0.0;
            for (int j = 0; j < TS; ++j) {
              const double p =
                  probs[((static_cast<size_t>(n) * H + head) * TS + i) * TS + j];
              CHECK(std::isfinite(p));
              if (j > i) CHECK(p == 0.0);
              row_sum += p;
            }
            CHECK_NEAR(row_sum, 1.0, 1e-12);
          }
        }
      }
    }
    verify_estimator_gradients_fd(est, th.data(), x_seq.data(), N, TS * FT,
                                  1e-5, 1e-6);

    // Negative bscale must NOT flip -inf to +inf
    std::fill(bscale_ptr, bscale_ptr + exp_bs, -1.5);
    verify_estimator_gradients_fd(est, th.data(), x_seq.data(), N, TS * FT,
                                  1e-5, 1e-6);

    // NaN entries in override_bias must still propagate even when bscale == 0.0
    *bscale_ptr = 0.0;
    auto nan_bias = causal_1h;
    nan_bias[0] = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> lp_nan(static_cast<size_t>(N), 0.0);
    est.log_prob(th.data(), x_seq.data(), N, lp_nan.data(), nan_bias.data(), 1);
    for (double v : lp_nan) CHECK(std::isnan(v));
  }

  // 2) NpePosterior with causal -inf runtime override_bias
  {
    ProductPrior prior;
    prior.dims = {
        PriorSpec1D::box_uniform(-2.0, 2.0, "a"),
        PriorSpec1D::normal(0.0, 1.0, "b"),
    };
    const int64_t N_tr = 32;
    std::vector<double> th_tr(static_cast<size_t>(N_tr) * D);
    prior.sample_batch(N_tr, 202u, th_tr.data());
    std::vector<double> x_tr(static_cast<size_t>(N_tr) * TS * FT);
    for (double &v : x_tr) v = rng.normal();

    NpePosterior post;
    EstimatorParams ep;
    ep.seq_len = TS;
    ep.token_dim = FT;
    ep.d_model = 8;
    ep.n_heads = H;
    ep.enc_n_blocks = 1;
    ep.n_blocks = 2;
    ep.hidden_dims = {8};
    ep.ensemble_size = 2;
    TrainConfig tcfg;
    tcfg.n_epochs = 4;
    tcfg.batch_size = 16;
    tcfg.seed = 25u;
    post.fit(prior, th_tr.data(), x_tr.data(), N_tr, TS * FT, CdeKind::AttnMAF,
             ep, tcfg);

    const double th_q[2] = {0.25, -0.35};
    std::vector<double> x_q(static_cast<size_t>(TS) * FT);
    for (double &v : x_q) v = rng.normal();

    double lp_none = 0.0, lp_causal = 0.0, lp_sc = 0.0;
    double g_an[2] = {};
    post.log_prob(th_q, x_q.data(), 1, true, &lp_none);
    post.log_prob(th_q, x_q.data(), 1, true, &lp_causal, causal_mh.data(), H);
    post.log_prob_and_score(th_q, x_q.data(), 1, true, &lp_sc, g_an,
                            causal_mh.data(), H);
    CHECK(std::isfinite(lp_none) && std::isfinite(lp_causal));
    CHECK(std::fabs(lp_none - lp_causal) > 1e-5);
    CHECK_NEAR(lp_sc, lp_causal, 1e-12);

    const double h = 1e-4;
    for (int d = 0; d < D; ++d) {
      double tp[2] = {th_q[0], th_q[1]}, tm[2] = {th_q[0], th_q[1]};
      tp[d] += h;
      tm[d] -= h;
      double lpp = 0.0, lpm = 0.0;
      post.log_prob(tp, x_q.data(), 1, true, &lpp, causal_mh.data(), H);
      post.log_prob(tm, x_q.data(), 1, true, &lpm, causal_mh.data(), H);
      CHECK_NEAR(g_an[d], (lpp - lpm) / (2.0 * h), 5e-3);
    }

    std::vector<double> smp(16 * D);
    post.sample(x_q.data(), 1, 16, 99u, smp.data(), causal_mh.data(), H);
    for (double v : smp) CHECK(std::isfinite(v));
  }

  // 3) AttnMafEstimator::fit catch(...) rollback preserves trained/untrained state
  {
    const std::vector<double> bias_a = causal_1h;
    const std::vector<double> bias_b = causal_mh;

    std::vector<double> th_tr(24u * D);
    std::vector<double> x_tr(24u * TS * FT);
    for (double &v : th_tr) v = rng.normal();
    for (double &v : x_tr) v = rng.normal();

    TrainConfig ok_cfg;
    ok_cfg.n_epochs = 2;
    ok_cfg.batch_size = 12;
    ok_cfg.validation_fraction = 0.2;
    ok_cfg.seed = 31u;

    TrainConfig bad_cfg;
    bad_cfg.learning_rate = -1.0;

    // Trained rollback
    AttnMafEstimator<double> est_tr(D, TS, FT, 8, H, 1, 2, 2, {8},
                                    AttnType::Softmax, bias_a, 1);
    est_tr.fit(th_tr.data(), x_tr.data(), 24, ok_cfg);
    CHECK(est_tr.is_trained());
    double lp_before = 0.0;
    est_tr.log_prob(th_tr.data(), x_tr.data(), 1, &lp_before);

    CHECK_THROWS(
        est_tr.fit(th_tr.data(), x_tr.data(), 24, bad_cfg, bias_b.data(), H),
        std::invalid_argument);
    CHECK(est_tr.is_trained());
    CHECK(est_tr.attn_bias_heads() == 1);
    CHECK(est_tr.attn_bias() == bias_a);
    double lp_after = 0.0;
    est_tr.log_prob(th_tr.data(), x_tr.data(), 1, &lp_after);
    CHECK_NEAR(lp_before, lp_after, 1e-12);

    // Untrained rollback
    AttnMafEstimator<double> est_un(D, TS, FT, 8, H, 1, 2, 2, {8},
                                    AttnType::Softmax, bias_a, 1);
    CHECK(!est_un.is_trained());
    CHECK_THROWS(
        est_un.fit(th_tr.data(), x_tr.data(), 24, bad_cfg, bias_b.data(), H),
        std::invalid_argument);
    CHECK(!est_un.is_trained());
    CHECK(est_un.attn_bias_heads() == 1);
    CHECK(est_un.attn_bias() == bias_a);
  }
}

TEST(product_prior_edge_cases_and_float_overloads) {
  const double nan_v = std::numeric_limits<double>::quiet_NaN();

  // 1) high - low overflow & NaN rejection in PriorSpec1D::validate
  CHECK_THROWS(
      PriorSpec1D::box_uniform(-1e308, 1e308, "u_ovf_f64",
                               ParamTransformKind::Identity, false),
      std::invalid_argument);
  CHECK_THROWS(
      PriorSpec1D::box_uniform(-1e308, 1e308, "u_ovf_f32",
                               ParamTransformKind::Identity, true),
      std::invalid_argument);
  CHECK_THROWS(
      PriorSpec1D::truncated_normal(0.0, 1e307, -1e308, 1e308, "tn_ovf_f64",
                                    ParamTransformKind::Identity, false),
      std::invalid_argument);
  CHECK_THROWS(
      PriorSpec1D::truncated_normal(0.0, 1e307, -1e308, 1e308, "tn_ovf_f32",
                                    ParamTransformKind::Identity, true),
      std::invalid_argument);

  CHECK_THROWS(PriorSpec1D::box_uniform(nan_v, 1.0), std::invalid_argument);
  CHECK_THROWS(PriorSpec1D::box_uniform(0.0, nan_v), std::invalid_argument);
  CHECK_THROWS(PriorSpec1D::truncated_normal(0.0, 1.0, nan_v, 1.0),
               std::invalid_argument);
  CHECK_THROWS(PriorSpec1D::truncated_normal(0.0, 1.0, 0.0, nan_v),
               std::invalid_argument);
  CHECK_THROWS(PriorSpec1D::normal(nan_v, 1.0), std::invalid_argument);
  CHECK_THROWS(PriorSpec1D::gamma(nan_v, 1.0), std::invalid_argument);
  CHECK_THROWS(PriorSpec1D::log_normal(0.0, nan_v), std::invalid_argument);

  // 2) n_sims == 0, n_sims < 0, null pointers, and dim == 0
  ProductPrior pp;
  pp.dims = {
      PriorSpec1D::box_uniform(-1.5, 2.5, "u", ParamTransformKind::Identity),
      PriorSpec1D::normal(0.3, 0.7, "n", ParamTransformKind::Softplus),
  };

  // n_sims == 0 succeeds even with null pointers
  pp.sample_batch(0, 1u, static_cast<float *>(nullptr));
  pp.sample_batch(0, 1u, static_cast<double *>(nullptr));
  pp.in_support_batch(0, static_cast<float *>(nullptr), nullptr);
  pp.log_prob_batch(0, static_cast<float *>(nullptr), nullptr);
  pp.grad_log_prob_batch(0, static_cast<float *>(nullptr), nullptr);
  pp.du_dtheta_batch(0, static_cast<float *>(nullptr), nullptr);
  pp.log_abs_det_jacobian_batch(0, static_cast<float *>(nullptr), nullptr);
  pp.d_log_abs_det_jacobian_dtheta_batch(0, static_cast<float *>(nullptr), nullptr);
  pp.apply_transform_batch(0, static_cast<float *>(nullptr), nullptr);
  pp.to_unconstrained_batch(0, static_cast<const float *>(nullptr),
                            static_cast<float *>(nullptr));
  pp.from_unconstrained_batch(0, static_cast<const float *>(nullptr),
                              static_cast<float *>(nullptr));

  // Negative n_sims throws
  CHECK_THROWS(pp.sample_batch(-1, 1u, static_cast<float *>(nullptr)),
               std::invalid_argument);
  CHECK_THROWS(pp.sample_batch(-1, 1u, static_cast<double *>(nullptr)),
               std::invalid_argument);
  CHECK_THROWS(pp.log_prob_batch(-1, static_cast<float *>(nullptr), nullptr),
               std::invalid_argument);
  CHECK_THROWS(pp.to_unconstrained_batch(-1, static_cast<const float *>(nullptr),
                                         static_cast<float *>(nullptr)),
               std::invalid_argument);
  CHECK_THROWS(
      pp.from_unconstrained_batch(-1, static_cast<const double *>(nullptr),
                                  static_cast<double *>(nullptr)),
      std::invalid_argument);

  // Null pointers with n_sims > 0 and dim > 0 throw
  float dummy_f = 0.0f;
  double dummy_d = 0.0;
  CHECK_THROWS(pp.sample_batch(2, 1u, static_cast<float *>(nullptr)),
               std::invalid_argument);
  CHECK_THROWS(pp.sample_batch(2, 1u, static_cast<double *>(nullptr)),
               std::invalid_argument);
  CHECK_THROWS(pp.log_prob_batch(2, static_cast<float *>(nullptr), &dummy_d),
               std::invalid_argument);
  CHECK_THROWS(pp.log_prob_batch(2, &dummy_f, static_cast<double *>(nullptr)),
               std::invalid_argument);
  CHECK_THROWS(
      pp.to_unconstrained_batch(2, static_cast<float *>(nullptr), &dummy_f),
      std::invalid_argument);
  CHECK_THROWS(
      pp.to_unconstrained_batch(2, &dummy_f, static_cast<float *>(nullptr)),
      std::invalid_argument);
  CHECK_THROWS(
      pp.from_unconstrained_batch(2, static_cast<double *>(nullptr), &dummy_d),
      std::invalid_argument);
  CHECK_THROWS(
      pp.from_unconstrained_batch(2, &dummy_d, static_cast<double *>(nullptr)),
      std::invalid_argument);

  // dim == 0
  ProductPrior empty_pp;
  CHECK(empty_pp.dim() == 0);
  empty_pp.validate();
  empty_pp.sample_batch(4, 1u, static_cast<float *>(nullptr));
  empty_pp.sample_batch(4, 1u, static_cast<double *>(nullptr));
  std::vector<double> lp0(4, 7.0);
  empty_pp.log_prob_batch(4, static_cast<double *>(nullptr), lp0.data());
  for (double v : lp0) CHECK(v == 0.0);
  CHECK_THROWS(empty_pp.log_prob_batch(4, static_cast<double *>(nullptr), nullptr),
               std::invalid_argument);
  empty_pp.to_unconstrained_batch(4, static_cast<const float *>(nullptr),
                                  static_cast<float *>(nullptr));
  empty_pp.from_unconstrained_batch(4, static_cast<const double *>(nullptr),
                                    static_cast<double *>(nullptr));

  // 3) float* batch overloads, high row_offset unsigned wrap safety & NaN inputs
  const int64_t N = 4;
  const int D = pp.dim();
  std::vector<float> draws_f(static_cast<size_t>(N) * D);
  const int64_t high_off = std::numeric_limits<int64_t>::max() - 1;
  pp.sample_batch(N, 555u, draws_f.data(), high_off);
  std::vector<uint8_t> mask_f(static_cast<size_t>(N));
  pp.in_support_batch(N, draws_f.data(), mask_f.data(), true);
  for (int64_t i = 0; i < N; ++i) {
    CHECK(mask_f[static_cast<size_t>(i)] == 1u);
  }

  std::vector<double> lp_f(static_cast<size_t>(N)), glp_f(static_cast<size_t>(N) * D),
      du_f(static_cast<size_t>(N) * D), ladj_f(static_cast<size_t>(N)),
      dladj_f(static_cast<size_t>(N) * D), phys_f(static_cast<size_t>(N) * D);
  std::vector<float> u_f(static_cast<size_t>(N) * D),
      rt_f(static_cast<size_t>(N) * D);
  pp.log_prob_batch(N, draws_f.data(), lp_f.data());
  pp.grad_log_prob_batch(N, draws_f.data(), glp_f.data());
  pp.du_dtheta_batch(N, draws_f.data(), du_f.data());
  pp.log_abs_det_jacobian_batch(N, draws_f.data(), ladj_f.data());
  pp.d_log_abs_det_jacobian_dtheta_batch(N, draws_f.data(), dladj_f.data());
  pp.apply_transform_batch(N, draws_f.data(), phys_f.data());
  pp.to_unconstrained_batch(N, draws_f.data(), u_f.data());
  pp.from_unconstrained_batch(N, u_f.data(), rt_f.data());
  for (size_t k = 0; k < draws_f.size(); ++k) {
    CHECK(std::isfinite(glp_f[k]) && std::isfinite(du_f[k]) &&
          std::isfinite(dladj_f[k]) && std::isfinite(phys_f[k]));
    CHECK_NEAR(rt_f[k], draws_f[k], 1e-5);
  }
  for (int64_t i = 0; i < N; ++i) {
    CHECK(std::isfinite(lp_f[static_cast<size_t>(i)]));
    CHECK(std::isfinite(ladj_f[static_cast<size_t>(i)]));
  }

  // Runtime NaN inputs
  const double th_nan[2] = {nan_v, 0.2};
  uint8_t m_nan = 1u;
  double lp_nan = 0.0;
  double glp_nan[2] = {0.0, 0.0};
  double u_nan_out[2] = {};
  pp.in_support_batch(1, th_nan, &m_nan, false);
  CHECK(m_nan == 0u);
  pp.log_prob_batch(1, th_nan, &lp_nan);
  CHECK(lp_nan == -std::numeric_limits<double>::infinity());
  pp.grad_log_prob_batch(1, th_nan, glp_nan);
  CHECK(std::isnan(glp_nan[0]) && std::isfinite(glp_nan[1]));
  CHECK_THROWS(pp.to_unconstrained_batch(1, th_nan, u_nan_out),
               std::domain_error);
  CHECK_THROWS(pp.from_unconstrained_batch(1, th_nan, u_nan_out),
               std::domain_error);
}

TEST(attn_maf_ensemble_fit_bias_serde_and_runtime_override) {
  PhiloxRng rng(1303u, 1u);
  ProductPrior prior;
  prior.dims = {
      PriorSpec1D::box_uniform(-2.0, 2.0, "a"),
      PriorSpec1D::normal(0.0, 1.0, "b"),
  };
  const int D = prior.dim();
  const int TS = 4;
  const int FT = 3;
  const int H = 2;
  const int64_t N_tr = 36;

  std::vector<double> th_tr(static_cast<size_t>(N_tr) * D);
  prior.sample_batch(N_tr, 303u, th_tr.data());
  std::vector<double> x_tr(static_cast<size_t>(N_tr) * TS * FT);
  for (double &v : x_tr) v = rng.normal();

  std::vector<float> fit_bias_1h(static_cast<size_t>(TS) * TS, 0.0f);
  for (int i = 0; i < TS; ++i) {
    for (int j = 0; j < TS; ++j) {
      fit_bias_1h[static_cast<size_t>(i) * TS + j] =
          (j > i) ? -std::numeric_limits<float>::infinity()
                  : (-0.4f * static_cast<float>(i - j));
    }
  }
  std::vector<double> zero_bias_1h(static_cast<size_t>(TS) * TS, 0.0);
  std::vector<double> rt_bias_mh(static_cast<size_t>(H) * TS * TS, 0.0);
  for (int h = 0; h < H; ++h) {
    for (int i = 0; i < TS; ++i) {
      for (int j = 0; j < TS; ++j) {
        rt_bias_mh[(static_cast<size_t>(h) * TS + i) * TS + j] =
            (j > i) ? -std::numeric_limits<double>::infinity()
                    : (0.3 * static_cast<double>(h + 1) *
                       static_cast<double>(i - j));
      }
    }
  }

  NpePosterior post;
  EstimatorParams ep;
  ep.seq_len = TS;
  ep.token_dim = FT;
  ep.d_model = 8;
  ep.n_heads = H;
  ep.enc_n_blocks = 1;
  ep.n_blocks = 2;
  ep.hidden_dims = {8};
  ep.ensemble_size = 2;
  ep.attn_bias = fit_bias_1h;
  ep.attn_bias_heads = 1;

  TrainConfig tcfg;
  tcfg.n_epochs = 4;
  tcfg.batch_size = 18;
  tcfg.seed = 45u;
  post.fit(prior, th_tr.data(), x_tr.data(), N_tr, TS * FT, CdeKind::AttnMAF,
           ep, tcfg);
  CHECK(post.ensemble_size() == 2);

  const auto blob = post.to_bytes();
  const auto loaded = NpePosterior::from_bytes(blob.data(), blob.size());
  CHECK(loaded.ensemble_size() == 2);
  CHECK(loaded.seq_len() == TS && loaded.token_dim() == FT);

  const double th_q[2] = {0.2, -0.3};
  std::vector<double> x_q(static_cast<size_t>(TS) * FT);
  for (double &v : x_q) v = rng.normal();

  double lp_post = 0.0, lp_loaded = 0.0, lp_zero = 0.0;
  post.log_prob(th_q, x_q.data(), 1, true, &lp_post);
  loaded.log_prob(th_q, x_q.data(), 1, true, &lp_loaded);
  loaded.log_prob(th_q, x_q.data(), 1, true, &lp_zero, zero_bias_1h.data(), 1);
  CHECK(std::isfinite(lp_loaded));
  CHECK_NEAR(lp_post, lp_loaded, 1e-12);
  CHECK(std::fabs(lp_loaded - lp_zero) > 1e-5);

  double g_post[2] = {}, g_loaded[2] = {}, lp_sc = 0.0;
  post.log_prob_and_score(th_q, x_q.data(), 1, true, &lp_sc, g_post);
  loaded.log_prob_and_score(th_q, x_q.data(), 1, true, &lp_sc, g_loaded);
  CHECK_NEAR(lp_sc, lp_loaded, 1e-12);
  for (int d = 0; d < D; ++d) CHECK_NEAR(g_post[d], g_loaded[d], 1e-12);

  std::vector<double> smp_post(12 * D), smp_loaded(12 * D);
  post.sample(x_q.data(), 1, 12, 77u, smp_post.data());
  loaded.sample(x_q.data(), 1, 12, 77u, smp_loaded.data());
  for (size_t k = 0; k < smp_post.size(); ++k) {
    CHECK(std::isfinite(smp_loaded[k]));
    CHECK_NEAR(smp_post[k], smp_loaded[k], 1e-12);
  }

  // Runtime override on loaded ensemble
  double lp_post_rt = 0.0, lp_loaded_rt = 0.0, lp_rt_sc = 0.0;
  double g_rt[2] = {};
  post.log_prob(th_q, x_q.data(), 1, true, &lp_post_rt, rt_bias_mh.data(), H);
  loaded.log_prob(th_q, x_q.data(), 1, true, &lp_loaded_rt, rt_bias_mh.data(),
                  H);
  loaded.log_prob_and_score(th_q, x_q.data(), 1, true, &lp_rt_sc, g_rt,
                            rt_bias_mh.data(), H);
  CHECK(std::isfinite(lp_loaded_rt));
  CHECK_NEAR(lp_post_rt, lp_loaded_rt, 1e-12);
  CHECK_NEAR(lp_rt_sc, lp_loaded_rt, 1e-12);
  CHECK(std::fabs(lp_loaded_rt - lp_loaded) > 1e-5);

  const double h = 1e-4;
  for (int d = 0; d < D; ++d) {
    double tp[2] = {th_q[0], th_q[1]}, tm[2] = {th_q[0], th_q[1]};
    tp[d] += h;
    tm[d] -= h;
    double lpp = 0.0, lpm = 0.0;
    loaded.log_prob(tp, x_q.data(), 1, true, &lpp, rt_bias_mh.data(), H);
    loaded.log_prob(tm, x_q.data(), 1, true, &lpm, rt_bias_mh.data(), H);
    CHECK_NEAR(g_rt[d], (lpp - lpm) / (2.0 * h), 5e-3);
  }

  std::vector<double> smp_rt(12 * D);
  loaded.sample(x_q.data(), 1, 12, 77u, smp_rt.data(), rt_bias_mh.data(), H);
  for (double v : smp_rt) CHECK(std::isfinite(v));
  CHECK(std::fabs(smp_rt[0] - smp_loaded[0]) > 1e-5);

  // Subsequent call without override still uses serialized fit-time bias
  double lp_loaded_after = 0.0;
  loaded.log_prob(th_q, x_q.data(), 1, true, &lp_loaded_after);
  CHECK_NEAR(lp_loaded_after, lp_loaded, 1e-12);
}

TEST(evaluate_calibration_core_edge_cases_and_validation) {
  ProductPrior prior;
  prior.dims = {
      PriorSpec1D::box_uniform(-2.0, 2.0, "a"),
      PriorSpec1D::normal(0.0, 1.0, "b"),
  };
  const int D = prior.dim();
  const int64_t N_tr = 40;
  std::vector<double> th_tr(static_cast<size_t>(N_tr) * D);
  prior.sample_batch(N_tr, 601u, th_tr.data());

  // Unconditional posterior with feature_dim == 0
  NpePosterior post_f0;
  EstimatorParams ep;
  ep.n_blocks = 2;
  ep.hidden_dims = {8};
  TrainConfig tcfg;
  tcfg.n_epochs = 4;
  tcfg.batch_size = 20;
  tcfg.seed = 61u;
  post_f0.fit(prior, th_tr.data(), static_cast<const double *>(nullptr), N_tr, 0,
              CdeKind::MAF, ep, tcfg);
  CHECK(post_f0.feature_dim() == 0);

  const int64_t n_cal = 8;
  const int64_t n_samples = 16;
  std::vector<double> th_cal(static_cast<size_t>(n_cal) * D);
  prior.sample_batch(n_cal, 602u, th_cal.data());
  const double lvls[2] = {0.5, 0.9};
  const double pstd_zero[2] = {0.0, 0.0};

  const auto res = evaluate_calibration_core(
      post_f0, th_cal.data(), nullptr, n_cal, lvls, 2, n_samples, pstd_zero,
      707u, 2);
  CHECK(res.sbc_ranks.size() == static_cast<size_t>(n_cal) * D);
  CHECK(res.central_coverage.size() == 2u * static_cast<size_t>(D));
  CHECK(res.hpd_coverage.size() == 2u);
  CHECK(res.shrinkage.size() == static_cast<size_t>(n_cal) * D);
  CHECK(res.zscore.size() == static_cast<size_t>(n_cal) * D);
  for (double v : res.central_coverage) CHECK(std::isfinite(v));
  for (double v : res.hpd_coverage) CHECK(std::isfinite(v));
  for (double v : res.shrinkage) CHECK(std::isfinite(v));
  for (double v : res.zscore) CHECK(std::isfinite(v));

  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const double inf_v = std::numeric_limits<double>::infinity();
  const double pstd_ok[2] = {1.0, 1.0};

  for (double bad_lvl : {0.0, 1.0, -0.1, 1.1, nan_v, inf_v, -inf_v}) {
    const double bad_lvls[1] = {bad_lvl};
    CHECK_THROWS(evaluate_calibration_core(post_f0, th_cal.data(), nullptr,
                                           n_cal, bad_lvls, 1, n_samples,
                                           pstd_ok, 1u, 1),
                 std::invalid_argument);
  }
  for (double bad_ps : {-0.1, nan_v, inf_v, -inf_v}) {
    const double bad_pstd[2] = {bad_ps, 1.0};
    CHECK_THROWS(evaluate_calibration_core(post_f0, th_cal.data(), nullptr,
                                           n_cal, lvls, 2, n_samples, bad_pstd,
                                           1u, 1),
                 std::invalid_argument);
  }

  std::vector<double> smp(static_cast<size_t>(n_cal) * n_samples * D, 0.25);
  std::vector<double> shr_out, zs_out;
  for (double bad_ps : {-0.1, nan_v, inf_v, -inf_v}) {
    const double bad_pstd[2] = {1.0, bad_ps};
    CHECK_THROWS(shrinkage_zscore(smp.data(), th_cal.data(), bad_pstd, n_cal,
                                  n_samples, D, shr_out, zs_out),
                 std::invalid_argument);
  }
}

TEST(mdn_from_bytes_large_param_dim_no_int_overflow) {
  // Craft a trained TVBC v1 MDN payload with param_dim = 64512 (<= kMaxCdeDim
  // and K=1 so K * D * (D - 1) / 2 fits in int, while int(D) * int(D - 1)
  // overflows 32-bit signed int under UBSan and wraps negative).
  using namespace tvb::cde::serde_detail;
  std::vector<uint8_t> buf;
  append_tvbc_header(buf, CdeKind::MDN, /*param_dim=*/64512,
                     /*feature_dim=*/0, /*seq_len=*/0, /*token_dim=*/0,
                     /*scalar_bytes=*/4u, /*is_trained=*/true);
  append_i32(buf, 1);         // K = 1
  append_f64(buf, 1e-4);      // diag_floor
  append_f64(buf, 20.0);      // log_diag_limit
  append_u32(buf, 0u);        // n_hidden = 0
  // Six empty float32 vectors for W_logits, b_logits, W_mu, b_mu, W_ld, b_ld
  // so deserialization reaches the n_off size validation.
  for (int i = 0; i < 6; ++i) {
    append_u64(buf, 0u);
  }
  CHECK_THROWS(MdnEstimator<float>::from_bytes(buf.data(), buf.size()),
               std::runtime_error);
}

// ===========================================================================
// 6. BLAS / Accelerate Large-GEMM Dispatch & 20-Op DL Tape / DlGraph Tests
// ===========================================================================

TEST(linalg_gemm_blas_large_dispatch_and_validation) {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
  CHECK(linalg::has_cblas_dispatch());
#endif

  PhiloxRng rng(777u, 1u);
  const int M = 25, N = 19, K = 33;  // M * N * K = 15675 >= 4096
  auto run_typed = [&](auto tag) {
    using T = decltype(tag);
    const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;
    std::vector<T> A(static_cast<size_t>(M) * K);
    std::vector<T> B_nn(static_cast<size_t>(K) * N);
    std::vector<T> B_nt(static_cast<size_t>(N) * K);
    std::vector<T> A_tn(static_cast<size_t>(K) * M);
    std::vector<T> bias(static_cast<size_t>(N));
    std::vector<T> C_init(static_cast<size_t>(M) * N);
    for (T &v : A) v = static_cast<T>(rng.normal());
    for (T &v : B_nn) v = static_cast<T>(rng.normal());
    for (T &v : B_nt) v = static_cast<T>(rng.normal());
    for (T &v : A_tn) v = static_cast<T>(rng.normal());
    for (T &v : bias) v = static_cast<T>(rng.normal());
    for (T &v : C_init) v = static_cast<T>(rng.normal());

    // beta == 0 with NaN poison in C and bias != nullptr
    {
      std::vector<T> C(static_cast<size_t>(M) * N,
                       std::numeric_limits<T>::quiet_NaN());
      linalg::gemm_nn<T>(M, N, K, A.data(), K, B_nn.data(), N, C.data(), N,
                         T(0.75), T(0), bias.data());
      for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(A[static_cast<size_t>(i) * K + k]) *
                   static_cast<double>(B_nn[static_cast<size_t>(k) * N + j]);
          }
          CHECK_NEAR(C[static_cast<size_t>(i) * N + j],
                     0.75 * acc + static_cast<double>(bias[j]), tol);
        }
      }
    }

    // gemm_tn with beta != 0 and bias != nullptr
    {
      std::vector<T> C = C_init;
      linalg::gemm_tn<T>(M, N, K, A_tn.data(), M, B_nn.data(), N, C.data(), N,
                         T(1.1), T(-0.4), bias.data());
      for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(A_tn[static_cast<size_t>(k) * M + i]) *
                   static_cast<double>(B_nn[static_cast<size_t>(k) * N + j]);
          }
          const double ref =
              1.1 * acc - 0.4 * static_cast<double>(C_init[static_cast<size_t>(i) * N + j]) +
              static_cast<double>(bias[j]);
          CHECK_NEAR(C[static_cast<size_t>(i) * N + j], ref, tol);
        }
      }
    }

    // gemm_nt with beta != 0 and bias == nullptr
    {
      std::vector<T> C = C_init;
      linalg::gemm_nt<T>(M, N, K, A.data(), K, B_nt.data(), K, C.data(), N,
                         T(-0.6), T(0.5), nullptr);
      for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(A[static_cast<size_t>(i) * K + k]) *
                   static_cast<double>(B_nt[static_cast<size_t>(j) * K + k]);
          }
          const double ref =
              -0.6 * acc + 0.5 * static_cast<double>(C_init[static_cast<size_t>(i) * N + j]);
          CHECK_NEAR(C[static_cast<size_t>(i) * N + j], ref, tol);
        }
      }
    }
  };

  run_typed(float{});
  run_typed(double{});

  // Dimension / null validation
  float dummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  CHECK_THROWS(linalg::gemm_nn<float>(2, 2, -1, dummy, 2, dummy, 2, dummy, 2),
               std::invalid_argument);
  CHECK_THROWS(linalg::gemm_nn<float>(2, 2, 2, nullptr, 2, dummy, 2, dummy, 2),
               std::invalid_argument);
  CHECK_THROWS(linalg::gemm_nt<float>(2, 2, 2, dummy, 2, dummy, 1, dummy, 2),
               std::invalid_argument);
  CHECK_THROWS(linalg::gemm_tn<float>(2, 2, 2, dummy, 1, dummy, 2, dummy, 2),
               std::invalid_argument);
}

TEST(dl_tape_raw_ops_and_pack_cmds_fovea_zero_fill) {
  using namespace tvb::ml::dl;

  // Test raw packed execution: XENT (valid+invalid labels), FOVEA mode 2 acc=0
  // zero-fill expansion, MAXPOOL idx, SMAX causal, GEMM (large BLAS path),
  // EXPECTED_RT NO_BIAS, CONN_KL, HAZARD_NLL, RL_LIK, BOLD_STEP.
  std::vector<Cmd> cmds;
  // [0..11]: xent logits (3x4), [12..14]: labels [-1, 2, nan], [15..26]: odl, [27..29]: loss
  cmds.emplace_back(PID_XENT,
                    std::initializer_list<uint32_t>{0u, 12u, 15u, 27u, 3u, 4u,
                                                    fbits(0.5f)},
                    3u);
  // [32..47]: fovea img (1,1,4,4), [48..49]: gaze, [50..53]: dy, [54..69]: dimg (sentinel 999)
  cmds.emplace_back(
      PID_FOVEA_POLAR,
      std::initializer_list<uint32_t>{2u, 32u, 48u, 50u, 54u, 1u, 1u, 4u, 4u,
                                      (2u | (2u << 16)), fbits(0.6f),
                                      fbits(1.5f)},
      4u);
  // [70..85]: maxpool in (1,1,4,4), [86..89]: out, [90..93]: idx, [94..109]: dx
  cmds.emplace_back(PID_MAXPOOL2D_2X2,
                    std::initializer_list<uint32_t>{0u, 70u, 86u, 90u, 1u, 4u, 4u},
                    4u);
  cmds.emplace_back(PID_MAXPOOL2D_2X2,
                    std::initializer_list<uint32_t>{1u, 94u, 86u, 90u, 1u, 4u, 4u},
                    16u);
  // [110..115]: expected_rt z (2x3), [116..121]: dz
  cmds.emplace_back(PID_EXPECTED_RT,
                    std::initializer_list<uint32_t>{1u, 110u, NO_BIAS, 116u, 2u,
                                                    3u, fbits(0.1f), fbits(0.25f)},
                    2u);
  // Export to out[0..56]
  cmds.emplace_back(PID_XFER_EMB,
                    std::initializer_list<uint32_t>{X_SIM_TO_OUT, 27u, 0u, 0u, 3u},
                    3u);
  cmds.emplace_back(PID_XFER_EMB,
                    std::initializer_list<uint32_t>{X_SIM_TO_OUT, 15u, 0u, 3u, 12u},
                    12u);
  cmds.emplace_back(PID_XFER_EMB,
                    std::initializer_list<uint32_t>{X_SIM_TO_OUT, 54u, 0u, 15u, 16u},
                    16u);
  cmds.emplace_back(PID_XFER_EMB,
                    std::initializer_list<uint32_t>{X_SIM_TO_OUT, 90u, 0u, 31u, 4u},
                    4u);

  const PackedCmds packed = pack_cmds(cmds);
  // pack_cmds expands PID_FOVEA_POLAR mode=2 acc=0 by prepending PID_UN zero-fill!
  CHECK(packed.n_cmds == cmds.size() + 1u);
  CHECK(packed.meta[4u * 1u + 0u] == PID_UN);

  std::vector<float> init(128u, 0.0f);
  PhiloxRng rng(7u, 1u);
  for (int i = 0; i < 12; ++i) init[static_cast<size_t>(i)] = static_cast<float>(rng.normal());
  init[12] = -1.0f;
  init[13] = 2.0f;
  init[14] = std::numeric_limits<float>::quiet_NaN();
  for (int i = 32; i < 48; ++i) init[static_cast<size_t>(i)] = static_cast<float>(rng.normal());
  init[48] = 0.1f;
  init[49] = -0.2f;
  init[50] = 1.0f;
  init[51] = 2.0f;
  init[52] = 3.0f;
  init[53] = 4.0f;
  for (int i = 54; i < 70; ++i) init[static_cast<size_t>(i)] = 999.0f;
  for (int i = 70; i < 86; ++i) init[static_cast<size_t>(i)] = static_cast<float>(i - 70);
  for (int i = 110; i < 116; ++i) init[static_cast<size_t>(i)] = -1.0f + 0.4f * (i - 110);

  const DlCpuResult res = run_dl_tape_cpu(
      nullptr, 0u, init.data(), init.size(), packed.meta.data(), packed.n_cmds,
      packed.pc.data(), 128u, 4u, 35u, 1u);
  CHECK(res.device_used == "cpu");
  CHECK(res.out.size() == 35u);
  // Invalid XENT rows 0 and 2 give 0 loss and 0 dlogits
  CHECK_NEAR(res.out[0], 0.0, 1e-12);
  CHECK(std::isfinite(res.out[1]) && res.out[1] > 0.0f);
  CHECK_NEAR(res.out[2], 0.0, 1e-12);
  for (int c = 0; c < 4; ++c) {
    CHECK_NEAR(res.out[static_cast<size_t>(3 + c)], 0.0, 1e-12);
    CHECK_NEAR(res.out[static_cast<size_t>(11 + c)], 0.0, 1e-12);
  }
  // Fovea sentinel 999.0 must have been zero-filled before scatter-add!
  for (int i = 15; i < 31; ++i) {
    CHECK(std::isfinite(res.out[static_cast<size_t>(i)]));
    CHECK(res.out[static_cast<size_t>(i)] < 100.0f);
  }
  // Maxpool indices are 3.0 (bottom-right of each 2x2 block for strictly increasing input)
  for (int i = 31; i < 35; ++i) {
    CHECK_NEAR(res.out[static_cast<size_t>(i)], 3.0, 1e-6);
  }
}

TEST(dl_graph_vjp_and_adamw_end_to_end) {
  using namespace tvb::ml::dl;

  // 1. Verify VJP gradients against central FD for an MLP + LayerNorm + GELU +
  // XEnt + Softmax + BOLD_step + FoveaPolar graph.
  auto build_rich_graph = []() {
    PhiloxRng rng(4242u, 1u);
    DlGraph g;
    auto rand_vec = [&](size_t n, double scale) {
      std::vector<float> v(n);
      for (float &x : v) x = static_cast<float>(rng.normal() * scale);
      return v;
    };
    DlTensor W1 = g.param("W1", {4, 6}, rand_vec(24u, 0.3));
    DlTensor b1 = g.param("b1", {6}, rand_vec(6u, 0.1));
    DlTensor gm = g.param("gm", {6}, std::vector<float>(6u, 1.0f));
    DlTensor bt = g.param("bt", {6}, std::vector<float>(6u, 0.0f));
    DlTensor W2 = g.param("W2", {6, 4}, rand_vec(24u, 0.3));
    DlTensor st0 = g.param(
        "st0", {4, 2},
        std::vector<float>{0.02f, 0.03f, 1.02f, 1.01f, 1.00f, 1.01f, 1.00f, 0.99f});
    DlTensor u_drive = g.param("u", {2}, std::vector<float>{0.08f, -0.05f});
    DlTensor img = g.param("img", {1, 1, 4, 4}, rand_vec(16u, 0.4));
    DlTensor gaze = g.param("gaze", {1, 2}, std::vector<float>{0.1f, -0.15f});
    g.seal();

    DlTensor x = g.data("x", {2, 4});
    DlTensor labels = g.data("labels", {2});

    DlTensor h = g.layernorm(g.act(g.linear(x, W1, b1), "gelu"), gm, bt);
    DlTensor logits = g.linear(h, W2);
    DlTensor l_xent = g.xent(logits, labels, "xent", 1.0f);

    DlTensor sm = g.softmax(logits, 0.8f, true, 2u);
    DlTensor l_sm = g.reduce_sum(g.square(sm));

    DlTensor bold_out = g.bold_step(st0, 0.5f, 0.65f, 0.41f, 0.98f, 0.32f, 0.4f,
                                    0.04f, u_drive);
    DlTensor y_bold = g.view(bold_out, 8u, {2});
    DlTensor l_bold = g.reduce_sum(g.square(y_bold));

    DlTensor fov = g.fovea_polar(img, gaze, 2u, 3u, 0.6f, 1.2f);
    DlTensor l_fov = g.reduce_sum(g.square(fov));

    DlTensor loss =
        g.add(g.add(l_xent, l_sm, 0.5f), g.add(l_bold, l_fov, 0.5f));
    g.backward(loss);
    g.log_loss(loss);
    return std::make_pair(std::move(g), loss);
  };

  auto built = build_rich_graph();
  DlGraph &g_fd = built.first;
  std::map<std::string, std::vector<float>> blk;
  blk["x"] = {0.2f, -0.5f, 0.8f, 0.1f, -0.3f, 0.4f, -0.2f, 0.6f};
  blk["labels"] = {1.0f, 3.0f};
  DlTape tp_fd = g_fd.build({blk}, 1u, std::nullopt, false);
  const DlCpuResult res0 = run_dl_tape_cpu(tp_fd);

  const float h = 1e-3f;
  for (const DlTensor &p : g_fd.params()) {
    for (size_t idx = 0u; idx < p.size(); ++idx) {
      const float an = res0.arena[p.grad().off() + idx];
      DlTape tp_p = tp_fd;
      tp_p.sim_init[p.off() + idx] += h;
      const float lp = run_dl_tape_cpu(tp_p).out[0];
      DlTape tp_m = tp_fd;
      tp_m.sim_init[p.off() + idx] -= h;
      const float lm = run_dl_tape_cpu(tp_m).out[0];
      const float fd = (lp - lm) / (2.0f * h);
      CHECK_NEAR(an, fd, 2e-2);
    }
  }

  // 2. End-to-end multi-iteration AdamW training with large GEMM (triggers BLAS
  // when TVB_HAVE_CBLAS=1: B=16, D_in=16, H=32 -> 16*32*16 = 8192 >= 4096).
  {
    PhiloxRng rng(99u, 1u);
    DlGraph g;
    auto rand_vec = [&](size_t n, double scale) {
      std::vector<float> v(n);
      for (float &x : v) x = static_cast<float>(rng.normal() * scale);
      return v;
    };
    DlTensor W1 = g.param("W1", {16, 32}, rand_vec(512u, 0.25));
    DlTensor b1 = g.param("b1", {32}, std::vector<float>(32u, 0.0f));
    DlTensor W2 = g.param("W2", {32, 4}, rand_vec(128u, 0.25));
    DlTensor b2 = g.param("b2", {4}, std::vector<float>(4u, 0.0f));
    g.seal();

    DlTensor x = g.data("x", {16, 16});
    DlTensor y = g.data("y", {16});
    DlTensor h1 = g.act(g.linear(x, W1, b1), "relu");
    DlTensor logits = g.linear(h1, W2, b2);
    DlTensor loss = g.xent(logits, y, "loss", 1.0f);
    g.backward(loss);
    g.log_loss(loss);
    g.adam(0.03f, 0.9f, 0.99f, 1e-8f, 1e-4f);

    std::map<std::string, std::vector<float>> train_blk;
    train_blk["x"] = rand_vec(256u, 1.0);
    train_blk["y"].resize(16u);
    for (size_t i = 0u; i < 16u; ++i) {
      train_blk["y"][i] = static_cast<float>(i % 4u);
    }
    DlTape tp;
    {
      DlGraph scoped_g;
      DlTensor sW = scoped_g.param("W", {16, 4}, rand_vec(64u, 0.2));
      scoped_g.seal();
      DlTensor sx = scoped_g.data("x", {16, 16});
      DlTensor sl = scoped_g.linear(sx, sW);
      scoped_g.backward(sl);
      scoped_g.log_loss(sl);
      scoped_g.adam(0.01f);
      tp = scoped_g.build({train_blk}, 2u, std::nullopt, false);
    }  // scoped_g destroyed before expand/run_dl_tape_cpu (UAF regression guard)
    const DlCpuResult scoped_res = run_dl_tape_cpu(tp);
    CHECK(scoped_res.out.size() == 2u);

    DlTape tp2 = g.build({train_blk}, 30u, std::nullopt, true);
    const DlCpuResult tr = run_dl_tape_cpu(tp2);
    CHECK(tr.out.size() == 30u + tp2.P);
    for (uint32_t k = 0u; k < 30u; ++k) {
      CHECK(std::isfinite(tr.out[k]));
    }
    CHECK(tr.out[29] < tr.out[0] - 0.3f);
  }
}

TEST(post_phase8_ml_and_linalg_edge_cases) {
  using namespace tvb::ml::dl;

  // 1. DlGraph move-construction safety (no dangling [this] captures)
  {
    DlGraph g1;
    DlTensor w = g1.param("w", {2}, {1.5f, -0.5f});
    g1.seal();
    DlTensor d = g1.data("d", {2});
    DlTensor y = g1.mul(w, d);
    DlGraph g2 = std::move(g1);
    DlTensor loss = g2.reduce_sum(g2.square(y));
    g2.backward(loss);
    g2.log_loss(loss);
    g2.adam(0.05f);
    std::map<std::string, std::vector<float>> blk{{"d", {2.0f, -3.0f}}};
    DlTape tp = g2.build({blk}, 3u, std::nullopt, true);
    const DlCpuResult res = run_dl_tape_cpu(tp);
    CHECK(std::isfinite(res.out[0]) && res.out[2] < res.out[0]);
  }

  // 2. Float-cast-overflow guard on 1e20f indices (UBSan-clean) & shifted overlap in PID_BIN
  {
    DlTape tp;
    tp.n_iter = 1u;
    tp.sim_total = 24u;
    tp.mf_total = 2u;
    tp.out_total = 1u;
    tp.P = 0u;
    tp.static_data = {0.0f};
    // 0..1: {1e20f, 0.0f} (also obs for HAZARD_NLL), 2..3: logits {1.0f, 2.0f},
    // 4..5: {NaN, -1e20f}, 6..7: {NaN, 5.0f}, 8..11: {1,2,3,4}.
    // Separate outputs: 12..13 (smax), 14..15 (emb_gather), 16 (relu_bwd),
    // 17 (hazard), 18 (xent loss), 19 (rl_lik loss), 20..21 (dlogits scratch).
    tp.sim_init = {
        1e20f, 0.0f, 1.0f, 2.0f,
        std::numeric_limits<float>::quiet_NaN(), -1e20f,
        std::numeric_limits<float>::quiet_NaN(), 5.0f,
        1.0f, 2.0f, 3.0f, 4.0f,
        9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };
    // Shifted overlapping PID_BIN: oa=8, oc=9, n=3 -> sim[9..11] = {2, 4, 6}
    tp.iter_cmds.emplace_back(PID_BIN,
                              std::initializer_list<uint32_t>{8u, 8u, 9u, 3u, B_ADD, 3u, fbits(1.0f), 3u},
                              3u);
    // Out-of-range float-cast-overflow guard: X_EMB_GATHER idx at off=4 ({NaN, -1e20f}) -> zeros [14..15]
    tp.iter_cmds.emplace_back(PID_XFER_EMB,
                              std::initializer_list<uint32_t>{X_EMB_GATHER, 8u, 4u, 14u, 2u, 2u, 1u, 0u},
                              2u);
    // HAZARD_NLL (mode=0, oz=2, oobs=0, oout=17, odz=0, B=1, T=2, scale=1.0) with t_obs=1e20f
    tp.iter_cmds.emplace_back(PID_HAZARD_NLL,
                              std::initializer_list<uint32_t>{0u, 2u, 0u, 17u, 0u, 1u, 2u, fbits(1.0f)},
                              1u);
    // B_RELU_BWD: upstream=NaN (idx 4), y=-1e20f <= 0 (idx 5) -> must yield 0.0f at sim[16]
    tp.iter_cmds.emplace_back(PID_BIN,
                              std::initializer_list<uint32_t>{4u, 5u, 16u, 1u, B_RELU_BWD, 1u, fbits(1.0f), 1u},
                              1u);
    // PID_SMAX with NaN at sim[4..5] -> propagates NaN to sim[12..13]
    tp.iter_cmds.emplace_back(PID_SMAX,
                              std::initializer_list<uint32_t>{SMAX_FWD, 4u, 12u, 0u, 1u, 2u, fbits(1.0f), 2u, 0u},
                              1u);
    // PID_XENT with out-of-range 1e20f label at idx=0 -> zero loss at sim[18]
    tp.iter_cmds.emplace_back(PID_XENT,
                              std::initializer_list<uint32_t>{2u, 0u, 20u, 18u, 1u, 2u, fbits(1.0f)},
                              1u);
    // PID_RL_LIK with valid logits [2..3] and out-of-range 1e20f action at idx=0 -> finite entropy loss at sim[19]
    tp.iter_cmds.emplace_back(PID_RL_LIK,
                              std::initializer_list<uint32_t>{0u, 2u, 0u, 19u, 0u, 1u, 2u, fbits(0.01f), fbits(1.0f)},
                              1u);
    const DlCpuResult res = run_dl_tape_cpu(tp);
    // Check shifted overlap copied before overwrite: sim[9..11] == {2, 4, 6}
    CHECK_NEAR(res.arena[9], 2.0f, 1e-6);
    CHECK_NEAR(res.arena[10], 4.0f, 1e-6);
    CHECK_NEAR(res.arena[11], 6.0f, 1e-6);
    CHECK(std::isnan(res.arena[12]) && std::isnan(res.arena[13]));
    CHECK_NEAR(res.arena[14], 0.0f, 1e-6);
    CHECK_NEAR(res.arena[15], 0.0f, 1e-6);
    CHECK_NEAR(res.arena[16], 0.0f, 1e-6);
    CHECK(std::isfinite(res.arena[17]));
    CHECK_NEAR(res.arena[18], 0.0f, 1e-6);
    CHECK(std::isfinite(res.arena[19]));
  }

  // 3. pack_cmds overflow guard & DlGraph xent/matmul validation
  {
    Cmd bad_fovea(PID_FOVEA_POLAR,
                  std::array<uint32_t, MAX_ARGS>{2u, 0u, 0u, 0u, 0u, 65536u, 65536u, 1u, 1u, 0u, 0u, 0u},
                  1u);
    CHECK_THROWS(pack_cmds({bad_fovea}), std::overflow_error);

    DlGraph gx;
    gx.seal();
    DlTensor empty_logits = gx.tensor({0, 3}, "empty_logits", true);
    DlTensor empty_labels = gx.tensor({0}, "empty_labels", false);
    CHECK_THROWS(gx.xent(empty_logits, empty_labels), std::invalid_argument);
    DlTensor A = gx.tensor({2, 2}, "A");
    DlTensor B = gx.tensor({2, 2}, "B");
    CHECK_THROWS(gx.matmul(A, B, 2u, 2u, 2u, 1u, false, false, 1.0f, false, false, "mm", A),
                 std::invalid_argument);
    DlTensor wrong_c = gx.tensor({3}, "wrong_c");
    CHECK_THROWS(gx.matmul(A, B, 2u, 2u, 2u, 1u, false, false, 1.0f, false, false, "mm", wrong_c),
                 std::invalid_argument);
  }

  // 4. Linalg gemm aliasing throw & llt_cholesky in-place (A == L_out)
  {
    float buf[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    CHECK_THROWS(tvb::cde::linalg::gemm_nn<float>(2, 2, 2, buf, 2, buf, 2, buf, 2),
                 std::invalid_argument);
    double sym[9] = {
        4.0, 2.0, -2.0,
        2.0, 5.0,  1.0,
       -2.0, 1.0,  6.0,
    };
    std::vector<double> L_ref(9, 0.0);
    std::vector<double> L_inplace(sym, sym + 9);
    CHECK(tvb::cde::linalg::llt_cholesky(3, sym, L_ref.data()));
    CHECK(tvb::cde::linalg::llt_cholesky(3, L_inplace.data(), L_inplace.data()));
    for (size_t i = 0u; i < 9u; ++i) {
      CHECK_NEAR(L_inplace[i], L_ref[i], 1e-12);
    }
  }
}

TEST(review_fixes_cde_infer_and_dl_nan_validation) {
  using namespace tvb::cde;
  using namespace tvb::infer;
  using namespace tvb::ml::dl;

  // 1) MDN with feature_dim=0, hidden={}, param_dim=2 collects W_off_ & b_off_
  {
    MdnEstimator<double> mdn(2, 0, 2, {});
    mdn.init_weights(42u);
    std::vector<double *> ptrs;
    std::vector<size_t> sizes;
    std::vector<uint8_t> is_w;
    mdn.collect_params(ptrs, sizes, &is_w);
    // Expected: W_logits, b_logits, W_mu, b_mu, W_ld, b_ld, W_off, b_off (8 buffers)
    CHECK(ptrs.size() == 8u);
    CHECK(sizes.size() == 8u && sizes[7] == 2u);
    CHECK(is_w[6] == 1u && is_w[7] == 0u);

    std::vector<std::vector<double>> gbuf(ptrs.size());
    std::vector<double *> gptrs(ptrs.size());
    for (size_t i = 0u; i < ptrs.size(); ++i) {
      gbuf[i].assign(sizes[i], 0.0);
      gptrs[i] = gbuf[i].data();
    }
    const double th[4] = {0.2, -0.4, -0.1, 0.5};
    const double loss = mdn.loss_and_grad_flat(th, nullptr, 2, gptrs);
    CHECK(std::isfinite(loss));
    // b_off_ gradient must be non-zero for off-diagonal correlated samples
    CHECK(std::abs(gbuf[7][0]) > 1e-9 || std::abs(gbuf[7][1]) > 1e-9);

    const auto blob = mdn.to_bytes();
    const auto mdn_rt = MdnEstimator<double>::from_bytes(blob.data(), blob.size());
    double lp0[2]{}, lp1[2]{};
    mdn.log_prob(th, nullptr, 2, lp0);
    mdn_rt.log_prob(th, nullptr, 2, lp1);
    CHECK_NEAR(lp0[0], lp1[0], 1e-12);
    CHECK_NEAR(lp0[1], lp1[1], 1e-12);

    std::vector<double> smp(8u, 0.0);
    mdn_rt.sample(nullptr, 1, 4, 7u, smp.data());
    for (double v : smp) CHECK(std::isfinite(v));
  }

  // 2) RQS NaN propagation (forward, inverse, backward) & MdnEstimator::forward_params NaN
  {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    rqs_detail::RqsParams1D<double> cfg;
    cfg.K = 4;
    cfg.tail_bound = 2.0;
    std::vector<double> raw(static_cast<size_t>(3 * cfg.K - 1), 0.0);
    std::vector<double> braw(raw.size(), 0.0);
    std::vector<double> pw, ph, W, H, xk, yk, dk, sig_s;
    double y_out = 0.0, ld_out = 0.0;
    int bin_out = 0;
    rqs_detail::rqs_forward_scalar(nan_v, raw.data(), cfg, y_out, ld_out,
                                   bin_out, pw, ph, W, H, xk, yk, dk, sig_s);
    CHECK(std::isnan(y_out) && std::isnan(ld_out) && bin_out == -1);
    const double inv_nan = rqs_detail::rqs_inverse_scalar(
        nan_v, raw.data(), cfg, pw, ph, W, H, xk, yk, dk, sig_s);
    CHECK(std::isnan(inv_nan));
    double bx = 0.0;
    rqs_detail::rqs_backward_scalar(nan_v, raw.data(), cfg, 1.0, 0.5, bx,
                                    braw.data(), pw, ph, W, H, xk, yk, dk, sig_s);
    CHECK(std::isnan(bx));

    MdnEstimator<double> mdn_n(1, 2, 2, {4});
    mdn_n.init_weights(19u);
    std::vector<std::vector<double>> hs;
    std::vector<double> log_pi, pi, mu, diag, off, exp_ld;
    std::vector<uint8_t> ld_mask;
    const double x_nan[2] = {nan_v, 0.0};
    mdn_n.forward_params(x_nan, 1, hs, log_pi, pi, mu, diag, off, &exp_ld,
                         &ld_mask);
    for (size_t i = 0u; i < diag.size(); ++i) {
      CHECK(std::isnan(diag[i]));
      CHECK(std::isnan(exp_ld[i]));
      CHECK(ld_mask[i] == 0u);
    }
    const double th_ok = 0.0;
    double lp_nan = 0.0;
    mdn_n.log_prob(&th_ok, x_nan, 1, &lp_nan);
    CHECK(std::isnan(lp_nan));
  }

  // 3) DlGraph NaN propagation (act("relu") / maxpool2d_2x2) & validation
  {
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    // 3a) relu(NaN) backward propagates NaN to parameter gradient
    DlGraph gr;
    DlTensor w_nan = gr.param("w", {1}, {nan_f});
    gr.seal();
    DlTensor r = gr.act(w_nan, "relu");
    gr.backward(r);
    gr.log_loss(r);
    DlTape tpr = gr.build({}, 1u, w_nan.grad(), true);
    const DlCpuResult res_r = run_dl_tape_cpu(tpr);
    CHECK(std::isnan(res_r.out[0]));
    CHECK(std::isnan(res_r.arena[w_nan.grad().off()]));

    // 3b) maxpool2d_2x2(NaN in 2x2 window) propagates NaN in forward & routes argmax gradient to NaN index
    DlGraph gp;
    DlTensor img = gp.param("img", {1, 1, 2, 2}, {1.0f, nan_f, 2.0f, 3.0f});
    gp.seal();
    DlTensor pool = gp.maxpool2d_2x2(img);
    gp.backward(pool);
    gp.log_loss(pool);
    DlTape tpp = gp.build({}, 1u, std::nullopt, false);
    const DlCpuResult res_p = run_dl_tape_cpu(tpp);
    CHECK(std::isnan(res_p.out[0]));
    CHECK_NEAR(res_p.arena[img.grad().off() + 1u], 1.0f, 1e-6);
    CHECK_NEAR(res_p.arena[img.grad().off() + 3u], 0.0f, 1e-6);

    // 3c) DlGraph layernorm/xent/build validation
    DlGraph gv;
    gv.seal();
    DlTensor x = gv.tensor({2, 3}, "x");
    DlTensor bad_g = gv.tensor({2}, "bad_g");
    DlTensor ok_b = gv.tensor({3}, "ok_b");
    CHECK_THROWS(gv.layernorm(x, bad_g, ok_b), std::invalid_argument);
    CHECK_THROWS(gv.layernorm(x, ok_b, bad_g), std::invalid_argument);
    DlTensor bad_lbl = gv.tensor({4}, "bad_lbl");
    CHECK_THROWS(gv.xent(x, bad_lbl), std::invalid_argument);
    DlGraph gb;
    gb.seal();
    DlTensor d = gb.data("d", {2});
    (void)d;
    CHECK_THROWS(gb.build({}, 1u), std::invalid_argument);
  }

  // 4) hpd_coverage_parallel rejects invalid levels and eval_hpd_row handles -inf/equal endpoints cleanly
  {
    MdnEstimator<float> mdn1(1, 1, 1, {4});
    mdn1.init_weights(77u);
    std::vector<uint8_t> tvbn;
    tvbn.push_back('T');
    tvbn.push_back('V');
    tvbn.push_back('B');
    tvbn.push_back('N');
    serde_detail::append_u32(tvbn, 1u);
    ProductPrior pr;
    pr.dims = {PriorSpec1D::normal(0.0, 1.0, "p", ParamTransformKind::Identity)};
    pr.serialize_into(tvbn);
    Standardizer sc;
    sc.param_dim = 1;
    sc.feature_dim = 1;
    sc.theta_mean = {0.0};
    sc.theta_std = {1.0};
    sc.x_mean = {0.0};
    sc.x_std = {1.0};
    sc.serialize_into(tvbn);
    const auto mb = mdn1.to_bytes();
    serde_detail::append_u32(tvbn, 1u);
    serde_detail::append_i64(tvbn, 16);
    serde_detail::append_u64(tvbn, static_cast<uint64_t>(mb.size()));
    tvbn.insert(tvbn.end(), mb.begin(), mb.end());
    const auto post = NpePosterior::from_bytes(tvbn.data(), tvbn.size());

    const double th_true = 0.0, x0 = 0.0;
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double inf_v = std::numeric_limits<double>::infinity();
    for (double bad_lvl : {0.0, 1.0, -0.1, 1.2, nan_v, inf_v, -inf_v}) {
      CHECK_THROWS(hpd_coverage_parallel(post, &th_true, &x0, 1, &bad_lvl, 1,
                                         8, 1u),
                   std::invalid_argument);
    }

    const double lvls[2] = {0.5, 0.9};
    std::vector<double> lp_neginf{-inf_v, -inf_v, -inf_v, 1.0};
    uint8_t inside[2]{};
    infer_detail::eval_hpd_row(lp_neginf, -inf_v, lvls, 2, inside);
    CHECK(inside[0] == 1u && inside[1] == 1u);

    std::vector<double> lp_single{-5.0};
    infer_detail::eval_hpd_row(lp_single, -5.0, lvls, 2, inside);
    CHECK(inside[0] == 1u && inside[1] == 1u);
    infer_detail::eval_hpd_row(lp_single, -6.0, lvls, 2, inside);
    CHECK(inside[0] == 0u && inside[1] == 0u);
  }
}

TEST(group2_dl_graph_negative_dims) {
  using namespace tvb::ml::dl;
  auto make_bad_tensor = [](std::vector<int64_t> shape) {
    auto st = std::make_shared<DlTensor::State>();
    st->off = 0u;
    st->shape = std::move(shape);
    st->size = 0u;
    return DlTensor(std::move(st));
  };

  DlGraph g;
  DlTensor bad_2d = make_bad_tensor({-2, 4});
  DlTensor bad_obs = make_bad_tensor({-2, 2});
  DlTensor bad_3d = make_bad_tensor({-2, 4, 4});
  DlTensor bad_4d = make_bad_tensor({-1, 1, 4, 4});
  DlTensor bad_w4d = make_bad_tensor({1, 1, 3, 3});
  DlTensor bad_w2d = make_bad_tensor({4, 2});
  DlTensor bad_gaze = make_bad_tensor({-1, 2});

  CHECK_THROWS(g.hazard_nll(bad_2d, bad_obs), std::invalid_argument);
  CHECK_THROWS(g.expected_rt(bad_2d), std::invalid_argument);
  CHECK_THROWS(g.rl_lik(bad_2d, bad_obs), std::invalid_argument);
  CHECK_THROWS(g.transpose(bad_2d), std::invalid_argument);
  CHECK_THROWS(g.transpose(bad_4d), std::invalid_argument);
  CHECK_THROWS(g.linear(bad_2d, bad_w2d), std::invalid_argument);
  CHECK_THROWS(g.maxpool2d_2x2(bad_3d), std::invalid_argument);
  CHECK_THROWS(g.maxpool2d_2x2(bad_4d), std::invalid_argument);
  CHECK_THROWS(g.conv2d_3x3(bad_4d, bad_w4d), std::invalid_argument);
  CHECK_THROWS(g.fovea_polar(bad_4d, bad_gaze, 2u, 2u, 1.0f, 1.0f),
               std::invalid_argument);
}

}  // namespace

int main() {
  int passed = 0;
  for (const auto &tc : registry()) {
    const int before = g_failures;
    tc.fn();
    if (g_failures == before) {
      std::cout << "[PASS] " << tc.name << "\n";
      ++passed;
    } else {
      std::cerr << "[FAIL] " << tc.name << "\n";
    }
  }
  std::cout << passed << "/" << registry().size() << " tests passed";
  if (g_failures > 0) {
    std::cout << " (" << g_failures << " assertion failures)";
  }
  std::cout << "\n";
  return (g_failures == 0) ? 0 : 1;
}
