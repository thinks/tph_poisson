#include <algorithm>// std::all_of
#include <array>
#include <cinttypes>// PRIXPTR
#include <cmath>
#include <cstdint>// int32_t, etc
#include <cstdio>// std::printf
#include <cstdlib>// EXIT_SUCCESS
#include <cstring>// std::memcmp
#include <functional>// std::function
#include <future>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef TPH_POISSON_TEST_USE_F64
#include "tph_poisson_f64.h"
static_assert(std::is_same_v<tph_poisson_real, double>);
#else
#include "tph_poisson_f32.h"
static_assert(std::is_same_v<tph_poisson_real, float>);
#endif

#include "require.h"

using Real = TPH_POISSON_REAL_TYPE;

using unique_poisson_ptr =
  std::unique_ptr<tph_poisson_sampling, std::function<void(tph_poisson_sampling *)>>;
static auto make_unique_poisson() -> unique_poisson_ptr
{
  return unique_poisson_ptr(new tph_poisson_sampling{}, [](tph_poisson_sampling *s) {
    tph_poisson_destroy(s);
    delete s;
  });
}

// Brute-force (with some tricks) verification that the distance between each possible
// sample pair meets the Poisson requirement, i.e. is greater than some radius.
static void TestRadius()
{
  const auto valid_radius = [](const std::vector<Real> bounds_min,
                              const std::vector<Real> bounds_max,
                              tph_poisson_allocator *alloc) {
    if (bounds_min.size() != bounds_max.size()) { return false; }
    tph_poisson_args args = {};
    args.ndims = static_cast<int32_t>(bounds_min.size());
    args.bounds_min = bounds_min.data();
    args.bounds_max = bounds_max.data();
    args.radius = 2;
    args.seed = UINT64_C(1981);
    args.max_sample_attempts = UINT32_C(30);
    unique_poisson_ptr sampling = make_unique_poisson();
    if (tph_poisson_create(&args, alloc, sampling.get()) != TPH_POISSON_SUCCESS) { return false; }
    const tph_poisson_real *samples = tph_poisson_get_samples(sampling.get());
    if (samples == nullptr) { return false; }

    // Setup threading.
    // Avoid spawning more threads than there are samples (although very unlikely).
    const ptrdiff_t thread_count =
      std::thread::hardware_concurrency() > 0
        ? std::min(static_cast<ptrdiff_t>(std::thread::hardware_concurrency()), sampling->nsamples)
        : static_cast<ptrdiff_t>(1);

    // Launch threads.
    std::vector<std::future<bool>> futures;
    for (ptrdiff_t i = 0; i < thread_count; ++i) {
      futures.emplace_back(std::async(std::launch::async,
        [i,
          samples,
          thread_count,
          ndims = sampling->ndims,
          nsamples = sampling->nsamples,
          r = args.radius]() {
          // We know that distance is symmetrical, such that
          // dist(s[j], s[k]) == dist(s[k], s[j]). Therefore
          // we need only compute the upper half of the matrix (excluding the diagonal).
          //
          // Load balance threads such that "short" (small j) and "long" (large j)
          // columns are divided evenly among threads.
          const Real r_sqr = r * r;
          for (ptrdiff_t j = i; j < nsamples; j += thread_count) {
            const Real *sj = &samples[j * ndims];
            const ptrdiff_t k_max = j;
            for (ptrdiff_t k = 0; k < k_max; ++k) {
              const Real *sk = &samples[k * ndims];
              Real dist_sqr = 0;
              for (int32_t m = 0; m < ndims; ++m) { dist_sqr += (sj[m] - sk[m]) * (sj[m] - sk[m]); }
              if (!(dist_sqr > r_sqr)) { return false; }
            }
          }
          return true;
        }));
    }

    // Check results.
    for (auto &&f : futures) { f.wait(); }
    return std::all_of(
      std::begin(futures), std::end(futures), [](std::future<bool> &f) { return f.get(); });
  };

  constexpr tph_poisson_allocator *alloc = nullptr;
  REQUIRE(valid_radius(/*bounds_min=*/{ -100, -100 }, /*bounds_max=*/{ 100, 100 }, alloc));
  REQUIRE(valid_radius({ -20, -20, -20 }, { 20, 20, 20 }, alloc));
  REQUIRE(valid_radius({ -10, -10, -10, -10 }, { 10, 10, 10, 10 }, alloc));
}

// Verify that all samples are within the specified bounds.
static void TestBounds()
{
  const auto valid_bounds = [](const std::vector<Real> bounds_min,
                              const std::vector<Real> bounds_max,
                              tph_poisson_allocator *alloc) {
    if (bounds_min.size() != bounds_max.size()) { return false; }
    tph_poisson_args args = {};
    args.ndims = static_cast<int32_t>(bounds_min.size());
    args.bounds_min = bounds_min.data();
    args.bounds_max = bounds_max.data();
    args.radius = 2;
    args.seed = UINT64_C(1981);
    args.max_sample_attempts = UINT32_C(30);
    unique_poisson_ptr sampling = make_unique_poisson();
    if (tph_poisson_create(&args, alloc, sampling.get()) != TPH_POISSON_SUCCESS) { return false; }
    const tph_poisson_real *samples = tph_poisson_get_samples(sampling.get());
    if (samples == nullptr) { return false; }
    for (ptrdiff_t i = 0; i < sampling->nsamples; ++i) {
      const Real *p = &samples[i * sampling->ndims];
      for (int32_t j = 0; j < sampling->ndims; ++j) {
        const size_t jj = static_cast<size_t>(j);
        // clang-format off
        if ((static_cast<int>(p[jj] >= bounds_min[jj]) & 
             static_cast<int>(p[jj] <= bounds_max[jj])) == 0) {
          return false;
        }
        // clang-format on
      }
    }
    return true;
  };

  constexpr tph_poisson_allocator *alloc = nullptr;
  REQUIRE(valid_bounds(/*bounds_min=*/{ -100, -100 }, /*bounds_max=*/{ 100, 100 }, alloc));
  REQUIRE(valid_bounds({ -20, -20, -20 }, { 20, 20, 20 }, alloc));
  REQUIRE(valid_bounds({ -10, -10, -10, -10 }, { 10, 10, 10, 10 }, alloc));
}

// Verify that we get a denser sampling, i.e. more samples,
// when we increase the max sample attempts parameter (with
// all other parameters constant).
static void TestVaryingMaxSampleAttempts()
{
  constexpr int32_t ndims = INT32_C(2);
  constexpr std::array<Real, ndims> bounds_min{ -10, -10 };
  constexpr std::array<Real, ndims> bounds_max{ 10, 10 };
  constexpr tph_poisson_allocator *alloc = nullptr;

  tph_poisson_args args_10 = {};
  args_10.ndims = ndims;
  args_10.radius = static_cast<Real>(0.5);
  args_10.bounds_min = bounds_min.data();
  args_10.bounds_max = bounds_max.data();
  args_10.seed = UINT64_C(1981);
  args_10.max_sample_attempts = UINT32_C(10);
  tph_poisson_args args_40 = args_10;
  args_40.max_sample_attempts = UINT32_C(40);

  unique_poisson_ptr sampling_10 = make_unique_poisson();
  unique_poisson_ptr sampling_40 = make_unique_poisson();
  REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&args_10, alloc, sampling_10.get()));
  REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&args_40, alloc, sampling_40.get()));

  REQUIRE(sampling_10->nsamples < sampling_40->nsamples);
}

// Verify that different seeds give different sample distributions (with
// all other parameters constant).
static void TestVaryingSeed()
{
  constexpr int32_t ndims = INT32_C(2);
  constexpr std::array<Real, ndims> bounds_min{ -10, -10 };
  constexpr std::array<Real, ndims> bounds_max{ 10, 10 };
  constexpr tph_poisson_allocator *alloc = nullptr;

  tph_poisson_args args_1981 = {};
  args_1981.ndims = ndims;
  args_1981.radius = static_cast<Real>(0.5);
  args_1981.bounds_min = bounds_min.data();
  args_1981.bounds_max = bounds_max.data();
  args_1981.max_sample_attempts = UINT32_C(20);
  args_1981.seed = UINT64_C(1981);
  tph_poisson_args args_1337 = args_1981;
  args_1337.seed = UINT64_C(1337);

  unique_poisson_ptr sampling_1981 = make_unique_poisson();
  unique_poisson_ptr sampling_1337 = make_unique_poisson();
  REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&args_1981, alloc, sampling_1981.get()));
  REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&args_1337, alloc, sampling_1337.get()));

  const tph_poisson_real *samples_1981 = tph_poisson_get_samples(sampling_1981.get());
  const tph_poisson_real *samples_1337 = tph_poisson_get_samples(sampling_1337.get());
  REQUIRE(samples_1981 != nullptr);
  REQUIRE(samples_1337 != nullptr);

  // For each sample in the first point set compute the smallest
  // distance checking every sample in the second point set.
  // Then, if the smallest distance is larger than some threshold
  // we say that the sample from the first point set is distinct
  // from every sample in the second point set. Thus the two
  // distributions must be different.
  REQUIRE([&]() {
    for (ptrdiff_t i = 0; i < sampling_1981->nsamples; ++i) {
      const Real *p = &samples_1981[i * sampling_1981->ndims];
      Real min_sqr_dist = std::numeric_limits<Real>::max();
      for (ptrdiff_t j = 0; j < sampling_1337->nsamples; ++j) {
        const Real *q = &samples_1337[j * sampling_1337->ndims];
        Real sqr_dist = 0;
        for (int32_t k = 0; k < ndims; ++k) { sqr_dist += (p[k] - q[k]) * (p[k] - q[k]); }
        min_sqr_dist = std::min(min_sqr_dist, sqr_dist);
      }
      if (std::sqrt(min_sqr_dist) > static_cast<Real>(0.1)) { return true; }
    }
    return false;
  }());
}

static void TestInvalidArgs()
{
// Work-around for MSVC compiler not being able to handle constexpr
// capture in lambdas.
// constexpr int32_t ndims = 2;
#define NDIMS INT32_C(2)

  constexpr std::array<Real, NDIMS> bounds_min{ -10, -10 };
  constexpr std::array<Real, NDIMS> bounds_max{ 10, 10 };
  constexpr tph_poisson_allocator *alloc = nullptr;

  tph_poisson_args valid_args = {};
  valid_args.radius = 1;
  valid_args.ndims = NDIMS;
  valid_args.bounds_min = bounds_min.data();
  valid_args.bounds_max = bounds_max.data();
  valid_args.max_sample_attempts = UINT32_C(30);
  valid_args.seed = UINT64_C(333);
  // Verify valid arguments.
  unique_poisson_ptr sampling = make_unique_poisson();
  REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&valid_args, alloc, sampling.get()));
  REQUIRE(sampling->ndims == NDIMS);
  REQUIRE(sampling->nsamples > 0);
  REQUIRE(tph_poisson_get_samples(sampling.get()) != nullptr);
  // Reset sampling.
  sampling = make_unique_poisson();
  REQUIRE(sampling->ndims == 0);
  REQUIRE(sampling->nsamples == 0);

  const char *func = TPH_PRETTY_FUNCTION;

  // sampling == NULL
  [&] {
    tph_poisson_args args = valid_args;
    REQUIRE_F(
      TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, /*sampling=*/nullptr), func);
  }();

  // Incomplete (custom) allocator.
  [&] {
    tph_poisson_args args = valid_args;
    tph_poisson_allocator incomplete_alloc = {};
    REQUIRE_F(incomplete_alloc.malloc == nullptr, func);
    REQUIRE_F(incomplete_alloc.free == nullptr, func);
    REQUIRE_F(
      TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, &incomplete_alloc, sampling.get()),
      func);
  }();
  [&] {
    tph_poisson_args args = valid_args;
    tph_poisson_allocator incomplete_alloc = {};
    incomplete_alloc.malloc = dummy_malloc;
    REQUIRE_F(incomplete_alloc.free == nullptr, func);
    REQUIRE_F(
      TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, &incomplete_alloc, sampling.get()),
      func);
  }();
  [&] {
    tph_poisson_args args = valid_args;
    tph_poisson_allocator incomplete_alloc = {};
    incomplete_alloc.free = dummy_free;
    REQUIRE_F(incomplete_alloc.malloc == nullptr, func);
    REQUIRE_F(
      TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, &incomplete_alloc, sampling.get()),
      func);
  }();

  // args == NULL
  [&] {
    REQUIRE_F(
      TPH_POISSON_INVALID_ARGS == tph_poisson_create(/*args=*/nullptr, alloc, sampling.get()),
      func);
  }();

  // radius <= 0
  [&] {
    tph_poisson_args args = valid_args;
    args.radius = 0;
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    args.radius = -1;
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);
  }();

  // ndims <= 0
  [&] {
    tph_poisson_args args = valid_args;
    args.ndims = 0;
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    args.ndims = -1;
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);
  }();

  // max_sample_attempts == 0
  [&] {
    tph_poisson_args args = valid_args;
    args.max_sample_attempts = 0;
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);
  }();

  // bounds_min >= bounds_max
  [&] {
    tph_poisson_args args = valid_args;
    args.bounds_min = nullptr;
    args.bounds_max = nullptr;
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min0{ 10, 10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max0{ 10, 10 };
    args.bounds_min = invalid_bounds_min0.data();
    args.bounds_max = invalid_bounds_max0.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min1{ 10, -10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max1{ 10, 10 };
    args.bounds_min = invalid_bounds_min1.data();
    args.bounds_max = invalid_bounds_max1.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min2{ -10, 10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max2{ 10, 10 };
    args.bounds_min = invalid_bounds_min2.data();
    args.bounds_max = invalid_bounds_max2.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min3{ 10, 10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max3{ -10, -10 };
    args.bounds_min = invalid_bounds_min3.data();
    args.bounds_max = invalid_bounds_max3.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min4{ 10, -10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max4{ -10, 10 };
    args.bounds_min = invalid_bounds_min4.data();
    args.bounds_max = invalid_bounds_max4.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min5{ -10, 10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max5{ 10, -10 };
    args.bounds_min = invalid_bounds_min5.data();
    args.bounds_max = invalid_bounds_max5.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    // clang-format off
    constexpr std::array<Real, NDIMS> invalid_bounds_min6{ 
      -10, std::numeric_limits<Real>::quiet_NaN() };
    constexpr std::array<Real, NDIMS> invalid_bounds_max6{ 10, 10 };
    args.bounds_min = invalid_bounds_min6.data();
    args.bounds_max = invalid_bounds_max6.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min7{ 
      std::numeric_limits<Real>::quiet_NaN(), -10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max7{ 10, 10 };
    args.bounds_min = invalid_bounds_min7.data();
    args.bounds_max = invalid_bounds_max7.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min8{ -10, -10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max8{ 
      std::numeric_limits<Real>::quiet_NaN(), 10 };
    args.bounds_min = invalid_bounds_min8.data();
    args.bounds_max = invalid_bounds_max8.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);

    constexpr std::array<Real, NDIMS> invalid_bounds_min9{ -10, -10 };
    constexpr std::array<Real, NDIMS> invalid_bounds_max9{ 
      10, std::numeric_limits<Real>::quiet_NaN()};
    args.bounds_min = invalid_bounds_min9.data();
    args.bounds_max = invalid_bounds_max9.data();
    REQUIRE_F(TPH_POISSON_INVALID_ARGS == tph_poisson_create(&args, alloc, sampling.get()), func);
    // clang-format on
  }();

  // Verify that no output was written by failed attempts.
  REQUIRE(sampling->ndims == 0);
  REQUIRE(sampling->nsamples == 0);
  REQUIRE(tph_poisson_get_samples(sampling.get()) == nullptr);
#undef NDIMS
}

static void TestDestroy()
{
  // NOTE: Also verifies correct behaviour of tph_poisson_get_samples().

  constexpr int32_t ndims = 2;
  constexpr std::array<Real, ndims> bounds_min{ -10, -10 };
  constexpr std::array<Real, ndims> bounds_max{ 10, 10 };
  constexpr tph_poisson_allocator *alloc = nullptr;

  tph_poisson_args valid_args = {};
  valid_args.radius = 1;
  valid_args.ndims = ndims;
  valid_args.bounds_min = bounds_min.data();
  valid_args.bounds_max = bounds_max.data();
  valid_args.max_sample_attempts = UINT32_C(30);
  valid_args.seed = UINT64_C(333);

  // Zero-initialized sampling has no samples.
  tph_poisson_sampling sampling = {};
  constexpr uint8_t zeros[sizeof(tph_poisson_sampling)] = { 0 };
  REQUIRE(std::memcmp(&sampling, zeros, sizeof(tph_poisson_sampling)) == 0);
  REQUIRE(tph_poisson_get_samples(&sampling) == nullptr);

  // Successfully created sampling has samples.
  REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&valid_args, alloc, &sampling));
  REQUIRE(tph_poisson_get_samples(&sampling) != nullptr);

  // Destroyed sampling has no samples.
  tph_poisson_destroy(&sampling);
  REQUIRE(tph_poisson_get_samples(&sampling) == nullptr);

  // "No" sampling has no samples...
  REQUIRE(tph_poisson_get_samples(/*sampling=*/nullptr) == nullptr);

  // Double create without intermediate destroy.
  REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&valid_args, alloc, &sampling));
  REQUIRE(tph_poisson_get_samples(&sampling) != nullptr);
  REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&valid_args, alloc, &sampling));
  REQUIRE(tph_poisson_get_samples(&sampling) != nullptr);

  // Double destroy (no crash).
  tph_poisson_destroy(&sampling);
  REQUIRE(tph_poisson_get_samples(&sampling) == nullptr);
  tph_poisson_destroy(&sampling);
  REQUIRE(tph_poisson_get_samples(&sampling) == nullptr);
}

// Reference implementation matching the unoptimized linear-index grid search,
// used to verify sample-for-sample identity across 1D/2D/3D/4D, tiny bounds,
// and multiple seeds.
static std::vector<Real> ReferencePoissonCreate(const std::vector<Real> &bounds_min,
  const std::vector<Real> &bounds_max,
  const Real radius,
  const uint32_t max_sample_attempts,
  const uint64_t seed)
{
  const int32_t ndims = static_cast<int32_t>(bounds_min.size());
  const size_t udims = bounds_min.size();

  auto splitmix64 = [](uint64_t &state) -> uint64_t {
    uint64_t r = (state += UINT64_C(0x9E3779B97F4A7C15));
    r = (r ^ (r >> 30U)) * UINT64_C(0xBF58476D1CE4E5B9);
    r = (r ^ (r >> 27U)) * UINT64_C(0x94D049BB133111EB);
    return r ^ (r >> 31U);
  };

  uint64_t sm = seed;
  std::array<uint64_t, 4> prng = {
    splitmix64(sm), splitmix64(sm), splitmix64(sm), splitmix64(sm)
  };
  auto next_u64 = [&prng]() -> uint64_t {
    const uint64_t result = prng[0] + prng[3];
    const uint64_t t = prng[1] << 17U;
    prng[2] ^= prng[0];
    prng[3] ^= prng[1];
    prng[1] ^= prng[2];
    prng[0] ^= prng[3];
    prng[2] ^= t;
    prng[3] = (prng[3] << 45U) | (prng[3] >> 49U);
    return result;
  };
  auto to_double = [](const uint64_t x) -> double {
    return static_cast<double>(x >> 11U) * 0x1.0p-53;
  };

  const Real grid_dx =
    (static_cast<Real>(0.999) * radius) / TPH_POISSON_SQRT(static_cast<Real>(ndims));
  const Real grid_dx_rcp = static_cast<Real>(1) / grid_dx;
  const Real r_sqr = radius * radius;

  std::vector<ptrdiff_t> grid_size(udims, 0);
  std::vector<ptrdiff_t> grid_stride(udims, 1);
  ptrdiff_t grid_linear_size = 1;
  for (size_t i = 0; i < udims; ++i) {
    grid_size[i] = static_cast<ptrdiff_t>(
      TPH_POISSON_CEIL((bounds_max[i] - bounds_min[i]) * grid_dx_rcp));
    grid_linear_size *= grid_size[i];
    if (i > 0) { grid_stride[i] = grid_stride[i - 1] * grid_size[i - 1]; }
  }

  std::vector<uint32_t> grid_cells(static_cast<size_t>(grid_linear_size), UINT32_C(0xFFFFFFFF));
  std::vector<Real> samples;
  std::vector<ptrdiff_t> active_indices;

  auto add_sample = [&](const std::vector<Real> &s) {
    const ptrdiff_t idx = static_cast<ptrdiff_t>(samples.size() / udims);
    for (size_t i = 0; i < udims; ++i) { samples.push_back(s[i]); }
    active_indices.push_back(idx);
    ptrdiff_t k = 0;
    for (size_t i = 0; i < udims; ++i) {
      const ptrdiff_t xi =
        static_cast<ptrdiff_t>(TPH_POISSON_FLOOR((s[i] - bounds_min[i]) * grid_dx_rcp));
      k += xi * grid_stride[i];
    }
    grid_cells[static_cast<size_t>(k)] = static_cast<uint32_t>(idx);
  };

  std::vector<Real> candidate(udims, static_cast<Real>(0));
  for (size_t i = 0; i < udims; ++i) {
    Real v = bounds_min[i]
             + static_cast<Real>(to_double(next_u64())) * (bounds_max[i] - bounds_min[i]);
    if (v < bounds_min[i]) {
      v = bounds_min[i];
    } else if (bounds_max[i] < v) {
      v = bounds_max[i];
    }
    candidate[i] = v;
  }
  add_sample(candidate);

  std::vector<ptrdiff_t> min_idx(udims, 0);
  std::vector<ptrdiff_t> max_idx(udims, 0);
  std::vector<ptrdiff_t> grid_idx(udims, 0);

  while (!active_indices.empty()) {
    const size_t rand_idx = static_cast<size_t>(next_u64() % static_cast<uint64_t>(active_indices.size()));
    const ptrdiff_t active_sample_idx = active_indices[rand_idx];
    uint32_t attempt = 0;
    while (attempt < max_sample_attempts) {
      for (;;) {
        Real sqr_mag = 0;
        for (size_t i = 0; i < udims; ++i) {
          candidate[i] = static_cast<Real>(-2.0 + 4.0 * to_double(next_u64()));
          sqr_mag += candidate[i] * candidate[i];
        }
        if ((static_cast<Real>(1) < sqr_mag) && (sqr_mag <= static_cast<Real>(4))) {
          for (size_t i = 0; i < udims; ++i) {
            candidate[i] =
              samples[static_cast<size_t>(active_sample_idx) * udims + i] + radius * candidate[i];
          }
          break;
        }
      }

      bool inside = true;
      for (size_t i = 0; i < udims; ++i) {
        inside = inside && (candidate[i] >= bounds_min[i]) && (candidate[i] <= bounds_max[i]);
      }

      if (inside) {
        for (size_t i = 0; i < udims; ++i) {
          const Real si = candidate[i] - bounds_min[i];
          ptrdiff_t lo = static_cast<ptrdiff_t>(TPH_POISSON_FLOOR((si - radius) * grid_dx_rcp));
          ptrdiff_t hi = static_cast<ptrdiff_t>(TPH_POISSON_FLOOR((si + radius) * grid_dx_rcp));
          if (lo < 0) {
            lo = 0;
          } else if (lo >= grid_size[i]) {
            lo = grid_size[i] - 1;
          }
          if (hi < 0) {
            hi = 0;
          } else if (hi >= grid_size[i]) {
            hi = grid_size[i] - 1;
          }
          min_idx[i] = lo;
          max_idx[i] = hi;
        }

        grid_idx = min_idx;
        bool within = false;
        size_t dim = 0;
        do {
          ptrdiff_t k = grid_idx[0];
          for (size_t i = 1; i < udims; ++i) { k += grid_idx[i] * grid_stride[i]; }
          const uint32_t cell = grid_cells[static_cast<size_t>(k)];
          if (cell != UINT32_C(0xFFFFFFFF) && cell != static_cast<uint32_t>(active_sample_idx)) {
            const Real *cs = &samples[static_cast<size_t>(cell) * udims];
            Real d_sqr = (candidate[0] - cs[0]) * (candidate[0] - cs[0]);
            for (size_t i = 1; i < udims; ++i) {
              const Real di = candidate[i] - cs[i];
              d_sqr += di * di;
            }
            if (d_sqr < r_sqr) {
              within = true;
              break;
            }
          }
          for (dim = 0; dim < udims; ++dim) {
            ++grid_idx[dim];
            if (grid_idx[dim] <= max_idx[dim]) { break; }
            grid_idx[dim] = min_idx[dim];
          }
        } while (dim != udims);

        if (!within) {
          add_sample(candidate);
          break;
        }
      }
      ++attempt;
    }

    if (attempt == max_sample_attempts) {
      active_indices[rand_idx] = active_indices.back();
      active_indices.pop_back();
    }
  }

  return samples;
}

static void TestReferenceParity()
{
  const auto check_case = [](const std::vector<Real> &bounds_min,
                            const std::vector<Real> &bounds_max,
                            const Real radius,
                            const uint32_t max_sample_attempts,
                            const uint64_t seed) {
    tph_poisson_args args = {};
    args.bounds_min = bounds_min.data();
    args.bounds_max = bounds_max.data();
    args.radius = radius;
    args.ndims = static_cast<int32_t>(bounds_min.size());
    args.max_sample_attempts = max_sample_attempts;
    args.seed = seed;

    unique_poisson_ptr sampling = make_unique_poisson();
    REQUIRE(TPH_POISSON_SUCCESS == tph_poisson_create(&args, /*alloc=*/nullptr, sampling.get()));
    const Real *samples = tph_poisson_get_samples(sampling.get());
    REQUIRE(samples != nullptr);

    const std::vector<Real> ref =
      ReferencePoissonCreate(bounds_min, bounds_max, radius, max_sample_attempts, seed);
    const size_t total_coords = static_cast<size_t>(sampling->nsamples * sampling->ndims);
    REQUIRE(sampling->ndims == args.ndims);
    REQUIRE(total_coords == ref.size());
    REQUIRE(std::memcmp(samples, ref.data(), total_coords * sizeof(Real)) == 0);
  };

  // 1D grids (normal and tiny 4-cell bounds).
  check_case({ -10 }, { 10 }, static_cast<Real>(1.0), UINT32_C(30), UINT64_C(0));
  check_case({ -10 }, { 10 }, static_cast<Real>(1.0), UINT32_C(30), UINT64_C(1981));
  check_case({ 0 }, { static_cast<Real>(3.5) }, static_cast<Real>(1.0), UINT32_C(30), UINT64_C(7));

  // 2D grids: normal, asymmetric, tiny/single-cell-axis bounds, multiple seeds.
  for (const uint64_t seed : { UINT64_C(0), UINT64_C(42), UINT64_C(1337), UINT64_C(1981) }) {
    check_case({ -15, -15 }, { 15, 15 }, static_cast<Real>(1.5), UINT32_C(30), seed);
  }
  check_case({ -3, 10 }, { 25, 14 }, static_cast<Real>(1.25), UINT32_C(25), UINT64_C(7));
  check_case({ 0, 0 },
    { static_cast<Real>(1.0), static_cast<Real>(1.0) },
    static_cast<Real>(1.0),
    UINT32_C(30),
    UINT64_C(1));
  check_case({ 0, 0 },
    { static_cast<Real>(2.8), static_cast<Real>(0.4) },
    static_cast<Real>(1.0),
    UINT32_C(30),
    UINT64_C(5));
  check_case({ 0, 0 },
    { static_cast<Real>(0.4), static_cast<Real>(2.8) },
    static_cast<Real>(1.0),
    UINT32_C(30),
    UINT64_C(9));

  // 3D grids: normal, thin slab (single cell along axes), tiny 2x2x2, multiple seeds.
  for (const uint64_t seed : { UINT64_C(0), UINT64_C(42), UINT64_C(1981) }) {
    check_case({ -6, -6, -6 }, { 6, 6, 6 }, static_cast<Real>(1.5), UINT32_C(30), seed);
  }
  check_case({ 0, 0, 0 },
    { 8, 8, static_cast<Real>(0.3) },
    static_cast<Real>(1.0),
    UINT32_C(30),
    UINT64_C(17));
  check_case({ 0, 0, 0 },
    { static_cast<Real>(2.4), static_cast<Real>(0.3), static_cast<Real>(0.3) },
    static_cast<Real>(1.0),
    UINT32_C(30),
    UINT64_C(11));
  check_case({ 0, 0, 0 },
    { static_cast<Real>(0.8), static_cast<Real>(0.8), static_cast<Real>(0.8) },
    static_cast<Real>(1.0),
    UINT32_C(30),
    UINT64_C(13));

  // 4D grids: normal, thin axes (min == max on multiple dims), multiple seeds.
  for (const uint64_t seed : { UINT64_C(0), UINT64_C(1981) }) {
    check_case({ -3, -3, -3, -3 }, { 3, 3, 3, 3 }, static_cast<Real>(1.5), UINT32_C(30), seed);
  }
  check_case({ 0, 0, 0, 0 },
    { 3, static_cast<Real>(0.3), 3, static_cast<Real>(0.3) },
    static_cast<Real>(1.0),
    UINT32_C(30),
    UINT64_C(23));
  check_case({ 0, 0, 0, 0 },
    { static_cast<Real>(2.0),
      static_cast<Real>(0.3),
      static_cast<Real>(0.3),
      static_cast<Real>(0.3) },
    static_cast<Real>(1.0),
    UINT32_C(30),
    UINT64_C(29));
}

int main(int /*argc*/, char * /*argv*/[])
{
  std::printf("TestInvalidArgs...\n");
  TestInvalidArgs();

  std::printf("TestRadius...\n");
  TestRadius();

  std::printf("TestBounds...\n");
  TestBounds();

  std::printf("TestVaryingMaxSampleAttempts...\n");
  TestVaryingMaxSampleAttempts();

  std::printf("TestVaryingSeed...\n");
  TestVaryingSeed();

  std::printf("TestDestroy...\n");
  TestDestroy();

  std::printf("TestReferenceParity...\n");
  TestReferenceParity();

  return EXIT_SUCCESS;
}
