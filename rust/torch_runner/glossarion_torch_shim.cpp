// Glossarion Rust's TorchScript runner shim: a small C ABI over libtorch's TorchScript API
// (torch::jit::load / Module::forward), so the Rust engine can run TorchScript modules without a C++
// binding of its own.
//
// It is built in CI against the pinned libtorch archive of each platform (build-rust.yml, job
// torch-shim, dispatched with torch_assets), published once as a pinned release asset, downloaded at
// runtime next to the user's libtorch (torch_runner.rs, checked by size + SHA-256) and opened with
// libloading. The app never links it or libtorch. It links torch_cpu and c10 only; the CUDA build of
// libtorch exports the same C++ API from the same library names, and torch_deps.rs loads torch_cuda
// first so the CUDA kernels are registered when the user has the GPU build.
//
// Every function catches every exception: nothing may unwind into Rust. Errors are copied into the
// caller's buffer (UTF-8, NUL-terminated, truncated to its size).

#include <torch/script.h>
#include <torch/cuda.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#define GTS_API extern "C" __declspec(dllexport)
#else
#define GTS_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

// Bump when a signature below changes; torch_runner.rs refuses a shim with another version.
constexpr int kAbiVersion = 1;

struct GtsModule {
  torch::jit::Module module;
  c10::Device device;
  c10::ScalarType dtype;
  // ultralytics writes its export metadata (names, imgsz, stride, task) as the extra file config.txt.
  std::string config;
};

struct GtsOutputs {
  std::vector<at::Tensor> tensors;  // float32, contiguous, on the CPU
  std::vector<std::vector<int64_t>> shapes;
};

void set_error(char* err, size_t len, const std::string& msg) {
  if (err == nullptr || len == 0) return;
  const size_t n = std::min(len - 1, msg.size());
  std::memcpy(err, msg.data(), n);
  err[n] = '\0';
}

c10::ScalarType dtype_of(int code) {
  switch (code) {
    case 1:
      return at::kHalf;
    case 2:
      return at::kBFloat16;
    default:
      return at::kFloat;
  }
}

c10::Device device_of(int code) {
  if (code < 0) return c10::Device(c10::kCPU);
  return c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(code));
}

// Every tensor of a module result, depth first (a tensor, or tuples / lists of them).
void collect(const c10::IValue& v, std::vector<at::Tensor>& out) {
  if (v.isTensor()) {
    out.push_back(v.toTensor());
  } else if (v.isTuple()) {
    for (const auto& e : v.toTupleRef().elements()) collect(e, out);
  } else if (v.isList()) {
    for (const auto& e : v.toListRef()) collect(e, out);
  }
}

}  // namespace

#define GTS_CATCH(err, len, fail)                       \
  catch (const c10::Error& e) {                         \
    set_error(err, len, e.what_without_backtrace());    \
    return fail;                                        \
  }                                                     \
  catch (const std::exception& e) {                     \
    set_error(err, len, e.what());                      \
    return fail;                                        \
  }                                                     \
  catch (...) {                                         \
    set_error(err, len, "unknown libtorch error");      \
    return fail;                                        \
  }

GTS_API int gts_abi_version() { return kAbiVersion; }

// CUDA devices libtorch can use (0 with the CPU build, without a driver or without a GPU).
GTS_API int gts_cuda_device_count() {
  try {
    return torch::cuda::is_available() ? static_cast<int>(torch::cuda::device_count()) : 0;
  } catch (...) {
    return 0;
  }
}

GTS_API void gts_set_num_threads(int n) {
  try {
    if (n > 0) at::set_num_threads(n);
  } catch (...) {
  }
}

// Load a TorchScript module from its bytes onto `device` (-1 CPU, else the CUDA index) in `dtype`
// (0 float32, 1 float16, 2 bfloat16), in eval mode. Returns null and fills `err` on failure.
GTS_API void* gts_load(const uint8_t* data, size_t len, int device, int dtype, char* err, size_t errlen) {
  try {
    std::istringstream in(std::string(reinterpret_cast<const char*>(data), len), std::ios::in | std::ios::binary);
    const c10::Device dev = device_of(device);
    torch::jit::ExtraFilesMap extra{{"config.txt", ""}};
    torch::jit::Module m = torch::jit::load(in, dev, extra);
    m.eval();
    const c10::ScalarType st = dtype_of(dtype);
    m.to(dev, st);
    return new GtsModule{std::move(m), dev, st, extra["config.txt"]};
  }
  GTS_CATCH(err, errlen, nullptr)
}

// The module's config.txt extra file ("" when it has none). Valid until gts_free.
GTS_API const char* gts_module_config(void* module) {
  return module == nullptr ? "" : static_cast<GtsModule*>(module)->config.c_str();
}

GTS_API void gts_free(void* module) { delete static_cast<GtsModule*>(module); }

// Run forward() on `n` float32 inputs (each converted to the module's device and dtype). Returns the
// result's tensors as float32 CPU tensors (gts_output_*), or null and fills `err`.
GTS_API void* gts_forward(void* module, int n, const float* const* datas, const int64_t* const* shapes,
                          const int* ndims, char* err, size_t errlen) {
  try {
    if (module == nullptr) throw std::runtime_error("no module");
    auto* m = static_cast<GtsModule*>(module);
    c10::InferenceMode guard;
    std::vector<c10::IValue> inputs;
    inputs.reserve(static_cast<size_t>(std::max(n, 0)));
    for (int i = 0; i < n; ++i) {
      std::vector<int64_t> shape(shapes[i], shapes[i] + ndims[i]);
      at::Tensor t = at::from_blob(const_cast<float*>(datas[i]), shape, at::TensorOptions().dtype(at::kFloat));
      inputs.emplace_back(t.to(m->device, m->dtype, /*non_blocking=*/false, /*copy=*/true));
    }
    c10::IValue result = m->module.forward(inputs);
    std::vector<at::Tensor> tensors;
    collect(result, tensors);
    auto* out = new GtsOutputs();
    for (auto& t : tensors) {
      at::Tensor c = t.detach().to(at::kCPU, at::kFloat).contiguous();
      out->shapes.push_back(c.sizes().vec());
      out->tensors.push_back(std::move(c));
    }
    return out;
  }
  GTS_CATCH(err, errlen, nullptr)
}

GTS_API int gts_output_count(void* out) {
  return out == nullptr ? 0 : static_cast<int>(static_cast<GtsOutputs*>(out)->tensors.size());
}

GTS_API int gts_output_ndim(void* out, int i) {
  auto* o = static_cast<GtsOutputs*>(out);
  if (o == nullptr || i < 0 || static_cast<size_t>(i) >= o->shapes.size()) return -1;
  return static_cast<int>(o->shapes[static_cast<size_t>(i)].size());
}

GTS_API const int64_t* gts_output_shape(void* out, int i) {
  auto* o = static_cast<GtsOutputs*>(out);
  if (o == nullptr || i < 0 || static_cast<size_t>(i) >= o->shapes.size()) return nullptr;
  return o->shapes[static_cast<size_t>(i)].data();
}

GTS_API const float* gts_output_data(void* out, int i) {
  auto* o = static_cast<GtsOutputs*>(out);
  if (o == nullptr || i < 0 || static_cast<size_t>(i) >= o->tensors.size()) return nullptr;
  return o->tensors[static_cast<size_t>(i)].data_ptr<float>();
}

GTS_API void gts_output_free(void* out) { delete static_cast<GtsOutputs*>(out); }
