// --profile: CUPTI's activity API records every kernel's start and end on the device; a table
// of GPU time by kernel name (and the share of the wall the device was busy) for the warm fold.
// CUPTI is LOADED when --profile asks for it (dlopen), never linked: a fold needs no CUPTI, and a prebuilt binary
// (the wheel) must not depend on a library only the profiler reads.
// On AMD GPUs the same table comes from rocprofiler-sdk's kernel-dispatch tracing (ROCm's own profiler library, in the
// ROCm the binary runs with), loaded the same way.
#pragma once
#include <cxxabi.h>
#include <dlfcn.h>
#include <memory>
#include <string>

namespace prof {
inline std::map<std::string, std::pair<double, int>> byName;   // name -> (ns, calls)
inline uint64_t first = UINT64_MAX, last = 0; inline double busy = 0;
inline bool on = false;
inline std::string shortName(const char* mangled) {
  int status = 0;
  std::unique_ptr<char, void (*)(void*)> d(abi::__cxa_demangle(mangled, nullptr, nullptr, &status), std::free);
  std::string n = status == 0 ? d.get() : mangled;
  size_t p = n.find('(');            // drop the argument list; keep template arguments
  return p == std::string::npos ? n : n.substr(0, p);
}
inline void account(const char* name, uint64_t start, uint64_t end) {
  auto& e = byName[shortName(name)];
  e.first += (double)(end - start); e.second += 1;
  busy += (double)(end - start);
  first = std::min<uint64_t>(first, start); last = std::max<uint64_t>(last, end);
}
inline void report(int top) {
  std::vector<std::pair<std::string, std::pair<double, int>>> rows(byName.begin(), byName.end());
  std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
  double span = last > first ? (double)(last - first) : 1;
  printf("GPU kernel time %.1f ms over a %.1f ms span (%.0f%% busy):\n", busy / 1e6, span / 1e6, 100 * busy / span);
  for (int i = 0; i < (int)rows.size() && i < top; ++i)
    printf("  %8.2f ms %5.1f%% %7d  %s\n", rows[i].second.first / 1e6, 100 * rows[i].second.first / busy,
           rows[i].second.second, rows[i].first.substr(0, 90).c_str());
}
}  // namespace prof

#if defined(__HIP__)
#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <unistd.h>
#include <atomic>
#include <mutex>
#include <unordered_map>
// (the two record layouts read below, as rocprofiler-sdk 1.4 declares them in buffer_tracing.h and callback_tracing.h; those
// two headers bring in rocprofiler's tables of every HIP API's arguments, which do not compile under the per-thread default
// stream this binary is built with - HIP renames hipMemcpy to hipMemcpy_spt there, and the table has a member of each name)
typedef struct {
  uint64_t size; rocprofiler_buffer_tracing_kind_t kind; rocprofiler_kernel_dispatch_operation_t operation;
  rocprofiler_async_correlation_id_t correlation_id; rocprofiler_thread_id_t thread_id;
  rocprofiler_timestamp_t start_timestamp, end_timestamp; rocprofiler_kernel_dispatch_info_t dispatch_info;
} lfKernelDispatchRecord;
typedef struct {
  uint64_t size, kernel_id, code_object_id; const char* kernel_name; uint64_t kernel_object;
  uint32_t kernarg_segment_size, kernarg_segment_alignment, group_segment_size, private_segment_size, sgpr_count, arch_vgpr_count, accum_vgpr_count;
  int64_t kernel_code_entry_byte_offset; rocprofiler_address_t kernel_address;
} lfKernelSymbolRecord;
typedef void (*lfCallbackTracingCb)(rocprofiler_callback_tracing_record_t, rocprofiler_user_data_t*, void*);
namespace prof {
// rocprofiler-sdk, registered from inside the process (rocprofiler_force_configure, which also works after the HIP
// runtime is up): a context with the code-object service, which names every kernel as its code object loads, and the
// kernel-dispatch buffer, whose records carry the device start and end of each dispatch
inline rocprofiler_status_t (*createContext)(rocprofiler_context_id_t*) = nullptr;
inline rocprofiler_status_t (*createBuffer)(rocprofiler_context_id_t, size_t, size_t, rocprofiler_buffer_policy_t, rocprofiler_buffer_tracing_cb_t, void*, rocprofiler_buffer_id_t*) = nullptr;
inline rocprofiler_status_t (*configureBuffer)(rocprofiler_context_id_t, rocprofiler_buffer_tracing_kind_t, const rocprofiler_tracing_operation_t*, size_t, rocprofiler_buffer_id_t) = nullptr;
inline rocprofiler_status_t (*configureCallback)(rocprofiler_context_id_t, rocprofiler_callback_tracing_kind_t, const rocprofiler_tracing_operation_t*, size_t, lfCallbackTracingCb, void*) = nullptr;
inline rocprofiler_status_t (*startContext)(rocprofiler_context_id_t) = nullptr;
inline rocprofiler_status_t (*flushBuffer)(rocprofiler_buffer_id_t) = nullptr;
inline rocprofiler_status_t (*forceConfigure)(rocprofiler_configure_func_t) = nullptr;
inline rocprofiler_context_id_t context{};
inline rocprofiler_buffer_id_t buffer{};
inline std::mutex mu;                                   // (the services call back from rocprofiler's own threads)
inline std::unordered_map<uint64_t, std::string> kernelNames;
inline bool ready = false;
inline void codeObjectCb(rocprofiler_callback_tracing_record_t r, rocprofiler_user_data_t*, void*) {
  if (r.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT || r.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
      r.phase != ROCPROFILER_CALLBACK_PHASE_LOAD) return;
  auto* d = (const lfKernelSymbolRecord*)r.payload;
  std::string n = d->kernel_name;
  if (n.size() > 3 && n.compare(n.size() - 3, 3, ".kd") == 0) n.resize(n.size() - 3);
  std::lock_guard<std::mutex> g(mu); kernelNames[d->kernel_id] = n;
}
// rocprofiler-sdk writes a dispatch's record from a thread of its own some time after the kernel ends, so a flush right
// after cudaDeviceSynchronize delivers only the records written so far (a tenth of a cf-af2 fold's; the rest followed
// within half a second). Dispatches are counted as they are enqueued, and start/stop wait for that many records.
inline std::atomic<long> enqueued{0}, delivered{0};
inline void enqueueCb(rocprofiler_callback_tracing_record_t r, rocprofiler_user_data_t*, void*) {
  if (r.kind == ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH && r.operation == ROCPROFILER_KERNEL_DISPATCH_ENQUEUE &&
      r.phase == ROCPROFILER_CALLBACK_PHASE_EXIT) ++enqueued;
}
inline void dispatchCb(rocprofiler_context_id_t, rocprofiler_buffer_id_t, rocprofiler_record_header_t** headers, size_t n, void*, uint64_t) {
  std::lock_guard<std::mutex> g(mu);
  for (size_t i = 0; i < n; ++i) {
    if (headers[i]->category != ROCPROFILER_BUFFER_CATEGORY_TRACING || headers[i]->kind != ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH) continue;
    auto* k = (const lfKernelDispatchRecord*)headers[i]->payload;
    ++delivered;
    if (!on) continue;
    auto it = kernelNames.find(k->dispatch_info.kernel_id);
    account(it == kernelNames.end() ? "?" : it->second.c_str(), k->start_timestamp, k->end_timestamp);
  }
}
inline int toolInit(rocprofiler_client_finalize_t, void*) {
  static const rocprofiler_tracing_operation_t enqueue = ROCPROFILER_KERNEL_DISPATCH_ENQUEUE;
  if (createContext(&context) || configureCallback(context, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, nullptr, 0, codeObjectCb, nullptr) ||
      configureCallback(context, ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH, &enqueue, 1, enqueueCb, nullptr) ||
      createBuffer(context, 16 << 20, 8 << 20, ROCPROFILER_BUFFER_POLICY_LOSSLESS, dispatchCb, nullptr, &buffer) ||
      configureBuffer(context, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, buffer) || startContext(context)) return -1;
  ready = true;
  return 0;
}
inline rocprofiler_tool_configure_result_t* configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* id) {
  id->name = "cf-profile";
  static rocprofiler_tool_configure_result_t cfg{sizeof(cfg), toolInit, [](void*) {}, nullptr};
  return &cfg;
}
inline void init() {
  if (ready) return;
  void* lib = dlopen("librocprofiler-sdk.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) { fprintf(stderr, "--profile needs rocprofiler-sdk (librocprofiler-sdk.so.1, in ROCm's lib directory): %s\n", dlerror()); lfExit(1); }
  createContext = (decltype(createContext))dlsym(lib, "rocprofiler_create_context");
  createBuffer = (decltype(createBuffer))dlsym(lib, "rocprofiler_create_buffer");
  configureBuffer = (decltype(configureBuffer))dlsym(lib, "rocprofiler_configure_buffer_tracing_service");
  configureCallback = (decltype(configureCallback))dlsym(lib, "rocprofiler_configure_callback_tracing_service");
  startContext = (decltype(startContext))dlsym(lib, "rocprofiler_start_context");
  flushBuffer = (decltype(flushBuffer))dlsym(lib, "rocprofiler_flush_buffer");
  forceConfigure = (decltype(forceConfigure))dlsym(lib, "rocprofiler_force_configure");
  if (!createContext || !createBuffer || !configureBuffer || !configureCallback || !startContext || !flushBuffer || !forceConfigure) {
    fprintf(stderr, "--profile: this rocprofiler-sdk lacks the tracing API\n"); lfExit(1);
  }
  if (forceConfigure(configure) != ROCPROFILER_STATUS_SUCCESS || !ready) { fprintf(stderr, "--profile: rocprofiler-sdk refused to start its kernel tracing\n"); lfExit(1); }
}
inline void settle() {      // every kernel enqueued so far has ended and its record has been delivered
  CK(cudaDeviceSynchronize());
  for (int i = 0; i < 6000; ++i) {
    flushBuffer(buffer);
    if (delivered >= enqueued) return;
    usleep(5000);
  }
  fprintf(stderr, "--profile: %ld kernel dispatch records were not delivered in 30 s\n", (long)(enqueued - delivered));
}
inline void start() { settle(); std::lock_guard<std::mutex> g(mu); byName.clear(); busy = 0; first = UINT64_MAX; last = 0; on = true; }
inline void stop(int top = 25) {
  settle();
  std::lock_guard<std::mutex> g(mu);
  on = false;
  report(top);
}
}  // namespace prof
#else
#include <cupti.h>

namespace prof {
inline CUptiResult (*getNextRecord)(uint8_t*, size_t, CUpti_Activity**) = nullptr;
inline CUptiResult (*registerCallbacks)(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc) = nullptr;
inline CUptiResult (*enable)(CUpti_ActivityKind) = nullptr;
inline CUptiResult (*flushAll)(uint32_t) = nullptr;
inline void CUPTIAPI bufferRequested(uint8_t** buffer, size_t* size, size_t* maxRecords) {
  *size = 8 << 20; *buffer = (uint8_t*)aligned_alloc(8, *size); *maxRecords = 0;
}
inline void CUPTIAPI bufferCompleted(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t validSize) {
  CUpti_Activity* record = nullptr;
  while (getNextRecord(buffer, validSize, &record) == CUPTI_SUCCESS) {
    if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
      auto* k = (CUpti_ActivityKernel5*)record;
      if (!on) continue;
      account(k->name, k->start, k->end);
    }
  }
  free(buffer);
}
inline void init() {
  // the CUPTI of the toolkit this was compiled with (12 here, 13 on Colab): its activity records are read through that
  // toolkit's own struct layouts, which another major version need not keep
  const std::string name = "libcupti.so." + std::to_string(CUDART_VERSION / 1000);
  void* lib = dlopen(name.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!lib) lib = dlopen("libcupti.so", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) { fprintf(stderr, "--profile needs CUPTI (%s, the CUDA toolkit's extras/CUPTI/lib64): %s\n", name.c_str(), dlerror()); lfExit(1); }
  getNextRecord = (decltype(getNextRecord))dlsym(lib, "cuptiActivityGetNextRecord");
  registerCallbacks = (decltype(registerCallbacks))dlsym(lib, "cuptiActivityRegisterCallbacks");
  enable = (decltype(enable))dlsym(lib, "cuptiActivityEnable");
  flushAll = (decltype(flushAll))dlsym(lib, "cuptiActivityFlushAll");
  if (!getNextRecord || !registerCallbacks || !enable || !flushAll) { fprintf(stderr, "--profile: this CUPTI lacks the activity API\n"); lfExit(1); }
  registerCallbacks(bufferRequested, bufferCompleted);
  enable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}
inline void start() { flushAll(0); byName.clear(); busy = 0; first = UINT64_MAX; last = 0; on = true; }
inline void stop(int top = 25) {
  CK(cudaDeviceSynchronize());
  flushAll(0);
  on = false;
  report(top);
}
}  // namespace prof
#endif
