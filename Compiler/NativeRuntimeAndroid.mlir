  llvm.mlir.global internal constant @strict_linux("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00Android\00") : !llvm.array<24 x i8>
  llvm.mlir.global internal constant @strict_temp_template("\0E\00\00\00\00\00\00\00\0E\00\00\00\00\00\00\00./strictXXXXXX\00") : !llvm.array<31 x i8>
  llvm.mlir.global internal constant @strict_shell("\0E\00\00\00\00\00\00\00\0E\00\00\00\00\00\00\00/system/bin/sh\00") : !llvm.array<31 x i8>
  llvm.mlir.global internal constant @strict_online(97 : i32) : i32
  llvm.mlir.global internal constant @strict_physical_pages(98 : i32) : i32
  llvm.mlir.global internal constant @strict_page_size(39 : i32) : i32
  // no way yet to give up the rights of the running process (TestBudget.Confine), so no code of strangers is run here
  func.func private @strict_confined(%bytes: i64) -> i1 {
    %unable = arith.constant false
    return %unable : i1
  }
  llvm.func @signal(i32, !llvm.ptr) -> !llvm.ptr
  // a write to a caller that went away (its socket closed) fails instead of ending the process with SIGPIPE
  func.func private @strict_guard() {
    %brokenPipe = arith.constant 13 : i32
    %ignoreBits = arith.constant 1 : i64
    %ignore = llvm.inttoptr %ignoreBits : i64 to !llvm.ptr
    %previousPipe = llvm.call @signal(%brokenPipe, %ignore) : (i32, !llvm.ptr) -> !llvm.ptr
    %one = arith.constant 1 : i64
    %stackBytes = arith.constant 65536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %stack = func.call @strict_malloc(%stackBytes) : (i64) -> !llvm.ptr
    %alternate = llvm.alloca %one x !llvm.array<24 x i8> : (i64) -> !llvm.ptr
    llvm.store %stack, %alternate : !llvm.ptr, !llvm.ptr
    %stackFlags = llvm.getelementptr %alternate[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %noFlags = arith.constant 0 : i32
    llvm.store %noFlags, %stackFlags : i32, !llvm.ptr
    %stackSize = llvm.getelementptr %alternate[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %stackBytes, %stackSize : i64, !llvm.ptr
    %alternated = llvm.call @sigaltstack(%alternate, %null) : (!llvm.ptr, !llvm.ptr) -> i32
    %action = llvm.alloca %one x !llvm.array<32 x i8> : (i64) -> !llvm.ptr
    %actionBytes = arith.constant 32 : i64
    %cleared = llvm.call @memset(%action, %noFlags, %actionBytes) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %handler = llvm.mlir.addressof @strict_overflow_handler : !llvm.ptr
    %handlerSlot = llvm.getelementptr %action[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %handler, %handlerSlot : !llvm.ptr, !llvm.ptr
    %actionFlags = llvm.getelementptr %action[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %resetOnStackWithInfo = arith.constant -2013265916 : i32
    llvm.store %resetOnStackWithInfo, %actionFlags : i32, !llvm.ptr
    %segmentation = arith.constant 11 : i32
    %installed = llvm.call @sigaction(%segmentation, %action, %null) : (i32, !llvm.ptr, !llvm.ptr) -> i32
    return
  }
  func.func private @strict_temp_file() -> f64 {
    %size = arith.constant 15 : i64
    %templateLengths = llvm.mlir.addressof @strict_temp_template : !llvm.ptr
    %template = llvm.getelementptr %templateLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %name = func.call @strict_text_room(%size) : (i64) -> !llvm.ptr
    %copied = llvm.call @memcpy(%name, %template, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %descriptor = llvm.call @mkstemp(%name) : (!llvm.ptr) -> i32
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    %result = func.call @strict_text_sealed(%name) : (!llvm.ptr) -> f64
    return %result : f64
  }
  func.func private @strict_stack_lowest(%stack: !llvm.ptr) -> i64 {
    %lowest = func.call @strict_thread_stack_lowest(%stack) : (!llvm.ptr) -> i64
    return %lowest : i64
  }
  // the web runs kernels as WebGPU shaders (NativeRuntimeWeb.mlir), everywhere else the device code takes them
  func.func private @strict_gpu_shaded(%name: !llvm.ptr, %count: i64, %source: f64, %kind: i64, %values: !llvm.ptr, %valueCount: i64, %mask: i64, %format: i64) -> f64 {
    %none = arith.constant 0.0 : f64
    return %none : f64
  }
  // lists of class 255 live in WebGPU buffers (NativeRuntimeWeb.mlir), there are none here
  func.func private @strict_gpu_web_get(%holder: !llvm.ptr, %device: i64) -> !llvm.ptr {
    %none = llvm.mlir.zero : !llvm.ptr
    return %none : !llvm.ptr
  }
  func.func private @strict_gpu_web_give(%device: i64) {
    return
  }
  func.func private @strict_gpu_web_trim() {
    return
  }
  func.func private @strict_gpu_web_evict() {
    return
  }
  // 8 bit rows that only are in WebGPU buffers joined in a new one (NativeRuntimeWeb.mlir), 0 here
  func.func private @strict_gpu_web_gathered(%items: !llvm.ptr, %count: i64, %shape: !llvm.ptr) -> i64 {
    %none = arith.constant 0 : i64
    return %none : i64
  }
  // a WebGPU buffer of the words at data (NativeRuntimeWeb.mlir), 0 here
  func.func private @strict_gpu_web_uploaded(%data: !llvm.ptr, %words: i64, %halves: i64) -> i64 {
    %none = arith.constant 0 : i64
    return %none : i64
  }
  // whether kernels run as WebGPU shaders (NativeRuntimeWeb.mlir), never here
  func.func private @strict_gpu_webgpu() -> i1 {
    %no = arith.constant false
    return %no : i1
  }
  // two lists in WebGPU buffers joined there (NativeRuntimeWeb.mlir), 0.0 here
  // the next line the page hands in on the web (NativeRuntimeWeb.mlir), 0.0 here: Process.InputLine reads the standard input
  // rows only in a WebGPU buffer (strict_rows_web), never here
  func.func private @strict_web_rows_only(%rows: f64) -> i1 {
    %no = arith.constant false
    return %no : i1
  }
  // a file the page maps to a URL (Module.strictFiles), only on the web
  func.func private @strict_web_file_mapped(%name: !llvm.ptr) -> i1 {
    %no = arith.constant false
    return %no : i1
  }
  func.func private @strict_web_input_line() -> f64 {
    %none = arith.constant 0.0 : f64
    return %none : f64
  }
  func.func private @strict_gpu_web_joined(%left: f64, %right: f64) -> f64 {
    %none = arith.constant 0.0 : f64
    return %none : f64
  }
  func.func private @strict_gpu_library(%isAmd: i1) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.return %null : !llvm.ptr
  }
  // below API 29 every thread local is a call (emulated): a thread finds its GC lane by its thread pointer, one word
  // per slot holds the pointer shifted above 16 bits and the lane below; a slot of another thread falls back to them
  llvm.mlir.global internal @strict_thread_lanes(dense<0> : tensor<1024xi64>) : !llvm.array<1024 x i64>
  llvm.mlir.global internal @strict_inside_rows(dense<0> : tensor<512xi64>) : !llvm.array<512 x i64>
  func.func private @strict_gc_lane_index() -> i64 attributes {llvm.passthrough = ["alwaysinline"]} {
    %pointer = llvm.inline_asm "mrs $0, TPIDR_EL0", "=r" : () -> i64
    %golden = arith.constant -7046029254386353131 : i64
    %mixed = arith.muli %pointer, %golden : i64
    %indexShift = arith.constant 54 : i64
    %index = arith.shrui %mixed, %indexShift : i64
    %table = llvm.mlir.addressof @strict_thread_lanes : !llvm.ptr
    %slot = llvm.getelementptr %table[0, %index] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<1024 x i64>
    %word = llvm.load %slot atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %laneBits = arith.constant 16 : i64
    %key = arith.shli %pointer, %laneBits : i64
    %difference = arith.xori %word, %key : i64
    %laneLimit = arith.constant 65536 : i64
    %isMine = arith.cmpi ult, %difference, %laneLimit : i64
    cf.cond_br %isMine, ^known, ^look
  ^known:
    return %difference : i64
  ^look:
    %taken = func.call @strict_gc_lane_claimed(%slot, %key) : (!llvm.ptr, i64) -> i64
    return %taken : i64
  }
  func.func private @strict_gc_lane_claimed(%slot: !llvm.ptr, %key: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %taken = func.call @strict_gc_lane_local() : () -> i64
    %free = arith.constant 0 : i64
    %entry = arith.ori %key, %taken : i64
    %claim = llvm.cmpxchg %slot, %free, %entry monotonic monotonic : !llvm.ptr, i64
    return %taken : i64
  }
  // the lane 0 that threads beyond 511 share keeps its thread local
  func.func private @strict_inside_slot() -> !llvm.ptr attributes {llvm.passthrough = ["alwaysinline"]} {
    %lane = func.call @strict_gc_lane_index() : () -> i64
    %zero = arith.constant 0 : i64
    %shared = arith.cmpi eq, %lane, %zero : i64
    cf.cond_br %shared, ^local, ^row
  ^local:
    %localSlot = func.call @strict_inside_local() : () -> !llvm.ptr
    return %localSlot : !llvm.ptr
  ^row:
    %rows = llvm.mlir.addressof @strict_inside_rows : !llvm.ptr
    %rowSlot = llvm.getelementptr %rows[0, %lane] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<512 x i64>
    return %rowSlot : !llvm.ptr
  }
  func.func private @strict_inside_local() -> !llvm.ptr attributes {llvm.passthrough = ["noinline"]} {
    %slot = llvm.mlir.addressof @strict_pool_inside : !llvm.ptr
    return %slot : !llvm.ptr
  }
