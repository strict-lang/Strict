  llvm.mlir.global internal constant @strict_heap_bytes(1073741824 : i64) : i64
  llvm.mlir.global internal constant @strict_macos("\03\00\00\00\00\00\00\00\03\00\00\00\00\00\00\00iOS\00") : !llvm.array<20 x i8>
  llvm.mlir.global internal constant @strict_temp_template("\0D\00\00\00\00\00\00\00\0D\00\00\00\00\00\00\00/strictXXXXXX\00") : !llvm.array<30 x i8>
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
  llvm.mlir.global internal constant @strict_temp_variable("\06\00\00\00\00\00\00\00\06\00\00\00\00\00\00\00TMPDIR\00") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @strict_temp_failed("\19\00\00\00\00\00\00\00\19\00\00\00\00\00\00\00TemporaryFileCreateFailed\00") : !llvm.array<42 x i8>
  func.func private @strict_temp_file() -> f64 {
    %variableLengths = llvm.mlir.addressof @strict_temp_variable : !llvm.ptr
    %variable = llvm.getelementptr %variableLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %directory = llvm.call @getenv(%variable) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %missing = llvm.icmp "eq" %directory, %null : !llvm.ptr
    cf.cond_br %missing, ^failed, ^create
  ^create:
    %folder = func.call @strict_text_from(%directory) : (!llvm.ptr) -> f64
    %templateLengths = llvm.mlir.addressof @strict_temp_template : !llvm.ptr
    %template = llvm.getelementptr %templateLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %ending = func.call @strict_bits(%template) : (!llvm.ptr) -> f64
    %path = func.call @strict_text_concat(%folder, %ending) : (f64, f64) -> f64
    %name = func.call @strict_text_ptr(%path) : (f64) -> !llvm.ptr
    %descriptor = llvm.call @mkstemp(%name) : (!llvm.ptr) -> i32
    %zero = arith.constant 0 : i32
    %invalid = arith.cmpi slt, %descriptor, %zero : i32
    cf.cond_br %invalid, ^failed, ^close
  ^close:
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    return %path : f64
  ^failed:
    %messageLengths = llvm.mlir.addressof @strict_temp_failed : !llvm.ptr
    %message = llvm.getelementptr %messageLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %error = func.call @strict_error_named(%message) : (!llvm.ptr) -> f64
    return %error : f64
  }
  // an app has no way to give up the rights of the running process (TestBudget.Confine), so no code of strangers is run here
  func.func private @strict_confined(%bytes: i64) -> i1 {
    %unable = arith.constant false
    return %unable : i1
  }
