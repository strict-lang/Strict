  llvm.mlir.global internal constant @strict_heap_bytes(68719476736 : i64) : i64
  llvm.mlir.global internal constant @strict_macos("\05\00\00\00\00\00\00\00\05\00\00\00\00\00\00\00MacOS\00") : !llvm.array<22 x i8>
  llvm.mlir.global internal constant @strict_temp_template("\11\00\00\00\00\00\00\00\11\00\00\00\00\00\00\00/tmp/strictXXXXXX\00") : !llvm.array<34 x i8>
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
    cf.cond_br %isAmd, ^failed, ^open
  ^open:
    %pathLengths = llvm.mlir.addressof @strict_metal_n_library : !llvm.ptr
    %path = llvm.getelementptr %pathLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %now = arith.constant 2 : i32
    %library = llvm.call @dlopen(%path, %now) : (!llvm.ptr, i32) -> !llvm.ptr
    %missing = llvm.icmp "eq" %library, %null : !llvm.ptr
    cf.cond_br %missing, ^failed, ^runtime
  ^runtime:
    %libraryBits = llvm.ptrtoint %library : !llvm.ptr to i64
    %libraryIndex = arith.constant 14 : i64
    llvm.call @strict_metal_put(%libraryIndex, %libraryBits) : (i64, i64) -> ()
    %everywhere = arith.constant -2 : i64
    %default = llvm.inttoptr %everywhere : i64 to !llvm.ptr
    %sendLengths = llvm.mlir.addressof @strict_metal_n_send : !llvm.ptr
    %send = llvm.getelementptr %sendLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %registerLengths = llvm.mlir.addressof @strict_metal_n_register : !llvm.ptr
    %register = llvm.getelementptr %registerLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %classLengths = llvm.mlir.addressof @strict_metal_n_class : !llvm.ptr
    %class = llvm.getelementptr %classLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %pushLengths = llvm.mlir.addressof @strict_metal_n_push : !llvm.ptr
    %push = llvm.getelementptr %pushLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %popLengths = llvm.mlir.addressof @strict_metal_n_pop : !llvm.ptr
    %pop = llvm.getelementptr %popLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four = arith.constant 4 : i64
    %found = func.call @strict_metal_resolve(%default, %send, %zero) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %registered = func.call @strict_metal_resolve(%default, %register, %one) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %classes = func.call @strict_metal_resolve(%default, %class, %two) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %pushes = func.call @strict_metal_resolve(%default, %push, %three) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %pops = func.call @strict_metal_resolve(%default, %pop, %four) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %both = arith.andi %found, %registered : i1
    %withClasses = arith.andi %both, %classes : i1
    %withPush = arith.andi %withClasses, %pushes : i1
    %all = arith.andi %withPush, %pops : i1
    cf.cond_br %all, ^done, ^failed
  ^done:
    return %library : !llvm.ptr
  ^failed:
    return %null : !llvm.ptr
  }
  func.func private @strict_temp_file() -> f64 {
    %templateLengths = llvm.mlir.addressof @strict_temp_template : !llvm.ptr
    %template = llvm.getelementptr %templateLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %length = llvm.call @strlen(%template) : (!llvm.ptr) -> i64
    %one = arith.constant 1 : i64
    %size = arith.addi %length, %one : i64
    %name = func.call @strict_text_room(%size) : (i64) -> !llvm.ptr
    %copied = llvm.call @memcpy(%name, %template, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %descriptor = llvm.call @mkstemp(%name) : (!llvm.ptr) -> i32
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    %result = func.call @strict_text_sealed(%name) : (!llvm.ptr) -> f64
    return %result : f64
  }
  llvm.func @sandbox_init(!llvm.ptr, i64, !llvm.ptr) -> i32
  llvm.func @setrlimit(i32, !llvm.ptr) -> i32
  llvm.mlir.global internal constant @strict_confining("(version 1)(deny default (with no-log))(allow file-read* sysctl-read)(allow signal process-info* (target self))\00") : !llvm.array<112 x i8>
  // the process keeps reading files and its threads, the sandbox refuses all else for good and for all threads: writing,
  // making, moving and deleting files, sockets, programs and new processes, services of the system, looking into others.
  // The heap asks before it grows (strict_memory_limit), all other memory is limited by the system from the addresses in
  // use now on (RLIMIT_AS): the reserved heap is in there already, the stacks of new threads count in full
  func.func private @strict_confined(%bytes: i64) -> i1 {
    %success = arith.constant 0 : i32
    %none = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %reserved, %used = func.call @strict_memory_sizes() : () -> (i64, i64)
    %isKnown = arith.cmpi sgt, %used, %none : i64
    %most = arith.addi %reserved, %bytes : i64
    %limits = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    llvm.store %most, %limits : i64, !llvm.ptr
    %hardSlot = llvm.getelementptr %limits[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %most, %hardSlot : i64, !llvm.ptr
    %addresses = arith.constant 5 : i32
    %limited = llvm.call @setrlimit(%addresses, %limits) : (i32, !llvm.ptr) -> i32
    %isLimited = arith.cmpi eq, %limited, %success : i32
    %limit = arith.addi %used, %bytes : i64
    %limitSlot = llvm.mlir.addressof @strict_memory_limit : !llvm.ptr
    llvm.store %limit, %limitSlot : i64, !llvm.ptr
    %profile = llvm.mlir.addressof @strict_confining : !llvm.ptr
    %reason = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %refused = llvm.call @sandbox_init(%profile, %none, %reason) : (!llvm.ptr, i64, !llvm.ptr) -> i32
    %isClosed = arith.cmpi eq, %refused, %success : i32
    %isBound = arith.andi %isKnown, %isLimited : i1
    %isConfined = arith.andi %isBound, %isClosed : i1
    return %isConfined : i1
  }
