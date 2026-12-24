  llvm.mlir.global internal constant @strict_linux("\05\00\00\00\00\00\00\00\05\00\00\00\00\00\00\00Linux\00") : !llvm.array<22 x i8>
  llvm.mlir.global internal constant @strict_temp_template("\11\00\00\00\00\00\00\00\11\00\00\00\00\00\00\00/tmp/strictXXXXXX\00") : !llvm.array<34 x i8>
  llvm.mlir.global internal constant @strict_shell("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00/bin/sh\00") : !llvm.array<24 x i8>
  llvm.mlir.global internal constant @strict_online(84 : i32) : i32
  llvm.mlir.global internal constant @strict_physical_pages(85 : i32) : i32
  llvm.mlir.global internal constant @strict_page_size(30 : i32) : i32
  llvm.func @strict_pause() attributes {passthrough = ["alwaysinline"]} {
    llvm.call_intrinsic "llvm.x86.sse2.pause"() : () -> ()
    llvm.return
  }
  func.func private @strict_registers_spilled() -> (i64, i64) {
    %none = arith.constant 0 : i64
    return %none, %none : i64, i64
  }
  llvm.func @gettid() -> i32
  // the main stack grows up to its limit (RLIMIT_STACK) below where it started, raised to 64 MB like on Windows and
  // macOS (8 MB is the usual default, the kernel keeps at least 128 MB free below the stack for growing)
  func.func private @strict_stack_lowest(%stack: !llvm.ptr) -> i64 {
    %process = llvm.call @getpid() : () -> i32
    %self = llvm.call @gettid() : () -> i32
    %isMain = arith.cmpi eq, %process, %self : i32
    cf.cond_br %isMain, ^main, ^worker
  ^worker:
    %workerLowest = func.call @strict_thread_stack_lowest(%stack) : (!llvm.ptr) -> i64
    return %workerLowest : i64
  ^main:
    %none = arith.constant 0 : i64
    %two = arith.constant 2 : i64
    %success = arith.constant 0 : i32
    %stackResource = arith.constant 3 : i32
    %most = arith.constant 67108864 : i64
    %limits = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    llvm.store %none, %limits : i64, !llvm.ptr
    %got = llvm.call @getrlimit(%stackResource, %limits) : (i32, !llvm.ptr) -> i32
    %current = llvm.load %limits : !llvm.ptr -> i64
    %hardSlot = llvm.getelementptr %limits[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %hard = llvm.load %hardSlot : !llvm.ptr -> i64
    %allowed = arith.minui %most, %hard : i64
    %wanted = arith.maxui %current, %allowed : i64
    llvm.store %wanted, %limits : i64, !llvm.ptr
    %set = llvm.call @setrlimit(%stackResource, %limits) : (i32, !llvm.ptr) -> i32
    %isRaised = arith.cmpi eq, %set, %success : i32
    %limit = arith.select %isRaised, %wanted, %current : i64
    %size = arith.minui %limit, %most : i64
    %top = llvm.ptrtoint %stack : !llvm.ptr to i64
    %lowest = arith.subi %top, %size : i64
    return %lowest : i64
  }
  // what a confined process may not ask the system for: writing, making, moving and deleting files, sockets, programs and
  // new processes (threads stay), looking into others. The words are a classic BPF program for x86-64 (code, jumps,
  // value): another architecture ends the process, the calls are refused, clone3 is unknown so that libc takes clone
  llvm.mlir.global internal constant @strict_confining(dense<[17179869216, -4611685751099228139, 32, 4611686018431189045, 266291707925, 365075890197, 1876904312853, 176097198101, 180392099861, 210456805397, 214751707157, 227636543509, 244816347157, 249111248917, 253406150677, 1382982483989, 326420463637, 352190201877, 356485103637, 360780005397, 369369874453, 373664776213, 377959677973, 386549547029, 395139416085, 571233009685, 1108103856149, 1112398757909, 1116693659669, 1129578496021, 1133873397781, 1138168299541, 1142463201301, 1151053070357, 1202592612373, 1357211369493, 433793335317, 1331441434645, 1335736336405, 1825362542613, 1378685878293, 1361505943573, 1168232349717, 1322851106837, 708670717973, 691490783253, 1301376073749, 1305670975509, 1868311691285, 240518365205, 1103806922773, 8590393365, 9223090561878065158, 68719476768, 281475094151237, 9223090561878065158, 137438953504, 6884832837701, 9223090561878065158, 103079215136, 6884832641093, 9223090561878065158, 1407379178520582, 1407538092310534, -9223372036854775802]> : tensor<65xi64>) {alignment = 8 : i64} : !llvm.array<65 x i64>
  llvm.func @syscall(i64, ...) -> i64
  llvm.mlir.global internal constant @strict_statm_data("%*s %*s %*s %*s %*s %ld\00") : !llvm.array<24 x i8>
  // the heap asks before it grows (strict_memory_limit), all other memory is limited by the system from what is reserved
  // now on: the reserved heap and the stacks of the threads count in full there
  func.func private @strict_confined(%bytes: i64) -> i1 {
    %success = arith.constant 0 : i32
    %two = arith.constant 2 : i64
    %limits = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    %formatPointer = llvm.mlir.addressof @strict_statm_data : !llvm.ptr
    %data = func.call @strict_statm_bytes(%formatPointer) : (!llvm.ptr) -> i64
    %most = arith.addi %data, %bytes : i64
    llvm.store %most, %limits : i64, !llvm.ptr
    %hardSlot = llvm.getelementptr %limits[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %most, %hardSlot : i64, !llvm.ptr
    %limitSlot = llvm.mlir.addressof @strict_memory_limit : !llvm.ptr
    llvm.store %bytes, %limitSlot : i64, !llvm.ptr
    %dataResource = arith.constant 2 : i32
    %limited = llvm.call @setrlimit(%dataResource, %limits) : (i32, !llvm.ptr) -> i32
    %isLimited = arith.cmpi eq, %limited, %success : i32
    %noNewPrivileges = arith.constant 38 : i32
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i64
    %bound = llvm.call @prctl(%noNewPrivileges, %one, %zero, %zero, %zero) : (i32, i64, i64, i64, i64) -> i32
    %isBound = arith.cmpi eq, %bound, %success : i32
    %program = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    %count = arith.constant 65 : i64
    llvm.store %count, %program : i64, !llvm.ptr
    %filter = llvm.mlir.addressof @strict_confining : !llvm.ptr
    %filterSlot = llvm.getelementptr %program[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %filter, %filterSlot : !llvm.ptr, !llvm.ptr
    %seccomp = arith.constant 317 : i64
    %allThreads = arith.constant 1 : i64
    %filtered = llvm.call @syscall(%seccomp, %one, %allThreads, %program) vararg(!llvm.func<i64 (i64, ...)>) : (i64, i64, i64, !llvm.ptr) -> i64
    %isFiltered = arith.cmpi eq, %filtered, %zero : i64
    %isStarted = arith.andi %isLimited, %isBound : i1
    %isConfined = arith.andi %isStarted, %isFiltered : i1
    return %isConfined : i1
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
    %action = llvm.alloca %one x !llvm.array<152 x i8> : (i64) -> !llvm.ptr
    %actionBytes = arith.constant 152 : i64
    %cleared = llvm.call @memset(%action, %noFlags, %actionBytes) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %handler = llvm.mlir.addressof @strict_overflow_handler : !llvm.ptr
    llvm.store %handler, %action : !llvm.ptr, !llvm.ptr
    %actionFlags = llvm.getelementptr %action[136] : (!llvm.ptr) -> !llvm.ptr, i8
    %resetOnStackWithInfo = arith.constant -2013265916 : i32
    llvm.store %resetOnStackWithInfo, %actionFlags : i32, !llvm.ptr
    %segmentation = arith.constant 11 : i32
    %installed = llvm.call @sigaction(%segmentation, %action, %null) : (i32, !llvm.ptr, !llvm.ptr) -> i32
    return
  }
  func.func private @strict_temp_file() -> f64 {
    %size = arith.constant 18 : i64
    %templateLengths = llvm.mlir.addressof @strict_temp_template : !llvm.ptr
    %template = llvm.getelementptr %templateLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %name = func.call @strict_text_room(%size) : (i64) -> !llvm.ptr
    %copied = llvm.call @memcpy(%name, %template, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %descriptor = llvm.call @mkstemp(%name) : (!llvm.ptr) -> i32
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    %result = func.call @strict_text_sealed(%name) : (!llvm.ptr) -> f64
    return %result : f64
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
    %nvidiaLengths = llvm.mlir.addressof @strict_gpu_driver : !llvm.ptr
    %nvidia = llvm.getelementptr %nvidiaLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %amdLengths = llvm.mlir.addressof @strict_gpu_amd_driver : !llvm.ptr
    %amd = llvm.getelementptr %amdLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %name = arith.select %isAmd, %amd, %nvidia : !llvm.ptr
    %now = arith.constant 2 : i32
    %library = llvm.call @dlopen(%name, %now) : (!llvm.ptr, i32) -> !llvm.ptr
    return %library : !llvm.ptr
  }
  func.func private @strict_gc_lane_index() -> i64 attributes {llvm.passthrough = ["alwaysinline"]} {
    %lane = func.call @strict_gc_lane_local() : () -> i64
    return %lane : i64
  }
  func.func private @strict_inside_slot() -> !llvm.ptr attributes {llvm.passthrough = ["alwaysinline"]} {
    %slot = llvm.mlir.addressof @strict_pool_inside : !llvm.ptr
    return %slot : !llvm.ptr
  }
