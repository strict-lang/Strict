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
  llvm.mlir.global internal @strict_cpu_avx2_cached(0 : i32) : i32
  llvm.mlir.global internal constant @strict_cpu_plain_env("STRICT_CPU_PLAIN\00") : !llvm.array<17 x i8>
  func.func private @strict_cpu_has_avx2_fma() -> i1 {
    %slot = llvm.mlir.addressof @strict_cpu_avx2_cached : !llvm.ptr
    %cached = llvm.load %slot atomic acquire {alignment = 4 : i64} : !llvm.ptr -> i32
    %z32 = arith.constant 0 : i32
    %one32 = arith.constant 1 : i32
    %two32 = arith.constant 2 : i32
    %known = arith.cmpi ne, %cached, %z32 : i32
    cf.cond_br %known, ^fast, ^detect
  ^fast:
    %fastOk = arith.cmpi eq, %cached, %two32 : i32
    return %fastOk : i1
  ^detect:
    %envName = llvm.mlir.addressof @strict_cpu_plain_env : !llvm.ptr
    %envVal = llvm.call @getenv(%envName) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %hasEnv = llvm.icmp "ne" %envVal, %null : !llvm.ptr
    cf.cond_br %hasEnv, ^checkEnv, ^cpuid0
  ^checkEnv:
    %ch = llvm.load %envVal : !llvm.ptr -> i8
    %c0 = arith.constant 0 : i8
    %c48 = arith.constant 48 : i8
    %notEmpty = arith.cmpi ne, %ch, %c0 : i8
    %notZero = arith.cmpi ne, %ch, %c48 : i8
    %forcedPlain = arith.andi %notEmpty, %notZero : i1
    cf.cond_br %forcedPlain, ^noAvx, ^cpuid0
  ^noAvx:
    llvm.store %one32, %slot atomic release {alignment = 4 : i64} : i32, !llvm.ptr
    %falseVal = arith.constant false
    return %falseVal : i1
  ^cpuid0:
    %c6 = arith.constant 6 : i32
    %c7 = arith.constant 7 : i32
    %c32 = arith.constant 32 : i32
    %leaf0 = llvm.inline_asm has_side_effects "cpuid", "={eax},={ebx},={ecx},={edx},{eax},{ecx}" %z32, %z32 : (i32, i32) -> !llvm.struct<(i32, i32, i32, i32)>
    %maxLeaf = llvm.extractvalue %leaf0[0] : !llvm.struct<(i32, i32, i32, i32)>
    %has7 = arith.cmpi uge, %maxLeaf, %c7 : i32
    cf.cond_br %has7, ^cpuid1, ^noAvx
  ^cpuid1:
    %leaf1 = llvm.inline_asm has_side_effects "cpuid", "={eax},={ebx},={ecx},={edx},{eax},{ecx}" %one32, %z32 : (i32, i32) -> !llvm.struct<(i32, i32, i32, i32)>
    %ecx1 = llvm.extractvalue %leaf1[2] : !llvm.struct<(i32, i32, i32, i32)>
    %mask1 = arith.constant 402657280 : i32
    %m1 = arith.andi %ecx1, %mask1 : i32
    %ok1 = arith.cmpi eq, %m1, %mask1 : i32
    cf.cond_br %ok1, ^xgetbv, ^noAvx
  ^xgetbv:
    %xcr = llvm.inline_asm has_side_effects "xgetbv", "={eax},={edx},{ecx}" %z32 : (i32) -> !llvm.struct<(i32, i32)>
    %xcr0 = llvm.extractvalue %xcr[0] : !llvm.struct<(i32, i32)>
    %mx = arith.andi %xcr0, %c6 : i32
    %okX = arith.cmpi eq, %mx, %c6 : i32
    cf.cond_br %okX, ^cpuid7, ^noAvx
  ^cpuid7:
    %leaf7 = llvm.inline_asm has_side_effects "cpuid", "={eax},={ebx},={ecx},={edx},{eax},{ecx}" %c7, %z32 : (i32, i32) -> !llvm.struct<(i32, i32, i32, i32)>
    %ebx7 = llvm.extractvalue %leaf7[1] : !llvm.struct<(i32, i32, i32, i32)>
    %m7 = arith.andi %ebx7, %c32 : i32
    %ok = arith.cmpi eq, %m7, %c32 : i32
    %state = arith.select %ok, %two32, %one32 : i32
    llvm.store %state, %slot atomic release {alignment = 4 : i64} : i32, !llvm.ptr
    return %ok : i1
  }
  func.func private @strict_gemm_6x16_fma(%kc: i64, %ac: !llvm.ptr, %bc: !llvm.ptr, %c: !llvm.ptr, %ldc: i64, %firstK: i1) attributes {llvm.passthrough = ["noinline", ["target-features", "+avx2,+fma"]]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c0_i32 = llvm.mlir.constant(0 : i32) : i32
    %zscalar = arith.constant 0.0 : f32
    %undef = llvm.mlir.undef : vector<8xf32>
    %zins = llvm.insertelement %zscalar, %undef[%c0_i32 : i32] : vector<8xf32>
    %zvec = llvm.shufflevector %zins, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %row0 = arith.constant 0 : i64
    %row1 = arith.addi %row0, %ldc : i64
    %row2 = arith.addi %row1, %ldc : i64
    %row3 = arith.addi %row2, %ldc : i64
    %row4 = arith.addi %row3, %ldc : i64
    %row5 = arith.addi %row4, %ldc : i64
    %cp00 = llvm.getelementptr %c[%row0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %r0p8 = arith.addi %row0, %c8 : i64
    %cp01 = llvm.getelementptr %c[%r0p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %cp10 = llvm.getelementptr %c[%row1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %r1p8 = arith.addi %row1, %c8 : i64
    %cp11 = llvm.getelementptr %c[%r1p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %cp20 = llvm.getelementptr %c[%row2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %r2p8 = arith.addi %row2, %c8 : i64
    %cp21 = llvm.getelementptr %c[%r2p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %cp30 = llvm.getelementptr %c[%row3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %r3p8 = arith.addi %row3, %c8 : i64
    %cp31 = llvm.getelementptr %c[%r3p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %cp40 = llvm.getelementptr %c[%row4] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %r4p8 = arith.addi %row4, %c8 : i64
    %cp41 = llvm.getelementptr %c[%r4p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %cp50 = llvm.getelementptr %c[%row5] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %r5p8 = arith.addi %row5, %c8 : i64
    %cp51 = llvm.getelementptr %c[%r5p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    cf.cond_br %firstK, ^kinit(%zvec, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>), ^loadc
  ^loadc:
    %lc00 = llvm.load %cp00 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc01 = llvm.load %cp01 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc10 = llvm.load %cp10 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc11 = llvm.load %cp11 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc20 = llvm.load %cp20 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc21 = llvm.load %cp21 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc30 = llvm.load %cp30 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc31 = llvm.load %cp31 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc40 = llvm.load %cp40 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc41 = llvm.load %cp41 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc50 = llvm.load %cp50 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %lc51 = llvm.load %cp51 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    cf.br ^kinit(%lc00, %lc01, %lc10, %lc11, %lc20, %lc21, %lc30, %lc31, %lc40, %lc41, %lc50, %lc51 : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>)
  ^kinit(%ic00: vector<8xf32>, %ic01: vector<8xf32>, %ic10: vector<8xf32>, %ic11: vector<8xf32>, %ic20: vector<8xf32>, %ic21: vector<8xf32>, %ic30: vector<8xf32>, %ic31: vector<8xf32>, %ic40: vector<8xf32>, %ic41: vector<8xf32>, %ic50: vector<8xf32>, %ic51: vector<8xf32>):
    %mask4 = arith.constant -4 : i64
    %klim4 = arith.andi %kc, %mask4 : i64
    cf.br ^kloop4(%c0, %ic00, %ic01, %ic10, %ic11, %ic20, %ic21, %ic30, %ic31, %ic40, %ic41, %ic50, %ic51 : i64, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>)
  ^kloop4(%k4: i64, %u00: vector<8xf32>, %u01: vector<8xf32>, %u10: vector<8xf32>, %u11: vector<8xf32>, %u20: vector<8xf32>, %u21: vector<8xf32>, %u30: vector<8xf32>, %u31: vector<8xf32>, %u40: vector<8xf32>, %u41: vector<8xf32>, %u50: vector<8xf32>, %u51: vector<8xf32>):
    %more4 = arith.cmpi slt, %k4, %klim4 : i64
    cf.cond_br %more4, ^kbody4, ^ktail(%k4, %u00, %u01, %u10, %u11, %u20, %u21, %u30, %u31, %u40, %u41, %u50, %u51 : i64, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>)
  ^kbody4:
    %boBase = arith.muli %k4, %c16 : i64
    %aoBase = arith.muli %k4, %c6 : i64
    %ub0 = arith.addi %boBase, %c0 : i64
    %ua0 = arith.addi %aoBase, %c0 : i64
    %ubp0_0 = llvm.getelementptr %bc[%ub0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ubv0_0 = llvm.load %ubp0_0 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %ub0p8 = arith.addi %ub0, %c8 : i64
    %ubp0_1 = llvm.getelementptr %bc[%ub0p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ubv0_1 = llvm.load %ubp0_1 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %uap0_0 = llvm.getelementptr %ac[%ua0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas0_0 = llvm.load %uap0_0 : !llvm.ptr -> f32
    %uai0_0 = llvm.insertelement %uas0_0, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav0_0 = llvm.shufflevector %uai0_0, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un0_00 = llvm.intr.fma(%uav0_0, %ubv0_0, %u00) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un0_01 = llvm.intr.fma(%uav0_0, %ubv0_1, %u01) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr0_1 = arith.constant 1 : i64
    %uao0_1 = arith.addi %ua0, %cr0_1 : i64
    %uap0_1 = llvm.getelementptr %ac[%uao0_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas0_1 = llvm.load %uap0_1 : !llvm.ptr -> f32
    %uai0_1 = llvm.insertelement %uas0_1, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav0_1 = llvm.shufflevector %uai0_1, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un0_10 = llvm.intr.fma(%uav0_1, %ubv0_0, %u10) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un0_11 = llvm.intr.fma(%uav0_1, %ubv0_1, %u11) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr0_2 = arith.constant 2 : i64
    %uao0_2 = arith.addi %ua0, %cr0_2 : i64
    %uap0_2 = llvm.getelementptr %ac[%uao0_2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas0_2 = llvm.load %uap0_2 : !llvm.ptr -> f32
    %uai0_2 = llvm.insertelement %uas0_2, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav0_2 = llvm.shufflevector %uai0_2, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un0_20 = llvm.intr.fma(%uav0_2, %ubv0_0, %u20) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un0_21 = llvm.intr.fma(%uav0_2, %ubv0_1, %u21) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr0_3 = arith.constant 3 : i64
    %uao0_3 = arith.addi %ua0, %cr0_3 : i64
    %uap0_3 = llvm.getelementptr %ac[%uao0_3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas0_3 = llvm.load %uap0_3 : !llvm.ptr -> f32
    %uai0_3 = llvm.insertelement %uas0_3, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav0_3 = llvm.shufflevector %uai0_3, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un0_30 = llvm.intr.fma(%uav0_3, %ubv0_0, %u30) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un0_31 = llvm.intr.fma(%uav0_3, %ubv0_1, %u31) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr0_4 = arith.constant 4 : i64
    %uao0_4 = arith.addi %ua0, %cr0_4 : i64
    %uap0_4 = llvm.getelementptr %ac[%uao0_4] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas0_4 = llvm.load %uap0_4 : !llvm.ptr -> f32
    %uai0_4 = llvm.insertelement %uas0_4, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav0_4 = llvm.shufflevector %uai0_4, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un0_40 = llvm.intr.fma(%uav0_4, %ubv0_0, %u40) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un0_41 = llvm.intr.fma(%uav0_4, %ubv0_1, %u41) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr0_5 = arith.constant 5 : i64
    %uao0_5 = arith.addi %ua0, %cr0_5 : i64
    %uap0_5 = llvm.getelementptr %ac[%uao0_5] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas0_5 = llvm.load %uap0_5 : !llvm.ptr -> f32
    %uai0_5 = llvm.insertelement %uas0_5, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav0_5 = llvm.shufflevector %uai0_5, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un0_50 = llvm.intr.fma(%uav0_5, %ubv0_0, %u50) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un0_51 = llvm.intr.fma(%uav0_5, %ubv0_1, %u51) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cbo1 = arith.constant 16 : i64
    %cao1 = arith.constant 6 : i64
    %ub1 = arith.addi %boBase, %cbo1 : i64
    %ua1 = arith.addi %aoBase, %cao1 : i64
    %ubp1_0 = llvm.getelementptr %bc[%ub1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ubv1_0 = llvm.load %ubp1_0 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %ub1p8 = arith.addi %ub1, %c8 : i64
    %ubp1_1 = llvm.getelementptr %bc[%ub1p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ubv1_1 = llvm.load %ubp1_1 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %uap1_0 = llvm.getelementptr %ac[%ua1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas1_0 = llvm.load %uap1_0 : !llvm.ptr -> f32
    %uai1_0 = llvm.insertelement %uas1_0, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav1_0 = llvm.shufflevector %uai1_0, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un1_00 = llvm.intr.fma(%uav1_0, %ubv1_0, %un0_00) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un1_01 = llvm.intr.fma(%uav1_0, %ubv1_1, %un0_01) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr1_1 = arith.constant 1 : i64
    %uao1_1 = arith.addi %ua1, %cr1_1 : i64
    %uap1_1 = llvm.getelementptr %ac[%uao1_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas1_1 = llvm.load %uap1_1 : !llvm.ptr -> f32
    %uai1_1 = llvm.insertelement %uas1_1, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav1_1 = llvm.shufflevector %uai1_1, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un1_10 = llvm.intr.fma(%uav1_1, %ubv1_0, %un0_10) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un1_11 = llvm.intr.fma(%uav1_1, %ubv1_1, %un0_11) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr1_2 = arith.constant 2 : i64
    %uao1_2 = arith.addi %ua1, %cr1_2 : i64
    %uap1_2 = llvm.getelementptr %ac[%uao1_2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas1_2 = llvm.load %uap1_2 : !llvm.ptr -> f32
    %uai1_2 = llvm.insertelement %uas1_2, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav1_2 = llvm.shufflevector %uai1_2, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un1_20 = llvm.intr.fma(%uav1_2, %ubv1_0, %un0_20) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un1_21 = llvm.intr.fma(%uav1_2, %ubv1_1, %un0_21) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr1_3 = arith.constant 3 : i64
    %uao1_3 = arith.addi %ua1, %cr1_3 : i64
    %uap1_3 = llvm.getelementptr %ac[%uao1_3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas1_3 = llvm.load %uap1_3 : !llvm.ptr -> f32
    %uai1_3 = llvm.insertelement %uas1_3, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav1_3 = llvm.shufflevector %uai1_3, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un1_30 = llvm.intr.fma(%uav1_3, %ubv1_0, %un0_30) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un1_31 = llvm.intr.fma(%uav1_3, %ubv1_1, %un0_31) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr1_4 = arith.constant 4 : i64
    %uao1_4 = arith.addi %ua1, %cr1_4 : i64
    %uap1_4 = llvm.getelementptr %ac[%uao1_4] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas1_4 = llvm.load %uap1_4 : !llvm.ptr -> f32
    %uai1_4 = llvm.insertelement %uas1_4, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav1_4 = llvm.shufflevector %uai1_4, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un1_40 = llvm.intr.fma(%uav1_4, %ubv1_0, %un0_40) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un1_41 = llvm.intr.fma(%uav1_4, %ubv1_1, %un0_41) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr1_5 = arith.constant 5 : i64
    %uao1_5 = arith.addi %ua1, %cr1_5 : i64
    %uap1_5 = llvm.getelementptr %ac[%uao1_5] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas1_5 = llvm.load %uap1_5 : !llvm.ptr -> f32
    %uai1_5 = llvm.insertelement %uas1_5, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav1_5 = llvm.shufflevector %uai1_5, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un1_50 = llvm.intr.fma(%uav1_5, %ubv1_0, %un0_50) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un1_51 = llvm.intr.fma(%uav1_5, %ubv1_1, %un0_51) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cbo2 = arith.constant 32 : i64
    %cao2 = arith.constant 12 : i64
    %ub2 = arith.addi %boBase, %cbo2 : i64
    %ua2 = arith.addi %aoBase, %cao2 : i64
    %ubp2_0 = llvm.getelementptr %bc[%ub2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ubv2_0 = llvm.load %ubp2_0 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %ub2p8 = arith.addi %ub2, %c8 : i64
    %ubp2_1 = llvm.getelementptr %bc[%ub2p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ubv2_1 = llvm.load %ubp2_1 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %uap2_0 = llvm.getelementptr %ac[%ua2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas2_0 = llvm.load %uap2_0 : !llvm.ptr -> f32
    %uai2_0 = llvm.insertelement %uas2_0, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav2_0 = llvm.shufflevector %uai2_0, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un2_00 = llvm.intr.fma(%uav2_0, %ubv2_0, %un1_00) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un2_01 = llvm.intr.fma(%uav2_0, %ubv2_1, %un1_01) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr2_1 = arith.constant 1 : i64
    %uao2_1 = arith.addi %ua2, %cr2_1 : i64
    %uap2_1 = llvm.getelementptr %ac[%uao2_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas2_1 = llvm.load %uap2_1 : !llvm.ptr -> f32
    %uai2_1 = llvm.insertelement %uas2_1, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav2_1 = llvm.shufflevector %uai2_1, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un2_10 = llvm.intr.fma(%uav2_1, %ubv2_0, %un1_10) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un2_11 = llvm.intr.fma(%uav2_1, %ubv2_1, %un1_11) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr2_2 = arith.constant 2 : i64
    %uao2_2 = arith.addi %ua2, %cr2_2 : i64
    %uap2_2 = llvm.getelementptr %ac[%uao2_2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas2_2 = llvm.load %uap2_2 : !llvm.ptr -> f32
    %uai2_2 = llvm.insertelement %uas2_2, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav2_2 = llvm.shufflevector %uai2_2, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un2_20 = llvm.intr.fma(%uav2_2, %ubv2_0, %un1_20) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un2_21 = llvm.intr.fma(%uav2_2, %ubv2_1, %un1_21) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr2_3 = arith.constant 3 : i64
    %uao2_3 = arith.addi %ua2, %cr2_3 : i64
    %uap2_3 = llvm.getelementptr %ac[%uao2_3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas2_3 = llvm.load %uap2_3 : !llvm.ptr -> f32
    %uai2_3 = llvm.insertelement %uas2_3, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav2_3 = llvm.shufflevector %uai2_3, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un2_30 = llvm.intr.fma(%uav2_3, %ubv2_0, %un1_30) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un2_31 = llvm.intr.fma(%uav2_3, %ubv2_1, %un1_31) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr2_4 = arith.constant 4 : i64
    %uao2_4 = arith.addi %ua2, %cr2_4 : i64
    %uap2_4 = llvm.getelementptr %ac[%uao2_4] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas2_4 = llvm.load %uap2_4 : !llvm.ptr -> f32
    %uai2_4 = llvm.insertelement %uas2_4, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav2_4 = llvm.shufflevector %uai2_4, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un2_40 = llvm.intr.fma(%uav2_4, %ubv2_0, %un1_40) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un2_41 = llvm.intr.fma(%uav2_4, %ubv2_1, %un1_41) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr2_5 = arith.constant 5 : i64
    %uao2_5 = arith.addi %ua2, %cr2_5 : i64
    %uap2_5 = llvm.getelementptr %ac[%uao2_5] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas2_5 = llvm.load %uap2_5 : !llvm.ptr -> f32
    %uai2_5 = llvm.insertelement %uas2_5, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav2_5 = llvm.shufflevector %uai2_5, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un2_50 = llvm.intr.fma(%uav2_5, %ubv2_0, %un1_50) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un2_51 = llvm.intr.fma(%uav2_5, %ubv2_1, %un1_51) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cbo3 = arith.constant 48 : i64
    %cao3 = arith.constant 18 : i64
    %ub3 = arith.addi %boBase, %cbo3 : i64
    %ua3 = arith.addi %aoBase, %cao3 : i64
    %ubp3_0 = llvm.getelementptr %bc[%ub3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ubv3_0 = llvm.load %ubp3_0 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %ub3p8 = arith.addi %ub3, %c8 : i64
    %ubp3_1 = llvm.getelementptr %bc[%ub3p8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ubv3_1 = llvm.load %ubp3_1 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %uap3_0 = llvm.getelementptr %ac[%ua3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas3_0 = llvm.load %uap3_0 : !llvm.ptr -> f32
    %uai3_0 = llvm.insertelement %uas3_0, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav3_0 = llvm.shufflevector %uai3_0, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un3_00 = llvm.intr.fma(%uav3_0, %ubv3_0, %un2_00) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un3_01 = llvm.intr.fma(%uav3_0, %ubv3_1, %un2_01) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr3_1 = arith.constant 1 : i64
    %uao3_1 = arith.addi %ua3, %cr3_1 : i64
    %uap3_1 = llvm.getelementptr %ac[%uao3_1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas3_1 = llvm.load %uap3_1 : !llvm.ptr -> f32
    %uai3_1 = llvm.insertelement %uas3_1, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav3_1 = llvm.shufflevector %uai3_1, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un3_10 = llvm.intr.fma(%uav3_1, %ubv3_0, %un2_10) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un3_11 = llvm.intr.fma(%uav3_1, %ubv3_1, %un2_11) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr3_2 = arith.constant 2 : i64
    %uao3_2 = arith.addi %ua3, %cr3_2 : i64
    %uap3_2 = llvm.getelementptr %ac[%uao3_2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas3_2 = llvm.load %uap3_2 : !llvm.ptr -> f32
    %uai3_2 = llvm.insertelement %uas3_2, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav3_2 = llvm.shufflevector %uai3_2, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un3_20 = llvm.intr.fma(%uav3_2, %ubv3_0, %un2_20) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un3_21 = llvm.intr.fma(%uav3_2, %ubv3_1, %un2_21) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr3_3 = arith.constant 3 : i64
    %uao3_3 = arith.addi %ua3, %cr3_3 : i64
    %uap3_3 = llvm.getelementptr %ac[%uao3_3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas3_3 = llvm.load %uap3_3 : !llvm.ptr -> f32
    %uai3_3 = llvm.insertelement %uas3_3, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav3_3 = llvm.shufflevector %uai3_3, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un3_30 = llvm.intr.fma(%uav3_3, %ubv3_0, %un2_30) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un3_31 = llvm.intr.fma(%uav3_3, %ubv3_1, %un2_31) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr3_4 = arith.constant 4 : i64
    %uao3_4 = arith.addi %ua3, %cr3_4 : i64
    %uap3_4 = llvm.getelementptr %ac[%uao3_4] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas3_4 = llvm.load %uap3_4 : !llvm.ptr -> f32
    %uai3_4 = llvm.insertelement %uas3_4, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav3_4 = llvm.shufflevector %uai3_4, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un3_40 = llvm.intr.fma(%uav3_4, %ubv3_0, %un2_40) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un3_41 = llvm.intr.fma(%uav3_4, %ubv3_1, %un2_41) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr3_5 = arith.constant 5 : i64
    %uao3_5 = arith.addi %ua3, %cr3_5 : i64
    %uap3_5 = llvm.getelementptr %ac[%uao3_5] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %uas3_5 = llvm.load %uap3_5 : !llvm.ptr -> f32
    %uai3_5 = llvm.insertelement %uas3_5, %undef[%c0_i32 : i32] : vector<8xf32>
    %uav3_5 = llvm.shufflevector %uai3_5, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %un3_50 = llvm.intr.fma(%uav3_5, %ubv3_0, %un2_50) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %un3_51 = llvm.intr.fma(%uav3_5, %ubv3_1, %un2_51) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %k4next = arith.addi %k4, %c4 : i64
    cf.br ^kloop4(%k4next, %un3_00, %un3_01, %un3_10, %un3_11, %un3_20, %un3_21, %un3_30, %un3_31, %un3_40, %un3_41, %un3_50, %un3_51 : i64, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>)
  ^ktail(%k: i64, %acc00: vector<8xf32>, %acc01: vector<8xf32>, %acc10: vector<8xf32>, %acc11: vector<8xf32>, %acc20: vector<8xf32>, %acc21: vector<8xf32>, %acc30: vector<8xf32>, %acc31: vector<8xf32>, %acc40: vector<8xf32>, %acc41: vector<8xf32>, %acc50: vector<8xf32>, %acc51: vector<8xf32>):
    %more = arith.cmpi slt, %k, %kc : i64
    cf.cond_br %more, ^kbody, ^store
  ^kbody:
    %bo = arith.muli %k, %c16 : i64
    %bp0 = llvm.getelementptr %bc[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %b0 = llvm.load %bp0 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %bo1 = arith.addi %bo, %c8 : i64
    %bp1 = llvm.getelementptr %bc[%bo1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %b1 = llvm.load %bp1 {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
    %ao = arith.muli %k, %c6 : i64
    %ap0 = llvm.getelementptr %ac[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %as0 = llvm.load %ap0 : !llvm.ptr -> f32
    %ai0 = llvm.insertelement %as0, %undef[%c0_i32 : i32] : vector<8xf32>
    %av0 = llvm.shufflevector %ai0, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %nacc00 = llvm.intr.fma(%av0, %b0, %acc00) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %nacc01 = llvm.intr.fma(%av0, %b1, %acc01) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr1 = arith.constant 1 : i64
    %ao1 = arith.addi %ao, %cr1 : i64
    %ap1 = llvm.getelementptr %ac[%ao1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %as1 = llvm.load %ap1 : !llvm.ptr -> f32
    %ai1 = llvm.insertelement %as1, %undef[%c0_i32 : i32] : vector<8xf32>
    %av1 = llvm.shufflevector %ai1, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %nacc10 = llvm.intr.fma(%av1, %b0, %acc10) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %nacc11 = llvm.intr.fma(%av1, %b1, %acc11) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr2 = arith.constant 2 : i64
    %ao2 = arith.addi %ao, %cr2 : i64
    %ap2 = llvm.getelementptr %ac[%ao2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %as2 = llvm.load %ap2 : !llvm.ptr -> f32
    %ai2 = llvm.insertelement %as2, %undef[%c0_i32 : i32] : vector<8xf32>
    %av2 = llvm.shufflevector %ai2, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %nacc20 = llvm.intr.fma(%av2, %b0, %acc20) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %nacc21 = llvm.intr.fma(%av2, %b1, %acc21) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr3 = arith.constant 3 : i64
    %ao3 = arith.addi %ao, %cr3 : i64
    %ap3 = llvm.getelementptr %ac[%ao3] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %as3 = llvm.load %ap3 : !llvm.ptr -> f32
    %ai3 = llvm.insertelement %as3, %undef[%c0_i32 : i32] : vector<8xf32>
    %av3 = llvm.shufflevector %ai3, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %nacc30 = llvm.intr.fma(%av3, %b0, %acc30) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %nacc31 = llvm.intr.fma(%av3, %b1, %acc31) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr4 = arith.constant 4 : i64
    %ao4 = arith.addi %ao, %cr4 : i64
    %ap4 = llvm.getelementptr %ac[%ao4] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %as4 = llvm.load %ap4 : !llvm.ptr -> f32
    %ai4 = llvm.insertelement %as4, %undef[%c0_i32 : i32] : vector<8xf32>
    %av4 = llvm.shufflevector %ai4, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %nacc40 = llvm.intr.fma(%av4, %b0, %acc40) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %nacc41 = llvm.intr.fma(%av4, %b1, %acc41) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %cr5 = arith.constant 5 : i64
    %ao5 = arith.addi %ao, %cr5 : i64
    %ap5 = llvm.getelementptr %ac[%ao5] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %as5 = llvm.load %ap5 : !llvm.ptr -> f32
    %ai5 = llvm.insertelement %as5, %undef[%c0_i32 : i32] : vector<8xf32>
    %av5 = llvm.shufflevector %ai5, %undef [0, 0, 0, 0, 0, 0, 0, 0] : vector<8xf32>
    %nacc50 = llvm.intr.fma(%av5, %b0, %acc50) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %nacc51 = llvm.intr.fma(%av5, %b1, %acc51) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %knext = arith.addi %k, %c1 : i64
    cf.br ^ktail(%knext, %nacc00, %nacc01, %nacc10, %nacc11, %nacc20, %nacc21, %nacc30, %nacc31, %nacc40, %nacc41, %nacc50, %nacc51 : i64, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>)
  ^store:
    llvm.store %acc00, %cp00 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc01, %cp01 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc10, %cp10 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc11, %cp11 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc20, %cp20 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc21, %cp21 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc30, %cp30 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc31, %cp31 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc40, %cp40 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc41, %cp41 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc50, %cp50 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    llvm.store %acc51, %cp51 {alignment = 4 : i64} : vector<8xf32>, !llvm.ptr
    return
  }
  func.func private @strict_gemm_4x8_f64_avx2(%kc: i64, %ac: !llvm.ptr, %bc: !llvm.ptr, %c: !llvm.ptr, %ldc: i64, %firstK: i1) attributes {llvm.passthrough = ["noinline", ["target-features", "+avx2"]]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c0_i32 = llvm.mlir.constant(0 : i32) : i32
    %zscalar = arith.constant 0.0 : f64
    %undef = llvm.mlir.undef : vector<4xf64>
    %zins = llvm.insertelement %zscalar, %undef[%c0_i32 : i32] : vector<4xf64>
    %zvec = llvm.shufflevector %zins, %undef [0, 0, 0, 0] : vector<4xf64>
    %row0 = arith.constant 0 : i64
    %row1 = arith.addi %row0, %ldc : i64
    %row2 = arith.addi %row1, %ldc : i64
    %row3 = arith.addi %row2, %ldc : i64
    %cp00 = llvm.getelementptr %c[%row0] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %r0p4 = arith.addi %row0, %c4 : i64
    %cp01 = llvm.getelementptr %c[%r0p4] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %cp10 = llvm.getelementptr %c[%row1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %r1p4 = arith.addi %row1, %c4 : i64
    %cp11 = llvm.getelementptr %c[%r1p4] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %cp20 = llvm.getelementptr %c[%row2] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %r2p4 = arith.addi %row2, %c4 : i64
    %cp21 = llvm.getelementptr %c[%r2p4] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %cp30 = llvm.getelementptr %c[%row3] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %r3p4 = arith.addi %row3, %c4 : i64
    %cp31 = llvm.getelementptr %c[%r3p4] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    cf.cond_br %firstK, ^kloop(%c0, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec, %zvec : i64, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>), ^loadc
  ^loadc:
    %lc00 = llvm.load %cp00 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %lc01 = llvm.load %cp01 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %lc10 = llvm.load %cp10 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %lc11 = llvm.load %cp11 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %lc20 = llvm.load %cp20 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %lc21 = llvm.load %cp21 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %lc30 = llvm.load %cp30 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %lc31 = llvm.load %cp31 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    cf.br ^kloop(%c0, %lc00, %lc01, %lc10, %lc11, %lc20, %lc21, %lc30, %lc31 : i64, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>)
  ^kloop(%k: i64, %acc00: vector<4xf64>, %acc01: vector<4xf64>, %acc10: vector<4xf64>, %acc11: vector<4xf64>, %acc20: vector<4xf64>, %acc21: vector<4xf64>, %acc30: vector<4xf64>, %acc31: vector<4xf64>):
    %more = arith.cmpi slt, %k, %kc : i64
    cf.cond_br %more, ^kbody, ^store
  ^kbody:
    %bo = arith.muli %k, %c8 : i64
    %bp0 = llvm.getelementptr %bc[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %b0 = llvm.load %bp0 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %bo1 = arith.addi %bo, %c4 : i64
    %bp1 = llvm.getelementptr %bc[%bo1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %b1 = llvm.load %bp1 {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
    %ao = arith.muli %k, %c4 : i64
    %ap0 = llvm.getelementptr %ac[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %as0 = llvm.load %ap0 : !llvm.ptr -> f64
    %ai0 = llvm.insertelement %as0, %undef[%c0_i32 : i32] : vector<4xf64>
    %av0 = llvm.shufflevector %ai0, %undef [0, 0, 0, 0] : vector<4xf64>
    %p00 = arith.mulf %av0, %b0 : vector<4xf64>
    %nacc00 = arith.addf %acc00, %p00 : vector<4xf64>
    %p01 = arith.mulf %av0, %b1 : vector<4xf64>
    %nacc01 = arith.addf %acc01, %p01 : vector<4xf64>
    %cr1 = arith.constant 1 : i64
    %ao1 = arith.addi %ao, %cr1 : i64
    %ap1 = llvm.getelementptr %ac[%ao1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %as1 = llvm.load %ap1 : !llvm.ptr -> f64
    %ai1 = llvm.insertelement %as1, %undef[%c0_i32 : i32] : vector<4xf64>
    %av1 = llvm.shufflevector %ai1, %undef [0, 0, 0, 0] : vector<4xf64>
    %p10 = arith.mulf %av1, %b0 : vector<4xf64>
    %nacc10 = arith.addf %acc10, %p10 : vector<4xf64>
    %p11 = arith.mulf %av1, %b1 : vector<4xf64>
    %nacc11 = arith.addf %acc11, %p11 : vector<4xf64>
    %cr2 = arith.constant 2 : i64
    %ao2 = arith.addi %ao, %cr2 : i64
    %ap2 = llvm.getelementptr %ac[%ao2] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %as2 = llvm.load %ap2 : !llvm.ptr -> f64
    %ai2 = llvm.insertelement %as2, %undef[%c0_i32 : i32] : vector<4xf64>
    %av2 = llvm.shufflevector %ai2, %undef [0, 0, 0, 0] : vector<4xf64>
    %p20 = arith.mulf %av2, %b0 : vector<4xf64>
    %nacc20 = arith.addf %acc20, %p20 : vector<4xf64>
    %p21 = arith.mulf %av2, %b1 : vector<4xf64>
    %nacc21 = arith.addf %acc21, %p21 : vector<4xf64>
    %cr3 = arith.constant 3 : i64
    %ao3 = arith.addi %ao, %cr3 : i64
    %ap3 = llvm.getelementptr %ac[%ao3] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %as3 = llvm.load %ap3 : !llvm.ptr -> f64
    %ai3 = llvm.insertelement %as3, %undef[%c0_i32 : i32] : vector<4xf64>
    %av3 = llvm.shufflevector %ai3, %undef [0, 0, 0, 0] : vector<4xf64>
    %p30 = arith.mulf %av3, %b0 : vector<4xf64>
    %nacc30 = arith.addf %acc30, %p30 : vector<4xf64>
    %p31 = arith.mulf %av3, %b1 : vector<4xf64>
    %nacc31 = arith.addf %acc31, %p31 : vector<4xf64>
    %knext = arith.addi %k, %c1 : i64
    cf.br ^kloop(%knext, %nacc00, %nacc01, %nacc10, %nacc11, %nacc20, %nacc21, %nacc30, %nacc31 : i64, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>)
  ^store:
    llvm.store %acc00, %cp00 {alignment = 8 : i64} : vector<4xf64>, !llvm.ptr
    llvm.store %acc01, %cp01 {alignment = 8 : i64} : vector<4xf64>, !llvm.ptr
    llvm.store %acc10, %cp10 {alignment = 8 : i64} : vector<4xf64>, !llvm.ptr
    llvm.store %acc11, %cp11 {alignment = 8 : i64} : vector<4xf64>, !llvm.ptr
    llvm.store %acc20, %cp20 {alignment = 8 : i64} : vector<4xf64>, !llvm.ptr
    llvm.store %acc21, %cp21 {alignment = 8 : i64} : vector<4xf64>, !llvm.ptr
    llvm.store %acc30, %cp30 {alignment = 8 : i64} : vector<4xf64>, !llvm.ptr
    llvm.store %acc31, %cp31 {alignment = 8 : i64} : vector<4xf64>, !llvm.ptr
    return
  }
