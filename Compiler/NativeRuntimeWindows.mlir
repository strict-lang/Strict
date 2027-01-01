  // the heap the collector reserves (its page table and cards are an 8192th and a 512th of it), a pause while spinning
  llvm.mlir.global internal constant @strict_heap_bytes(68719476736 : i64) : i64
  llvm.func @strict_pause() attributes {passthrough = ["alwaysinline"]} {
    llvm.call_intrinsic "llvm.x86.sse2.pause"() : () -> ()
    llvm.return
  }
  llvm.func @SwitchToThread() -> i32
  // a thread that waited long gives its processor to a thread that is ready to run on it
  llvm.func @strict_yield() {
    %switched = llvm.call @SwitchToThread() : () -> i32
    llvm.return
  }
  llvm.func @qsort(!llvm.ptr, i64, i64, !llvm.ptr)
  // all values the collector has to see are on the stack (locals in wasm are not, see NativeRuntimeWeb.mlir)
  // the collector reads possible references 8 bytes at a time (wasm32 keeps pointers in 4 bytes)
  llvm.mlir.global internal constant @strict_word_bytes(8 : i64) : i64
  // a reclaim of objects without references after every MB allocated
  llvm.mlir.global internal constant @strict_reclaim_bytes(1048576 : i64) : i64
  llvm.func @strict_word(%at: i64) -> i64 attributes {passthrough = ["alwaysinline"]} {
    %pointer = llvm.inttoptr %at : i64 to !llvm.ptr
    %word = llvm.load %pointer : !llvm.ptr -> i64
    llvm.return %word : i64
  }
  func.func private @strict_registers_spilled() -> (i64, i64) {
    %none = arith.constant 0 : i64
    return %none, %none : i64, i64
  }
  func.func private @strict_stack_top(%stack: !llvm.ptr) -> i64 {
    %top = llvm.ptrtoint %stack : !llvm.ptr to i64
    return %top : i64
  }
  // snprintf with one or two numbers, its size is 32 bits in wasm32, newer Windows SDKs only have it inline in stdio.h
  // the GNU path drops this line: MinGW libucrt already defines snprintf, and ld.lld would seek liblegacy_stdio_definitions.a
  llvm.linker_options ["/DEFAULTLIB:legacy_stdio_definitions.lib"]
  llvm.func @strict_print_precise(%buffer: !llvm.ptr, %size: i64, %format: !llvm.ptr, %precision: i32, %number: f64) -> i32 {
    %written = llvm.call @snprintf(%buffer, %size, %format, %precision, %number) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, i32, f64) -> i32
    llvm.return %written : i32
  }
  llvm.func @strict_print_number(%buffer: !llvm.ptr, %size: i64, %format: !llvm.ptr, %number: f64) -> i32 {
    %written = llvm.call @snprintf(%buffer, %size, %format, %number) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, f64) -> i32
    llvm.return %written : i32
  }
  llvm.func @strict_print_integer(%buffer: !llvm.ptr, %size: i64, %format: !llvm.ptr, %number: i32) -> i32 {
    %written = llvm.call @snprintf(%buffer, %size, %format, %number) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    llvm.return %written : i32
  }
  llvm.func @VirtualAlloc(!llvm.ptr, i64, i32, i32) -> !llvm.ptr
  llvm.func @VirtualFree(!llvm.ptr, i64, i32) -> i32
  // pages committed bit by bit in one large reservation cost 5 times more at their first use than pages of a region that
  // was reserved and committed at once (10 GB: 1.2 and 0.2 s, reading models 6 and 10 GB/s). So the heap is one
  // placeholder and every commit replaces a piece of it by a region of its own, at least 4 MB; a commit or a release
  // over several regions goes from one to the next. Regions start at 64 KB, the
  // cards of 1 MB at 2 KB. 0 here: before Windows 10 1803, one reservation as before
  llvm.mlir.global internal constant @strict_region_library("kernelbase.dll\00") : !llvm.array<15 x i8>
  llvm.mlir.global internal constant @strict_region_function("VirtualAlloc2\00") : !llvm.array<14 x i8>
  llvm.mlir.global internal @strict_region_allocate(0 : i64) {alignment = 8 : i64} : i64
  // a null pointer when the addresses have no free piece of that size
  func.func private @strict_reserve(%size: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.constant 0 : i32
    %noAccess = arith.constant 1 : i32
    %libraryName = llvm.mlir.addressof @strict_region_library : !llvm.ptr
    %library = llvm.call @LoadLibraryA(%libraryName) : (!llvm.ptr) -> !llvm.ptr
    %functionName = llvm.mlir.addressof @strict_region_function : !llvm.ptr
    %allocate = llvm.call @GetProcAddress(%library, %functionName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %isAbsent = llvm.icmp "eq" %allocate, %null : !llvm.ptr
    cf.cond_br %isAbsent, ^whole, ^placeholder
  ^placeholder:
    %reservePlaceholder = arith.constant 270336 : i32
    %place = llvm.call %allocate(%null, %null, %size, %reservePlaceholder, %noAccess, %null, %none) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr, i32) -> !llvm.ptr
    %isRefused = llvm.icmp "eq" %place, %null : !llvm.ptr
    cf.cond_br %isRefused, ^whole, ^keep
  ^keep:
    %allocateBits = llvm.ptrtoint %allocate : !llvm.ptr to i64
    %slot = llvm.mlir.addressof @strict_region_allocate : !llvm.ptr
    llvm.store %allocateBits, %slot : i64, !llvm.ptr
    cf.br ^done(%place : !llvm.ptr)
  ^whole:
    %reserve = arith.constant 8192 : i32
    %reserved = llvm.call @VirtualAlloc(%null, %size, %reserve, %noAccess) : (!llvm.ptr, i64, i32, i32) -> !llvm.ptr
    cf.br ^done(%reserved : !llvm.ptr)
  ^done(%result: !llvm.ptr):
    return %result : !llvm.ptr
  }
  // the bytes from at on that are in one region and one state, where that region starts and if it is still a placeholder
  func.func private @strict_region(%at: !llvm.ptr) -> (i64, !llvm.ptr, i1) {
    %infoBytes = arith.constant 48 : i64
    %info = llvm.alloca %infoBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %answered = llvm.call @VirtualQuery(%at, %info, %infoBytes) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %baseSlot = llvm.getelementptr %info[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %base = llvm.load %baseSlot : !llvm.ptr -> !llvm.ptr
    %protectSlot = llvm.getelementptr %info[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %protect = llvm.load %protectSlot : !llvm.ptr -> i32
    %bytesSlot = llvm.getelementptr %info[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %bytes = llvm.load %bytesSlot : !llvm.ptr -> i64
    %noAccess = arith.constant 1 : i32
    %isPlaceholder = arith.cmpi eq, %protect, %noAccess : i32
    return %bytes, %base, %isPlaceholder : i64, !llvm.ptr, i1
  }
  func.func private @strict_committed(%at: !llvm.ptr, %size: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %commit = arith.constant 4096 : i32
    %readWrite = arith.constant 4 : i32
    %none = arith.constant 0 : i64
    %noCount = arith.constant 0 : i32
    %yes = arith.constant true
    %no = arith.constant false
    %committed = llvm.call @VirtualAlloc(%at, %size, %commit, %readWrite) : (!llvm.ptr, i64, i32, i32) -> !llvm.ptr
    %isCommitted = llvm.icmp "ne" %committed, %null : !llvm.ptr
    %slot = llvm.mlir.addressof @strict_region_allocate : !llvm.ptr
    %allocateBits = llvm.load %slot : !llvm.ptr -> i64
    %isWhole = arith.cmpi eq, %allocateBits, %none : i64
    %isDone = arith.ori %isCommitted, %isWhole : i1
    %leastBytes = arith.constant 4194304 : i64
    cf.cond_br %isDone, ^done(%isCommitted : i1), ^align
  ^align:
    %pageRest = arith.constant 65535 : i64
    %pageMask = arith.constant -65536 : i64
    %address = llvm.ptrtoint %at : !llvm.ptr to i64
    %aligned = arith.andi %address, %pageMask : i64
    %before = arith.subi %address, %aligned : i64
    %whole = arith.addi %size, %before : i64
    %first = llvm.inttoptr %aligned : i64 to !llvm.ptr
    cf.br ^region(%first, %whole, %leastBytes : !llvm.ptr, i64, i64)
  ^region(%start: !llvm.ptr, %rest: i64, %least: i64):
    %more = arith.cmpi sgt, %rest, %none : i64
    cf.cond_br %more, ^ask, ^done(%yes : i1)
  ^ask:
    %region:3 = func.call @strict_region(%start) : (!llvm.ptr) -> (i64, !llvm.ptr, i1)
    cf.cond_br %region#2, ^split, ^inside
  ^inside:
    %part = arith.minui %rest, %region#0 : i64
    %again = llvm.call @VirtualAlloc(%start, %part, %commit, %readWrite) : (!llvm.ptr, i64, i32, i32) -> !llvm.ptr
    cf.br ^checked(%again, %part, %none : !llvm.ptr, i64, i64)
  ^split:
    %padded = arith.addi %rest, %pageRest : i64
    %rounded = arith.andi %padded, %pageMask : i64
    %wanted = arith.maxui %rounded, %least : i64
    %piece = arith.minui %wanted, %region#0 : i64
    %splitPlaceholder = arith.constant 32770 : i32
    %isSplit = llvm.call @VirtualFree(%start, %piece, %splitPlaceholder) : (!llvm.ptr, i64, i32) -> i32
    %allocate = llvm.inttoptr %allocateBits : i64 to !llvm.ptr
    %replacePlaceholder = arith.constant 28672 : i32
    %filled = llvm.call %allocate(%null, %start, %piece, %replacePlaceholder, %readWrite, %null, %noCount) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr, i32) -> !llvm.ptr
    cf.br ^checked(%filled, %piece, %least : !llvm.ptr, i64, i64)
  ^checked(%got: !llvm.ptr, %bytes: i64, %tried: i64):
    %isRefused = llvm.icmp "eq" %got, %null : !llvm.ptr
    cf.cond_br %isRefused, ^refused, ^next
  ^next:
    %following = llvm.getelementptr %start[%bytes] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %rest, %bytes : i64
    cf.br ^region(%following, %left, %least : !llvm.ptr, i64, i64)
  ^refused:
    %wasAhead = arith.cmpi ugt, %tried, %none : i64
    cf.cond_br %wasAhead, ^region(%start, %rest, %none : !llvm.ptr, i64, i64), ^done(%no : i1)
  ^done(%result: i1):
    return %result : i1
  }
  // a whole region becomes a placeholder again, so its next commit is a new region with cheap pages
  func.func private @strict_decommit(%at: !llvm.ptr, %size: i64) {
    %decommit = arith.constant 16384 : i32
    %none = arith.constant 0 : i64
    %noCount = arith.constant 0 : i32
    %slot = llvm.mlir.addressof @strict_region_allocate : !llvm.ptr
    %allocateBits = llvm.load %slot : !llvm.ptr -> i64
    %isWhole = arith.cmpi eq, %allocateBits, %none : i64
    %leastBytes = arith.constant 1048576 : i64
    %isSmall = arith.cmpi ult, %size, %leastBytes : i64
    %atOnce = arith.ori %isWhole, %isSmall : i1
    cf.cond_br %atOnce, ^once, ^region(%at, %size : !llvm.ptr, i64)
  ^once:
    %freed = llvm.call @VirtualFree(%at, %size, %decommit) : (!llvm.ptr, i64, i32) -> i32
    %isFreed = arith.cmpi ne, %freed, %noCount : i32
    %finished = arith.ori %isFreed, %isWhole : i1
    cf.cond_br %finished, ^done, ^region(%at, %size : !llvm.ptr, i64)
  ^region(%start: !llvm.ptr, %rest: i64):
    %more = arith.cmpi sgt, %rest, %none : i64
    cf.cond_br %more, ^ask, ^done
  ^ask:
    %region:3 = func.call @strict_region(%start) : (!llvm.ptr) -> (i64, !llvm.ptr, i1)
    %part = arith.minui %rest, %region#0 : i64
    %isStart = llvm.icmp "eq" %region#1, %start : !llvm.ptr
    %fits = arith.cmpi ule, %region#0, %rest : i64
    %isRegion = arith.andi %isStart, %fits : i1
    cf.cond_br %region#2, ^next, ^filled
  ^filled:
    cf.cond_br %isRegion, ^back, ^pages
  ^back:
    %toPlaceholder = arith.constant 32770 : i32
    %given = llvm.call @VirtualFree(%start, %part, %toPlaceholder) : (!llvm.ptr, i64, i32) -> i32
    %isGiven = arith.cmpi ne, %given, %noCount : i32
    cf.cond_br %isGiven, ^next, ^pages
  ^pages:
    %gone = llvm.call @VirtualFree(%start, %part, %decommit) : (!llvm.ptr, i64, i32) -> i32
    cf.br ^next
  ^next:
    %following = llvm.getelementptr %start[%part] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %rest, %part : i64
    cf.br ^region(%following, %left : !llvm.ptr, i64)
  ^done:
    return
  }
  llvm.func @FindFirstFileW(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @FindNextFileW(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @WideCharToMultiByte(i32, i32, !llvm.ptr, i32, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @FindClose(!llvm.ptr) -> i32
  llvm.func @GetFileAttributesA(!llvm.ptr) -> i32
  llvm.func @CreateDirectoryA(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @getenv(!llvm.ptr) -> !llvm.ptr
  llvm.func @_putenv_s(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @GetLocaleInfoA(i32, i32, !llvm.ptr, i32) -> i32
  llvm.func @SearchPathA(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @GetTempPathA(i32, !llvm.ptr) -> i32
  llvm.func @CreateFileA(!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
  llvm.func @GetStdHandle(i32) -> !llvm.ptr
  llvm.func @CreateProcessA(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @WaitForSingleObject(!llvm.ptr, i32) -> i32
  llvm.func @TerminateProcess(!llvm.ptr, i32) -> i32
  llvm.func @GetExitCodeProcess(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @GetProcessTimes(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @CloseHandle(!llvm.ptr) -> i32
  llvm.func @OpenProcess(i32, i32, i32) -> !llvm.ptr
  llvm.func @DeleteFileA(!llvm.ptr) -> i32
  llvm.func @GetModuleFileNameA(!llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.func @GetFileAttributesExA(!llvm.ptr, i32, !llvm.ptr) -> i32
  llvm.func @GetFileInformationByHandleEx(!llvm.ptr, i32, !llvm.ptr, i32) -> i32
  llvm.func @_localtime64(!llvm.ptr) -> !llvm.ptr
  llvm.mlir.global internal constant @strict_separator_path("\01\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00/\00") : !llvm.array<18 x i8>
  llvm.mlir.global internal constant @strict_any_file("\01\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00*\00") : !llvm.array<18 x i8>
  llvm.func @MultiByteToWideChar(i32, i32, !llvm.ptr, i32, !llvm.ptr, i32) -> i32
  llvm.mlir.global internal constant @strict_state_library("ntdll.dll\00") : !llvm.array<10 x i8>
  llvm.mlir.global internal constant @strict_state_query("NtQueryInformationByName\00") : !llvm.array<25 x i8>
  llvm.mlir.global internal constant @strict_state_convert("RtlDosPathNameToNtPathName_U_WithStatus\00") : !llvm.array<40 x i8>
  llvm.mlir.global internal constant @strict_state_free("RtlFreeUnicodeString\00") : !llvm.array<21 x i8>
  llvm.mlir.global internal @strict_state_functions(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  // the functions above, 0 is unset and -1 at the first slot means this Windows has none (before Windows 10 1709)
  func.func private @strict_state_loaded() -> i64 {
    %slots = llvm.mlir.addressof @strict_state_functions : !llvm.ptr
    %libraryName = llvm.mlir.addressof @strict_state_library : !llvm.ptr
    %library = llvm.call @LoadLibraryA(%libraryName) : (!llvm.ptr) -> !llvm.ptr
    %queryName = llvm.mlir.addressof @strict_state_query : !llvm.ptr
    %query = llvm.call @GetProcAddress(%library, %queryName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %convertName = llvm.mlir.addressof @strict_state_convert : !llvm.ptr
    %convert = llvm.call @GetProcAddress(%library, %convertName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %freeName = llvm.mlir.addressof @strict_state_free : !llvm.ptr
    %free = llvm.call @GetProcAddress(%library, %freeName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %noQuery = llvm.icmp "eq" %query, %null : !llvm.ptr
    %noConvert = llvm.icmp "eq" %convert, %null : !llvm.ptr
    %noFree = llvm.icmp "eq" %free, %null : !llvm.ptr
    %noPath = arith.ori %noConvert, %noFree : i1
    %isAbsent = arith.ori %noQuery, %noPath : i1
    %convertBits = llvm.ptrtoint %convert : !llvm.ptr to i64
    %freeBits = llvm.ptrtoint %free : !llvm.ptr to i64
    %queryBits = llvm.ptrtoint %query : !llvm.ptr to i64
    %absent = arith.constant -1 : i64
    %first = arith.select %isAbsent, %absent, %queryBits : i64
    %convertSlot = llvm.getelementptr %slots[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %freeSlot = llvm.getelementptr %slots[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %convertBits, %convertSlot atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %freeBits, %freeSlot atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %first, %slots atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %first : i64
  }
  // reads write time (byte 24), change time (32) and attributes (56) at name with one system call instead of open, query and
  // close: 1 found, 0 missing, -1 not answered (links, devices, network, invalid names), the caller asks the slower way then
  func.func private @strict_file_state(%name: !llvm.ptr, %state: !llvm.ptr) -> i32 {
    %unanswered = arith.constant -1 : i32
    %missing = arith.constant 0 : i32
    %found = arith.constant 1 : i32
    %unset = arith.constant 0 : i64
    %absent = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %wideBytes = arith.constant 2048 : i64
    %wide = llvm.alloca %wideBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %structBytes = arith.constant 80 : i64
    %structs = llvm.alloca %structBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %slots = llvm.mlir.addressof @strict_state_functions : !llvm.ptr
    %kept = llvm.load %slots atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %isUnset = arith.cmpi eq, %kept, %unset : i64
    cf.cond_br %isUnset, ^load, ^loaded(%kept : i64)
  ^load:
    %first = func.call @strict_state_loaded() : () -> i64
    cf.br ^loaded(%first : i64)
  ^loaded(%queryBits: i64):
    %isAbsent = arith.cmpi eq, %queryBits, %absent : i64
    cf.cond_br %isAbsent, ^done(%unanswered : i32), ^widen
  ^widen:
    %wideRoom = arith.constant 1024 : i32
    %length = llvm.call @MultiByteToWideChar(%missing, %missing, %name, %unanswered, %wide, %wideRoom) : (i32, i32, !llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %isTooLong = arith.cmpi eq, %length, %missing : i32
    cf.cond_br %isTooLong, ^done(%unanswered : i32), ^convert
  ^convert:
    %convertSlot = llvm.getelementptr %slots[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %convertBits = llvm.load %convertSlot atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %convert = llvm.inttoptr %convertBits : i64 to !llvm.ptr
    %path = llvm.getelementptr %structs[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %converted = llvm.call %convert(%wide, %path, %null, %null) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %isRefused = arith.cmpi slt, %converted, %missing : i32
    cf.cond_br %isRefused, ^done(%unanswered : i32), ^query
  ^query:
    %objectSize = arith.constant 48 : i64
    llvm.store %objectSize, %structs : i64, !llvm.ptr
    %rootSlot = llvm.getelementptr %structs[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %null, %rootSlot : !llvm.ptr, !llvm.ptr
    %pathSlot = llvm.getelementptr %structs[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %path, %pathSlot : !llvm.ptr, !llvm.ptr
    %ignoringCase = arith.constant 64 : i64
    %flagsSlot = llvm.getelementptr %structs[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %ignoringCase, %flagsSlot : i64, !llvm.ptr
    %securitySlot = llvm.getelementptr %structs[32] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %null, %securitySlot : !llvm.ptr, !llvm.ptr
    %qualitySlot = llvm.getelementptr %structs[40] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %null, %qualitySlot : !llvm.ptr, !llvm.ptr
    %statusBlock = llvm.getelementptr %structs[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %stateSize = arith.constant 72 : i32
    %stateClass = arith.constant 68 : i32
    %query = llvm.inttoptr %queryBits : i64 to !llvm.ptr
    %status = llvm.call %query(%structs, %statusBlock, %state, %stateSize, %stateClass) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32) -> i32
    %freeSlot = llvm.getelementptr %slots[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %freeBits = llvm.load %freeSlot atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %free = llvm.inttoptr %freeBits : i64 to !llvm.ptr
    llvm.call %free(%path) : !llvm.ptr, (!llvm.ptr) -> ()
    %isRead = arith.cmpi sge, %status, %missing : i32
    cf.cond_br %isRead, ^read, ^failed
  ^read:
    %attributesSlot = llvm.getelementptr %state[56] : (!llvm.ptr) -> !llvm.ptr, i8
    %attributes = llvm.load %attributesSlot : !llvm.ptr -> i32
    %linkFlag = arith.constant 1024 : i32
    %masked = arith.andi %attributes, %linkFlag : i32
    %isLink = arith.cmpi ne, %masked, %missing : i32
    %answer = arith.select %isLink, %unanswered, %found : i32
    cf.br ^done(%answer : i32)
  ^failed:
    %nameNotFound = arith.constant -1073741772 : i32
    %pathNotFound = arith.constant -1073741766 : i32
    %isNameMissing = arith.cmpi eq, %status, %nameNotFound : i32
    %isPathMissing = arith.cmpi eq, %status, %pathNotFound : i32
    %isMissing = arith.ori %isNameMissing, %isPathMissing : i1
    %reason = arith.select %isMissing, %missing, %unanswered : i32
    cf.br ^done(%reason : i32)
  ^done(%result: i32):
    return %result : i32
  }
  // like GetFileAttributesA, -1 when nothing is at name
  func.func private @strict_file_attributes(%name: !llvm.ptr) -> i32 {
    %invalid = arith.constant -1 : i32
    %missing = arith.constant 0 : i32
    %stateBytes = arith.constant 72 : i64
    %state = llvm.alloca %stateBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %known = func.call @strict_file_state(%name, %state) : (!llvm.ptr, !llvm.ptr) -> i32
    %isFound = arith.cmpi sgt, %known, %missing : i32
    cf.cond_br %isFound, ^found, ^other
  ^found:
    %attributesSlot = llvm.getelementptr %state[56] : (!llvm.ptr) -> !llvm.ptr, i8
    %attributes = llvm.load %attributesSlot : !llvm.ptr -> i32
    return %attributes : i32
  ^other:
    %isMissing = arith.cmpi eq, %known, %missing : i32
    cf.cond_br %isMissing, ^missing, ^ask
  ^missing:
    return %invalid : i32
  ^ask:
    %asked = llvm.call @GetFileAttributesA(%name) : (!llvm.ptr) -> i32
    return %asked : i32
  }
  // whether a file (no directory) is at name, without opening it (a file held by File.HasTakenLock opens for nobody else)
  func.func private @strict_file_present(%name: !llvm.ptr) -> i1 {
    %invalid = arith.constant -1 : i32
    %directoryFlag = arith.constant 16 : i32
    %none = arith.constant 0 : i32
    %attributes = func.call @strict_file_attributes(%name) : (!llvm.ptr) -> i32
    %found = arith.cmpi ne, %attributes, %invalid : i32
    %masked = arith.andi %attributes, %directoryFlag : i32
    %isFile = arith.cmpi eq, %masked, %none : i32
    %present = arith.andi %found, %isFile : i1
    return %present : i1
  }
  func.func private @strict_directory_exists(%self: f64, %path: f64) -> f64 {
    %pathLength = func.call @strict_text_long(%path) : (f64) -> f64
    %noLength = arith.constant 0.0 : f64
    %isNamed = arith.cmpf one, %pathLength, %noLength : f64
    cf.cond_br %isNamed, ^named, ^unnamed
  ^unnamed:
    %absent = func.call @strict_boolean(%isNamed) : (i1) -> f64
    return %absent : f64
  ^named:
    %invalid = arith.constant -1 : i32
    %directoryFlag = arith.constant 16 : i32
    %none = arith.constant 0 : i32
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %attributes = func.call @strict_file_attributes(%name) : (!llvm.ptr) -> i32
    %valid = arith.cmpi ne, %attributes, %invalid : i32
    %masked = arith.andi %attributes, %directoryFlag : i32
    %isDirectory = arith.cmpi ne, %masked, %none : i32
    %exists = arith.andi %valid, %isDirectory : i1
    %result = func.call @strict_boolean(%exists) : (i1) -> f64
    return %result : f64
  }
  llvm.func @GetCurrentDirectoryA(i32, !llvm.ptr) -> i32
  llvm.func @_fdopen(i32, !llvm.ptr) -> !llvm.ptr
  llvm.func @_open_osfhandle(!llvm.ptr, i32) -> i32
  // fopen for reading that lets others replace or delete the file meanwhile, fopen itself is refused while a file is replaced
  func.func private @strict_file_reading(%name: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %readAccess = arith.constant -2147483648 : i32
    %allShare = arith.constant 7 : i32
    %openExisting = arith.constant 3 : i32
    %normal = arith.constant 128 : i32
    %handle = llvm.call @CreateFileA(%name, %readAccess, %allShare, %null, %openExisting, %normal, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    %address = llvm.ptrtoint %handle : !llvm.ptr to i64
    %invalid = arith.constant -1 : i64
    %isOpened = arith.cmpi ne, %address, %invalid : i64
    cf.cond_br %isOpened, ^number, ^done(%null : !llvm.ptr)
  ^number:
    %binaryNotInherited = arith.constant 32896 : i32
    %descriptor = llvm.call @_open_osfhandle(%handle, %binaryNotInherited) : (!llvm.ptr, i32) -> i32
    %none = arith.constant 0 : i32
    %isNumbered = arith.cmpi sge, %descriptor, %none : i32
    cf.cond_br %isNumbered, ^stream, ^close
  ^close:
    %closed = llvm.call @CloseHandle(%handle) : (!llvm.ptr) -> i32
    cf.br ^done(%null : !llvm.ptr)
  ^stream:
    %modeLengths = llvm.mlir.addressof @strict_read_mode : !llvm.ptr
    %mode = llvm.getelementptr %modeLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %stream = llvm.call @_fdopen(%descriptor, %mode) : (i32, !llvm.ptr) -> !llvm.ptr
    cf.br ^done(%stream : !llvm.ptr)
  ^done(%file: !llvm.ptr):
    return %file : !llvm.ptr
  }
  // the standard input as it is: in text mode it ends at a byte 26 (Ctrl+Z)
  llvm.func @_setmode(i32, i32) -> i32
  func.func private @strict_standard_input() -> !llvm.ptr {
    %standardInput = arith.constant 0 : i32
    %binary = arith.constant 32768 : i32
    %before = llvm.call @_setmode(%standardInput, %binary) : (i32, i32) -> i32
    %modeLengths = llvm.mlir.addressof @strict_read_mode : !llvm.ptr
    %mode = llvm.getelementptr %modeLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %stream = llvm.call @_fdopen(%standardInput, %mode) : (i32, !llvm.ptr) -> !llvm.ptr
    return %stream : !llvm.ptr
  }
  func.func private @strict_directory_current(%self: f64) -> f64 {
    %cached = func.call @strict_folder_cached() : () -> f64
    %none = arith.constant 0.0 : f64
    %hasCached = arith.cmpf one, %cached, %none : f64
    cf.cond_br %hasCached, ^hit, ^query
  ^hit:
    return %cached : f64
  ^query:
    %usual = arith.constant 1024 : i64
    cf.br ^sized(%usual : i64)
  ^sized(%size: i64):
    %limit = arith.trunci %size : i64 to i32
    %path = func.call @strict_text_room(%size) : (i64) -> !llvm.ptr
    %length = llvm.call @GetCurrentDirectoryA(%limit, %path) : (i32, !llvm.ptr) -> i32
    %index = arith.extui %length : i32 to i64
    %isShort = arith.cmpi uge, %index, %size : i64
    cf.cond_br %isShort, ^sized(%index : i64), ^read
  ^read:
    %end = llvm.getelementptr %path[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %terminator = arith.constant 0 : i8
    llvm.store %terminator, %end : i8, !llvm.ptr
    %system = func.call @strict_text_sealed(%path) : (!llvm.ptr) -> f64
    %result = func.call @strict_folder_current(%system) : (f64) -> f64
    return %result : f64
  }
  // a symbolic link, a junction or another reparse point
  func.func private @strict_entry_linked(%name: !llvm.ptr) -> i1 {
    %none = arith.constant 0 : i32
    %unknown = arith.constant -1 : i32
    %linkFlag = arith.constant 1024 : i32
    %attributes = llvm.call @GetFileAttributesA(%name) : (!llvm.ptr) -> i32
    %masked = arith.andi %attributes, %linkFlag : i32
    %isLink = arith.cmpi ne, %masked, %none : i32
    %isKnown = arith.cmpi ne, %attributes, %unknown : i32
    %result = arith.andi %isLink, %isKnown : i1
    return %result : i1
  }
  llvm.func @SetFileAttributesA(!llvm.ptr, i32) -> i32
  llvm.func @RemoveDirectoryA(!llvm.ptr) -> i32
  func.func private @strict_is_separator(%byte: i8) -> i1 {
    %slash = arith.constant 47 : i8
    %backslash = arith.constant 92 : i8
    %isSlash = arith.cmpi eq, %byte, %slash : i8
    %isBackslash = arith.cmpi eq, %byte, %backslash : i8
    %result = arith.ori %isSlash, %isBackslash : i1
    return %result : i1
  }
  // removes a file, also a read only one, an empty folder or a link, not what it leads to
  func.func private @strict_entry_removed(%name: !llvm.ptr) -> i1 {
    %none = arith.constant 0 : i32
    %readOnly = arith.constant 1 : i32
    %directoryFlag = arith.constant 16 : i32
    %attributes = llvm.call @GetFileAttributesA(%name) : (!llvm.ptr) -> i32
    %readOnlyPart = arith.andi %attributes, %readOnly : i32
    %isReadOnly = arith.cmpi ne, %readOnlyPart, %none : i32
    cf.cond_br %isReadOnly, ^writable, ^kind
  ^writable:
    %cleared = arith.xori %attributes, %readOnly : i32
    %changed = llvm.call @SetFileAttributesA(%name, %cleared) : (!llvm.ptr, i32) -> i32
    cf.br ^kind
  ^kind:
    %masked = arith.andi %attributes, %directoryFlag : i32
    %isDirectory = arith.cmpi ne, %masked, %none : i32
    cf.cond_br %isDirectory, ^folder, ^file
  ^folder:
    %removed = llvm.call @RemoveDirectoryA(%name) : (!llvm.ptr) -> i32
    cf.br ^done(%removed : i32)
  ^file:
    %deleted = llvm.call @DeleteFileA(%name) : (!llvm.ptr) -> i32
    cf.br ^done(%deleted : i32)
  ^done(%success: i32):
    %result = arith.cmpi ne, %success, %none : i32
    return %result : i1
  }
  func.func private @strict_directory_create(%self: f64, %path: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %created = llvm.call @CreateDirectoryA(%name, %null) : (!llvm.ptr, !llvm.ptr) -> i32
    %failure = arith.constant 0 : i32
    %made = arith.cmpi ne, %created, %failure : i32
    %result = func.call @strict_directory_created(%made, %path) : (i1, f64) -> f64
    return %result : f64
  }
  llvm.func @SetCurrentDirectoryA(!llvm.ptr) -> i32
  llvm.func @GetFullPathNameW(!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
  // the absolute path of name, null for none: GetFullPathNameA refuses more than 260 characters whatever its buffer holds
  func.func private @strict_full_path(%name: !llvm.ptr) -> !llvm.ptr {
    %none = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %three = arith.constant 3 : i64
    %untilZero = arith.constant -1 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
    %room = arith.addi %bytes, %one : i64
    %room32 = arith.trunci %room : i64 to i32
    %wide = llvm.alloca %room x i16 : (i64) -> !llvm.ptr
    %widened = llvm.call @MultiByteToWideChar(%none, %none, %name, %untilZero, %wide, %room32) : (i32, i32, !llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %needed = llvm.call @GetFullPathNameW(%wide, %none, %null, %null) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    %isRefused = arith.cmpi eq, %needed, %none : i32
    cf.cond_br %isRefused, ^missing, ^resolve
  ^resolve:
    %characters = arith.extui %needed : i32 to i64
    %wideFull = llvm.alloca %characters x i16 : (i64) -> !llvm.ptr
    %length = llvm.call @GetFullPathNameW(%wide, %needed, %wideFull, %null) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    %isResolved = arith.cmpi ult, %length, %needed : i32
    cf.cond_br %isResolved, ^narrow, ^missing
  ^narrow:
    %size = arith.muli %characters, %three : i64
    %size32 = arith.trunci %size : i64 to i32
    %full = func.call @strict_alloc_text(%size) : (i64) -> !llvm.ptr
    %narrowed = llvm.call @WideCharToMultiByte(%none, %none, %wideFull, %untilZero, %full, %size32, %null, %null) : (i32, i32, !llvm.ptr, i32, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    return %full : !llvm.ptr
  ^missing:
    return %null : !llvm.ptr
  }
  // this thread changes its folder (strict_folder) and the process folder follows for native libraries, they open
  // relative paths there (GgufFile.c); requests run one at a time per process, threads in one server have to pass paths
  func.func private @strict_directory_change(%self: f64, %path: f64) -> f64 {
    %exists = func.call @strict_directory_exists(%self, %path) : (f64, f64) -> f64
    %no = arith.constant 0.0 : f64
    %yes = arith.constant 1.0 : f64
    %isFolder = arith.cmpf one, %exists, %no : f64
    cf.cond_br %isFolder, ^change, ^done(%no : f64)
  ^change:
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %full = func.call @strict_full_path(%name) : (!llvm.ptr) -> !llvm.ptr
    %isFull = llvm.icmp "ne" %full, %null : !llvm.ptr
    cf.cond_br %isFull, ^keep, ^done(%no : f64)
  ^keep:
    func.call @strict_folder_changed(%full) : (!llvm.ptr) -> ()
    %processFolder = llvm.call @SetCurrentDirectoryA(%full) : (!llvm.ptr) -> i32
    cf.br ^done(%yes : f64)
  ^done(%result: f64):
    %isChanged = arith.cmpf one, %result, %no : f64
    %answer = func.call @strict_directory_changed(%isChanged) : (i1) -> f64
    return %answer : f64
  }
  func.func private @strict_path_join(%path: f64, %name: f64) -> f64 {
    %separatorTextLengths = llvm.mlir.addressof @strict_separator_path : !llvm.ptr
    %separatorText = llvm.getelementptr %separatorTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %separator = func.call @strict_bits(%separatorText) : (!llvm.ptr) -> f64
    %prefix = func.call @strict_text_concat(%path, %separator) : (f64, f64) -> f64
    %result = func.call @strict_text_concat(%prefix, %name) : (f64, f64) -> f64
    return %result : f64
  }
  // FindFirstFile and FindNextFile with the entry in data as the A functions give it (attributes, write time at 20, link
  // tag at 36, name at 44) and room for every name: those stop the listing at a name of more than 259 UTF-8 bytes
  func.func private @strict_find_first(%search: !llvm.ptr, %data: !llvm.ptr) -> !llvm.ptr {
    %one = arith.constant 1 : i64
    %none = arith.constant 0 : i32
    %untilZero = arith.constant -1 : i32
    %entryBytes = arith.constant 592 : i64
    %invalid = arith.constant -1 : i64
    %bytes = llvm.call @strlen(%search) : (!llvm.ptr) -> i64
    %room = arith.addi %bytes, %one : i64
    %room32 = arith.trunci %room : i64 to i32
    %wide = llvm.alloca %room x i16 : (i64) -> !llvm.ptr
    %entry = llvm.alloca %entryBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %widened = llvm.call @MultiByteToWideChar(%none, %none, %search, %untilZero, %wide, %room32) : (i32, i32, !llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %handle = llvm.call @FindFirstFileW(%wide, %entry) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %address = llvm.ptrtoint %handle : !llvm.ptr to i64
    %isFound = arith.cmpi ne, %address, %invalid : i64
    cf.cond_br %isFound, ^found, ^done
  ^found:
    func.call @strict_find_entry(%entry, %data) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^done
  ^done:
    return %handle : !llvm.ptr
  }
  func.func private @strict_find_next(%handle: !llvm.ptr, %data: !llvm.ptr) -> i32 {
    %none = arith.constant 0 : i32
    %entryBytes = arith.constant 592 : i64
    %entry = llvm.alloca %entryBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %more = llvm.call @FindNextFileW(%handle, %entry) : (!llvm.ptr, !llvm.ptr) -> i32
    %hasMore = arith.cmpi ne, %more, %none : i32
    cf.cond_br %hasMore, ^found, ^done
  ^found:
    func.call @strict_find_entry(%entry, %data) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^done
  ^done:
    return %more : i32
  }
  func.func private @strict_find_entry(%entry: !llvm.ptr, %data: !llvm.ptr) {
    %none = arith.constant 0 : i32
    %untilZero = arith.constant -1 : i32
    %headBytes = arith.constant 44 : i64
    %nameRoom = arith.constant 1040 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %copied = llvm.call @memcpy(%data, %entry, %headBytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %wideName = llvm.getelementptr %entry[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %name = llvm.getelementptr %data[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %narrowed = llvm.call @WideCharToMultiByte(%none, %none, %wideName, %untilZero, %name, %nameRoom, %null, %null) : (i32, i32, !llvm.ptr, i32, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    return
  }
  func.func private @strict_directory_files_listed(%self: f64, %path: f64, %pattern: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %four = arith.constant 4.0 : f64
    %size = arith.constant 1088 : i64
    %invalidHandle = arith.constant -1 : i64
    %directoryFlag = arith.constant 16 : i32
    %none = arith.constant 0 : i32
    %anyTextLengths = llvm.mlir.addressof @strict_any_file : !llvm.ptr
    %anyText = llvm.getelementptr %anyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %any = func.call @strict_bits(%anyText) : (!llvm.ptr) -> f64
    %isUnset = arith.cmpf oeq, %pattern, %zero : f64
    %safePattern = arith.select %isUnset, %any, %pattern : f64
    %patternLength = func.call @strict_text_long(%safePattern) : (f64) -> f64
    %isEmpty = arith.cmpf oeq, %patternLength, %zero : f64
    %chosen = arith.select %isEmpty, %any, %safePattern : f64
    %search = func.call @strict_path_join(%path, %chosen) : (f64, f64) -> f64
    %searchText = func.call @strict_named(%search) : (f64) -> !llvm.ptr
    %data = func.call @strict_alloc_text(%size) : (i64) -> !llvm.ptr
    %created = func.call @strict_list_new(%four, %zero) : (f64, f64) -> f64
    %handle = func.call @strict_find_first(%searchText, %data) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %handleValue = llvm.ptrtoint %handle : !llvm.ptr to i64
    %failed = arith.cmpi eq, %handleValue, %invalidHandle : i64
    cf.cond_br %failed, ^done(%created : f64), ^entry(%created : f64)
  ^entry(%found: f64):
    %attributes = llvm.load %data : !llvm.ptr -> i32
    %masked = arith.andi %attributes, %directoryFlag : i32
    %isFile = arith.cmpi eq, %masked, %none : i32
    cf.cond_br %isFile, ^add(%found : f64), ^next(%found : f64)
  ^add(%before: f64):
    %fileName = llvm.getelementptr %data[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %nameBits = func.call @strict_text_from(%fileName) : (!llvm.ptr) -> f64
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_bits(%emptyText) : (!llvm.ptr) -> f64
    %copied = func.call @strict_text_concat(%nameBits, %empty) : (f64, f64) -> f64
    %full = func.call @strict_path_join(%path, %copied) : (f64, f64) -> f64
    %added = func.call @strict_list_add(%before, %full) : (f64, f64) -> f64
    cf.br ^next(%added : f64)
  ^next(%current: f64):
    %more = func.call @strict_find_next(%handle, %data) : (!llvm.ptr, !llvm.ptr) -> i32
    %hasMore = arith.cmpi ne, %more, %none : i32
    cf.cond_br %hasMore, ^entry(%current : f64), ^close(%current : f64)
  ^close(%all: f64):
    %closed = llvm.call @FindClose(%handle) : (!llvm.ptr) -> i32
    cf.br ^done(%all : f64)
  ^done(%result: f64):
    return %result : f64
  }
  // newest write time of the files in a folder matching a pattern, read from the listing (not its subfolders), 0 for none
  func.func private @strict_directory_newest(%self: f64, %path: f64, %pattern: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %size = arith.constant 1088 : i64
    %invalidHandle = arith.constant -1 : i64
    %directoryFlag = arith.constant 16 : i32
    %none = arith.constant 0 : i32
    %epoch = arith.constant 116444736000000000 : i64
    %perSecond = arith.constant 1.0e7 : f64
    %anyTextLengths = llvm.mlir.addressof @strict_any_file : !llvm.ptr
    %anyText = llvm.getelementptr %anyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %any = func.call @strict_bits(%anyText) : (!llvm.ptr) -> f64
    %isUnset = arith.cmpf oeq, %pattern, %zero : f64
    %safePattern = arith.select %isUnset, %any, %pattern : f64
    %patternLength = func.call @strict_text_long(%safePattern) : (f64) -> f64
    %isEmpty = arith.cmpf oeq, %patternLength, %zero : f64
    %chosen = arith.select %isEmpty, %any, %safePattern : f64
    %search = func.call @strict_path_join(%path, %chosen) : (f64, f64) -> f64
    %searchText = func.call @strict_named(%search) : (f64) -> !llvm.ptr
    %data = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %handle = func.call @strict_find_first(%searchText, %data) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %handleValue = llvm.ptrtoint %handle : !llvm.ptr to i64
    %failed = arith.cmpi eq, %handleValue, %invalidHandle : i64
    cf.cond_br %failed, ^done(%zero : f64), ^entry(%zero : f64)
  ^entry(%newest: f64):
    %attributes = llvm.load %data : !llvm.ptr -> i32
    %masked = arith.andi %attributes, %directoryFlag : i32
    %isFile = arith.cmpi eq, %masked, %none : i32
    %writeSlot = llvm.getelementptr %data[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %fileTime = llvm.load %writeSlot {alignment = 4 : i64} : !llvm.ptr -> i64
    %since = arith.subi %fileTime, %epoch : i64
    %ticks = arith.sitofp %since : i64 to f64
    %seconds = arith.divf %ticks, %perSecond : f64
    %own = arith.select %isFile, %seconds, %zero : f64
    %later = arith.maximumf %newest, %own : f64
    %more = func.call @strict_find_next(%handle, %data) : (!llvm.ptr, !llvm.ptr) -> i32
    %hasMore = arith.cmpi ne, %more, %none : i32
    cf.cond_br %hasMore, ^entry(%later : f64), ^close(%later : f64)
  ^close(%all: f64):
    %closed = llvm.call @FindClose(%handle) : (!llvm.ptr) -> i32
    cf.br ^done(%all : f64)
  ^done(%result: f64):
    return %result : f64
  }
  // the marks of all files below a folder (strict_marks_wanted): one listing per folder, no call per file;
  // nothing behind a link
  func.func private @strict_directory_marks(%path: f64) -> i64 {
    %size = arith.constant 1088 : i64
    %notLinked = arith.constant false
    %linkFlag = arith.constant 1024 : i32
    %namesOther = arith.constant 536870912 : i32
    %invalidHandle = arith.constant -1 : i64
    %directoryFlag = arith.constant 16 : i32
    %none = arith.constant 0 : i32
    %zero = arith.constant 0 : i64
    %anyTextLengths = llvm.mlir.addressof @strict_any_file : !llvm.ptr
    %anyText = llvm.getelementptr %anyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %any = func.call @strict_bits(%anyText) : (!llvm.ptr) -> f64
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_bits(%emptyText) : (!llvm.ptr) -> f64
    %search = func.call @strict_path_join(%path, %any) : (f64, f64) -> f64
    %searchText = func.call @strict_named(%search) : (f64) -> !llvm.ptr
    %data = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %handle = func.call @strict_find_first(%searchText, %data) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %handleValue = llvm.ptrtoint %handle : !llvm.ptr to i64
    %failed = arith.cmpi eq, %handleValue, %invalidHandle : i64
    cf.cond_br %failed, ^done(%zero : i64), ^entry(%zero : i64)
  ^entry(%marks: i64):
    %fileName = llvm.getelementptr %data[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %isDotName = func.call @strict_is_dot_name(%fileName) : (!llvm.ptr) -> i1
    cf.cond_br %isDotName, ^next(%marks : i64), ^named
  ^named:
    %attributes = llvm.load %data : !llvm.ptr -> i32
    %masked = arith.andi %attributes, %directoryFlag : i32
    %isDirectory = arith.cmpi ne, %masked, %none : i32
    %linkPart = arith.andi %attributes, %linkFlag : i32
    %isTagged = arith.cmpi ne, %linkPart, %none : i32
    %tagSlot = llvm.getelementptr %data[36] : (!llvm.ptr) -> !llvm.ptr, i8
    %tag = llvm.load %tagSlot {alignment = 4 : i64} : !llvm.ptr -> i32
    %otherPart = arith.andi %tag, %namesOther : i32
    %isOther = arith.cmpi ne, %otherPart, %none : i32
    %isLink = arith.andi %isTagged, %isOther : i1
    %isOwn = arith.cmpi eq, %isLink, %notLinked : i1
    %isInside = arith.andi %isDirectory, %isOwn : i1
    %nameBits = func.call @strict_text_from(%fileName) : (!llvm.ptr) -> f64
    %copied = func.call @strict_text_concat(%nameBits, %empty) : (f64, f64) -> f64
    %full = func.call @strict_path_join(%path, %copied) : (f64, f64) -> f64
    cf.cond_br %isInside, ^nested, ^file
  ^nested:
    %inner = func.call @strict_directory_marks(%full) : (f64) -> i64
    cf.br ^marked(%inner : i64)
  ^file:
    %timeSlot = llvm.getelementptr %data[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %time = llvm.load %timeSlot {alignment = 4 : i64} : !llvm.ptr -> i64
    %lengthSlot = llvm.getelementptr %data[28] : (!llvm.ptr) -> !llvm.ptr, i8
    %length = llvm.load %lengthSlot {alignment = 4 : i64} : !llvm.ptr -> i64
    %entry = func.call @strict_mark_entry(%full, %time, %length) : (f64, i64, i64) -> i64
    cf.br ^marked(%entry : i64)
  ^marked(%mark: i64):
    %sum = arith.addi %marks, %mark : i64
    cf.br ^next(%sum : i64)
  ^next(%current: i64):
    %more = func.call @strict_find_next(%handle, %data) : (!llvm.ptr, !llvm.ptr) -> i32
    %hasMore = arith.cmpi ne, %more, %none : i32
    cf.cond_br %hasMore, ^entry(%current : i64), ^close(%current : i64)
  ^close(%all: i64):
    %closed = llvm.call @FindClose(%handle) : (!llvm.ptr) -> i32
    cf.br ^done(%all : i64)
  ^done(%result: i64):
    return %result : i64
  }
  func.func private @strict_directory_readmodified(%self: f64, %path: f64) -> f64 {
    %isMarked = func.call @strict_marks_wanted(%path) : (f64) -> i1
    cf.cond_br %isMarked, ^marks, ^newest
  ^marks:
    %folder = func.call @strict_marks_folder(%path) : (f64) -> f64
    %marks = func.call @strict_directory_marks(%folder) : (f64) -> i64
    %number = func.call @strict_marks_number(%marks) : (i64) -> f64
    return %number : f64
  ^newest:
    %newest = func.call @strict_directory_newest_tree_listed(%self, %path) : (f64, f64) -> f64
    return %newest : f64
  }
  // newest write time of the folder, its subfolders and files: one listing per folder, no call per file; nothing behind
  // a link, one to a folder above never ended
  func.func private @strict_directory_newest_tree_listed(%self: f64, %path: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %size = arith.constant 1088 : i64
    %invalidHandle = arith.constant -1 : i64
    %directoryFlag = arith.constant 16 : i32
    %none = arith.constant 0 : i32
    %notLinked = arith.constant false
    %end = arith.constant 0 : i8
    %epoch = arith.constant 116444736000000000 : i64
    %perSecond = arith.constant 1.0e7 : f64
    %anyTextLengths = llvm.mlir.addressof @strict_any_file : !llvm.ptr
    %anyText = llvm.getelementptr %anyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %any = func.call @strict_bits(%anyText) : (!llvm.ptr) -> f64
    %search = func.call @strict_path_join(%path, %any) : (f64, f64) -> f64
    %searchText = func.call @strict_named(%search) : (f64) -> !llvm.ptr
    %data = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %handle = func.call @strict_find_first(%searchText, %data) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %handleValue = llvm.ptrtoint %handle : !llvm.ptr to i64
    %failed = arith.cmpi eq, %handleValue, %invalidHandle : i64
    cf.cond_br %failed, ^done(%zero : f64), ^entry(%zero : f64)
  ^entry(%newest: f64):
    %attributes = llvm.load %data : !llvm.ptr -> i32
    %masked = arith.andi %attributes, %directoryFlag : i32
    %isDirectory = arith.cmpi ne, %masked, %none : i32
    %fileName = llvm.getelementptr %data[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %isDotName = func.call @strict_is_dot_name(%fileName) : (!llvm.ptr) -> i1
    %secondSlot = llvm.getelementptr %fileName[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %second = llvm.load %secondSlot : !llvm.ptr -> i8
    %isShort = arith.cmpi eq, %second, %end : i8
    %isSelf = arith.andi %isDotName, %isShort : i1
    %isNamed = arith.xori %isDotName, %isDirectory : i1
    %linkFlag = arith.constant 1024 : i32
    %linkPart = arith.andi %attributes, %linkFlag : i32
    %isTagged = arith.cmpi ne, %linkPart, %none : i32
    %tagSlot = llvm.getelementptr %data[36] : (!llvm.ptr) -> !llvm.ptr, i8
    %tag = llvm.load %tagSlot {alignment = 4 : i64} : !llvm.ptr -> i32
    %namesOther = arith.constant 536870912 : i32
    %otherPart = arith.andi %tag, %namesOther : i32
    %isOther = arith.cmpi ne, %otherPart, %none : i32
    %isLink = arith.andi %isTagged, %isOther : i1
    %isOwn = arith.cmpi eq, %isLink, %notLinked : i1
    %isInside = arith.andi %isNamed, %isOwn : i1
    %isChild = arith.andi %isDirectory, %isInside : i1
    %writeSlot = llvm.getelementptr %data[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %fileTime = llvm.load %writeSlot {alignment = 4 : i64} : !llvm.ptr -> i64
    %since = arith.subi %fileTime, %epoch : i64
    %ticks = arith.sitofp %since : i64 to f64
    %seconds = arith.divf %ticks, %perSecond : f64
    %isParent = arith.xori %isDotName, %isSelf : i1
    %own = arith.select %isParent, %zero, %seconds : f64
    %later = arith.maximumf %newest, %own : f64
    cf.cond_br %isChild, ^nested(%later : f64), ^next(%later : f64)
  ^nested(%before: f64):
    %nameBits = func.call @strict_text_from(%fileName) : (!llvm.ptr) -> f64
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_bits(%emptyText) : (!llvm.ptr) -> f64
    %copied = func.call @strict_text_concat(%nameBits, %empty) : (f64, f64) -> f64
    %full = func.call @strict_path_join(%path, %copied) : (f64, f64) -> f64
    %inner = func.call @strict_directory_newest_tree_listed(%self, %full) : (f64, f64) -> f64
    %deeper = arith.maximumf %before, %inner : f64
    cf.br ^next(%deeper : f64)
  ^next(%current: f64):
    %more = func.call @strict_find_next(%handle, %data) : (!llvm.ptr, !llvm.ptr) -> i32
    %hasMore = arith.cmpi ne, %more, %none : i32
    cf.cond_br %hasMore, ^entry(%current : f64), ^close(%current : f64)
  ^close(%all: f64):
    %closed = llvm.call @FindClose(%handle) : (!llvm.ptr) -> i32
    cf.br ^done(%all : f64)
  ^done(%result: f64):
    return %result : f64
  }
  // the last name of a path like the disk spells it, found without listing its folder; the given one when it is missing
  func.func private @strict_directory_spell(%self: f64, %path: f64) -> f64 {
    %size = arith.constant 1088 : i64
    %invalidHandle = arith.constant -1 : i64
    %searchText = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %data = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %handle = func.call @strict_find_first(%searchText, %data) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %handleValue = llvm.ptrtoint %handle : !llvm.ptr to i64
    %failed = arith.cmpi eq, %handleValue, %invalidHandle : i64
    cf.cond_br %failed, ^missing, ^found
  ^missing:
    %given = func.call @strict_path_last(%path) : (f64) -> f64
    return %given : f64
  ^found:
    %closed = llvm.call @FindClose(%handle) : (!llvm.ptr) -> i32
    %fileName = llvm.getelementptr %data[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %name = func.call @strict_text_from(%fileName) : (!llvm.ptr) -> f64
    return %name : f64
  }
  func.func private @strict_directory_directories_listed(%self: f64, %path: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %four = arith.constant 4.0 : f64
    %size = arith.constant 1088 : i64
    %invalidHandle = arith.constant -1 : i64
    %directoryFlag = arith.constant 16 : i32
    %none = arith.constant 0 : i32
    %anyTextLengths = llvm.mlir.addressof @strict_any_file : !llvm.ptr
    %anyText = llvm.getelementptr %anyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %any = func.call @strict_bits(%anyText) : (!llvm.ptr) -> f64
    %search = func.call @strict_path_join(%path, %any) : (f64, f64) -> f64
    %searchText = func.call @strict_named(%search) : (f64) -> !llvm.ptr
    %data = func.call @strict_alloc_text(%size) : (i64) -> !llvm.ptr
    %created = func.call @strict_list_new(%four, %zero) : (f64, f64) -> f64
    %handle = func.call @strict_find_first(%searchText, %data) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %handleValue = llvm.ptrtoint %handle : !llvm.ptr to i64
    %failed = arith.cmpi eq, %handleValue, %invalidHandle : i64
    cf.cond_br %failed, ^done(%created : f64), ^entry(%created : f64)
  ^entry(%found: f64):
    %attributes = llvm.load %data : !llvm.ptr -> i32
    %masked = arith.andi %attributes, %directoryFlag : i32
    %isDirectory = arith.cmpi ne, %masked, %none : i32
    %fileName = llvm.getelementptr %data[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %isDotName = func.call @strict_is_dot_name(%fileName) : (!llvm.ptr) -> i1
    %notDot = arith.xori %isDotName, %isDirectory : i1
    %take = arith.andi %isDirectory, %notDot : i1
    cf.cond_br %take, ^add(%found : f64), ^next(%found : f64)
  ^add(%before: f64):
    %nameBits = func.call @strict_text_from(%fileName) : (!llvm.ptr) -> f64
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_bits(%emptyText) : (!llvm.ptr) -> f64
    %copied = func.call @strict_text_concat(%nameBits, %empty) : (f64, f64) -> f64
    %full = func.call @strict_path_join(%path, %copied) : (f64, f64) -> f64
    %added = func.call @strict_list_add(%before, %full) : (f64, f64) -> f64
    cf.br ^next(%added : f64)
  ^next(%current: f64):
    %more = func.call @strict_find_next(%handle, %data) : (!llvm.ptr, !llvm.ptr) -> i32
    %hasMore = arith.cmpi ne, %more, %none : i32
    cf.cond_br %hasMore, ^entry(%current : f64), ^close(%current : f64)
  ^close(%all: f64):
    %closed = llvm.call @FindClose(%handle) : (!llvm.ptr) -> i32
    cf.br ^done(%all : f64)
  ^done(%result: f64):
    return %result : f64
  }
  llvm.mlir.global internal constant @strict_windows("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00Windows\00") : !llvm.array<24 x i8>
  llvm.mlir.global internal constant @strict_path_variable("\04\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00PATH\00") : !llvm.array<21 x i8>
  llvm.mlir.global internal constant @strict_exe_extension("\04\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00.exe\00") : !llvm.array<21 x i8>
  llvm.mlir.global internal constant @strict_pipe_process("\\\\.\\pipe\\strict-%x\00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_pipe_number("-%x\00") : !llvm.array<4 x i8>
  llvm.mlir.global internal @strict_pipe_count(0 : i32) : i32
  llvm.mlir.global internal constant @strict_quote_space("\02\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\22 \00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_start_failed("\10\00\00\00\00\00\00\00\10\00\00\00\00\00\00\00could not start \00") : !llvm.array<33 x i8>
  // tools and downloads stop after 10 minutes (30 s stopped clang in parallel builds and model downloads)
  llvm.mlir.global internal constant @strict_timed_out("\09\00\00\00\00\00\00\00\09\00\00\00\00\00\00\00timed out\00") : !llvm.array<26 x i8>
  // LOCALE_SNAME (0x5c) of the user's default locale (0x400), like de-DE; an empty text when Windows has none
  func.func private @strict_system_locale(%self: f64) -> f64 {
    %size = arith.constant 96 : i64
    %limit = arith.constant 85 : i32
    %user = arith.constant 1024 : i32
    %name = arith.constant 92 : i32
    %buffer = func.call @strict_text_room(%size) : (i64) -> !llvm.ptr
    %terminator = arith.constant 0 : i8
    llvm.store %terminator, %buffer : i8, !llvm.ptr
    %written = llvm.call @GetLocaleInfoA(%user, %name, %buffer, %limit) : (i32, i32, !llvm.ptr, i32) -> i32
    %result = func.call @strict_text_sealed(%buffer) : (!llvm.ptr) -> f64
    return %result : f64
  }
  func.func private @strict_process_operatingsystem(%self: f64) -> f64 {
    %nameLengths = llvm.mlir.addressof @strict_windows : !llvm.ptr
    %name = llvm.getelementptr %nameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %result = func.call @strict_bits(%name) : (!llvm.ptr) -> f64
    return %result : f64
  }
  func.func private @strict_process_current(%self: f64) -> f64 {
    %usual = arith.constant 1024 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    cf.br ^sized(%usual : i64)
  ^sized(%size: i64):
    %limit = arith.trunci %size : i64 to i32
    %path = func.call @strict_text_room(%size) : (i64) -> !llvm.ptr
    %length = llvm.call @GetModuleFileNameA(%null, %path, %limit) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %index = arith.extui %length : i32 to i64
    %isCut = arith.cmpi uge, %index, %size : i64
    %twice = arith.addi %size, %size : i64
    cf.cond_br %isCut, ^sized(%twice : i64), ^read
  ^read:
    %end = llvm.getelementptr %path[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %terminator = arith.constant 0 : i8
    llvm.store %terminator, %end : i8, !llvm.ptr
    %result = func.call @strict_text_sealed(%path) : (!llvm.ptr) -> f64
    return %result : f64
  }
  llvm.func @_time64(!llvm.ptr) -> i64
  llvm.func @QueryPerformanceCounter(!llvm.ptr) -> i32
  llvm.func @QueryPerformanceFrequency(!llvm.ptr) -> i32
  llvm.func @GetCurrentThread() -> !llvm.ptr
  llvm.func @GetThreadTimes(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  // seconds this thread ran on a core (kernel and user time in 100 ns), what a collection really cost while cores were shared
  // the cycles this thread ran (QueryThreadCycleTime) at the rate of the cycle counter since the start: GetThreadTimes
  // only moves in 15.6 ms clock ticks, a 5 ms collection counted as 0 or 15.6 ms; the first 10 ms still use it
  llvm.func @QueryThreadCycleTime(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @GetCurrentThreadId() -> i32
  llvm.func @OpenThread(i32, i32, i32) -> !llvm.ptr
  func.func private @strict_thread_seconds() -> f64 {
    %current = llvm.call @GetCurrentThread() : () -> !llvm.ptr
    %seconds = func.call @strict_thread_handle_seconds(%current) : (!llvm.ptr) -> f64
    return %seconds : f64
  }
  // a handle to the current thread other threads can read the run time of (a unit test's watchdog), 0 when not opened
  func.func private @strict_thread_clock() -> i64 {
    %limitedQuery = arith.constant 2048 : i32
    %noInherit = arith.constant 0 : i32
    %id = llvm.call @GetCurrentThreadId() : () -> i32
    %handle = llvm.call @OpenThread(%limitedQuery, %noInherit, %id) : (i32, i32, i32) -> !llvm.ptr
    %token = llvm.ptrtoint %handle : !llvm.ptr to i64
    return %token : i64
  }
  func.func private @strict_thread_clock_seconds(%token: i64) -> f64 {
    %handle = llvm.inttoptr %token : i64 to !llvm.ptr
    %seconds = func.call @strict_thread_handle_seconds(%handle) : (!llvm.ptr) -> f64
    return %seconds : f64
  }
  func.func private @strict_thread_handle_seconds(%thread: !llvm.ptr) -> f64 {
    %one = arith.constant 1 : i64
    %now = func.call @strict_clock() : () -> f64
    %startedSlot = llvm.mlir.addressof @strict_started : !llvm.ptr
    %started = llvm.load %startedSlot : !llvm.ptr -> f64
    %elapsed = arith.subf %now, %started : f64
    %calibrated = arith.constant 0.01 : f64
    %isCalibrated = arith.cmpf oge, %elapsed, %calibrated : f64
    cf.cond_br %isCalibrated, ^cycles, ^ticks
  ^cycles:
    %cyclesSlot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %queried = llvm.call @QueryThreadCycleTime(%thread, %cyclesSlot) : (!llvm.ptr, !llvm.ptr) -> i32
    %cycles = llvm.load %cyclesSlot : !llvm.ptr -> i64
    %counter = llvm.call_intrinsic "llvm.readcyclecounter"() : () -> i64
    %startedCyclesSlot = llvm.mlir.addressof @strict_started_cycles : !llvm.ptr
    %startedCycles = llvm.load %startedCyclesSlot : !llvm.ptr -> i64
    %passed = arith.subi %counter, %startedCycles : i64
    %passedFloat = arith.uitofp %passed : i64 to f64
    %rate = arith.divf %passedFloat, %elapsed : f64
    %cyclesFloat = arith.uitofp %cycles : i64 to f64
    %ran = arith.divf %cyclesFloat, %rate : f64
    return %ran : f64
  ^ticks:
    %four = arith.constant 4 : i64
    %times = llvm.alloca %four x i64 : (i64) -> !llvm.ptr
    %exitSlot = llvm.getelementptr %times[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %kernelSlot = llvm.getelementptr %times[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %userSlot = llvm.getelementptr %times[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %read = llvm.call @GetThreadTimes(%thread, %times, %exitSlot, %kernelSlot, %userSlot) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %kernel = llvm.load %kernelSlot : !llvm.ptr -> i64
    %user = llvm.load %userSlot : !llvm.ptr -> i64
    %ticks = arith.addi %kernel, %user : i64
    %ticksFloat = arith.uitofp %ticks : i64 to f64
    %perSecond = arith.constant 1.0e7 : f64
    %seconds = arith.divf %ticksFloat, %perSecond : f64
    return %seconds : f64
  }
  // TickCountQuad of KUSER_SHARED_DATA, which every process can read at this address: it moves on every 15.6 ms and costs
  // one load, GetTickCount64 reads the same
  func.func private @strict_tick() -> i64 attributes {llvm.passthrough = ["alwaysinline"]} {
    %shared = arith.constant 2147353376 : i64
    %slot = llvm.inttoptr %shared : i64 to !llvm.ptr
    %tick = llvm.load volatile %slot : !llvm.ptr -> i64
    return %tick : i64
  }
  func.func private @strict_clock() -> f64 {
    %one = arith.constant 1 : i64
    %counter = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %frequency = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %counted = llvm.call @QueryPerformanceCounter(%counter) : (!llvm.ptr) -> i32
    %measured = llvm.call @QueryPerformanceFrequency(%frequency) : (!llvm.ptr) -> i32
    %ticks = llvm.load %counter : !llvm.ptr -> i64
    %perSecond = llvm.load %frequency : !llvm.ptr -> i64
    %ticksFloat = arith.sitofp %ticks : i64 to f64
    %perSecondFloat = arith.sitofp %perSecond : i64 to f64
    %seconds = arith.divf %ticksFloat, %perSecondFloat : f64
    return %seconds : f64
  }
  llvm.func @QueryUnbiasedInterruptTime(!llvm.ptr) -> i32
  // the time the machine was awake (interrupt time without sleep and hibernation, 100 ns ticks), for the command limit
  func.func private @strict_awake_clock() -> f64 {
    %one = arith.constant 1 : i64
    %slot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %read = llvm.call @QueryUnbiasedInterruptTime(%slot) : (!llvm.ptr) -> i32
    %ticks = llvm.load %slot : !llvm.ptr -> i64
    %ticksFloat = arith.uitofp %ticks : i64 to f64
    %perSecond = arith.constant 1.0e7 : f64
    %seconds = arith.divf %ticksFloat, %perSecond : f64
    return %seconds : f64
  }
  llvm.func @GetSystemTimePreciseAsFileTime(!llvm.ptr)
  func.func private @strict_time_now(%self: f64) -> f64 {
    %one = arith.constant 1 : i64
    %slot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    llvm.call @GetSystemTimePreciseAsFileTime(%slot) : (!llvm.ptr) -> ()
    %fileTime = llvm.load %slot : !llvm.ptr -> i64
    %epoch = arith.constant 116444736000000000 : i64
    %since = arith.subi %fileTime, %epoch : i64
    %ticks = arith.sitofp %since : i64 to f64
    %perSecond = arith.constant 1.0e7 : f64
    %seconds = arith.divf %ticks, %perSecond : f64
    return %seconds : f64
  }
  func.func private @strict_random_seed() -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %now = llvm.call @_time64(%null) : (!llvm.ptr) -> i64
    %one = arith.constant 1 : i64
    %slot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %address = llvm.ptrtoint %slot : !llvm.ptr to i64
    %mixed = arith.xori %now, %address : i64
    return %mixed : i64
  }
  llvm.func @MoveFileExA(!llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.func @GetLastError() -> i32
  // true after a short wait when the last file call failed with access denied or the other given error, which another
  // process briefly causes by holding or deleting the file (a reader or a scanner), up to 50 attempts
  func.func private @strict_file_retried(%attempt: i32, %otherError: i32) -> i1 {
    %error = llvm.call @GetLastError() : () -> i32
    %accessDenied = arith.constant 5 : i32
    %attempts = arith.constant 50 : i32
    %once = arith.constant 1 : i32
    %isDenied = arith.cmpi eq, %error, %accessDenied : i32
    %isOther = arith.cmpi eq, %error, %otherError : i32
    %isHeld = arith.ori %isDenied, %isOther : i1
    %isLeft = arith.cmpi ult, %attempt, %attempts : i32
    %isRetried = arith.andi %isHeld, %isLeft : i1
    cf.cond_br %isRetried, ^wait, ^done
  ^wait:
    llvm.call @Sleep(%once) : (i32) -> ()
    cf.br ^done
  ^done:
    return %isRetried : i1
  }
  // true when name is a folder or read-only: no attempt ever opens it for writing, a file that is just replaced or
  // deleted answers with other attributes or none
  func.func private @strict_file_unwritable(%name: !llvm.ptr) -> i1 {
    %missing = arith.constant -1 : i32
    %folderOrReadOnly = arith.constant 17 : i32
    %none = arith.constant 0 : i32
    %attributes = llvm.call @GetFileAttributesA(%name) : (!llvm.ptr) -> i32
    %isFound = arith.cmpi ne, %attributes, %missing : i32
    %refusing = arith.andi %attributes, %folderOrReadOnly : i32
    %isRefusing = arith.cmpi ne, %refusing, %none : i32
    %isUnwritable = arith.andi %isFound, %isRefusing : i1
    return %isUnwritable : i1
  }
  // true after a short wait when name did not open for writing because another process (a reader or a scanner) holds it
  func.func private @strict_file_held(%attempt: i32, %name: !llvm.ptr) -> i1 {
    %true = arith.constant true
    %sharingViolation = arith.constant 32 : i32
    %isAgain = func.call @strict_file_retried(%attempt, %sharingViolation) : (i32, i32) -> i1
    cf.cond_br %isAgain, ^judged, ^done(%isAgain : i1)
  ^judged:
    %isUnwritable = func.call @strict_file_unwritable(%name) : (!llvm.ptr) -> i1
    %isWritable = arith.xori %isUnwritable, %true : i1
    cf.br ^done(%isWritable : i1)
  ^done(%result: i1):
    return %result : i1
  }
  llvm.func @SetFileInformationByHandle(!llvm.ptr, i32, !llvm.ptr, i32) -> i32
  // replaces newName in one step: others find the old or the new file there (a busy NTFS still shows none once in about
  // 30000 reads), with MoveFileEx one open in five is refused; false when a reader does not share it or it is not supported
  func.func private @strict_file_replaced(%name: !llvm.ptr, %newName: !llvm.ptr) -> i1 {
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %deleteAccess = arith.constant 1114112 : i32
    %allShare = arith.constant 7 : i32
    %openExisting = arith.constant 3 : i32
    %folderOrLink = arith.constant 35651584 : i32
    %handle = llvm.call @CreateFileA(%name, %deleteAccess, %allShare, %null, %openExisting, %folderOrLink, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    %address = llvm.ptrtoint %handle : !llvm.ptr to i64
    %invalid = arith.constant -1 : i64
    %isOpened = arith.cmpi ne, %address, %invalid : i64
    cf.cond_br %isOpened, ^widen, ^done(%false : i1)
  ^widen:
    %newBytes = llvm.call @strlen(%newName) : (!llvm.ptr) -> i64
    %step = arith.constant 1 : i64
    %tailBytes = arith.constant 32 : i64
    %doubled = arith.shli %newBytes, %step : i64
    %roomBytes = arith.addi %doubled, %tailBytes : i64
    %rename = llvm.alloca %roomBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %wide = llvm.getelementptr %rename[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %none = arith.constant 0 : i32
    %untilZero = arith.constant -1 : i32
    %wideCount = arith.addi %newBytes, %step : i64
    %wideRoom = arith.trunci %wideCount : i64 to i32
    %length = llvm.call @MultiByteToWideChar(%none, %none, %newName, %untilZero, %wide, %wideRoom) : (i32, i32, !llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %isShort = arith.cmpi sgt, %length, %none : i32
    cf.cond_br %isShort, ^replace, ^close(%false : i1)
  ^replace:
    %replaceInOneStep = arith.constant 3 : i64
    %lengthSlot = llvm.getelementptr %rename[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %rootSlot = llvm.getelementptr %rename[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %one = arith.constant 1 : i32
    %characters = arith.subi %length, %one : i32
    %nameBytes = arith.shli %characters, %one : i32
    llvm.store %replaceInOneStep, %rename : i64, !llvm.ptr
    llvm.store %null, %rootSlot : !llvm.ptr, !llvm.ptr
    llvm.store %nameBytes, %lengthSlot : i32, !llvm.ptr
    %headBytes = arith.constant 24 : i32
    %bytes = arith.addi %nameBytes, %headBytes : i32
    %renameInfoEx = arith.constant 22 : i32
    %set = llvm.call @SetFileInformationByHandle(%handle, %renameInfoEx, %rename, %bytes) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %isSet = arith.cmpi ne, %set, %none : i32
    cf.br ^close(%isSet : i1)
  ^close(%isReplaced: i1):
    %closed = llvm.call @CloseHandle(%handle) : (!llvm.ptr) -> i32
    cf.br ^done(%isReplaced : i1)
  ^done(%result: i1):
    return %result : i1
  }
  // adds the bytes at the end of the file in one step: the system puts them behind what other processes wrote until then;
  // 0 when all are written, 1 when the file did not open and 2 when the disk took a part only
  func.func private @strict_file_appended(%name: !llvm.ptr, %data: !llvm.ptr, %bytes: i64) -> i32 {
    %done = arith.constant 0 : i32
    %step = arith.constant 1 : i32
    %short = arith.constant 2 : i32
    %nothing = arith.constant 0 : i64
    %single = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %appendOnly = arith.constant 1048580 : i32
    %allShare = arith.constant 7 : i32
    %openAlways = arith.constant 4 : i32
    %normal = arith.constant 128 : i32
    %sharingViolation = arith.constant 32 : i32
    %invalid = arith.constant -1 : i64
    %chunk = arith.constant 1073741824 : i64
    %writtenSlot = llvm.alloca %single x i32 : (i64) -> !llvm.ptr
    cf.br ^open(%done : i32)
  ^open(%attempt: i32):
    %handle = llvm.call @CreateFileA(%name, %appendOnly, %allShare, %null, %openAlways, %normal, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    %address = llvm.ptrtoint %handle : !llvm.ptr to i64
    %isOpened = arith.cmpi ne, %address, %invalid : i64
    cf.cond_br %isOpened, ^left(%nothing : i64), ^refused
  ^refused:
    %next = arith.addi %attempt, %step : i32
    %isAgain = func.call @strict_file_retried(%next, %sharingViolation) : (i32, i32) -> i1
    cf.cond_br %isAgain, ^judged, ^unopened
  ^judged:
    %isUnwritable = func.call @strict_file_unwritable(%name) : (!llvm.ptr) -> i1
    cf.cond_br %isUnwritable, ^unopened, ^open(%next : i32)
  ^unopened:
    return %step : i32
  ^left(%at: i64):
    %rest = arith.subi %bytes, %at : i64
    %hasRest = arith.cmpi sgt, %rest, %nothing : i64
    cf.cond_br %hasRest, ^write, ^close(%done : i32)
  ^write:
    %size = arith.minsi %rest, %chunk : i64
    %size32 = arith.trunci %size : i64 to i32
    %from = llvm.getelementptr %data[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %done, %writtenSlot : i32, !llvm.ptr
    %stored = llvm.call @WriteFile(%handle, %from, %size32, %writtenSlot, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    %written = llvm.load %writtenSlot : !llvm.ptr -> i32
    %isStored = arith.cmpi ne, %stored, %done : i32
    %isWhole = arith.cmpi eq, %written, %size32 : i32
    %isFine = arith.andi %isStored, %isWhole : i1
    %until = arith.addi %at, %size : i64
    cf.cond_br %isFine, ^left(%until : i64), ^close(%short : i32)
  ^close(%state: i32):
    %closed = llvm.call @CloseHandle(%handle) : (!llvm.ptr) -> i32
    return %state : i32
  }
  // true when no file is left at name, a missing one too: retried briefly while another process (a reader or a scanner)
  // holds it open or a program that just ended still holds its own file, a folder and a read-only file are refused at once
  func.func private @strict_file_removed(%name: !llvm.ptr) -> i1 {
    %true = arith.constant true
    %false = arith.constant false
    %none = arith.constant 0 : i32
    %once = arith.constant 1 : i32
    %missing = arith.constant -1 : i32
    %sharingViolation = arith.constant 32 : i32
    cf.br ^try(%none : i32)
  ^try(%attempt: i32):
    %deleted = llvm.call @DeleteFileA(%name) : (!llvm.ptr) -> i32
    %isDeleted = arith.cmpi ne, %deleted, %none : i32
    cf.cond_br %isDeleted, ^done(%true : i1), ^refused
  ^refused:
    %next = arith.addi %attempt, %once : i32
    %isAgain = func.call @strict_file_retried(%next, %sharingViolation) : (i32, i32) -> i1
    %attributes = llvm.call @GetFileAttributesA(%name) : (!llvm.ptr) -> i32
    %isMissing = arith.cmpi eq, %attributes, %missing : i32
    cf.cond_br %isMissing, ^done(%true : i1), ^judged
  ^judged:
    %isUnwritable = func.call @strict_file_unwritable(%name) : (!llvm.ptr) -> i1
    %isOpen = arith.xori %isUnwritable, %true : i1
    %isTried = arith.andi %isAgain, %isOpen : i1
    cf.cond_br %isTried, ^try(%next : i32), ^done(%false : i1)
  ^done(%result: i1):
    return %result : i1
  }
  // replaces newPath, retried briefly while another process (a reader or a scanner) still holds or deletes it
  func.func private @strict_file_rename(%path: f64, %newPath: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %replacing = arith.constant 1 : i32
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %newName = func.call @strict_named(%newPath) : (f64) -> !llvm.ptr
    %failed = arith.constant 0 : i32
    %sharingViolation = arith.constant 32 : i32
    cf.br ^try(%failed : i32)
  ^try(%attempt: i32):
    %isReplaced = func.call @strict_file_replaced(%name, %newName) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %isReplaced, ^done, ^refused
  ^refused:
    %again = arith.addi %attempt, %replacing : i32
    %isAgain = func.call @strict_file_retried(%again, %sharingViolation) : (i32, i32) -> i1
    cf.cond_br %isAgain, ^try(%again : i32), ^classic
  ^classic:
    %attempts = arith.constant 50 : i32
    %isUnable = arith.cmpi slt, %again, %attempts : i32
    cf.cond_br %isUnable, ^move(%attempt : i32), ^unmoved
  ^move(%tried: i32):
    %moved = llvm.call @MoveFileExA(%name, %newName, %replacing) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %isMoved = arith.cmpi ne, %moved, %failed : i32
    cf.cond_br %isMoved, ^done, ^failed
  ^failed:
    %next = arith.addi %tried, %replacing : i32
    %isRetried = func.call @strict_file_retried(%next, %sharingViolation) : (i32, i32) -> i1
    cf.cond_br %isRetried, ^move(%next : i32), ^unmoved
  ^unmoved:
    %error = func.call @strict_file_unrenamed(%path) : (f64) -> f64
    return %error : f64
  ^done:
    return %zero : f64
  }
  llvm.mlir.global internal constant @strict_crash_suffix("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00.crash.txt\00") : !llvm.array<27 x i8>
  llvm.mlir.global internal constant @strict_crash_mode("\02\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00wb\00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_dialog_library("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00user32.dll\00") : !llvm.array<27 x i8>
  llvm.mlir.global internal constant @strict_dialog_symbol("\0B\00\00\00\00\00\00\00\0B\00\00\00\00\00\00\00MessageBoxA\00") : !llvm.array<28 x i8>
  llvm.mlir.global internal constant @strict_dialog_title("\11\00\00\00\00\00\00\00\11\00\00\00\00\00\00\00Application error\00") : !llvm.array<34 x i8>
  llvm.mlir.global internal constant @strict_dialog_written("\26\00\00\00\00\00\00\00\26\00\00\00\00\00\00\00%.*s%s\0AThe full error message is in %s\00") : !llvm.array<55 x i8>
  llvm.mlir.global internal constant @strict_dialog_unwritten("\38\00\00\00\00\00\00\00\38\00\00\00\00\00\00\00%.*s%s\0AThe full error message could not be written to %s\00") : !llvm.array<73 x i8>
  llvm.mlir.global internal constant @strict_dialog_cut("\06\00\00\00\00\00\00\00\06\00\00\00\00\00\00\00\0A  ...\00") : !llvm.array<23 x i8>
  llvm.func @strict_error_dialog(%text: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %libraryNameLengths = llvm.mlir.addressof @strict_dialog_library : !llvm.ptr
    %libraryName = llvm.getelementptr %libraryNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %library = llvm.call @LoadLibraryA(%libraryName) : (!llvm.ptr) -> !llvm.ptr
    %symbolLengths = llvm.mlir.addressof @strict_dialog_symbol : !llvm.ptr
    %symbol = llvm.getelementptr %symbolLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %function = llvm.call @GetProcAddress(%library, %symbol) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %missing = llvm.icmp "eq" %function, %null : !llvm.ptr
    cf.cond_br %missing, ^done, ^show
  ^show:
    %titleLengths = llvm.mlir.addressof @strict_dialog_title : !llvm.ptr
    %title = llvm.getelementptr %titleLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %flags = llvm.mlir.constant(16 : i32) : i32
    %shown = llvm.call %function(%null, %text, %title, %flags) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> i32
    cf.br ^done
  ^done:
    llvm.return
  }
  llvm.func @strict_crash_log(%text: !llvm.ptr) {
    %output = llvm.mlir.constant(-11 : i32) : i32
    %handle = llvm.call @GetStdHandle(%output) : (i32) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %windowed = llvm.icmp "eq" %handle, %null : !llvm.ptr
    cf.cond_br %windowed, ^write, ^done
  ^write:
    %size = llvm.mlir.constant(1100 : i64) : i64
    %path = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %limit = llvm.mlir.constant(1080 : i32) : i32
    %length = llvm.call @GetModuleFileNameA(%null, %path, %limit) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %offset = llvm.zext %length : i32 to i64
    %end = llvm.getelementptr %path[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %suffixLengths = llvm.mlir.addressof @strict_crash_suffix : !llvm.ptr
    %suffix = llvm.getelementptr %suffixLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %suffixBytes = llvm.mlir.constant(11 : i64) : i64
    %appended = llvm.call @memcpy(%end, %suffix, %suffixBytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %modeLengths = llvm.mlir.addressof @strict_crash_mode : !llvm.ptr
    %mode = llvm.getelementptr %modeLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %file = llvm.call @fopen(%path, %mode) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %unopened = llvm.icmp "eq" %file, %null : !llvm.ptr
    %bytes = llvm.call @strlen(%text) : (!llvm.ptr) -> i64
    %unsaved = llvm.mlir.constant(false) : i1
    cf.cond_br %unopened, ^show(%unsaved : i1), ^fill
  ^fill:
    %one = llvm.mlir.constant(1 : i64) : i64
    %written = llvm.call @fwrite(%text, %one, %bytes, %file) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %closed = llvm.call @fclose(%file) : (!llvm.ptr) -> i32
    %complete = llvm.icmp "eq" %written, %bytes : i64
    %closedFine = llvm.mlir.constant(0 : i32) : i32
    %isClosed = llvm.icmp "eq" %closed, %closedFine : i32
    %saved = llvm.and %complete, %isClosed : i1
    cf.br ^show(%saved : i1)
  ^show(%isSaved: i1):
    %mostBytes = llvm.mlir.constant(1500 : i64) : i64
    %shownLimit = llvm.intr.umin(%bytes, %mostBytes) : (i64, i64) -> i64
    %start = llvm.mlir.constant(0 : i64) : i64
    cf.br ^scan(%start, %start : i64, i64)
  ^scan(%index: i64, %lines: i64):
    %inside = llvm.icmp "ult" %index, %shownLimit : i64
    cf.cond_br %inside, ^character, ^cut(%index : i64)
  ^character:
    %at = llvm.getelementptr %text[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %character = llvm.load %at : !llvm.ptr -> i8
    %newline = llvm.mlir.constant(10 : i8) : i8
    %isNewline = llvm.icmp "eq" %character, %newline : i8
    %step = llvm.mlir.constant(1 : i64) : i64
    %next = llvm.add %index, %step : i64
    %counted = llvm.zext %isNewline : i1 to i64
    %nextLines = llvm.add %lines, %counted : i64
    %mostLines = llvm.mlir.constant(20 : i64) : i64
    %isFull = llvm.icmp "eq" %nextLines, %mostLines : i64
    cf.cond_br %isFull, ^cut(%index : i64), ^scan(%next, %nextLines : i64, i64)
  ^cut(%kept: i64):
    %shortened = llvm.icmp "ult" %kept, %bytes : i64
    %cutLengths = llvm.mlir.addressof @strict_dialog_cut : !llvm.ptr
    %marker = llvm.getelementptr %cutLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %nothing = llvm.getelementptr %cutLengths[22] : (!llvm.ptr) -> !llvm.ptr, i8
    %tail = llvm.select %shortened, %marker, %nothing : i1, !llvm.ptr
    %writtenLengths = llvm.mlir.addressof @strict_dialog_written : !llvm.ptr
    %writtenFormat = llvm.getelementptr %writtenLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %unwrittenLengths = llvm.mlir.addressof @strict_dialog_unwritten : !llvm.ptr
    %unwrittenFormat = llvm.getelementptr %unwrittenLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %format = llvm.select %isSaved, %writtenFormat, %unwrittenFormat : i1, !llvm.ptr
    %dialogSize = llvm.mlir.constant(4096 : i64) : i64
    %dialog = llvm.alloca %dialogSize x i8 : (i64) -> !llvm.ptr
    %precision = llvm.trunc %kept : i64 to i32
    %printed = llvm.call @snprintf(%dialog, %dialogSize, %format, %precision, %text, %tail, %path) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    llvm.call @strict_error_dialog(%dialog) : (!llvm.ptr) -> ()
    cf.br ^done
  ^done:
    llvm.return
  }
  llvm.func @AddVectoredExceptionHandler(i32, !llvm.ptr) -> !llvm.ptr
  llvm.func @SetThreadStackGuarantee(!llvm.ptr) -> i32
  llvm.func @ExitProcess(i32)
  llvm.mlir.global internal constant @strict_overflow_text("\58\00\00\00\00\00\00\00\58\00\00\00\00\00\00\00Error: StackOverflow, methods called each other without end until the stack was used up\0A\00") : !llvm.array<105 x i8>
  // STRICT_FAULTS names a file, a strict that runs tests and builds sets it for its children: an access violation adds
  // its code, the address it touched, its thread, its process and whether the process was ending already, then the
  // places on its stack as offset and module. Nothing here needs the C library, which is gone when a process ends
  llvm.func @GetEnvironmentVariableA(!llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.func @K32GetMappedFileNameA(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.mlir.global internal constant @strict_fault_switch("\0D\00\00\00\00\00\00\00\0D\00\00\00\00\00\00\00STRICT_FAULTS\00") : !llvm.array<30 x i8>
  llvm.mlir.global internal @strict_fault_ending(0 : i64) : i64
  llvm.func @strict_fault_leaving() {
    %one = llvm.mlir.constant(1 : i64) : i64
    %slot = llvm.mlir.addressof @strict_fault_ending : !llvm.ptr
    llvm.store %one, %slot : i64, !llvm.ptr
    llvm.return
  }
  func.func private @strict_fault_digits(%line: !llvm.ptr, %at: i64, %value: i64) -> i64 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %four = arith.constant 4 : i64
    %nine = arith.constant 9 : i64
    %count = arith.constant 16 : i64
    %low = arith.constant 15 : i64
    %figure = arith.constant 48 : i64
    %letter = arith.constant 87 : i64
    cf.br ^digit(%zero : i64)
  ^digit(%index: i64):
    %more = arith.cmpi slt, %index, %count : i64
    cf.cond_br %more, ^write, ^done
  ^write:
    %left = arith.subi %low, %index : i64
    %shift = arith.muli %left, %four : i64
    %shifted = arith.shrui %value, %shift : i64
    %part = arith.andi %shifted, %low : i64
    %isLetter = arith.cmpi sgt, %part, %nine : i64
    %start = arith.select %isLetter, %letter, %figure : i64
    %sum = arith.addi %part, %start : i64
    %character = arith.trunci %sum : i64 to i8
    %place = arith.addi %at, %index : i64
    %slot = llvm.getelementptr %line[%place] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %character, %slot : i8, !llvm.ptr
    %next = arith.addi %index, %one : i64
    cf.br ^digit(%next : i64)
  ^done:
    %end = arith.addi %at, %count : i64
    %space = arith.constant 32 : i8
    %spaceSlot = llvm.getelementptr %line[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %space, %spaceSlot : i8, !llvm.ptr
    %result = arith.addi %end, %one : i64
    return %result : i64
  }
  func.func private @strict_fault_place(%line: !llvm.ptr, %at: i64, %address: i64) -> i64 {
    %one = arith.constant 1 : i64
    %words = arith.constant 6 : i64
    %bytes = arith.constant 48 : i64
    %none = arith.constant 0 : i64
    %info = llvm.alloca %words x i64 : (i64) -> !llvm.ptr
    %baseSlot = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %none, %baseSlot : i64, !llvm.ptr
    %pointer = llvm.inttoptr %address : i64 to !llvm.ptr
    %got = llvm.call @VirtualQuery(%pointer, %info, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %base = llvm.load %baseSlot : !llvm.ptr -> i64
    %offset = arith.subi %address, %base : i64
    %named = func.call @strict_fault_digits(%line, %at, %offset) : (!llvm.ptr, i64, i64) -> i64
    %name = llvm.getelementptr %line[%named] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %own = arith.constant -1 : i64
    %process = llvm.inttoptr %own : i64 to !llvm.ptr
    %room = arith.constant 300 : i32
    %length = llvm.call @K32GetMappedFileNameA(%process, %pointer, %name, %room) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> i32
    %length64 = arith.extui %length : i32 to i64
    %end = arith.addi %named, %length64 : i64
    %feed = arith.constant 10 : i8
    %feedSlot = llvm.getelementptr %line[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %feed, %feedSlot : i8, !llvm.ptr
    %result = arith.addi %end, %one : i64
    return %result : i64
  }
  func.func private @strict_fault_note(%record: !llvm.ptr) {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pathSize = arith.constant 1100 : i64
    %path = llvm.alloca %pathSize x i8 : (i64) -> !llvm.ptr
    %nameLengths = llvm.mlir.addressof @strict_fault_switch : !llvm.ptr
    %name = llvm.getelementptr %nameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %pathLimit = arith.constant 1080 : i32
    %given = llvm.call @GetEnvironmentVariableA(%name, %path, %pathLimit) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %isNamed = arith.cmpi ult, %given, %pathLimit : i32
    %unset = arith.constant 0 : i32
    %isSet = arith.cmpi ne, %given, %unset : i32
    %isGiven = arith.andi %isNamed, %isSet : i1
    cf.cond_br %isGiven, ^collect, ^done
  ^collect:
    %lineSize = arith.constant 9000 : i64
    %line = llvm.alloca %lineSize x i8 : (i64) -> !llvm.ptr
    %code = llvm.load %record : !llvm.ptr -> i32
    %code64 = arith.extui %code : i32 to i64
    %coded = func.call @strict_fault_digits(%line, %zero, %code64) : (!llvm.ptr, i64, i64) -> i64
    %touchedSlot = llvm.getelementptr %record[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %touched = llvm.load %touchedSlot : !llvm.ptr -> i64
    %aimed = func.call @strict_fault_digits(%line, %coded, %touched) : (!llvm.ptr, i64, i64) -> i64
    %thread = llvm.call @GetCurrentThreadId() : () -> i32
    %thread64 = arith.extui %thread : i32 to i64
    %threaded = func.call @strict_fault_digits(%line, %aimed, %thread64) : (!llvm.ptr, i64, i64) -> i64
    %process = llvm.call @GetCurrentProcessId() : () -> i32
    %process64 = arith.extui %process : i32 to i64
    %owned = func.call @strict_fault_digits(%line, %threaded, %process64) : (!llvm.ptr, i64, i64) -> i64
    %endingSlot = llvm.mlir.addressof @strict_fault_ending : !llvm.ptr
    %ending = llvm.load %endingSlot : !llvm.ptr -> i64
    %headed = func.call @strict_fault_digits(%line, %owned, %ending) : (!llvm.ptr, i64, i64) -> i64
    %feed = arith.constant 10 : i8
    %feedAt = arith.subi %headed, %one : i64
    %feedSlot = llvm.getelementptr %line[%feedAt] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %feed, %feedSlot : i8, !llvm.ptr
    %instructionSlot = llvm.getelementptr %record[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %instruction = llvm.load %instructionSlot : !llvm.ptr -> i64
    %placed = func.call @strict_fault_place(%line, %headed, %instruction) : (!llvm.ptr, i64, i64) -> i64
    %limit = arith.constant 24 : i64
    %frames = llvm.alloca %limit x i64 : (i64) -> !llvm.ptr
    %skipped = arith.constant 0 : i32
    %wanted = arith.constant 24 : i32
    %captured = llvm.call @RtlCaptureStackBackTrace(%skipped, %wanted, %frames, %null) : (i32, i32, !llvm.ptr, !llvm.ptr) -> i16
    %count = arith.extui %captured : i16 to i64
    cf.br ^frame(%zero, %placed : i64, i64)
  ^frame(%index: i64, %at: i64):
    %more = arith.cmpi slt, %index, %count : i64
    cf.cond_br %more, ^add, ^write
  ^add:
    %slot = llvm.getelementptr %frames[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pc = llvm.load %slot : !llvm.ptr -> i64
    %added = func.call @strict_fault_place(%line, %at, %pc) : (!llvm.ptr, i64, i64) -> i64
    %following = arith.addi %index, %one : i64
    cf.br ^frame(%following, %added : i64, i64)
  ^write:
    %appending = arith.constant 4 : i32
    %shareAll = arith.constant 7 : i32
    %always = arith.constant 4 : i32
    %normal = arith.constant 128 : i32
    %file = llvm.call @CreateFileA(%path, %appending, %shareAll, %null, %always, %normal, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    %fileBits = llvm.ptrtoint %file : !llvm.ptr to i64
    %invalid = arith.constant -1 : i64
    %isOpen = arith.cmpi ne, %fileBits, %invalid : i64
    cf.cond_br %isOpen, ^save, ^done
  ^save:
    %size = arith.trunci %at : i64 to i32
    %countSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %written = llvm.call @WriteFile(%file, %line, %size, %countSlot, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    %closed = llvm.call @CloseHandle(%file) : (!llvm.ptr) -> i32
    cf.br ^done
  ^done:
    return
  }
  llvm.func @strict_overflow_handler(%pointers: !llvm.ptr) -> i32 {
    %record = llvm.load %pointers : !llvm.ptr -> !llvm.ptr
    %code = llvm.load %record : !llvm.ptr -> i32
    %overflow = llvm.mlir.constant(-1073741571 : i32) : i32
    %isOverflow = llvm.icmp "eq" %code, %overflow : i32
    cf.cond_br %isOverflow, ^report, ^other
  ^other:
    %violation = llvm.mlir.constant(-1073741819 : i32) : i32
    %isViolation = llvm.icmp "eq" %code, %violation : i32
    %endingSlot = llvm.mlir.addressof @strict_fault_ending : !llvm.ptr
    %ending = llvm.load %endingSlot : !llvm.ptr -> i64
    %running = llvm.mlir.constant(0 : i64) : i64
    %isEnding = llvm.icmp "ne" %ending, %running : i64
    %isNoted = llvm.and %isViolation, %isEnding : i1
    cf.cond_br %isNoted, ^note, ^search
  ^note:
    func.call @strict_fault_note(%record) : (!llvm.ptr) -> ()
    cf.br ^search
  ^report:
    %textLengths = llvm.mlir.addressof @strict_overflow_text : !llvm.ptr
    %text = llvm.getelementptr %textLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %printed = llvm.call @printf(%text) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr) -> i32
    llvm.call @strict_crash_log(%text) : (!llvm.ptr) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %flushed = llvm.call @fflush(%null) : (!llvm.ptr) -> i32
    llvm.call @ExitProcess(%code) : (i32) -> ()
    cf.br ^search
  ^search:
    %continueSearch = llvm.mlir.constant(0 : i32) : i32
    llvm.return %continueSearch : i32
  }
  llvm.func @SetUnhandledExceptionFilter(!llvm.ptr) -> !llvm.ptr
  llvm.mlir.global internal constant @strict_access_text("\79\00\00\00\00\00\00\00\79\00\00\00\00\00\00\00Error: AccessViolation, the program read or wrote memory it does not own (an instance used as a list or a missing value)\0A\00") : !llvm.array<138 x i8>
  llvm.mlir.global internal constant @strict_access_where("\22\00\00\00\00\00\00\00\22\00\00\00\00\00\00\00  at instruction %p, address %llx\0A\00") : !llvm.array<51 x i8>
  // an access violation nothing handled (the driver handles its own first) is reported instead of ending silently
  llvm.func @strict_crash_handler(%pointers: !llvm.ptr) -> i32 {
    %record = llvm.load %pointers : !llvm.ptr -> !llvm.ptr
    %code = llvm.load %record : !llvm.ptr -> i32
    func.call @strict_fault_note(%record) : (!llvm.ptr) -> ()
    %textLengths = llvm.mlir.addressof @strict_access_text : !llvm.ptr
    %text = llvm.getelementptr %textLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %printed = llvm.call @printf(%text) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr) -> i32
    %instructionSlot = llvm.getelementptr %record[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %instruction = llvm.load %instructionSlot : !llvm.ptr -> !llvm.ptr
    %addressSlot = llvm.getelementptr %record[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %address = llvm.load %addressSlot : !llvm.ptr -> i64
    %whereLengths = llvm.mlir.addressof @strict_access_where : !llvm.ptr
    %where = llvm.getelementptr %whereLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %placed = llvm.call @printf(%where, %instruction, %address) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    func.call @strict_places_print() : () -> ()
    func.call @strict_crash_offsets(%instruction) : (!llvm.ptr) -> ()
    llvm.call @strict_crash_log(%text) : (!llvm.ptr) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %flushed = llvm.call @fflush(%null) : (!llvm.ptr) -> i32
    llvm.call @ExitProcess(%code) : (i32) -> ()
    %handled = llvm.mlir.constant(1 : i32) : i32
    llvm.return %handled : i32
  }
  llvm.mlir.global internal constant @strict_offsets_first("\15\00\00\00\00\00\00\00\15\00\00\00\00\00\00\00  code offsets: +%llx\00") : !llvm.array<38 x i8>
  llvm.mlir.global internal constant @strict_offsets_next("\06\00\00\00\00\00\00\00\06\00\00\00\00\00\00\00 +%llx\00") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @strict_offsets_end("\01\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\0A\00") : !llvm.array<18 x i8>
  // the faulting instruction and the return addresses inside this executable as offsets from its start: a crash in
  // runtime code or on a thread without Strict methods is found with the .pdb of a STRICT_SYMBOLS=1 build
  func.func private @strict_crash_offsets(%instruction: !llvm.ptr) {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %limit = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %baseSlot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %handler = llvm.mlir.addressof @strict_crash_handler : !llvm.ptr
    %handlerBits = llvm.ptrtoint %handler : !llvm.ptr to i64
    %handlerEntry = llvm.call @RtlLookupFunctionEntry(%handlerBits, %baseSlot, %null) : (i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %base = llvm.load %baseSlot : !llvm.ptr -> i64
    %faulted = llvm.ptrtoint %instruction : !llvm.ptr to i64
    %faultOffset = arith.subi %faulted, %base : i64
    %firstLengths = llvm.mlir.addressof @strict_offsets_first : !llvm.ptr
    %first = llvm.getelementptr %firstLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %printedFirst = llvm.call @printf(%first, %faultOffset) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i64) -> i32
    %frames = llvm.alloca %limit x i64 : (i64) -> !llvm.ptr
    %skipped = arith.constant 0 : i32
    %wanted = arith.trunci %limit : i64 to i32
    %captured = llvm.call @RtlCaptureStackBackTrace(%skipped, %wanted, %frames, %null) : (i32, i32, !llvm.ptr, !llvm.ptr) -> i16
    %count = arith.extui %captured : i16 to i64
    %nextLengths = llvm.mlir.addressof @strict_offsets_next : !llvm.ptr
    %next = llvm.getelementptr %nextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    cf.br ^frame(%zero : i64)
  ^frame(%at: i64):
    %more = arith.cmpi slt, %at, %count : i64
    cf.cond_br %more, ^lookup, ^done
  ^lookup:
    %slot = llvm.getelementptr %frames[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pc = llvm.load %slot : !llvm.ptr -> i64
    %following = arith.addi %at, %one : i64
    %entry = llvm.call @RtlLookupFunctionEntry(%pc, %baseSlot, %null) : (i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %isCode = llvm.icmp "ne" %entry, %null : !llvm.ptr
    cf.cond_br %isCode, ^owned, ^frame(%following : i64)
  ^owned:
    %frameBase = llvm.load %baseSlot : !llvm.ptr -> i64
    %isOwn = arith.cmpi eq, %frameBase, %base : i64
    cf.cond_br %isOwn, ^print, ^frame(%following : i64)
  ^print:
    %offset = arith.subi %pc, %base : i64
    %printed = llvm.call @printf(%next, %offset) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i64) -> i32
    cf.br ^frame(%following : i64)
  ^done:
    %endLengths = llvm.mlir.addressof @strict_offsets_end : !llvm.ptr
    %end = llvm.getelementptr %endLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %printedEnd = llvm.call @printf(%end) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr) -> i32
    return
  }
  llvm.func @GetCurrentThreadStackLimits(!llvm.ptr, !llvm.ptr)
  func.func private @strict_stack_lowest(%stack: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i64
    %low = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %high = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    llvm.call @GetCurrentThreadStackLimits(%low, %high) : (!llvm.ptr, !llvm.ptr) -> ()
    %lowest = llvm.load %low : !llvm.ptr -> i64
    return %lowest : i64
  }
  func.func private @strict_guard() {
    %first = arith.constant 1 : i32
    %handler = llvm.mlir.addressof @strict_overflow_handler : !llvm.ptr
    %added = llvm.call @AddVectoredExceptionHandler(%first, %handler) : (i32, !llvm.ptr) -> !llvm.ptr
    %crashHandler = llvm.mlir.addressof @strict_crash_handler : !llvm.ptr
    %previousFilter = llvm.call @SetUnhandledExceptionFilter(%crashHandler) : (!llvm.ptr) -> !llvm.ptr
    %leaving = llvm.mlir.addressof @strict_fault_leaving : !llvm.ptr
    %registered = llvm.call @atexit(%leaving) : (!llvm.ptr) -> i32
    %one = arith.constant 1 : i64
    %reserve = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %bytes = arith.constant 65536 : i32
    llvm.store %bytes, %reserve : i32, !llvm.ptr
    %guaranteed = llvm.call @SetThreadStackGuarantee(%reserve) : (!llvm.ptr) -> i32
    func.call @strict_unthrottled() : () -> ()
    func.call @strict_console_spelled() : () -> ()
    return
  }
  llvm.func @GetConsoleMode(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @SetConsoleOutputCP(i32) -> i32
  // texts are UTF-8, a console window showed letters outside of ASCII in its old code page
  func.func private @strict_console_spelled() {
    %one = arith.constant 1 : i64
    %none = arith.constant 0 : i32
    %output = arith.constant -11 : i32
    %utf8 = arith.constant 65001 : i32
    %mode = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %handle = llvm.call @GetStdHandle(%output) : (i32) -> !llvm.ptr
    %asked = llvm.call @GetConsoleMode(%handle, %mode) : (!llvm.ptr, !llvm.ptr) -> i32
    %isConsole = arith.cmpi ne, %asked, %none : i32
    cf.cond_br %isConsole, ^console, ^done
  ^console:
    %changed = llvm.call @SetConsoleOutputCP(%utf8) : (i32) -> i32
    cf.br ^done
  ^done:
    return
  }
  llvm.func @GetCurrentProcess() -> !llvm.ptr
  llvm.func @SetProcessInformation(!llvm.ptr, i32, !llvm.ptr, i32) -> i32
  // execution speed throttling (EcoQoS) off: started from a background console Windows ran the program on its efficiency
  // cores (MossImage loaded Moss in 6.1-7.4 instead of 3.2-3.3 s)
  func.func private @strict_unthrottled() {
    %three = arith.constant 3 : i64
    %throttling = llvm.alloca %three x i32 : (i64) -> !llvm.ptr
    %version = arith.constant 1 : i32
    %executionSpeed = arith.constant 1 : i32
    %off = arith.constant 0 : i32
    llvm.store %version, %throttling : i32, !llvm.ptr
    %controlSlot = llvm.getelementptr %throttling[1] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %executionSpeed, %controlSlot : i32, !llvm.ptr
    %stateSlot = llvm.getelementptr %throttling[2] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %off, %stateSlot : i32, !llvm.ptr
    %process = llvm.call @GetCurrentProcess() : () -> !llvm.ptr
    %powerThrottling = arith.constant 4 : i32
    %bytes = arith.constant 12 : i32
    %unthrottled = llvm.call @SetProcessInformation(%process, %powerThrottling, %throttling, %bytes) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
    return
  }
  func.func private @strict_file_size(%name: !llvm.ptr) -> i64 {
    %dataSize = arith.constant 40 : i64
    %data = llvm.alloca %dataSize x i8 : (i64) -> !llvm.ptr
    %standard = arith.constant 0 : i32
    %found = llvm.call @GetFileAttributesExA(%name, %standard, %data) : (!llvm.ptr, i32, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %missing = arith.cmpi eq, %found, %none : i32
    %zero = arith.constant 0 : i64
    cf.cond_br %missing, ^done(%zero : i64), ^size
  ^size:
    %highSlot = llvm.getelementptr %data[28] : (!llvm.ptr) -> !llvm.ptr, i8
    %high = llvm.load %highSlot {alignment = 4 : i64} : !llvm.ptr -> i32
    %lowSlot = llvm.getelementptr %data[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %low = llvm.load %lowSlot {alignment = 4 : i64} : !llvm.ptr -> i32
    %upper = arith.extui %high : i32 to i64
    %lower = arith.extui %low : i32 to i64
    %shift = arith.constant 32 : i64
    %shifted = arith.shli %upper, %shift : i64
    %bytes = arith.ori %shifted, %lower : i64
    cf.br ^done(%bytes : i64)
  ^done(%result: i64):
    return %result : i64
  }
  func.func private @strict_file_modified(%path: f64) -> f64 {
    %overriddenText = func.call @strict_overridden(%path) : (f64) -> f64
    %unsetText = arith.constant 0.0 : f64
    %isOverridden = arith.cmpf one, %overriddenText, %unsetText : f64
    cf.cond_br %isOverridden, ^overridden, ^disk
  ^overridden:
    return %unsetText : f64
  ^disk:
    %dataSize = arith.constant 72 : i64
    %data = llvm.alloca %dataSize x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %none = arith.constant 0 : i32
    %zero = arith.constant 0.0 : f64
    %known = func.call @strict_file_state(%name, %data) : (!llvm.ptr, !llvm.ptr) -> i32
    %isFound = arith.cmpi sgt, %known, %none : i32
    %knownSlot = llvm.getelementptr %data[24] : (!llvm.ptr) -> !llvm.ptr, i8
    cf.cond_br %isFound, ^time(%knownSlot : !llvm.ptr), ^other
  ^other:
    %isMissing = arith.cmpi eq, %known, %none : i32
    cf.cond_br %isMissing, ^done(%zero : f64), ^ask
  ^ask:
    %found = llvm.call @GetFileAttributesExA(%name, %none, %data) : (!llvm.ptr, i32, !llvm.ptr) -> i32
    %missing = arith.cmpi eq, %found, %none : i32
    %askedSlot = llvm.getelementptr %data[20] : (!llvm.ptr) -> !llvm.ptr, i8
    cf.cond_br %missing, ^done(%zero : f64), ^time(%askedSlot : !llvm.ptr)
  ^time(%writeSlot: !llvm.ptr):
    %fileTime = llvm.load %writeSlot {alignment = 4 : i64} : !llvm.ptr -> i64
    %epoch = arith.constant 116444736000000000 : i64
    %since = arith.subi %fileTime, %epoch : i64
    %ticks = arith.sitofp %since : i64 to f64
    %perSecond = arith.constant 1.0e7 : f64
    %seconds = arith.divf %ticks, %perSecond : f64
    cf.br ^done(%seconds : f64)
  ^done(%result: f64):
    return %result : f64
  }
  func.func private @strict_file_changed(%path: f64) -> f64 {
    %overriddenText = func.call @strict_overridden(%path) : (f64) -> f64
    %zero = arith.constant 0.0 : f64
    %isOverridden = arith.cmpf one, %overriddenText, %zero : f64
    cf.cond_br %isOverridden, ^overridden, ^ask
  ^overridden:
    return %zero : f64
  ^ask:
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %noAccess = arith.constant 0 : i32
    %stateBytes = arith.constant 72 : i64
    %state = llvm.alloca %stateBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %known = func.call @strict_file_state(%name, %state) : (!llvm.ptr, !llvm.ptr) -> i32
    %isFound = arith.cmpi sgt, %known, %noAccess : i32
    %stateTimes = llvm.getelementptr %state[24] : (!llvm.ptr) -> !llvm.ptr, i8
    cf.cond_br %isFound, ^time(%stateTimes : !llvm.ptr), ^other
  ^other:
    %isMissing = arith.cmpi eq, %known, %noAccess : i32
    cf.cond_br %isMissing, ^overridden, ^open
  ^open:
    %allShare = arith.constant 7 : i32
    %openExisting = arith.constant 3 : i32
    %backupFlag = arith.constant 33554432 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %handle = llvm.call @CreateFileA(%name, %noAccess, %allShare, %null, %openExisting, %backupFlag, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    %handleBits = llvm.ptrtoint %handle : !llvm.ptr to i64
    %invalid = arith.constant -1 : i64
    %isInvalid = arith.cmpi eq, %handleBits, %invalid : i64
    cf.cond_br %isInvalid, ^fallback, ^query
  ^query:
    %five = arith.constant 5 : i64
    %basic = llvm.alloca %five x i64 : (i64) -> !llvm.ptr
    %basicClass = arith.constant 0 : i32
    %basicSize = arith.constant 40 : i32
    %queried = llvm.call @GetFileInformationByHandleEx(%handle, %basicClass, %basic, %basicSize) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %closed = llvm.call @CloseHandle(%handle) : (!llvm.ptr) -> i32
    %ok = arith.cmpi ne, %queried, %noAccess : i32
    %basicTimes = llvm.getelementptr %basic[2] : (!llvm.ptr) -> !llvm.ptr, i64
    cf.cond_br %ok, ^time(%basicTimes : !llvm.ptr), ^fallback
  ^time(%writeSlot: !llvm.ptr):
    %writeTime = llvm.load %writeSlot : !llvm.ptr -> i64
    %changeSlot = llvm.getelementptr %writeSlot[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %changeTime = llvm.load %changeSlot : !llvm.ptr -> i64
    %isNewer = arith.cmpi sgt, %changeTime, %writeTime : i64
    %latest = arith.select %isNewer, %changeTime, %writeTime : i64
    %epoch = arith.constant 116444736000000000 : i64
    %since = arith.subi %latest, %epoch : i64
    %ticks = arith.sitofp %since : i64 to f64
    %perSecond = arith.constant 1.0e7 : f64
    %seconds = arith.divf %ticks, %perSecond : f64
    return %seconds : f64
  ^fallback:
    %modified = func.call @strict_file_modified(%path) : (f64) -> f64
    return %modified : f64
  }
  func.func private @strict_process_built(%self: f64) -> f64 {
    %one = arith.constant 1 : i64
    %dataSize = arith.constant 40 : i64
    %data = llvm.alloca %dataSize x i8 : (i64) -> !llvm.ptr
    %seconds = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %path = func.call @strict_text_ptr(%self) : (f64) -> !llvm.ptr
    %standard = arith.constant 0 : i32
    %found = llvm.call @GetFileAttributesExA(%path, %standard, %data) : (!llvm.ptr, i32, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %missing = arith.cmpi eq, %found, %none : i32
    %null = llvm.mlir.zero : !llvm.ptr
    cf.cond_br %missing, ^done(%null : !llvm.ptr), ^time
  ^time:
    %writeSlot = llvm.getelementptr %data[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %fileTime = llvm.load %writeSlot {alignment = 4 : i64} : !llvm.ptr -> i64
    %epoch = arith.constant 116444736000000000 : i64
    %since = arith.subi %fileTime, %epoch : i64
    %ticks = arith.constant 10000000 : i64
    %count = arith.divsi %since, %ticks : i64
    llvm.store %count, %seconds : i64, !llvm.ptr
    %local = llvm.call @_localtime64(%seconds) : (!llvm.ptr) -> !llvm.ptr
    cf.br ^done(%local : !llvm.ptr)
  ^done(%time: !llvm.ptr):
    %result = func.call @strict_time_text(%time) : (!llvm.ptr) -> f64
    return %result : f64
  }
  // the full path of a program given with a folder: CreateProcessA looks for obj/A.exe beside the running program and in the
  // current folder, but not in the current one when NoDefaultCurrentDirectoryInExePath is set. A bare name stays as it is
  func.func private @strict_program_located(%path: f64) -> f64 {
    %joined = func.call @strict_program_joined(%path) : (f64) -> f64
    %name = func.call @strict_text_ptr(%joined) : (f64) -> !llvm.ptr
    %separatorsLengths = llvm.mlir.addressof @strict_separators : !llvm.ptr
    %separators = llvm.getelementptr %separatorsLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %separator = llvm.call @strpbrk(%name, %separators) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isBare = llvm.icmp "eq" %separator, %null : !llvm.ptr
    cf.cond_br %isBare, ^done(%joined : f64), ^search
  ^search:
    %full = func.call @strict_tool_path(%joined) : (f64) -> f64
    %size = func.call @strict_text_size(%full) : (f64) -> i64
    %none = arith.constant 0 : i64
    %isMissing = arith.cmpi eq, %size, %none : i64
    %chosen = arith.select %isMissing, %joined, %full : f64
    cf.br ^done(%chosen : f64)
  ^done(%result: f64):
    return %result : f64
  }
  llvm.mlir.global internal constant @strict_own_folder(".\00") : !llvm.array<2 x i8>
  // a name with a folder starts at the current folder like on Linux, only a plain name is looked for in PATH
  func.func private @strict_tool_path(%name: f64) -> f64 {
    %usual = arith.constant 1024 : i32
    %none = arith.constant 0 : i32
    %variableLengths = llvm.mlir.addressof @strict_path_variable : !llvm.ptr
    %variable = llvm.getelementptr %variableLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %listed = llvm.call @getenv(%variable) : (!llvm.ptr) -> !llvm.ptr
    %extensionLengths = llvm.mlir.addressof @strict_exe_extension : !llvm.ptr
    %extension = llvm.getelementptr %extensionLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %file = func.call @strict_name_whole(%name) : (f64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %slash = arith.constant 47 : i32
    %backslash = arith.constant 92 : i32
    %slashAt = llvm.call @strchr(%file, %slash) : (!llvm.ptr, i32) -> !llvm.ptr
    %backAt = llvm.call @strchr(%file, %backslash) : (!llvm.ptr, i32) -> !llvm.ptr
    %hasSlash = llvm.icmp "ne" %slashAt, %null : !llvm.ptr
    %hasBack = llvm.icmp "ne" %backAt, %null : !llvm.ptr
    %hasFolder = arith.ori %hasSlash, %hasBack : i1
    %own = llvm.mlir.addressof @strict_own_folder : !llvm.ptr
    %paths = llvm.select %hasFolder, %own, %listed : i1, !llvm.ptr
    cf.br ^search(%usual : i32)
  ^search(%size: i32):
    %bytes = arith.extui %size : i32 to i64
    %buffer = func.call @strict_text_room(%bytes) : (i64) -> !llvm.ptr
    %length = llvm.call @SearchPathA(%paths, %file, %extension, %size, %buffer, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    %found = arith.cmpi ugt, %length, %none : i32
    %isShort = arith.cmpi uge, %length, %size : i32
    cf.cond_br %isShort, ^search(%length : i32), ^searched
  ^searched:
    %path = func.call @strict_text_sealed(%buffer) : (!llvm.ptr) -> f64
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_bits(%emptyText) : (!llvm.ptr) -> f64
    cf.cond_br %found, ^kind, ^missing
  ^kind:
    %isFile = func.call @strict_file_present(%buffer) : (!llvm.ptr) -> i1
    cf.cond_br %isFile, ^found, ^missing
  ^found:
    return %path : f64
  ^missing:
    return %empty : f64
  }
  // the standard streams of a tool are named pipes, only those can be waited for together with the end of the tool:
  // Windows has no overlapped reads of CreatePipe. The tool gets a plain handle, this end is never inherited
  llvm.func @CreateNamedPipeA(!llvm.ptr, i32, i32, i32, i32, i32, i32, !llvm.ptr) -> !llvm.ptr
  llvm.func @CreateEventA(!llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
  llvm.func @GetOverlappedResult(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.func @GetTickCount64() -> i64
  llvm.func @CancelIoEx(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @WaitForMultipleObjects(i32, !llvm.ptr, i32, i32) -> i32
  func.func private @strict_pipe_opened(%streams: !llvm.ptr, %index: i64) -> !llvm.ptr {
    %none = arith.constant 0 : i64
    %zero = arith.constant 0 : i32
    %once = arith.constant 1 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %nameBytes = arith.constant 64 : i64
    %name = llvm.alloca %nameBytes x i8 : (i64) -> !llvm.ptr
    %processFormat = llvm.mlir.addressof @strict_pipe_process : !llvm.ptr
    %process = llvm.call @GetCurrentProcessId() : () -> i32
    %named = llvm.call @strict_print_integer(%name, %nameBytes, %processFormat, %process) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    %named64 = arith.extui %named : i32 to i64
    %tail = llvm.getelementptr %name[%named64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tailBytes = arith.subi %nameBytes, %named64 : i64
    %numberFormat = llvm.mlir.addressof @strict_pipe_number : !llvm.ptr
    %countSlot = llvm.mlir.addressof @strict_pipe_count : !llvm.ptr
    %isInput = arith.cmpi eq, %index, %none : i64
    // write or read, overlapped, the first of its name
    %inputMode = arith.constant 1074266114 : i32
    %outputMode = arith.constant 1074266113 : i32
    %mode = arith.select %isInput, %inputMode, %outputMode : i32
    %localBytes = arith.constant 8 : i32
    %room = arith.constant 65536 : i32
    %invalid = arith.constant -1 : i64
    %taken = arith.constant 5 : i32
    %tries = arith.constant 100 : i32
    cf.br ^try(%zero : i32)
  ^try(%tried: i32):
    %number = llvm.atomicrmw add %countSlot, %once monotonic : !llvm.ptr, i32
    %numbered = llvm.call @strict_print_integer(%tail, %tailBytes, %numberFormat, %number) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    %held = llvm.call @CreateNamedPipeA(%name, %mode, %localBytes, %once, %room, %room, %zero, %null) : (!llvm.ptr, i32, i32, i32, i32, i32, i32, !llvm.ptr) -> !llvm.ptr
    %heldBits = llvm.ptrtoint %held : !llvm.ptr to i64
    %isHeld = arith.cmpi ne, %heldBits, %invalid : i64
    cf.cond_br %isHeld, ^connect, ^failed
  ^failed:
    %error = llvm.call @GetLastError() : () -> i32
    %isTaken = arith.cmpi eq, %error, %taken : i32
    %again = arith.addi %tried, %once : i32
    %isLeft = arith.cmpi slt, %again, %tries : i32
    %isRetried = arith.andi %isTaken, %isLeft : i1
    cf.cond_br %isRetried, ^try(%again : i32), ^refused
  ^refused:
    return %held : !llvm.ptr
  ^connect:
    %handleWord = arith.constant 4 : i64
    %eventWord = arith.constant 3 : i64
    %openWord = arith.constant 8 : i64
    %one = arith.constant 1 : i64
    %handleSlot = func.call @strict_tool_stream_slot(%streams, %index, %handleWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %eventSlot = func.call @strict_tool_stream_slot(%streams, %index, %eventWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %event = llvm.call @CreateEventA(%null, %once, %zero, %null) : (!llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    llvm.store %held, %handleSlot : !llvm.ptr, !llvm.ptr
    llvm.store %event, %eventSlot : !llvm.ptr, !llvm.ptr
    llvm.store %one, %openSlot : i64, !llvm.ptr
    %attributeWords = arith.constant 3 : i64
    %length = arith.constant 24 : i64
    %attributes = llvm.alloca %attributeWords x i64 : (i64) -> !llvm.ptr
    %inheritSlot = llvm.getelementptr %attributes[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %securitySlot = llvm.getelementptr %attributes[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %length, %attributes : i64, !llvm.ptr
    llvm.store %none, %securitySlot : i64, !llvm.ptr
    llvm.store %one, %inheritSlot : i64, !llvm.ptr
    // the tool reads or writes and can ask what kind of file it has
    %reading = arith.constant -2147483392 : i32
    %writing = arith.constant 1073741952 : i32
    %access = arith.select %isInput, %reading, %writing : i32
    %present = arith.constant 3 : i32
    %given = llvm.call @CreateFileA(%name, %access, %zero, %attributes, %present, %zero, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    return %given : !llvm.ptr
  }
  // asks for the next bytes of an output or writes the rest of the input, all written closes it: the tool sees its end
  func.func private @strict_pipe_asked(%streams: !llvm.ptr, %index: i64) {
    %none = arith.constant 0 : i64
    %zero = arith.constant 0 : i32
    %pending = arith.constant 997 : i32
    %handleWord = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %overlapped = func.call @strict_tool_stream_slot(%streams, %index, %none) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %handleSlot = func.call @strict_tool_stream_slot(%streams, %index, %handleWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %handle = llvm.load %handleSlot : !llvm.ptr -> !llvm.ptr
    %next, %count = func.call @strict_tool_stream_next(%streams, %index) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bytes = arith.trunci %count : i64 to i32
    %isInput = arith.cmpi eq, %index, %none : i64
    %isWritten = arith.cmpi eq, %count, %none : i64
    cf.cond_br %isWritten, ^close, ^ask
  ^ask:
    cf.cond_br %isInput, ^write, ^read
  ^write:
    %written = llvm.call @WriteFile(%handle, %next, %bytes, %null, %overlapped) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    cf.br ^asked(%written : i32)
  ^read:
    %read = llvm.call @ReadFile(%handle, %next, %bytes, %null, %overlapped) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    cf.br ^asked(%read : i32)
  ^asked(%done: i32):
    %isDone = arith.cmpi ne, %done, %zero : i32
    cf.cond_br %isDone, ^open, ^look
  ^look:
    %error = llvm.call @GetLastError() : () -> i32
    %isPending = arith.cmpi eq, %error, %pending : i32
    cf.cond_br %isPending, ^open, ^refused
  ^refused:
    // a refused call can leave the record marked as waiting, nothing would ever end that
    llvm.store %none, %overlapped : i64, !llvm.ptr
    cf.br ^close
  ^close:
    func.call @strict_pipe_closed(%streams, %index) : (!llvm.ptr, i64) -> ()
    return
  ^open:
    return
  }
  // takes what went through since the last time and asks for more, answers if something did
  func.func private @strict_pipe_pumped(%streams: !llvm.ptr, %index: i64) -> i1 {
    %none = arith.constant 0 : i64
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %pending = arith.constant 259 : i64
    %handleWord = arith.constant 4 : i64
    %openWord = arith.constant 8 : i64
    %no = arith.constant false
    %yes = arith.constant true
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %opened = llvm.load %openSlot : !llvm.ptr -> i64
    %isOpen = arith.cmpi ne, %opened, %none : i64
    cf.cond_br %isOpen, ^look, ^still
  ^look:
    %overlapped = func.call @strict_tool_stream_slot(%streams, %index, %none) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %state = llvm.load volatile %overlapped : !llvm.ptr -> i64
    %isPending = arith.cmpi eq, %state, %pending : i64
    cf.cond_br %isPending, ^still, ^take
  ^still:
    return %no : i1
  ^take:
    %handleSlot = func.call @strict_tool_stream_slot(%streams, %index, %handleWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %handle = llvm.load %handleSlot : !llvm.ptr -> !llvm.ptr
    %countSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    llvm.store %zero, %countSlot : i32, !llvm.ptr
    %taken = llvm.call @GetOverlappedResult(%handle, %overlapped, %countSlot, %zero) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> i32
    %isTaken = arith.cmpi ne, %taken, %zero : i32
    cf.cond_br %isTaken, ^more, ^over
  ^more:
    %count = llvm.load %countSlot : !llvm.ptr -> i32
    %count64 = arith.extui %count : i32 to i64
    func.call @strict_tool_stream_moved(%streams, %index, %count64) : (!llvm.ptr, i64, i64) -> ()
    func.call @strict_pipe_asked(%streams, %index) : (!llvm.ptr, i64) -> ()
    return %yes : i1
  ^over:
    func.call @strict_pipe_closed(%streams, %index) : (!llvm.ptr, i64) -> ()
    return %yes : i1
  }
  // closes this end, a program the tool left running can still hold the other one: an open read or write ends first,
  // Windows writes into the bytes and the record until then
  func.func private @strict_pipe_closed(%streams: !llvm.ptr, %index: i64) {
    %none = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i32
    %waiting = arith.constant 1 : i32
    %pending = arith.constant 259 : i64
    %eventWord = arith.constant 3 : i64
    %handleWord = arith.constant 4 : i64
    %openWord = arith.constant 8 : i64
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %opened = llvm.load %openSlot : !llvm.ptr -> i64
    %isOpen = arith.cmpi ne, %opened, %none : i64
    cf.cond_br %isOpen, ^look, ^closed
  ^look:
    %overlapped = func.call @strict_tool_stream_slot(%streams, %index, %none) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %handleSlot = func.call @strict_tool_stream_slot(%streams, %index, %handleWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %eventSlot = func.call @strict_tool_stream_slot(%streams, %index, %eventWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %handle = llvm.load %handleSlot : !llvm.ptr -> !llvm.ptr
    %event = llvm.load %eventSlot : !llvm.ptr -> !llvm.ptr
    %state = llvm.load volatile %overlapped : !llvm.ptr -> i64
    %isPending = arith.cmpi eq, %state, %pending : i64
    cf.cond_br %isPending, ^cancel, ^close
  ^cancel:
    %countSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    llvm.store %zero, %countSlot : i32, !llvm.ptr
    %cancelled = llvm.call @CancelIoEx(%handle, %overlapped) : (!llvm.ptr, !llvm.ptr) -> i32
    %finished = llvm.call @GetOverlappedResult(%handle, %overlapped, %countSlot, %waiting) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> i32
    %isFinished = arith.cmpi ne, %finished, %zero : i32
    cf.cond_br %isFinished, ^last, ^close
  ^last:
    %count = llvm.load %countSlot : !llvm.ptr -> i32
    %count64 = arith.extui %count : i32 to i64
    func.call @strict_tool_stream_moved(%streams, %index, %count64) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^close
  ^close:
    %handleClosed = llvm.call @CloseHandle(%handle) : (!llvm.ptr) -> i32
    %eventClosed = llvm.call @CloseHandle(%event) : (!llvm.ptr) -> i32
    llvm.store %none, %openSlot : i64, !llvm.ptr
    cf.br ^closed
  ^closed:
    return
  }
  // everything an ended tool wrote: the pipe holds at most 64 KB of it, a program it left running can go on writing
  func.func private @strict_pipe_text(%streams: !llvm.ptr, %index: i64) -> f64 {
    %none = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %rounds = arith.constant 1024 : i64
    cf.br ^next(%none : i64)
  ^next(%round: i64):
    %isMoved = func.call @strict_pipe_pumped(%streams, %index) : (!llvm.ptr, i64) -> i1
    %after = arith.addi %round, %one : i64
    %isLeft = arith.cmpi slt, %after, %rounds : i64
    %isAgain = arith.andi %isMoved, %isLeft : i1
    cf.cond_br %isAgain, ^next(%after : i64), ^close
  ^close:
    func.call @strict_pipe_closed(%streams, %index) : (!llvm.ptr, i64) -> ()
    %text = func.call @strict_tool_stream_text(%streams, %index) : (!llvm.ptr, i64) -> f64
    return %text : f64
  }
  // holds the file exclusively until File.Delete or the end of this process, Windows deletes it then, but never one that
  // had content before; a file just deleted stays pending (access denied) while another process (a scanner) still has it
  // open, that is retried
  func.func private @strict_file_islocked(%path: f64) -> f64 {
    %held = func.call @strict_file_hastakenlock(%path) : (f64) -> f64
    return %held : f64
  }
  func.func private @strict_file_hastakenlock(%path: f64) -> f64 {
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %access = arith.constant 1073807360 : i32
    %share = arith.constant 0 : i32
    %always = arith.constant 4 : i32
    %deletedOnClose = arith.constant 67108992 : i32
    %normal = arith.constant 128 : i32
    %noBytes = arith.constant 0 : i64
    %bytes = func.call @strict_file_size(%name) : (!llvm.ptr) -> i64
    %isEmpty = arith.cmpi eq, %bytes, %noBytes : i64
    %deleting = arith.select %isEmpty, %deletedOnClose, %normal : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %invalid = arith.constant -1 : i64
    %first = arith.constant 0 : i32
    %once = arith.constant 1 : i32
    %accessDenied = arith.constant 5 : i32
    cf.br ^try(%first : i32)
  ^try(%attempt: i32):
    %handle = llvm.call @CreateFileA(%name, %access, %share, %null, %always, %deleting, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    %address = llvm.ptrtoint %handle : !llvm.ptr to i64
    %isOpened = arith.cmpi ne, %address, %invalid : i64
    cf.cond_br %isOpened, ^kept, ^failed
  ^failed:
    %next = arith.addi %attempt, %once : i32
    %isRetried = func.call @strict_file_retried(%next, %accessDenied) : (i32, i32) -> i1
    cf.cond_br %isRetried, ^try(%next : i32), ^done(%isOpened : i1)
  ^kept:
    func.call @strict_file_lock_kept(%path, %address) : (f64, i64) -> ()
    cf.br ^done(%isOpened : i1)
  ^done(%held: i1):
    %result = arith.uitofp %held : i1 to f64
    return %result : f64
  }
  // closes the handle of a file this process holds with File.HasTakenLock for File.Delete, Windows deletes the file then
  func.func private @strict_file_unlocked(%path: f64) {
    %zero = arith.constant 0 : i64
    %held = func.call @strict_file_lock_taken(%path) : (f64) -> i64
    %found = arith.cmpi ne, %held, %zero : i64
    cf.cond_br %found, ^close, ^done
  ^close:
    %handle = llvm.inttoptr %held : i64 to !llvm.ptr
    %one = arith.constant 1 : i64
    %isDeleted = arith.constant 1 : i32
    %dispositionInfo = arith.constant 4 : i32
    %dispositionBytes = arith.constant 4 : i32
    %disposition = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    llvm.store %isDeleted, %disposition : i32, !llvm.ptr
    %marked = llvm.call @SetFileInformationByHandle(%handle, %dispositionInfo, %disposition, %dispositionBytes) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %closed = llvm.call @CloseHandle(%handle) : (!llvm.ptr) -> i32
    cf.br ^done
  ^done:
    return
  }
  // runs a program with the console of this one (its output appears right away) and returns its exit code
  llvm.func @CreateJobObjectA(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @SetInformationJobObject(!llvm.ptr, i32, !llvm.ptr, i32) -> i32
  llvm.func @InitializeProcThreadAttributeList(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @UpdateProcThreadAttribute(!llvm.ptr, i32, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @DeleteProcThreadAttributeList(!llvm.ptr)
  llvm.func @GetHandleInformation(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @SetHandleInformation(!llvm.ptr, i32, i32) -> i32
  llvm.func @TerminateJobObject(!llvm.ptr, i32) -> i32
  llvm.func @ResumeThread(!llvm.ptr) -> i32
  llvm.mlir.global internal constant @strict_token_library("advapi32.dll\00") : !llvm.array<13 x i8>
  llvm.mlir.global internal constant @strict_token_open("OpenProcessToken\00") : !llvm.array<17 x i8>
  llvm.mlir.global internal constant @strict_token_set("SetTokenInformation\00") : !llvm.array<20 x i8>
  llvm.func @AssignProcessToJobObject(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @SetProcessMitigationPolicy(i32, !llvm.ptr, i64) -> i32
  // no program can be started: the policy refuses it at once, the job of its own ends what gets through and limits the
  // memory of the process. Then the low integrity level: what belongs to the user, files and registry, can be read and
  // not be written any more
  func.func private @strict_confined(%bytes: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.constant 0 : i32
    %size = arith.constant 144 : i64
    %size32 = arith.constant 144 : i32
    %limits = llvm.alloca %size x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %cleared = llvm.call @memset(%limits, %none, %size) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %activeAndMemory = arith.constant 264 : i32
    %flagsSlot = llvm.getelementptr %limits[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %activeAndMemory, %flagsSlot : i32, !llvm.ptr
    %one = arith.constant 1 : i32
    %activeSlot = llvm.getelementptr %limits[40] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %one, %activeSlot : i32, !llvm.ptr
    %memorySlot = llvm.getelementptr %limits[112] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %bytes, %memorySlot : i64, !llvm.ptr
    %process = llvm.call @GetCurrentProcess() : () -> !llvm.ptr
    %job = llvm.call @CreateJobObjectA(%null, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %extendedLimits = arith.constant 9 : i32
    %set = llvm.call @SetInformationJobObject(%job, %extendedLimits, %limits, %size32) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %assigned = llvm.call @AssignProcessToJobObject(%job, %process) : (!llvm.ptr, !llvm.ptr) -> i32
    %isSet = arith.cmpi ne, %set, %none : i32
    %isAssigned = arith.cmpi ne, %assigned, %none : i32
    %isJob = arith.andi %isSet, %isAssigned : i1
    %childPolicy = arith.constant 13 : i32
    %policyBytes = arith.constant 4 : i64
    %policy = llvm.alloca %policyBytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %one, %policy : i32, !llvm.ptr
    %forbidden = llvm.call @SetProcessMitigationPolicy(%childPolicy, %policy, %policyBytes) : (i32, !llvm.ptr, i64) -> i32
    %isForbidden = arith.cmpi ne, %forbidden, %none : i32
    %isLimited = arith.andi %isJob, %isForbidden : i1
    cf.cond_br %isLimited, ^token, ^unable
  ^token:
    %libraryName = llvm.mlir.addressof @strict_token_library : !llvm.ptr
    %library = llvm.call @LoadLibraryA(%libraryName) : (!llvm.ptr) -> !llvm.ptr
    %openName = llvm.mlir.addressof @strict_token_open : !llvm.ptr
    %open = llvm.call @GetProcAddress(%library, %openName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %setName = llvm.mlir.addressof @strict_token_set : !llvm.ptr
    %lower = llvm.call @GetProcAddress(%library, %setName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %count = arith.constant 1 : i64
    %tokenSlot = llvm.alloca %count x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %tokenSlot : !llvm.ptr, !llvm.ptr
    %adjustDefaultAndQuery = arith.constant 136 : i32
    %opened = llvm.call %open(%process, %adjustDefaultAndQuery, %tokenSlot) : !llvm.ptr, (!llvm.ptr, i32, !llvm.ptr) -> i32
    %isOpen = arith.cmpi ne, %opened, %none : i32
    cf.cond_br %isOpen, ^lower, ^unable
  ^lower:
    // TOKEN_MANDATORY_LABEL (the identifier behind it, 32 marks an integrity level) and S-1-16-4096 as its bytes
    %token = llvm.load %tokenSlot : !llvm.ptr -> !llvm.ptr
    %four = arith.constant 4 : i64
    %label = llvm.alloca %four x i64 : (i64) -> !llvm.ptr
    %identifier = llvm.getelementptr %label[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %identifier, %label : !llvm.ptr, !llvm.ptr
    %attributes = arith.constant 32 : i64
    %attributesSlot = llvm.getelementptr %label[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %attributes, %attributesSlot : i64, !llvm.ptr
    %mandatoryLabel = arith.constant 1152921504606847233 : i64
    llvm.store %mandatoryLabel, %identifier : i64, !llvm.ptr
    %low = arith.constant 4096 : i32
    %lowSlot = llvm.getelementptr %label[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %low, %lowSlot : i32, !llvm.ptr
    %integrityLevel = arith.constant 25 : i32
    %labelBytes = arith.constant 28 : i32
    %lowered = llvm.call %lower(%token, %integrityLevel, %label, %labelBytes) : !llvm.ptr, (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %isLow = arith.cmpi ne, %lowered, %none : i32
    %closed = llvm.call @CloseHandle(%token) : (!llvm.ptr) -> i32
    return %isLow : i1
  ^unable:
    %unable = arith.constant false
    return %unable : i1
  }
  // everything strict and its children use counts in one job: its memory, and its processes for a program that starts
  // itself again. No child can leave it, only while the limit is lifted (a server or a finished program is started then)
  llvm.func @QueryInformationJobObject(!llvm.ptr, i32, !llvm.ptr, i32, !llvm.ptr) -> i32
  llvm.mlir.global internal @strict_held_job(0 : i64) : i64
  llvm.mlir.global internal @strict_held_peak(0 : i64) : i64
  func.func private @strict_heap_held(%bytes: i64) {
    return
  }
  func.func private @strict_environment_set(%name: !llvm.ptr, %text: !llvm.ptr) {
    %changed = llvm.call @_putenv_s(%name, %text) : (!llvm.ptr, !llvm.ptr) -> i32
    return
  }
  llvm.func @GetCommandLineA() -> !llvm.ptr
  llvm.mlir.global internal @strict_start_refused(0 : i64) : i64
  llvm.mlir.global internal constant @strict_refused_bytes("Refused were %lld bytes more, %d programs used %lld MB at most\00") : !llvm.array<63 x i8>
  llvm.mlir.global internal constant @strict_refused_program("Refused was the program %.400s, started by %.400s while %d programs ran\00") : !llvm.array<72 x i8>
  // what was refused, as the line after the one with the limit: bytes or one more program, and what the job holds
  func.func private @strict_held_details(%bytes: i64, %text: !llvm.ptr, %size: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.constant 0 : i32
    %zero = arith.constant 0 : i64
    %jobSize = arith.constant 144 : i64
    %extendedSize = arith.constant 144 : i32
    %accountingSize = arith.constant 48 : i32
    %accounting = arith.constant 1 : i32
    %extendedLimits = arith.constant 9 : i32
    %job = llvm.alloca %jobSize x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %cleared = llvm.call @memset(%job, %none, %jobSize) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %counted = llvm.call @QueryInformationJobObject(%null, %accounting, %job, %accountingSize, %null) : (!llvm.ptr, i32, !llvm.ptr, i32, !llvm.ptr) -> i32
    %activeSlot = llvm.getelementptr %job[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %active = llvm.load %activeSlot : !llvm.ptr -> i32
    %read = llvm.call @QueryInformationJobObject(%null, %extendedLimits, %job, %extendedSize, %null) : (!llvm.ptr, i32, !llvm.ptr, i32, !llvm.ptr) -> i32
    %peakSlot = llvm.getelementptr %job[136] : (!llvm.ptr) -> !llvm.ptr, i8
    %peak = llvm.load %peakSlot : !llvm.ptr -> i64
    %twenty = arith.constant 20 : i64
    %megabytes = arith.shrui %peak, %twenty : i64
    %isProgram = arith.cmpi eq, %bytes, %zero : i64
    cf.cond_br %isProgram, ^program, ^memory
  ^memory:
    %byteFormat = llvm.mlir.addressof @strict_refused_bytes : !llvm.ptr
    %told = llvm.call @snprintf(%text, %size, %byteFormat, %bytes, %active, %megabytes) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, i64, i32, i64) -> i32
    return
  ^program:
    %startedSlot = llvm.mlir.addressof @strict_start_refused : !llvm.ptr
    %startedBits = llvm.load %startedSlot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %started = llvm.inttoptr %startedBits : i64 to !llvm.ptr
    %own = llvm.call @GetCommandLineA() : () -> !llvm.ptr
    %programFormat = llvm.mlir.addressof @strict_refused_program : !llvm.ptr
    %named = llvm.call @snprintf(%text, %size, %programFormat, %started, %own, %active) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> i32
    return
  }
  // whether a limit set outside of strict refused the bytes: the most its own job ever used and they are below its limit
  func.func private @strict_held_outside(%bytes: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.constant 0 : i32
    %zero = arith.constant 0 : i64
    %size = arith.constant 144 : i64
    %size32 = arith.constant 144 : i32
    %extendedLimits = arith.constant 9 : i32
    %limits = llvm.alloca %size x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %cleared = llvm.call @memset(%limits, %none, %size) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %read = llvm.call @QueryInformationJobObject(%null, %extendedLimits, %limits, %size32, %null) : (!llvm.ptr, i32, !llvm.ptr, i32, !llvm.ptr) -> i32
    %limitSlot = llvm.getelementptr %limits[120] : (!llvm.ptr) -> !llvm.ptr, i8
    %limit = llvm.load %limitSlot : !llvm.ptr -> i64
    %peakSlot = llvm.getelementptr %limits[136] : (!llvm.ptr) -> !llvm.ptr, i8
    %peak = llvm.load %peakSlot : !llvm.ptr -> i64
    %used = arith.addi %peak, %bytes : i64
    %isBelow = arith.cmpi ult, %used, %limit : i64
    %isMemory = arith.cmpi sgt, %bytes, %zero : i64
    %isOutside = arith.andi %isBelow, %isMemory : i1
    return %isOutside : i1
  }
  llvm.func @SetEvent(!llvm.ptr) -> i32
  llvm.func @OpenEventA(i32, i32, !llvm.ptr) -> !llvm.ptr
  llvm.mlir.global internal constant @strict_turn_name("STRICT_TURN\00") : !llvm.array<12 x i8>
  llvm.mlir.global internal constant @strict_turn_format("StrictTurn%u\00") : !llvm.array<13 x i8>
  llvm.mlir.global internal constant @strict_turn_whole("%s\00") : !llvm.array<3 x i8>
  llvm.mlir.global internal @strict_turn_text(dense<0> : tensor<32xi8>) : !llvm.array<32 x i8>
  llvm.mlir.global internal @strict_turn_event(0 : i64) : i64
  // only one process of a job tells its limit: the first holder makes an event that lets one waiter through and gives its
  // name to all children (STRICT_TURN), a holder inside of the job takes the same. Each new command can tell it again
  func.func private @strict_turn_share(%isHeld: i1) {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %size = arith.constant 32 : i64
    %synchronize = arith.constant 1048576 : i32
    %name = llvm.mlir.addressof @strict_turn_name : !llvm.ptr
    %text = llvm.mlir.addressof @strict_turn_text : !llvm.ptr
    %eventSlot = llvm.mlir.addressof @strict_turn_event : !llvm.ptr
    cf.cond_br %isHeld, ^held, ^lifted
  ^lifted:
    %empty = llvm.getelementptr %text[31] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @strict_environment_set(%name, %empty) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  ^held:
    %first = llvm.load %text : !llvm.ptr -> i8
    %zero = arith.constant 0 : i8
    %isNamed = arith.cmpi ne, %first, %zero : i8
    cf.cond_br %isNamed, ^again, ^look
  ^look:
    %given = llvm.call @getenv(%name) : (!llvm.ptr) -> !llvm.ptr
    %isGiven = llvm.icmp "ne" %given, %null : !llvm.ptr
    cf.cond_br %isGiven, ^open, ^create
  ^open:
    %outer = llvm.call @OpenEventA(%synchronize, %none, %given) : (i32, i32, !llvm.ptr) -> !llvm.ptr
    %isOpen = llvm.icmp "ne" %outer, %null : !llvm.ptr
    cf.cond_br %isOpen, ^take, ^create
  ^take:
    %closed = llvm.call @CloseHandle(%outer) : (!llvm.ptr) -> i32
    %whole = llvm.mlir.addressof @strict_turn_whole : !llvm.ptr
    %copied = llvm.call @snprintf(%text, %size, %whole, %given) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i32
    return
  ^create:
    %process = llvm.call @GetCurrentProcessId() : () -> i32
    %format = llvm.mlir.addressof @strict_turn_format : !llvm.ptr
    %written = llvm.call @snprintf(%text, %size, %format, %process) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    %created = llvm.call @CreateEventA(%null, %none, %one, %text) : (!llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    llvm.store %created, %eventSlot : !llvm.ptr, !llvm.ptr
    cf.br ^name
  ^again:
    %event = llvm.load %eventSlot : !llvm.ptr -> !llvm.ptr
    %isOwn = llvm.icmp "ne" %event, %null : !llvm.ptr
    cf.cond_br %isOwn, ^ready, ^name
  ^ready:
    %signaled = llvm.call @SetEvent(%event) : (!llvm.ptr) -> i32
    cf.br ^name
  ^name:
    func.call @strict_environment_set(%name, %text) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
  // whether this process tells the limit of its job: one of the children, and always the process that made the event, what
  // its children printed ends with it
  func.func private @strict_held_turn() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.constant 0 : i32
    %synchronize = arith.constant 1048576 : i32
    %true = arith.constant true
    %eventSlot = llvm.mlir.addressof @strict_turn_event : !llvm.ptr
    %event = llvm.load %eventSlot : !llvm.ptr -> !llvm.ptr
    %isOwn = llvm.icmp "ne" %event, %null : !llvm.ptr
    cf.cond_br %isOwn, ^own, ^child
  ^own:
    %taken = llvm.call @WaitForSingleObject(%event, %none) : (!llvm.ptr, i32) -> i32
    return %true : i1
  ^child:
    %name = llvm.mlir.addressof @strict_turn_name : !llvm.ptr
    %given = llvm.call @getenv(%name) : (!llvm.ptr) -> !llvm.ptr
    %isGiven = llvm.icmp "ne" %given, %null : !llvm.ptr
    cf.cond_br %isGiven, ^open, ^alone
  ^open:
    %outer = llvm.call @OpenEventA(%synchronize, %none, %given) : (i32, i32, !llvm.ptr) -> !llvm.ptr
    %isOpen = llvm.icmp "ne" %outer, %null : !llvm.ptr
    cf.cond_br %isOpen, ^ask, ^alone
  ^ask:
    %answer = llvm.call @WaitForSingleObject(%outer, %none) : (!llvm.ptr, i32) -> i32
    %isFirst = arith.cmpi eq, %answer, %none : i32
    return %isFirst : i1
  ^alone:
    return %true : i1
  }
  func.func private @strict_hold(%bytes: i64, %processes: i32) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %none = arith.constant 0 : i32
    %zero = arith.constant 0 : i64
    %size = arith.constant 144 : i64
    %size32 = arith.constant 144 : i32
    %extendedLimits = arith.constant 9 : i32
    %limits = llvm.alloca %size x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %cleared = llvm.call @memset(%limits, %none, %size) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %jobSlot = llvm.mlir.addressof @strict_held_job : !llvm.ptr
    %kept = llvm.load %jobSlot : !llvm.ptr -> !llvm.ptr
    %isMade = llvm.icmp "ne" %kept, %null : !llvm.ptr
    %isWanted = arith.cmpi sgt, %bytes, %zero : i64
    %isAsking = arith.cmpi slt, %bytes, %zero : i64
    cf.cond_br %isMade, ^known, ^first
  ^first:
    cf.cond_br %isWanted, ^create, ^unable
  ^unable:
    return %false : i1
  ^create:
    %created = llvm.call @CreateJobObjectA(%null, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    cf.br ^set(%created : !llvm.ptr)
  ^known:
    %read = llvm.call @QueryInformationJobObject(%kept, %extendedLimits, %limits, %size32, %null) : (!llvm.ptr, i32, !llvm.ptr, i32, !llvm.ptr) -> i32
    %peakSlot = llvm.getelementptr %limits[136] : (!llvm.ptr) -> !llvm.ptr, i8
    %peak = llvm.load %peakSlot : !llvm.ptr -> i64
    %beforeSlot = llvm.mlir.addressof @strict_held_peak : !llvm.ptr
    %before = llvm.load %beforeSlot : !llvm.ptr -> i64
    llvm.store %peak, %beforeSlot : i64, !llvm.ptr
    cf.cond_br %isAsking, ^compare, ^set(%kept : !llvm.ptr)
  ^compare:
    %limitSlot = llvm.getelementptr %limits[120] : (!llvm.ptr) -> !llvm.ptr, i8
    %limit = llvm.load %limitSlot : !llvm.ptr -> i64
    %sixteenth = arith.constant 4 : i64
    %room = arith.shrui %limit, %sixteenth : i64
    %near = arith.subi %limit, %room : i64
    %isNear = arith.cmpi ugt, %peak, %near : i64
    %isGrown = arith.cmpi ugt, %peak, %before : i64
    %isLimited = arith.cmpi ne, %limit, %zero : i64
    %isNearIt = arith.andi %isNear, %isLimited : i1
    %isReached = arith.andi %isNearIt, %isGrown : i1
    return %isReached : i1
  ^set(%job: !llvm.ptr):
    %memoryAndActive = arith.constant 520 : i32
    %breakaway = arith.constant 2048 : i32
    %flags = arith.select %isWanted, %memoryAndActive, %breakaway : i32
    %flagsSlot = llvm.getelementptr %limits[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %flags, %flagsSlot : i32, !llvm.ptr
    %activeSlot = llvm.getelementptr %limits[40] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %processes, %activeSlot : i32, !llvm.ptr
    %memorySlot = llvm.getelementptr %limits[120] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %bytes, %memorySlot : i64, !llvm.ptr
    %set = llvm.call @SetInformationJobObject(%job, %extendedLimits, %limits, %size32) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
    %isSet = arith.cmpi ne, %set, %none : i32
    cf.cond_br %isMade, ^share, ^enter
  ^enter:
    %process = llvm.call @GetCurrentProcess() : () -> !llvm.ptr
    %assigned = llvm.call @AssignProcessToJobObject(%job, %process) : (!llvm.ptr, !llvm.ptr) -> i32
    %isAssigned = arith.cmpi ne, %assigned, %none : i32
    cf.cond_br %isAssigned, ^keep, ^drop
  ^keep:
    llvm.store %job, %jobSlot : !llvm.ptr, !llvm.ptr
    cf.br ^share
  ^share:
    func.call @strict_turn_share(%isWanted) : (i1) -> ()
    cf.br ^done(%isSet : i1)
  ^drop:
    %closed = llvm.call @CloseHandle(%job) : (!llvm.ptr) -> i32
    cf.br ^done(%false : i1)
  ^done(%isHeld: i1):
    return %isHeld : i1
  }
  // a process the system did not start because its job is full (ERROR_NOT_ENOUGH_QUOTA)
  func.func private @strict_start_checked(%started: i32, %command: !llvm.ptr) {
    %none = arith.constant 0 : i32
    %full = arith.constant 1816 : i32
    %error = llvm.call @GetLastError() : () -> i32
    %isFailed = arith.cmpi eq, %started, %none : i32
    %isFull = arith.cmpi eq, %error, %full : i32
    %isRefused = arith.andi %isFailed, %isFull : i1
    cf.cond_br %isRefused, ^refused, ^done
  ^refused:
    %noBytes = arith.constant 0 : i64
    %commandBits = llvm.ptrtoint %command : !llvm.ptr to i64
    %commandSlot = llvm.mlir.addressof @strict_start_refused : !llvm.ptr
    llvm.store %commandBits, %commandSlot atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @strict_held_refused(%noBytes) : (i64) -> ()
    cf.br ^done
  ^done:
    return
  }
  func.func private @strict_job_made(%flags: i32) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %created = llvm.call @CreateJobObjectA(%null, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %size = arith.constant 144 : i64
    %limits = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %clear = arith.constant 0 : i32
    %cleared = llvm.call @memset(%limits, %clear, %size) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %flagsSlot = llvm.getelementptr %limits[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %flags, %flagsSlot : i32, !llvm.ptr
    %extendedLimits = arith.constant 9 : i32
    %size32 = arith.constant 144 : i32
    %set = llvm.call @SetInformationJobObject(%created, %extendedLimits, %limits, %size32) : (!llvm.ptr, i32, !llvm.ptr, i32) -> i32
    return %created : !llvm.ptr
  }
  // every child strict waits for runs in one job that ends it when strict ends (kill on job close, breakaway stays
  // allowed), also when strict is killed or crashes, so no child keeps running or stays behind without its parent
  llvm.mlir.global internal @strict_child_job(0 : i64) : i64
  func.func private @strict_child_job_kept() -> i64 {
    %zero = arith.constant 0 : i64
    %jobSlot = llvm.mlir.addressof @strict_child_job : !llvm.ptr
    %jobBits = llvm.load %jobSlot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %hasJob = arith.cmpi ne, %jobBits, %zero : i64
    cf.cond_br %hasJob, ^done(%jobBits : i64), ^create
  ^create:
    %killOnCloseAndBreakaway = arith.constant 10240 : i32
    %created = func.call @strict_job_made(%killOnCloseAndBreakaway) : (i32) -> !llvm.ptr
    %createdBits = llvm.ptrtoint %created : !llvm.ptr to i64
    %exchanged = llvm.cmpxchg %jobSlot, %zero, %createdBits acq_rel acquire : !llvm.ptr, i64
    %before = llvm.extractvalue %exchanged[0] : !llvm.struct<(i64, i1)>
    %isFirst = llvm.extractvalue %exchanged[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %isFirst, ^done(%createdBits : i64), ^other
  ^other:
    %closed = llvm.call @CloseHandle(%created) : (!llvm.ptr) -> i32
    cf.br ^done(%before : i64)
  ^done(%job: i64):
    return %job : i64
  }
  // starts a child inside of its jobs (a process started first and put into a job after it stayed behind suspended when
  // strict was killed in between) with nothing but its input, output and errors (startup[80] to [96]): any other
  // handle, a listening port too, would stay open as long as the child lives. startup is a STARTUPINFOEXA (112 bytes)
  func.func private @strict_child_created(%command: !llvm.ptr, %folder: !llvm.ptr, %startup: !llvm.ptr, %information: !llvm.ptr, %toolJob: !llvm.ptr) -> i32 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %three = arith.constant 3 : i64
    %none = arith.constant 0 : i32
    %inheritable = arith.constant 1 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %handles = llvm.alloca %three x i64 : (i64) -> !llvm.ptr
    %flags = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %streams = llvm.getelementptr %startup[80] : (!llvm.ptr) -> !llvm.ptr, i8
    cf.br ^stream(%zero, %zero, %zero : i64, i64, i64)
  ^stream(%index: i64, %count: i64, %fit: i64):
    %isLeft = arith.cmpi slt, %index, %three : i64
    cf.cond_br %isLeft, ^known, ^listed
  ^known:
    %next = arith.addi %index, %one : i64
    %fitting = arith.addi %fit, %one : i64
    %streamSlot = llvm.getelementptr %streams[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %stream = llvm.load %streamSlot : !llvm.ptr -> i64
    %isOpen = arith.cmpi sgt, %stream, %zero : i64
    cf.cond_br %isOpen, ^compare(%zero : i64), ^stream(%next, %count, %fit : i64, i64, i64)
  ^compare(%at: i64):
    %isCompared = arith.cmpi sge, %at, %count : i64
    cf.cond_br %isCompared, ^ask, ^same
  ^same:
    %keptSlot = llvm.getelementptr %handles[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %kept = llvm.load %keptSlot : !llvm.ptr -> i64
    %isSame = arith.cmpi eq, %kept, %stream : i64
    %after = arith.addi %at, %one : i64
    cf.cond_br %isSame, ^stream(%next, %count, %fitting : i64, i64, i64), ^compare(%after : i64)
  ^ask:
    llvm.store %none, %flags : i32, !llvm.ptr
    %handle = llvm.inttoptr %stream : i64 to !llvm.ptr
    %asked = llvm.call @GetHandleInformation(%handle, %flags) : (!llvm.ptr, !llvm.ptr) -> i32
    %answer = llvm.load %flags : !llvm.ptr -> i32
    %inherited = arith.andi %answer, %inheritable : i32
    %isInherited = arith.cmpi ne, %inherited, %none : i32
    cf.cond_br %isInherited, ^add, ^stream(%next, %count, %fit : i64, i64, i64)
  ^add:
    %addedSlot = llvm.getelementptr %handles[%count] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %stream, %addedSlot : i64, !llvm.ptr
    %more = arith.addi %count, %one : i64
    cf.br ^stream(%next, %more, %fitting : i64, i64, i64)
  ^listed:
    %two32 = arith.constant 2 : i32
    %two = arith.constant 2 : i64
    %eight = arith.constant 8 : i64
    %sizeSlot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    llvm.store %zero, %sizeSlot : i64, !llvm.ptr
    %measured = llvm.call @InitializeProcThreadAttributeList(%null, %two32, %none, %sizeSlot) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %size = llvm.load %sizeSlot : !llvm.ptr -> i64
    %attributes = llvm.alloca %size x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %prepared = llvm.call @InitializeProcThreadAttributeList(%attributes, %two32, %none, %sizeSlot) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %jobs = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    %childJob = func.call @strict_child_job_kept() : () -> i64
    llvm.store %childJob, %jobs : i64, !llvm.ptr
    %toolSlot = llvm.getelementptr %jobs[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %toolJob, %toolSlot : !llvm.ptr, !llvm.ptr
    %hasTool = llvm.icmp "ne" %toolJob, %null : !llvm.ptr
    %jobCount = arith.select %hasTool, %two, %one : i64
    %jobBytes = arith.muli %jobCount, %eight : i64
    %jobList = arith.constant 131085 : i64
    %jobsSet = llvm.call @UpdateProcThreadAttribute(%attributes, %none, %jobList, %jobs, %jobBytes, %null, %null) : (!llvm.ptr, i32, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i32
    %hasHandles = arith.cmpi sgt, %count, %zero : i64
    cf.cond_br %hasHandles, ^pass, ^start
  ^pass:
    %handleBytes = arith.muli %count, %eight : i64
    %handleList = arith.constant 131074 : i64
    %handlesSet = llvm.call @UpdateProcThreadAttribute(%attributes, %none, %handleList, %handles, %handleBytes, %null, %null) : (!llvm.ptr, i32, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i32
    cf.br ^start
  ^start:
    %length = arith.constant 112 : i32
    llvm.store %length, %startup : i32, !llvm.ptr
    %listSlot = llvm.getelementptr %startup[104] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %attributes, %listSlot : !llvm.ptr, !llvm.ptr
    // named when all three pass (STARTF_USESTDHANDLES), else Windows gives a console program copies of the ones it knows
    %flagsSlot = llvm.getelementptr %startup[60] : (!llvm.ptr) -> !llvm.ptr, i8
    %given = llvm.load %flagsSlot : !llvm.ptr -> i32
    %useHandles = arith.constant 256 : i32
    %isWhole = arith.cmpi eq, %fit, %three : i64
    %startFlags = arith.select %isWhole, %useHandles, %given : i32
    llvm.store %startFlags, %flagsSlot : i32, !llvm.ptr
    %inherit = arith.extui %hasHandles : i1 to i32
    %extended = arith.constant 524288 : i32
    %started = llvm.call @CreateProcessA(%null, %command, %null, %null, %inherit, %extended, %null, %folder, %startup, %information) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    func.call @strict_start_checked(%started, %command) : (i32, !llvm.ptr) -> ()
    llvm.call @DeleteProcThreadAttributeList(%attributes) : (!llvm.ptr) -> ()
    return %started : i32
  }
  func.func private @strict_process_start(%path: f64, %arguments: f64) -> f64 {
    %count = arith.constant 1 : i64
    %startupSize = arith.constant 112 : i64
    %informationSize = arith.constant 24 : i64
    %codeSize = arith.constant 4 : i64
    %noFlags = arith.constant 0 : i32
    %infinite = arith.constant -1 : i32
    %quoteTextLengths = llvm.mlir.addressof @strict_quote : !llvm.ptr
    %quoteText = llvm.getelementptr %quoteTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %quote = func.call @strict_bits(%quoteText) : (!llvm.ptr) -> f64
    %quoteSpaceTextLengths = llvm.mlir.addressof @strict_quote_space : !llvm.ptr
    %quoteSpaceText = llvm.getelementptr %quoteSpaceTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %quoteSpace = func.call @strict_bits(%quoteSpaceText) : (!llvm.ptr) -> f64
    %isWhole = func.call @strict_arguments_whole(%path, %arguments) : (f64, f64) -> i1
    cf.cond_br %isWhole, ^callable, ^uncallable
  ^uncallable:
    %refusedArguments = func.call @strict_arguments_error(%path) : (f64) -> f64
    return %refusedArguments : f64
  ^callable:
    %located = func.call @strict_program_located(%path) : (f64) -> f64
    %quoted = func.call @strict_text_concat(%quote, %located) : (f64, f64) -> f64
    %program = func.call @strict_text_concat(%quoted, %quoteSpace) : (f64, f64) -> f64
    %command = func.call @strict_text_concat(%program, %arguments) : (f64, f64) -> f64
    %startupWords = arith.constant 14 : i64
    %startup = llvm.alloca %startupWords x i64 : (i64) -> !llvm.ptr
    %startupZero = arith.constant 0 : i32
    %startupCleared = llvm.call @memset(%startup, %startupZero, %startupSize) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %inputHandle = arith.constant -10 : i32
    %outputHandle = arith.constant -11 : i32
    %errorHandle = arith.constant -12 : i32
    %input = llvm.call @GetStdHandle(%inputHandle) : (i32) -> !llvm.ptr
    %output = llvm.call @GetStdHandle(%outputHandle) : (i32) -> !llvm.ptr
    %error = llvm.call @GetStdHandle(%errorHandle) : (i32) -> !llvm.ptr
    %inputSlot = llvm.getelementptr %startup[80] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %input, %inputSlot : !llvm.ptr, !llvm.ptr
    %outputSlot = llvm.getelementptr %startup[88] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %output, %outputSlot : !llvm.ptr, !llvm.ptr
    %errorSlot = llvm.getelementptr %startup[96] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %error, %errorSlot : !llvm.ptr, !llvm.ptr
    %informationWords = arith.constant 3 : i64
    %information = llvm.alloca %informationWords x i64 : (i64) -> !llvm.ptr
    %commandText = func.call @strict_text_ptr(%command) : (f64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @strict_flush() : () -> ()
    %startFolder = func.call @strict_folder_pointer() : () -> !llvm.ptr
    %started = func.call @strict_child_created(%commandText, %startFolder, %startup, %information, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %failed = arith.cmpi eq, %started, %noFlags : i32
    cf.cond_br %failed, ^notStarted, ^running
  ^notStarted:
    %missing = arith.constant 127.0 : f64
    return %missing : f64
  ^running:
    %process = llvm.load %information : !llvm.ptr -> !llvm.ptr
    %threadSlot = llvm.getelementptr %information[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %thread = llvm.load %threadSlot : !llvm.ptr -> !llvm.ptr
    %waited = llvm.call @WaitForSingleObject(%process, %infinite) : (!llvm.ptr, i32) -> i32
    %codeSlot = llvm.alloca %count x i32 : (i64) -> !llvm.ptr
    %gotCode = llvm.call @GetExitCodeProcess(%process, %codeSlot) : (!llvm.ptr, !llvm.ptr) -> i32
    %exitCode = llvm.load %codeSlot : !llvm.ptr -> i32
    %exitNumber = arith.sitofp %exitCode : i32 to f64
    %closedProcess = llvm.call @CloseHandle(%process) : (!llvm.ptr) -> i32
    %closedThread = llvm.call @CloseHandle(%thread) : (!llvm.ptr) -> i32
    return %exitNumber : f64
  }
  // Process.Launched: a hidden child in its own process group that inherits no handles and is not waited for, outside
  // the job of strict_child_job (breakaway, again inside it when an outer job does not allow that)
  // ends the process of id (0 is none) and waits up to 5 s until it is gone
  func.func private @strict_process_ended(%number: i32) -> i1 {
    %none = arith.constant 0 : i32
    %no = arith.constant false
    %isNumber = arith.cmpi ne, %number, %none : i32
    cf.cond_br %isNumber, ^open, ^done
  ^open:
    %terminateAndWait = arith.constant 1048577 : i32
    %process = llvm.call @OpenProcess(%terminateAndWait, %none, %number) : (i32, i32, i32) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isOpen = llvm.icmp "ne" %process, %null : !llvm.ptr
    cf.cond_br %isOpen, ^terminate, ^done
  ^terminate:
    %exitCode = arith.constant 1 : i32
    %ended = llvm.call @TerminateProcess(%process, %exitCode) : (!llvm.ptr, i32) -> i32
    %patience = arith.constant 5000 : i32
    %waited = llvm.call @WaitForSingleObject(%process, %patience) : (!llvm.ptr, i32) -> i32
    %closed = llvm.call @CloseHandle(%process) : (!llvm.ptr) -> i32
    %isEnded = arith.cmpi ne, %ended, %none : i32
    return %isEnded : i1
  ^done:
    return %no : i1
  }
  // the variables of this process, NAME=value each, a zero pointer ends them
  llvm.func @__p__environ() -> !llvm.ptr
  func.func private @strict_environment_entries() -> !llvm.ptr {
    %place = llvm.call @__p__environ() : () -> !llvm.ptr
    %entries = llvm.load %place : !llvm.ptr -> !llvm.ptr
    return %entries : !llvm.ptr
  }
  // children started afterwards inherit it, an empty value removes the variable (_putenv_s also updates getenv)
  func.func private @strict_process_changevariable(%self: f64, %name: f64, %value: f64) -> f64 {
    %key = func.call @strict_name_whole(%name) : (f64) -> !llvm.ptr
    %setting = func.call @strict_text_ptr(%value) : (f64) -> !llvm.ptr
    %changed = llvm.call @_putenv_s(%key, %setting) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0.0 : f64
    return %none : f64
  }
  func.func private @strict_process_launch(%path: f64, %arguments: f64) -> f64 {
    %startupSize = arith.constant 104 : i64
    %startupLength = arith.constant 104 : i32
    %noInherit = arith.constant 0 : i32
    %hidden = arith.constant 134218240 : i32
    %quoteTextLengths = llvm.mlir.addressof @strict_quote : !llvm.ptr
    %quoteText = llvm.getelementptr %quoteTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %quote = func.call @strict_bits(%quoteText) : (!llvm.ptr) -> f64
    %quoteSpaceTextLengths = llvm.mlir.addressof @strict_quote_space : !llvm.ptr
    %quoteSpaceText = llvm.getelementptr %quoteSpaceTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %quoteSpace = func.call @strict_bits(%quoteSpaceText) : (!llvm.ptr) -> f64
    %isWhole = func.call @strict_arguments_whole(%path, %arguments) : (f64, f64) -> i1
    cf.cond_br %isWhole, ^callable, ^uncallable
  ^uncallable:
    %refusedArguments = func.call @strict_arguments_error(%path) : (f64) -> f64
    return %refusedArguments : f64
  ^callable:
    %located = func.call @strict_program_located(%path) : (f64) -> f64
    %quoted = func.call @strict_text_concat(%quote, %located) : (f64, f64) -> f64
    %program = func.call @strict_text_concat(%quoted, %quoteSpace) : (f64, f64) -> f64
    %command = func.call @strict_text_concat(%program, %arguments) : (f64, f64) -> f64
    %startupWords = arith.constant 13 : i64
    %startup = llvm.alloca %startupWords x i64 : (i64) -> !llvm.ptr
    %startupZero = arith.constant 0 : i32
    %startupCleared = llvm.call @memset(%startup, %startupZero, %startupSize) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    llvm.store %startupLength, %startup : i32, !llvm.ptr
    %informationWords = arith.constant 3 : i64
    %information = llvm.alloca %informationWords x i64 : (i64) -> !llvm.ptr
    %commandText = func.call @strict_text_ptr(%command) : (f64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @strict_flush() : () -> ()
    %startFolder = func.call @strict_folder_pointer() : () -> !llvm.ptr
    %breakaway = arith.constant 150995456 : i32
    %startedAway = llvm.call @CreateProcessA(%null, %commandText, %null, %null, %noInherit, %breakaway, %null, %startFolder, %startup, %information) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %awayFailed = arith.cmpi eq, %startedAway, %noInherit : i32
    cf.cond_br %awayFailed, ^inJob, ^running
  ^inJob:
    %started = llvm.call @CreateProcessA(%null, %commandText, %null, %null, %noInherit, %hidden, %null, %startFolder, %startup, %information) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    func.call @strict_start_checked(%started, %commandText) : (i32, !llvm.ptr) -> ()
    %failed = arith.cmpi eq, %started, %noInherit : i32
    cf.cond_br %failed, ^notStarted, ^running
  ^notStarted:
    %notStartedLengths = llvm.mlir.addressof @strict_process_not_started : !llvm.ptr
    %notStarted = func.call @strict_file_error(%notStartedLengths, %path) : (!llvm.ptr, f64) -> f64
    return %notStarted : f64
  ^running:
    %process = llvm.load %information : !llvm.ptr -> !llvm.ptr
    %threadSlot = llvm.getelementptr %information[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %thread = llvm.load %threadSlot : !llvm.ptr -> !llvm.ptr
    %idSlot = llvm.getelementptr %information[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %id = llvm.load %idSlot : !llvm.ptr -> i32
    %closedProcess = llvm.call @CloseHandle(%process) : (!llvm.ptr) -> i32
    %closedThread = llvm.call @CloseHandle(%thread) : (!llvm.ptr) -> i32
    %idNumber = arith.uitofp %id : i32 to f64
    return %idNumber : f64
  }
  llvm.func @SetEnvironmentVariableA(!llvm.ptr, !llvm.ptr) -> i32
  // a child of a tool batch inherits STRICT_THREADS while it starts (a share above 0, set and removed under the lock)
  func.func private @strict_tool_environment(%share: i64, %value: !llvm.ptr) {
    %zero = arith.constant 0 : i64
    %sharing = arith.cmpi sgt, %share, %zero : i64
    cf.cond_br %sharing, ^set, ^done
  ^set:
    %nameLengths = llvm.mlir.addressof @strict_threads_name : !llvm.ptr
    %name = llvm.getelementptr %nameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %set = llvm.call @SetEnvironmentVariableA(%name, %value) : (!llvm.ptr, !llvm.ptr) -> i32
    cf.br ^done
  ^done:
    return
  }
  // Process.RunTools starts several at once: a child must not inherit the output files of another one, an SRW lock lets
  // the threads waiting for it sleep while CreateProcessA takes milliseconds (spinning cost a core per waiting thread)
  llvm.mlir.global internal @strict_process_lock(0 : i64) : i64
  func.func private @strict_process_wait_handle(%process: !llvm.ptr, %timeout: i32) -> i32 attributes {llvm.passthrough = ["noinline", ["disable-tail-calls", "true"]]} {
    llvm.call @llvm.eh.unwind.init() : () -> ()
    %stackPointer = llvm.call_intrinsic "llvm.stacksave.p0"() : () -> !llvm.ptr
    %low = llvm.ptrtoint %stackPointer : !llvm.ptr to i64
    %entry = func.call @strict_gc_own_entry() : () -> !llvm.ptr
    func.call @strict_gc_parked(%entry, %low) : (!llvm.ptr, i64) -> ()
    %waited = llvm.call @WaitForSingleObject(%process, %timeout) : (!llvm.ptr, i32) -> i32
    func.call @strict_gc_resume(%entry) : (!llvm.ptr) -> ()
    return %waited : i32
  }
  // the process and each stream with an open read or write, whatever comes first
  func.func private @strict_process_wait_streams(%process: !llvm.ptr, %streams: !llvm.ptr, %timeout: i32) -> i32 attributes {llvm.passthrough = ["noinline", ["disable-tail-calls", "true"]]} {
    %none = arith.constant 0 : i64
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %three = arith.constant 3 : i64
    %most = arith.constant 4 : i64
    %openWord = arith.constant 8 : i64
    %handles = llvm.alloca %most x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %process, %handles : !llvm.ptr, !llvm.ptr
    cf.br ^next(%none, %one : i64, i64)
  ^next(%index: i64, %count: i64):
    %isLeft = arith.cmpi slt, %index, %three : i64
    cf.cond_br %isLeft, ^look, ^wait
  ^look:
    %after = arith.addi %index, %one : i64
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %opened = llvm.load %openSlot : !llvm.ptr -> i64
    %isOpen = arith.cmpi ne, %opened, %none : i64
    cf.cond_br %isOpen, ^add, ^next(%after, %count : i64, i64)
  ^add:
    %eventSlot = func.call @strict_tool_stream_slot(%streams, %index, %three) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %event = llvm.load %eventSlot : !llvm.ptr -> !llvm.ptr
    %handleSlot = llvm.getelementptr %handles[%count] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    llvm.store %event, %handleSlot : !llvm.ptr, !llvm.ptr
    %more = arith.addi %count, %one : i64
    cf.br ^next(%after, %more : i64, i64)
  ^wait:
    %count32 = arith.trunci %count : i64 to i32
    llvm.call @llvm.eh.unwind.init() : () -> ()
    %stackPointer = llvm.call_intrinsic "llvm.stacksave.p0"() : () -> !llvm.ptr
    %low = llvm.ptrtoint %stackPointer : !llvm.ptr to i64
    %entry = func.call @strict_gc_own_entry() : () -> !llvm.ptr
    func.call @strict_gc_parked(%entry, %low) : (!llvm.ptr, i64) -> ()
    %waited = llvm.call @WaitForMultipleObjects(%count32, %handles, %zero, %timeout) : (i32, !llvm.ptr, i32, i32) -> i32
    func.call @strict_gc_resume(%entry) : (!llvm.ptr) -> ()
    return %waited : i32
  }
  // waits for the tool and moves its streams meanwhile: 0 it ended, 1 its batch has less memory free than it keeps
  // (strict_tool_crowded, asked four times a second), else the time is over
  func.func private @strict_process_watched(%process: !llvm.ptr, %streams: !llvm.ptr, %timeout: i32) -> i32 {
    %none = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %ended = arith.constant 0 : i32
    %crowded = arith.constant 1 : i32
    %over = arith.constant 258 : i32
    %quarter = arith.constant 250 : i64
    %batchSlot = llvm.mlir.addressof @strict_tool_batch : !llvm.ptr
    %batch = llvm.load %batchSlot : !llvm.ptr -> i64
    %isKeeping = arith.cmpi ne, %batch, %none : i64
    %limit = arith.extui %timeout : i32 to i64
    %start = llvm.call @GetTickCount64() : () -> i64
    %end = arith.addi %start, %limit : i64
    %firstAsk = arith.addi %start, %quarter : i64
    func.call @strict_pipe_asked(%streams, %one) : (!llvm.ptr, i64) -> ()
    func.call @strict_pipe_asked(%streams, %two) : (!llvm.ptr, i64) -> ()
    %openWord = arith.constant 8 : i64
    %inputSlot = func.call @strict_tool_stream_slot(%streams, %none, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %inputOpen = llvm.load %inputSlot : !llvm.ptr -> i64
    %hasInput = arith.cmpi ne, %inputOpen, %none : i64
    cf.cond_br %hasInput, ^give, ^wait(%start, %firstAsk : i64, i64)
  ^give:
    func.call @strict_pipe_asked(%streams, %none) : (!llvm.ptr, i64) -> ()
    cf.br ^wait(%start, %firstAsk : i64, i64)
  ^wait(%now: i64, %nextAsk: i64):
    %left = arith.subi %end, %now : i64
    %untilAsk = arith.subi %nextAsk, %now : i64
    %nearest = arith.minsi %left, %untilAsk : i64
    %step = arith.select %isKeeping, %nearest, %left : i64
    %slice64 = arith.maxsi %step, %none : i64
    %slice = arith.trunci %slice64 : i64 to i32
    %waited = func.call @strict_process_wait_streams(%process, %streams, %slice) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %isEnded = arith.cmpi eq, %waited, %ended : i32
    cf.cond_br %isEnded, ^done(%ended : i32), ^pump
  ^pump:
    %inputMoved = func.call @strict_pipe_pumped(%streams, %none) : (!llvm.ptr, i64) -> i1
    %outputMoved = func.call @strict_pipe_pumped(%streams, %one) : (!llvm.ptr, i64) -> i1
    %errorMoved = func.call @strict_pipe_pumped(%streams, %two) : (!llvm.ptr, i64) -> i1
    %later = llvm.call @GetTickCount64() : () -> i64
    %isOver = arith.cmpi sge, %later, %end : i64
    cf.cond_br %isOver, ^done(%over : i32), ^check
  ^check:
    %isTime = arith.cmpi sge, %later, %nextAsk : i64
    %isAsked = arith.andi %isKeeping, %isTime : i1
    cf.cond_br %isAsked, ^ask, ^wait(%later, %nextAsk : i64, i64)
  ^ask:
    %isCrowded = func.call @strict_tool_crowded() : () -> i1
    %following = arith.addi %later, %quarter : i64
    cf.cond_br %isCrowded, ^done(%crowded : i32), ^wait(%later, %following : i64, i64)
  ^done(%result: i32):
    return %result : i32
  }
  // the console input unless the ToolOptions hold an input for this tool, that goes through a pipe
  func.func private @strict_tool_stdin(%console: !llvm.ptr, %streams: !llvm.ptr) -> !llvm.ptr {
    %none = arith.constant 0 : i64
    %hasInput = func.call @strict_tool_streams_made(%streams) : (!llvm.ptr) -> i1
    cf.cond_br %hasInput, ^open, ^done(%console : !llvm.ptr)
  ^open:
    %pipe = func.call @strict_pipe_opened(%streams, %none) : (!llvm.ptr, i64) -> !llvm.ptr
    cf.br ^done(%pipe : !llvm.ptr)
  ^done(%handle: !llvm.ptr):
    return %handle : !llvm.ptr
  }
  func.func private @strict_process_execute(%path: f64, %arguments: f64, %seconds: f64) -> f64 {
    %count = arith.constant 1 : i64
    %startupSize = arith.constant 112 : i64
    %useHandles = arith.constant 256 : i32
    %inputHandle = arith.constant -10 : i32
    %informationSize = arith.constant 24 : i64
    %inherit = arith.constant 1 : i32
    %noFlags = arith.constant 0 : i32
    %quoteTextLengths = llvm.mlir.addressof @strict_quote : !llvm.ptr
    %quoteText = llvm.getelementptr %quoteTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %quote = func.call @strict_bits(%quoteText) : (!llvm.ptr) -> f64
    %quoteSpaceTextLengths = llvm.mlir.addressof @strict_quote_space : !llvm.ptr
    %quoteSpaceText = llvm.getelementptr %quoteSpaceTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %quoteSpace = func.call @strict_bits(%quoteSpaceText) : (!llvm.ptr) -> f64
    %isWhole = func.call @strict_arguments_whole(%path, %arguments) : (f64, f64) -> i1
    cf.cond_br %isWhole, ^callable, ^uncallable
  ^uncallable:
    %refusedArguments = func.call @strict_arguments_result(%path) : (f64) -> f64
    return %refusedArguments : f64
  ^callable:
    %located = func.call @strict_program_located(%path) : (f64) -> f64
    %quoted = func.call @strict_text_concat(%quote, %located) : (f64, f64) -> f64
    %program = func.call @strict_text_concat(%quoted, %quoteSpace) : (f64, f64) -> f64
    %command = func.call @strict_text_concat(%program, %arguments) : (f64, f64) -> f64
    %streamWords = arith.constant 27 : i64
    %streams = llvm.alloca %streamWords x i64 : (i64) -> !llvm.ptr
    %inputStream = arith.constant 0 : i64
    %outputStream = arith.constant 1 : i64
    %errorStream = arith.constant 2 : i64
    %toolShareSlot = llvm.mlir.addressof @strict_tool_threads : !llvm.ptr
    %toolShare = llvm.load %toolShareSlot : !llvm.ptr -> i64
    %toolShareNumber = arith.sitofp %toolShare : i64 to f64
    %toolShareText = func.call @strict_number_text(%toolShareNumber) : (f64) -> f64
    %toolShareValue = func.call @strict_text_ptr(%toolShareText) : (f64) -> !llvm.ptr
    %commandText = func.call @strict_text_ptr(%command) : (f64) -> !llvm.ptr
    %startFolder = func.call @strict_folder_pointer() : () -> !llvm.ptr
    %startedAt = func.call @strict_clock() : () -> f64
    %lock = llvm.mlir.addressof @strict_process_lock : !llvm.ptr
    llvm.call @AcquireSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    %console = llvm.call @GetStdHandle(%inputHandle) : (i32) -> !llvm.ptr
    %input = func.call @strict_tool_stdin(%console, %streams) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %output = func.call @strict_pipe_opened(%streams, %outputStream) : (!llvm.ptr, i64) -> !llvm.ptr
    %error = func.call @strict_pipe_opened(%streams, %errorStream) : (!llvm.ptr, i64) -> !llvm.ptr
    %startupWords = arith.constant 14 : i64
    %startup = llvm.alloca %startupWords x i64 : (i64) -> !llvm.ptr
    %startupZero = arith.constant 0 : i32
    %startupCleared = llvm.call @memset(%startup, %startupZero, %startupSize) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %flagsSlot = llvm.getelementptr %startup[60] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %useHandles, %flagsSlot : i32, !llvm.ptr
    %inputSlot = llvm.getelementptr %startup[80] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %input, %inputSlot : !llvm.ptr, !llvm.ptr
    %outputSlot = llvm.getelementptr %startup[88] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %output, %outputSlot : !llvm.ptr, !llvm.ptr
    %errorSlot = llvm.getelementptr %startup[96] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %error, %errorSlot : !llvm.ptr, !llvm.ptr
    %informationWords = arith.constant 3 : i64
    %information = llvm.alloca %informationWords x i64 : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @strict_tool_environment(%toolShare, %toolShareValue) : (i64, !llvm.ptr) -> ()
    %unopened = arith.constant -1 : i64
    %outputBits = llvm.ptrtoint %output : !llvm.ptr to i64
    %errorBits = llvm.ptrtoint %error : !llvm.ptr to i64
    %isOutputUnopened = arith.cmpi eq, %outputBits, %unopened : i64
    %isErrorUnopened = arith.cmpi eq, %errorBits, %unopened : i64
    %inputBits = llvm.ptrtoint %input : !llvm.ptr to i64
    %isInputMissing = arith.cmpi eq, %inputBits, %unopened : i64
    %isInputPiped = llvm.icmp "ne" %input, %console : !llvm.ptr
    %isInputUnopened = arith.andi %isInputMissing, %isInputPiped : i1
    %isOutUnopened = arith.ori %isOutputUnopened, %isErrorUnopened : i1
    %isUnopened = arith.ori %isOutUnopened, %isInputUnopened : i1
    %startedText = arith.select %isUnopened, %null, %commandText : !llvm.ptr
    // a tool has its own job inside of the one of all children, a timeout ends the whole tree (cmd /c and what it
    // started); breakaway stays allowed and the job does not kill on close, servers a tool starts keep running
    %breakaway = arith.constant 2048 : i32
    %toolJob = func.call @strict_job_made(%breakaway) : (i32) -> !llvm.ptr
    %started = func.call @strict_child_created(%startedText, %startFolder, %startup, %information, %toolJob) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    func.call @strict_tool_environment(%toolShare, %null) : (i64, !llvm.ptr) -> ()
    // only the tool holds its ends from here on, tools started meanwhile do not get them
    %givenOutput = llvm.call @CloseHandle(%output) : (!llvm.ptr) -> i32
    %givenError = llvm.call @CloseHandle(%error) : (!llvm.ptr) -> i32
    %piped = llvm.icmp "ne" %input, %console : !llvm.ptr
    cf.cond_br %piped, ^closeInput, ^inputClosed
  ^closeInput:
    %closedInput = llvm.call @CloseHandle(%input) : (!llvm.ptr) -> i32
    cf.br ^inputClosed
  ^inputClosed:
    llvm.call @ReleaseSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    %failed = arith.cmpi eq, %started, %noFlags : i32
    cf.cond_br %failed, ^notStarted, ^running
  ^notStarted:
    %unusedJob = llvm.call @CloseHandle(%toolJob) : (!llvm.ptr) -> i32
    func.call @strict_pipe_closed(%streams, %inputStream) : (!llvm.ptr, i64) -> ()
    func.call @strict_pipe_closed(%streams, %outputStream) : (!llvm.ptr, i64) -> ()
    func.call @strict_pipe_closed(%streams, %errorStream) : (!llvm.ptr, i64) -> ()
    %startCode = arith.constant 1.0 : f64
    %startTextLengths = llvm.mlir.addressof @strict_start_failed : !llvm.ptr
    %startText = llvm.getelementptr %startTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %startPrefix = func.call @strict_bits(%startText) : (!llvm.ptr) -> f64
    %startError = func.call @strict_text_concat(%startPrefix, %path) : (f64, f64) -> f64
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_bits(%emptyText) : (!llvm.ptr) -> f64
    %noTime = arith.constant 0.0 : f64
    %startFailure = func.call @strict_process_result(%startCode, %empty, %startError, %noTime, %noTime) : (f64, f64, f64, f64, f64) -> f64
    return %startFailure : f64
  ^running:
    %thousand = arith.constant 1000.0 : f64
    %milliseconds = arith.mulf %seconds, %thousand : f64
    %timeout = arith.fptosi %milliseconds : f64 to i32
    %process = llvm.load %information : !llvm.ptr -> !llvm.ptr
    %threadSlot = llvm.getelementptr %information[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %thread = llvm.load %threadSlot : !llvm.ptr -> !llvm.ptr
    %waited = func.call @strict_process_watched(%process, %streams, %timeout) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %timedOut = arith.cmpi ne, %waited, %noFlags : i32
    %isShort = arith.cmpi eq, %waited, %inherit : i32
    cf.cond_br %timedOut, ^kill, ^exited
  ^kill:
    %treeKilled = llvm.call @TerminateJobObject(%toolJob, %inherit) : (!llvm.ptr, i32) -> i32
    %killed = llvm.call @TerminateProcess(%process, %inherit) : (!llvm.ptr, i32) -> i32
    %drain = arith.constant 2000 : i32
    %ended = func.call @strict_process_wait_handle(%process, %drain) : (!llvm.ptr, i32) -> i32
    %timeoutCode = arith.constant 124.0 : f64
    %shortCode = arith.constant 137.0 : f64
    %killedCode = arith.select %isShort, %shortCode, %timeoutCode : f64
    cf.br ^collect(%killedCode : f64)
  ^exited:
    %codeSlot = llvm.alloca %count x i32 : (i64) -> !llvm.ptr
    %gotCode = llvm.call @GetExitCodeProcess(%process, %codeSlot) : (!llvm.ptr, !llvm.ptr) -> i32
    %exitCode = llvm.load %codeSlot : !llvm.ptr -> i32
    %exitNumber = arith.sitofp %exitCode : i32 to f64
    cf.br ^collect(%exitNumber : f64)
  ^collect(%code: f64):
    %finishedAt = func.call @strict_clock() : () -> f64
    %wallSeconds = arith.subf %finishedAt, %startedAt : f64
    %timeWords = arith.constant 4 : i64
    %times = llvm.alloca %timeWords x i64 : (i64) -> !llvm.ptr
    %timeBytes = arith.constant 32 : i64
    %timeZero = arith.constant 0 : i32
    %timesCleared = llvm.call @memset(%times, %timeZero, %timeBytes) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %exitTimeSlot = llvm.getelementptr %times[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %kernelSlot = llvm.getelementptr %times[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %userSlot = llvm.getelementptr %times[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %gotTimes = llvm.call @GetProcessTimes(%process, %times, %exitTimeSlot, %kernelSlot, %userSlot) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %kernelTicks = llvm.load %kernelSlot : !llvm.ptr -> i64
    %userTicks = llvm.load %userSlot : !llvm.ptr -> i64
    %ticks = arith.addi %kernelTicks, %userTicks : i64
    %tickNumber = arith.sitofp %ticks : i64 to f64
    %tickSeconds = arith.constant 1.0e-7 : f64
    %processorSeconds = arith.mulf %tickNumber, %tickSeconds : f64
    %closedProcess = llvm.call @CloseHandle(%process) : (!llvm.ptr) -> i32
    %closedThread = llvm.call @CloseHandle(%thread) : (!llvm.ptr) -> i32
    %closedJob = llvm.call @CloseHandle(%toolJob) : (!llvm.ptr) -> i32
    func.call @strict_pipe_closed(%streams, %inputStream) : (!llvm.ptr, i64) -> ()
    %written = func.call @strict_pipe_text(%streams, %outputStream) : (!llvm.ptr, i64) -> f64
    %reported = func.call @strict_pipe_text(%streams, %errorStream) : (!llvm.ptr, i64) -> f64
    %timedOutTextLengths = llvm.mlir.addressof @strict_timed_out : !llvm.ptr
    %timedOutText = llvm.getelementptr %timedOutTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %timedOutMessage = func.call @strict_bits(%timedOutText) : (!llvm.ptr) -> f64
    %shortLengths = llvm.mlir.addressof @strict_tool_short : !llvm.ptr
    %shortText = llvm.getelementptr %shortLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shortMessage = func.call @strict_bits(%shortText) : (!llvm.ptr) -> f64
    %killedMessage = arith.select %isShort, %shortMessage, %timedOutMessage : f64
    %message = arith.select %timedOut, %killedMessage, %reported : f64
    %result = func.call @strict_process_result(%code, %written, %message, %wallSeconds, %processorSeconds) : (f64, f64, f64, f64, f64) -> f64
    return %result : f64
  }
  llvm.func @LoadLibraryA(!llvm.ptr) -> !llvm.ptr
  llvm.func @GetProcAddress(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @strict_library_call(%path: f64, %symbol: f64, %arguments: f64) -> f64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %cachedFn = func.call @strict_library_cached(%path, %symbol) : (f64, f64) -> !llvm.ptr
    %isCached = llvm.icmp "ne" %cachedFn, %null : !llvm.ptr
    cf.cond_br %isCached, ^found(%cachedFn : !llvm.ptr), ^load
  ^load:
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %resolved = func.call @strict_full_path(%name) : (!llvm.ptr) -> !llvm.ptr
    %isUnresolved = llvm.icmp "eq" %resolved, %null : !llvm.ptr
    %full = llvm.select %isUnresolved, %name, %resolved : i1, !llvm.ptr
    %library = llvm.call @LoadLibraryA(%full) : (!llvm.ptr) -> !llvm.ptr
    %isMissing = llvm.icmp "eq" %library, %null : !llvm.ptr
    cf.cond_br %isMissing, ^noLibrary, ^loaded
  ^noLibrary:
    %libraryMessageLengths = llvm.mlir.addressof @strict_library_missing : !llvm.ptr
    %libraryMessage = llvm.getelementptr %libraryMessageLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %libraryError = func.call @strict_error_named(%libraryMessage) : (!llvm.ptr) -> f64
    return %libraryError : f64
  ^loaded:
    %symbolName = func.call @strict_text_ptr(%symbol) : (f64) -> !llvm.ptr
    %function = llvm.call @GetProcAddress(%library, %symbolName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %isAbsent = llvm.icmp "eq" %function, %null : !llvm.ptr
    cf.cond_br %isAbsent, ^noSymbol, ^keep
  ^noSymbol:
    %symbolMessageLengths = llvm.mlir.addressof @strict_library_symbol_missing : !llvm.ptr
    %symbolMessage = llvm.getelementptr %symbolMessageLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %symbolError = func.call @strict_error_named(%symbolMessage) : (!llvm.ptr) -> f64
    return %symbolError : f64
  ^keep:
    func.call @strict_library_keep(%path, %symbol, %function) : (f64, f64, !llvm.ptr) -> ()
    cf.br ^found(%function : !llvm.ptr)
  ^found(%fn: !llvm.ptr):
    %result = func.call @strict_library_invoke(%fn, %arguments) : (!llvm.ptr, f64) -> f64
    %number = func.call @strict_canonical(%result) : (f64) -> f64
    return %number : f64
  }
  llvm.func @GetActiveProcessorCount(i16) -> i32
  llvm.func @GetPhysicallyInstalledSystemMemory(!llvm.ptr) -> i32
  llvm.func @CreateThread(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> !llvm.ptr
  llvm.func @AcquireSRWLockExclusive(!llvm.ptr)
  llvm.func @ReleaseSRWLockExclusive(!llvm.ptr)
  llvm.func @AcquireSRWLockShared(!llvm.ptr)
  llvm.func @ReleaseSRWLockShared(!llvm.ptr)
  llvm.func @SleepConditionVariableSRW(!llvm.ptr, !llvm.ptr, i32, i32) -> i32
  llvm.func @WakeAllConditionVariable(!llvm.ptr)
  llvm.func @WakeConditionVariable(!llvm.ptr)
  llvm.mlir.global internal @strict_library_lock(0 : i64) : i64
  llvm.func @strict_library_wait() {
    %lock = llvm.mlir.addressof @strict_library_lock : !llvm.ptr
    llvm.call @AcquireSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    llvm.return
  }
  llvm.func @strict_library_end() {
    %lock = llvm.mlir.addressof @strict_library_lock : !llvm.ptr
    llvm.call @ReleaseSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    llvm.return
  }
  llvm.mlir.global internal @strict_pool_lock(0 : i64) : i64
  llvm.mlir.global internal @strict_pool_await_lock(0 : i64) : i64
  llvm.mlir.global internal @strict_pool_signal(0 : i64) : i64
  llvm.mlir.global internal @strict_pool_late_signal(0 : i64) : i64
  llvm.mlir.global internal @strict_pool_finish(0 : i64) : i64
  llvm.mlir.global internal @strict_pool_awaiting(0 : i64) : i64
  llvm.func @GetLogicalProcessorInformationEx(i32, !llvm.ptr, !llvm.ptr) -> i32
  llvm.mlir.global internal @strict_pool_p_count(0 : i64) : i64
  llvm.mlir.global internal @strict_pool_p_processors(dense<0> : tensor<512xi32>) : !llvm.array<512 x i32>
  llvm.func @SetThreadIdealProcessorEx(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  // worker index prefers one logical processor, first one per core (on hybrid CPUs only max-EfficiencyClass P-cores),
  // then the second of each core, so a thread stays on the core and cache holding the items of its lane
  llvm.func @strict_pool_thread(%argument: !llvm.ptr) -> i32 {
    %index = llvm.ptrtoint %argument : !llvm.ptr to i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %zero64 = llvm.mlir.constant(0 : i64) : i64
    %processor = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %pCountSlot = llvm.mlir.addressof @strict_pool_p_count : !llvm.ptr
    %pCount = llvm.load %pCountSlot atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %hasHybrid = llvm.icmp "sgt" %pCount, %zero64 : i64
    %inHybrid = llvm.icmp "slt" %index, %pCount : i64
    %useHybrid = llvm.and %hasHybrid, %inHybrid : i1
    cf.cond_br %useHybrid, ^hybridIdeal, ^uniformIdeal
  ^hybridIdeal:
    %pTable = llvm.mlir.addressof @strict_pool_p_processors : !llvm.ptr
    %pEntry = llvm.getelementptr %pTable[0, %index] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<512 x i32>
    %packedProc = llvm.load %pEntry : !llvm.ptr -> i32
    llvm.store %packedProc, %processor : i32, !llvm.ptr
    cf.br ^setIdeal
  ^uniformIdeal:
    %all = llvm.mlir.constant(-1 : i16) : i16
    %firstGroup = llvm.mlir.constant(0 : i16) : i16
    %total = llvm.call @GetActiveProcessorCount(%all) : (i16) -> i32
    %perGroup = llvm.call @GetActiveProcessorCount(%firstGroup) : (i16) -> i32
    %totalWide = llvm.zext %total : i32 to i64
    %groupWide = llvm.zext %perGroup : i32 to i64
    %two = llvm.mlir.constant(2 : i64) : i64
    %doubled = llvm.mul %index, %two : i64
    %even = llvm.urem %doubled, %totalWide : i64
    %round = llvm.udiv %doubled, %totalWide : i64
    %sibling = llvm.and %round, %one : i64
    %logical = llvm.add %even, %sibling : i64
    %group = llvm.udiv %logical, %groupWide : i64
    %number = llvm.urem %logical, %groupWide : i64
    %groupShort = llvm.trunc %group : i64 to i16
    %numberByte = llvm.trunc %number : i64 to i8
    %zeroByte = llvm.mlir.constant(0 : i8) : i8
    llvm.store %groupShort, %processor : i16, !llvm.ptr
    %numberSlot = llvm.getelementptr %processor[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %numberByte, %numberSlot : i8, !llvm.ptr
    %reservedSlot = llvm.getelementptr %processor[3] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %zeroByte, %reservedSlot : i8, !llvm.ptr
    cf.br ^setIdeal
  ^setIdeal:
    %self = llvm.call @GetCurrentThread() : () -> !llvm.ptr
    %none = llvm.mlir.zero : !llvm.ptr
    %ideal = llvm.call @SetThreadIdealProcessorEx(%self, %processor, %none) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    llvm.call @strict_pool_serve() : () -> ()
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }
  llvm.func @strict_gpu_thread(%argument: !llvm.ptr) -> i32 {
    func.call @strict_gpu_warming() : () -> ()
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }
  func.func private @strict_gpu_spawn() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %procedure = llvm.mlir.addressof @strict_gpu_thread : !llvm.ptr
    %defaultStack = arith.constant 0 : i64
    %noFlags = arith.constant 0 : i32
    %thread = llvm.call @CreateThread(%null, %defaultStack, %procedure, %null, %noFlags, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> !llvm.ptr
    %created = llvm.icmp "ne" %thread, %null : !llvm.ptr
    cf.cond_br %created, ^close, ^done
  ^close:
    %closed = llvm.call @CloseHandle(%thread) : (!llvm.ptr) -> i32
    cf.br ^done
  ^done:
    return %created : i1
  }
  // bytes of physical memory, 0 when unknown
  func.func private @strict_host_memory() -> i64 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %kilobyte = arith.constant 1024 : i64
    %installed = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    llvm.store %zero, %installed : i64, !llvm.ptr
    %known = llvm.call @GetPhysicallyInstalledSystemMemory(%installed) : (!llvm.ptr) -> i32
    %kilobytes = llvm.load %installed : !llvm.ptr -> i64
    %bytes = arith.muli %kilobytes, %kilobyte : i64
    return %bytes : i64
  }
  llvm.func @GlobalMemoryStatusEx(!llvm.ptr) -> i32
  // no control groups here
  func.func private @strict_group_limit() -> i64 {
    %none = arith.constant 0 : i64
    return %none : i64
  }
  // free RAM for GpuMemory.HostAvailable: the lower of ullAvailPhys (byte 16 of MEMORYSTATUSEX, 64 bytes) and the
  // commit room ullAvailPageFile (byte 32), 0 when unknown; with a small page file the commit limit runs out first
  // (a resident H3Video at 47 of 67.8 GB committed: ffmpeg failed a 1 MB malloc while 27 GB of RAM were free)
  func.func private @strict_memory_available() -> f64 {
    %zero = arith.constant 0 : i64
    %eight = arith.constant 8 : i64
    %status = llvm.alloca %eight x i64 : (i64) -> !llvm.ptr
    %size = arith.constant 64 : i32
    llvm.store %zero, %status : i64, !llvm.ptr
    llvm.store %size, %status : i32, !llvm.ptr
    %availableSlot = llvm.getelementptr %status[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %zero, %availableSlot : i64, !llvm.ptr
    %commitSlot = llvm.getelementptr %status[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %zero, %commitSlot : i64, !llvm.ptr
    %read = llvm.call @GlobalMemoryStatusEx(%status) : (!llvm.ptr) -> i32
    %physical = llvm.load %availableSlot : !llvm.ptr -> i64
    %commit = llvm.load %commitSlot : !llvm.ptr -> i64
    %available = arith.minui %physical, %commit : i64
    %bytes = arith.uitofp %available : i64 to f64
    return %bytes : f64
  }
  // less memory than left is free: a growing heap collects and then ends instead of taking all of the machine
  func.func private @strict_memory_short(%left: i64) -> i1 {
    %available = func.call @strict_memory_available() : () -> f64
    %asked = arith.uitofp %left : i64 to f64
    %none = arith.constant 0.0 : f64
    %isKnown = arith.cmpf ogt, %available, %none : f64
    %isLess = arith.cmpf olt, %available, %asked : f64
    %isShort = arith.andi %isKnown, %isLess : i1
    return %isShort : i1
  }
  // Process.Id: the id of this process, a strict.exe self-build skips its own server when it restarts them
  func.func private @strict_process_id(%self: f64) -> f64 {
    %process = llvm.call @GetCurrentProcessId() : () -> i32
    %id = arith.uitofp %process : i32 to f64
    return %id : f64
  }
  llvm.func @K32GetProcessMemoryInfo(!llvm.ptr, !llvm.ptr, i32) -> i32
  // Process.MemoryUsed: the working set, WorkingSetSize at byte 16 of PROCESS_MEMORY_COUNTERS (72 bytes), 0 when unknown
  func.func private @strict_process_memoryused(%self: f64) -> f64 {
    %zero = arith.constant 0 : i64
    %nine = arith.constant 9 : i64
    %counters = llvm.alloca %nine x i64 : (i64) -> !llvm.ptr
    %size = arith.constant 72 : i32
    llvm.store %size, %counters : i32, !llvm.ptr
    %workingSlot = llvm.getelementptr %counters[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %zero, %workingSlot : i64, !llvm.ptr
    %process = llvm.call @GetCurrentProcess() : () -> !llvm.ptr
    %read = llvm.call @K32GetProcessMemoryInfo(%process, %counters, %size) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %working = llvm.load %workingSlot : !llvm.ptr -> i64
    %bytes = arith.uitofp %working : i64 to f64
    return %bytes : f64
  }
  // detects hybrid P-core logical processor count on Windows via GetLogicalProcessorInformationEx(RelationProcessorCore, 0),
  // returning 0 on homogeneous CPUs (AiServer) so non-hybrid hosts keep their existing default pool count
  func.func private @strict_windows_hybrid(%logicalTotal: i64) -> i64 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %zero32 = arith.constant 0 : i32
    %cap = arith.constant 512 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %envOverride = func.call @strict_hybrid_env(%logicalTotal) : (i64) -> i64
    %hasEnv = arith.cmpi sge, %envOverride, %zero : i64
    cf.cond_br %hasEnv, ^done(%envOverride : i64), ^querySize
  ^querySize:
    %lenSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    llvm.store %zero32, %lenSlot : i32, !llvm.ptr
    %probed = llvm.call @GetLogicalProcessorInformationEx(%zero32, %null, %lenSlot) : (i32, !llvm.ptr, !llvm.ptr) -> i32
    %needed32 = llvm.load %lenSlot : !llvm.ptr -> i32
    %needed = arith.extui %needed32 : i32 to i64
    %hasBytes = arith.cmpi sgt, %needed, %zero : i64
    cf.cond_br %hasBytes, ^readInfo(%needed : i64), ^done(%zero : i64)
  ^readInfo(%allocBytes: i64):
    %buffer = func.call @strict_malloc(%allocBytes) : (i64) -> !llvm.ptr
    %ok = llvm.call @GetLogicalProcessorInformationEx(%zero32, %buffer, %lenSlot) : (i32, !llvm.ptr, !llvm.ptr) -> i32
    %succeeded = arith.cmpi ne, %ok, %zero32 : i32
    %actual32 = llvm.load %lenSlot : !llvm.ptr -> i32
    %actual = arith.extui %actual32 : i32 to i64
    %pTable = llvm.mlir.addressof @strict_pool_p_processors : !llvm.ptr
    %parsed = arith.select %succeeded, %actual, %zero : i64
    %pCount = func.call @strict_hybrid_parse(%buffer, %parsed, %pTable, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buffer) : (!llvm.ptr) -> ()
    %posP = arith.cmpi sgt, %pCount, %zero : i64
    %lessP = arith.cmpi slt, %pCount, %logicalTotal : i64
    %isHybrid = arith.andi %posP, %lessP : i1
    %keptP = arith.select %isHybrid, %pCount, %zero : i64
    %pCountSlot = llvm.mlir.addressof @strict_pool_p_count : !llvm.ptr
    llvm.store %keptP, %pCountSlot atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^done(%keptP : i64)
  ^done(%result: i64):
    return %result : i64
  }
  func.func private @strict_pool_planned() -> i64 {
    %groups = arith.constant -1 : i16
    %processors = llvm.call @GetActiveProcessorCount(%groups) : (i16) -> i32
    %wide = arith.extui %processors : i32 to i64
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    // hybrid CPUs cap the parallel pool at P-core threads (16 of 32 on an 8P+16E laptop) while tool/link waves keep all 32;
    // homogeneous CPUs share strict_pool_share (96 of 128 on AiServer)
    %two = arith.constant 2 : i64
    %uniformStandard = func.call @strict_pool_share(%wide) : (i64) -> i64
    %hybrid = func.call @strict_windows_hybrid(%wide) : (i64) -> i64
    %isHybrid = arith.cmpi sgt, %hybrid, %zero : i64
    %hybridStandard = arith.maxsi %hybrid, %two : i64
    %standard = arith.select %isHybrid, %hybridStandard, %uniformStandard : i64
    %threads = func.call @strict_pool_size(%standard, %wide) : (i64, i64) -> i64
    %workers = arith.subi %threads, %one : i64
    return %workers : i64
  }
  // the pool threads [from, to), every one looks for the current job itself
  func.func private @strict_pool_spawn(%from: i64, %to: i64) {
    %one = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %procedure = llvm.mlir.addressof @strict_pool_thread : !llvm.ptr
    // 64 MB reserved like the main thread (STACK_SIZE_PARAM_IS_A_RESERVATION), loop bodies recurse as deep as it
    %workerStack = arith.constant 67108864 : i64
    %reserved = arith.constant 65536 : i32
    cf.br ^check(%from : i64)
  ^check(%index: i64):
    %more = arith.cmpi slt, %index, %to : i64
    cf.cond_br %more, ^spawn, ^done
  ^spawn:
    %workerIndex = llvm.inttoptr %index : i64 to !llvm.ptr
    %thread = llvm.call @CreateThread(%null, %workerStack, %procedure, %workerIndex, %reserved, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> !llvm.ptr
    %closed = llvm.call @CloseHandle(%thread) : (!llvm.ptr) -> i32
    %next = arith.addi %index, %one : i64
    cf.br ^check(%next : i64)
  ^done:
    return
  }
  llvm.func @strict_pool_sleep(%seen: i64, %seen1: i64, %group: i64) {
    %lock = llvm.mlir.addressof @strict_pool_lock : !llvm.ptr
    %earlySignal = llvm.mlir.addressof @strict_pool_signal : !llvm.ptr
    %lateSignal = llvm.mlir.addressof @strict_pool_late_signal : !llvm.ptr
    %earlyGroup = llvm.mlir.constant(0 : i64) : i64
    %isLate = llvm.icmp "ne" %group, %earlyGroup : i64
    %signal = llvm.select %isLate, %lateSignal, %earlySignal : i1, !llvm.ptr
    %jobSlot = llvm.mlir.addressof @strict_pool_job : !llvm.ptr
    %job1Slot = llvm.mlir.addressof @strict_pool1_job : !llvm.ptr
    %earlySleepers = llvm.mlir.addressof @strict_pool_sleepers : !llvm.ptr
    %lateSleepers = llvm.mlir.addressof @strict_pool_late_sleepers : !llvm.ptr
    %sleepersSlot = llvm.select %isLate, %lateSleepers, %earlySleepers : i1, !llvm.ptr
    %one = llvm.mlir.constant(1 : i64) : i64
    %forever = llvm.mlir.constant(-1 : i32) : i32
    %shared = llvm.mlir.constant(1 : i32) : i32
    llvm.call @AcquireSRWLockShared(%lock) : (!llvm.ptr) -> ()
    %sleeping = llvm.atomicrmw add %sleepersSlot, %one seq_cst : !llvm.ptr, i64
    cf.br ^check
  ^check:
    %current = llvm.load %jobSlot atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %same = llvm.icmp "eq" %current, %seen : i64
    %drainSlot = llvm.mlir.addressof @strict_gc_drain_active : !llvm.ptr
    %draining = llvm.load %drainSlot atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %noDrain = llvm.mlir.constant(0 : i64) : i64
    %isQuiet = llvm.icmp "eq" %draining, %noDrain : i64
    %current1 = llvm.load %job1Slot atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %same1 = llvm.icmp "eq" %current1, %seen1 : i64
    %still = llvm.and %same, %isQuiet : i1
    %isSleeping = llvm.and %still, %same1 : i1
    cf.cond_br %isSleeping, ^sleep, ^leave
  ^sleep:
    %slept = llvm.call @SleepConditionVariableSRW(%signal, %lock, %forever, %shared) : (!llvm.ptr, !llvm.ptr, i32, i32) -> i32
    cf.br ^check
  ^leave:
    %awake = llvm.atomicrmw sub %sleepersSlot, %one seq_cst : !llvm.ptr, i64
    llvm.call @ReleaseSRWLockShared(%lock) : (!llvm.ptr) -> ()
    llvm.return
  }
  // wakes as many sleeping workers as the job has chunks for besides the caller's: waking all 95 for a job of 4 items
  // cost the caller about 0.3 ms, they all took the lock again before the next job could wake anyone
  llvm.func @strict_pool_wake(%helpers: i64, %group: i64) {
    %lock = llvm.mlir.addressof @strict_pool_lock : !llvm.ptr
    %earlySignal = llvm.mlir.addressof @strict_pool_signal : !llvm.ptr
    %lateSignal = llvm.mlir.addressof @strict_pool_late_signal : !llvm.ptr
    %earlyGroup = llvm.mlir.constant(0 : i64) : i64
    %isLate = llvm.icmp "ne" %group, %earlyGroup : i64
    %signal = llvm.select %isLate, %lateSignal, %earlySignal : i1, !llvm.ptr
    %earlySleepers = llvm.mlir.addressof @strict_pool_sleepers : !llvm.ptr
    %lateSleepers = llvm.mlir.addressof @strict_pool_late_sleepers : !llvm.ptr
    %sleepersSlot = llvm.select %isLate, %lateSleepers, %earlySleepers : i1, !llvm.ptr
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %sleepers = llvm.load %sleepersSlot atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %anyone = llvm.icmp "ne" %sleepers, %zero : i64
    %needed = llvm.icmp "sgt" %helpers, %zero : i64
    %waking = llvm.and %anyone, %needed : i1
    cf.cond_br %waking, ^wake, ^leave
  ^wake:
    llvm.call @AcquireSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    llvm.call @ReleaseSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    %everyone = llvm.icmp "sge" %helpers, %sleepers : i64
    cf.cond_br %everyone, ^all, ^some(%zero : i64)
  ^all:
    llvm.call @WakeAllConditionVariable(%signal) : (!llvm.ptr) -> ()
    llvm.return
  ^some(%woken: i64):
    %more = llvm.icmp "slt" %woken, %helpers : i64
    cf.cond_br %more, ^single, ^leave
  ^single:
    llvm.call @WakeConditionVariable(%signal) : (!llvm.ptr) -> ()
    %next = llvm.add %woken, %one : i64
    cf.br ^some(%next : i64)
  ^leave:
    llvm.return
  }
  // the caller of a job sleeps here until its last chunk is done instead of spinning through a slow chunk
  // (a folder test's caller spun a core for the slowest child), strict_pool_finished of that chunk wakes it
  llvm.func @strict_pool_await(%count: i64) {
    %lock = llvm.mlir.addressof @strict_pool_await_lock : !llvm.ptr
    %signal = llvm.mlir.addressof @strict_pool_finish : !llvm.ptr
    %doneSlot = llvm.mlir.addressof @strict_pool_done : !llvm.ptr
    %awaitingSlot = llvm.mlir.addressof @strict_pool_awaiting : !llvm.ptr
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    llvm.call @AcquireSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    llvm.store %one, %awaitingSlot atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^check
  ^check:
    %done = llvm.load %doneSlot atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %finished = llvm.icmp "sge" %done, %count : i64
    cf.cond_br %finished, ^leave, ^sleep
  ^sleep:
    %forever = llvm.mlir.constant(-1 : i32) : i32
    %exclusive = llvm.mlir.constant(0 : i32) : i32
    %slept = llvm.call @SleepConditionVariableSRW(%signal, %lock, %forever, %exclusive) : (!llvm.ptr, !llvm.ptr, i32, i32) -> i32
    cf.br ^check
  ^leave:
    llvm.store %zero, %awaitingSlot atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @ReleaseSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    llvm.return
  }
  llvm.func @strict_pool_finished() {
    %lock = llvm.mlir.addressof @strict_pool_await_lock : !llvm.ptr
    %signal = llvm.mlir.addressof @strict_pool_finish : !llvm.ptr
    %awaitingSlot = llvm.mlir.addressof @strict_pool_awaiting : !llvm.ptr
    %zero = llvm.mlir.constant(0 : i64) : i64
    %awaiting = llvm.load %awaitingSlot atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %asleep = llvm.icmp "ne" %awaiting, %zero : i64
    cf.cond_br %asleep, ^wake, ^leave
  ^wake:
    llvm.call @AcquireSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    llvm.call @ReleaseSRWLockExclusive(%lock) : (!llvm.ptr) -> ()
    llvm.call @WakeConditionVariable(%signal) : (!llvm.ptr) -> ()
    llvm.return
  ^leave:
    llvm.return
  }
  llvm.mlir.global internal constant @strict_gpu_driver("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00nvcuda.dll\00") : !llvm.array<27 x i8>
  llvm.mlir.global internal constant @strict_gpu_amd_driver("\0C\00\00\00\00\00\00\00\0C\00\00\00\00\00\00\00amdhip64.dll\00") : !llvm.array<29 x i8>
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
    %library = llvm.call @LoadLibraryA(%name) : (!llvm.ptr) -> !llvm.ptr
    return %library : !llvm.ptr
  }
  func.func private @strict_gpu_lookup(%library: !llvm.ptr, %name: !llvm.ptr) -> !llvm.ptr {
    %function = llvm.call @GetProcAddress(%library, %name) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    return %function : !llvm.ptr
  }
  // WDDM's cuMemGetInfo ignores other programs (22.5 of 24 GB free while another process held 12 GB, Windows paged
  // memory out instead of failing), NVML's free memory of the same device (by its PCI bus) counts them, all ones without
  llvm.mlir.global internal constant @strict_nvml("\08\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00nvml.dll\00") : !llvm.array<25 x i8>
  llvm.mlir.global internal constant @strict_nvml_init("\0B\00\00\00\00\00\00\00\0B\00\00\00\00\00\00\00nvmlInit_v2\00") : !llvm.array<28 x i8>
  llvm.mlir.global internal constant @strict_nvml_device("\20\00\00\00\00\00\00\00\20\00\00\00\00\00\00\00nvmlDeviceGetHandleByPciBusId_v2\00") : !llvm.array<49 x i8>
  llvm.mlir.global internal constant @strict_nvml_memory("\17\00\00\00\00\00\00\00\17\00\00\00\00\00\00\00nvmlDeviceGetMemoryInfo\00") : !llvm.array<40 x i8>
  llvm.mlir.global internal constant @strict_gpu_bus("\13\00\00\00\00\00\00\00\13\00\00\00\00\00\00\00cuDeviceGetPCIBusId\00") : !llvm.array<36 x i8>
  llvm.func @WriteFile(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @ReadFile(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @GetCurrentProcessId() -> i32
  llvm.mlir.global internal constant @strict_gpu_lock_owner("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00 pid %d\00") : !llvm.array<24 x i8>
  // the GPU lock (strict_gpu_lock_take) is StrictGpu.lock in the temporary folder (one of strict_gpu_load_begin another name), only its holder writes it (others may
  // read the executable and process id in it) and Windows deletes it when it is closed or the holder ends; 0 when another
  // process holds it, its path is in buffer then
  func.func private @strict_gpu_lock_try(%buffer: !llvm.ptr, %name: !llvm.ptr) -> i64 {
    %none = arith.constant 0 : i64
    %pathSize = arith.constant 260 : i32
    %given = llvm.call @GetTempPathA(%pathSize, %buffer) : (i32, !llvm.ptr) -> i32
    %nowhere = arith.constant 0 : i32
    %hasRoom = arith.cmpi ult, %given, %pathSize : i32
    %length = arith.select %hasRoom, %given, %nowhere : i32
    %length64 = arith.extui %length : i32 to i64
    %end = llvm.getelementptr %buffer[%length64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nameLength = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
    %ending = arith.constant 1 : i64
    %nameBytes = arith.addi %nameLength, %ending : i64
    %isVolatile = arith.constant false
    llvm.call_intrinsic "llvm.memcpy.p0.p0.i64"(%end, %name, %nameBytes, %isVolatile) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %access = arith.constant 1073807360 : i32
    %shareRead = arith.constant 1 : i32
    %always = arith.constant 4 : i32
    %deleting = arith.constant 67108992 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %handle = llvm.call @CreateFileA(%buffer, %access, %shareRead, %null, %always, %deleting, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    %address = llvm.ptrtoint %handle : !llvm.ptr to i64
    %invalid = arith.constant -1 : i64
    %isHeld = arith.cmpi ne, %address, %invalid : i64
    cf.cond_br %isHeld, ^owned, ^busy
  ^busy:
    return %none : i64
  ^owned:
    %text = llvm.getelementptr %buffer[300] : (!llvm.ptr) -> !llvm.ptr, i8
    %exeSize = arith.constant 260 : i32
    %exeLength = llvm.call @GetModuleFileNameA(%null, %text, %exeSize) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %exeLength64 = arith.extui %exeLength : i32 to i64
    %textEnd = llvm.getelementptr %text[%exeLength64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %process = llvm.call @GetCurrentProcessId() : () -> i32
    %ownerLengths = llvm.mlir.addressof @strict_gpu_lock_owner : !llvm.ptr
    %owner = llvm.getelementptr %ownerLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %room = arith.constant 40 : i64
    %ownerLength = llvm.call @strict_print_integer(%textEnd, %room, %owner, %process) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    %total = arith.addi %exeLength, %ownerLength : i32
    %one = arith.constant 1 : i64
    %countSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %written = llvm.call @WriteFile(%handle, %text, %total, %countSlot, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    return %address : i64
  }
  // the holder of the GPU lock at the path in buffer, empty when it can not be read
  func.func private @strict_gpu_lock_holder(%buffer: !llvm.ptr) -> !llvm.ptr {
    %end = arith.constant 0 : i8
    %text = llvm.getelementptr %buffer[300] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %end, %text : i8, !llvm.ptr
    %reading = arith.constant -2147483648 : i32
    %shareAll = arith.constant 7 : i32
    %existing = arith.constant 3 : i32
    %normal = arith.constant 128 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %reader = llvm.call @CreateFileA(%buffer, %reading, %shareAll, %null, %existing, %normal, %null) : (!llvm.ptr, i32, i32, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
    %address = llvm.ptrtoint %reader : !llvm.ptr to i64
    %invalid = arith.constant -1 : i64
    %isOpen = arith.cmpi ne, %address, %invalid : i64
    cf.cond_br %isOpen, ^read, ^done
  ^read:
    %one = arith.constant 1 : i64
    %countSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %zero = arith.constant 0 : i32
    llvm.store %zero, %countSlot : i32, !llvm.ptr
    %most = arith.constant 299 : i32
    %read = llvm.call @ReadFile(%reader, %text, %most, %countSlot, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    %count = llvm.load %countSlot : !llvm.ptr -> i32
    %count64 = arith.extui %count : i32 to i64
    %textEnd = llvm.getelementptr %text[%count64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %end, %textEnd : i8, !llvm.ptr
    %closed = llvm.call @CloseHandle(%reader) : (!llvm.ptr) -> i32
    cf.br ^done
  ^done:
    return %text : !llvm.ptr
  }
  func.func private @strict_gpu_lock_give(%handle: i64) {
    %file = llvm.inttoptr %handle : i64 to !llvm.ptr
    %closed = llvm.call @CloseHandle(%file) : (!llvm.ptr) -> i32
    return
  }
  func.func private @strict_gpu_others_free() -> i64 {
    %unknown = arith.constant -1 : i64
    %unset = llvm.mlir.zero : !llvm.ptr
    %isAmd = func.call @strict_gpu_is_amd() : () -> i1
    cf.cond_br %isAmd, ^unknown, ^load
  ^load:
    %nvmlNameLengths = llvm.mlir.addressof @strict_nvml : !llvm.ptr
    %nvmlName = llvm.getelementptr %nvmlNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %nvml = llvm.call @LoadLibraryA(%nvmlName) : (!llvm.ptr) -> !llvm.ptr
    %noNvml = llvm.icmp "eq" %nvml, %unset : !llvm.ptr
    cf.cond_br %noNvml, ^unknown, ^resolve
  ^resolve:
    %initNameLengths = llvm.mlir.addressof @strict_nvml_init : !llvm.ptr
    %initName = llvm.getelementptr %initNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %init = llvm.call @GetProcAddress(%nvml, %initName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %deviceNameLengths = llvm.mlir.addressof @strict_nvml_device : !llvm.ptr
    %deviceName = llvm.getelementptr %deviceNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %device = llvm.call @GetProcAddress(%nvml, %deviceName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %memoryNameLengths = llvm.mlir.addressof @strict_nvml_memory : !llvm.ptr
    %memoryName = llvm.getelementptr %memoryNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %memory = llvm.call @GetProcAddress(%nvml, %memoryName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cudaNameLengths = llvm.mlir.addressof @strict_gpu_driver : !llvm.ptr
    %cudaName = llvm.getelementptr %cudaNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %cuda = llvm.call @LoadLibraryA(%cudaName) : (!llvm.ptr) -> !llvm.ptr
    %busNameLengths = llvm.mlir.addressof @strict_gpu_bus : !llvm.ptr
    %busName = llvm.getelementptr %busNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %bus = llvm.call @GetProcAddress(%cuda, %busName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %noInit = llvm.icmp "eq" %init, %unset : !llvm.ptr
    %noDevice = llvm.icmp "eq" %device, %unset : !llvm.ptr
    %noMemory = llvm.icmp "eq" %memory, %unset : !llvm.ptr
    %noBus = llvm.icmp "eq" %bus, %unset : !llvm.ptr
    %noNvmlCall = arith.ori %noInit, %noDevice : i1
    %noCall = arith.ori %noMemory, %noBus : i1
    %anyMissing = arith.ori %noNvmlCall, %noCall : i1
    cf.cond_br %anyMissing, ^unknown, ^query
  ^query:
    %zero32 = arith.constant 0 : i32
    %busLength = arith.constant 32 : i32
    %one = arith.constant 1 : i64
    %three = arith.constant 3 : i64
    %busBytes = arith.constant 32 : i64
    %initialized = llvm.call %init() : !llvm.ptr, () -> i32
    %busText = llvm.alloca %busBytes x i8 : (i64) -> !llvm.ptr
    %named = llvm.call %bus(%busText, %busLength, %zero32) : !llvm.ptr, (!llvm.ptr, i32, i32) -> i32
    %handleSlot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %found = llvm.call %device(%busText, %handleSlot) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i32
    %setUp = arith.ori %initialized, %named : i32
    %ready = arith.ori %setUp, %found : i32
    %ok = arith.cmpi eq, %ready, %zero32 : i32
    cf.cond_br %ok, ^measure, ^unknown
  ^measure:
    %handle = llvm.load %handleSlot : !llvm.ptr -> !llvm.ptr
    %sizes = llvm.alloca %three x i64 : (i64) -> !llvm.ptr
    %read = llvm.call %memory(%handle, %sizes) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i32
    %failed = arith.cmpi ne, %read, %zero32 : i32
    cf.cond_br %failed, ^unknown, ^free
  ^free:
    %freeSlot = llvm.getelementptr %sizes[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %free = llvm.load %freeSlot : !llvm.ptr -> i64
    return %free : i64
  ^unknown:
    return %unknown : i64
  }
  llvm.mlir.global internal constant @strict_gpu_ptx_ending("\04\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00.ptx\00") : !llvm.array<21 x i8>
  llvm.mlir.global internal constant @strict_gpu_older_ending("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00.older.ptx\00") : !llvm.array<27 x i8>

  llvm.func @Sleep(i32)
  // Process.Wait: blocks this thread for the given seconds
  func.func private @strict_process_wait(%self: f64, %seconds: f64) -> f64 {
    %thousand = arith.constant 1000.0 : f64
    %milliseconds = arith.mulf %seconds, %thousand : f64
    %wait = arith.fptosi %milliseconds : f64 to i32
    llvm.call @Sleep(%wait) : (i32) -> ()
    %none = arith.constant 0.0 : f64
    return %none : f64
  }
  func.func private @strict_test_pause() {
    %wait = arith.constant 1 : i32
    llvm.call @Sleep(%wait) : (i32) -> ()
    return
  }
  llvm.func @strict_test_thread(%argument: !llvm.ptr) -> i32 {
    func.call @strict_test_watch() : () -> ()
    %zero = arith.constant 0 : i32
    llvm.return %zero : i32
  }
  func.func private @strict_test_spawn() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %procedure = llvm.mlir.addressof @strict_test_thread : !llvm.ptr
    %stack = arith.constant 0 : i64
    %flags = arith.constant 0 : i32
    %thread = llvm.call @CreateThread(%null, %stack, %procedure, %null, %flags, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> !llvm.ptr
    %created = llvm.icmp "ne" %thread, %null : !llvm.ptr
    cf.cond_br %created, ^close, ^done
  ^close:
    %closed = llvm.call @CloseHandle(%thread) : (!llvm.ptr) -> i32
    cf.br ^done
  ^done:
    return %created : i1
  }

  func.func private @strict_test_quit() {
    %current = arith.constant -1 : i64
    %process = llvm.inttoptr %current : i64 to !llvm.ptr
    %failure = arith.constant 1 : i32
    %killed = llvm.call @TerminateProcess(%process, %failure) : (!llvm.ptr, i32) -> i32
    return
  }
  llvm.mlir.global internal constant @strict_test_winsock("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00ws2_32.dll\00") : !llvm.array<27 x i8>
  llvm.mlir.global internal constant @strict_test_select("\06\00\00\00\00\00\00\00\06\00\00\00\00\00\00\00select\00") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @strict_test_receive("\04\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00recv\00") : !llvm.array<21 x i8>
  // whether the peer closed the socket: readable at once but no byte to peek (a served request's caller went away)
  func.func private @strict_test_hungup(%socket: i64) -> i1 {
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %libraryNameLengths = llvm.mlir.addressof @strict_test_winsock : !llvm.ptr
    %libraryName = llvm.getelementptr %libraryNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %library = llvm.call @LoadLibraryA(%libraryName) : (!llvm.ptr) -> !llvm.ptr
    %selectNameLengths = llvm.mlir.addressof @strict_test_select : !llvm.ptr
    %selectName = llvm.getelementptr %selectNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %select = llvm.call @GetProcAddress(%library, %selectName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %receiveNameLengths = llvm.mlir.addressof @strict_test_receive : !llvm.ptr
    %receiveName = llvm.getelementptr %receiveNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %receive = llvm.call @GetProcAddress(%library, %receiveName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %hasSelect = llvm.icmp "ne" %select, %null : !llvm.ptr
    %hasReceive = llvm.icmp "ne" %receive, %null : !llvm.ptr
    %usable = arith.andi %hasSelect, %hasReceive : i1
    cf.cond_br %usable, ^select, ^done(%false : i1)
  ^select:
    %two = arith.constant 2 : i64
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i64
    %set = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    llvm.store %one, %set : i64, !llvm.ptr
    %entry = llvm.getelementptr %set[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %socket, %entry : i64, !llvm.ptr
    %limit = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    llvm.store %zero, %limit : i64, !llvm.ptr
    %ignored = arith.constant 0 : i32
    %ready = llvm.call %select(%ignored, %set, %null, %null, %limit) : !llvm.ptr, (i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %readable = arith.cmpi sgt, %ready, %ignored : i32
    cf.cond_br %readable, ^peek, ^done(%false : i1)
  ^peek:
    %byte = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %handle = llvm.inttoptr %socket : i64 to !llvm.ptr
    %wanted = arith.constant 1 : i32
    %peek = arith.constant 2 : i32
    %got = llvm.call %receive(%handle, %byte, %wanted, %peek) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i32, i32) -> i32
    %closed = arith.cmpi sle, %got, %ignored : i32
    cf.br ^done(%closed : i1)
  ^done(%hungUp: i1):
    return %hungUp : i1
  }
  // writes a formatted log line to handle, the socket strict_log routes to
  func.func private @strict_log_handle(%handle: i64, %format: !llvm.ptr, %text: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.constant 0 : i64
    %measured = llvm.call @snprintf(%null, %none, %format, %text) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i32
    %length = arith.extsi %measured : i32 to i64
    %one = arith.constant 1 : i64
    %size = arith.addi %length, %one : i64
    %buffer = func.call @strict_alloc_text(%size) : (i64) -> !llvm.ptr
    %formatted = llvm.call @snprintf(%buffer, %size, %format, %text) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i32
    %isCaptured = func.call @strict_capture_add(%handle, %buffer, %length) : (i64, !llvm.ptr, i64) -> i1
    cf.cond_br %isCaptured, ^captured, ^write
  ^captured:
    return
  ^write:
    %target = llvm.inttoptr %handle : i64 to !llvm.ptr
    %count = arith.trunci %length : i64 to i32
    %slots = arith.constant 1 : i64
    %done = llvm.alloca %slots x i32 : (i64) -> !llvm.ptr
    %result = llvm.call @WriteFile(%target, %buffer, %count, %done, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    return
  }
  // the start addresses of the functions of the stack frames for strict_places_print, from the unwind data of the image
  llvm.func @RtlCaptureStackBackTrace(i32, i32, !llvm.ptr, !llvm.ptr) -> i16
  llvm.func @RtlLookupFunctionEntry(i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  // the thread that armed the command limit (TestBudget.Limit): past the limit the watcher suspends it and unwinds its
  // stack, so a command spinning in a loop names the Strict methods it is in before it ends
  llvm.mlir.global internal @strict_command_thread(0 : i64) : i64
  llvm.func @SuspendThread(!llvm.ptr) -> i32
  llvm.func @GetThreadContext(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @RtlVirtualUnwind(i32, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @strict_command_thread_keep() {
    %access = arith.constant 2097151 : i32
    %no = arith.constant 0 : i32
    %id = llvm.call @GetCurrentThreadId() : () -> i32
    %handle = llvm.call @OpenThread(%access, %no, %id) : (i32, i32, i32) -> !llvm.ptr
    %bits = llvm.ptrtoint %handle : !llvm.ptr to i64
    %slot = llvm.mlir.addressof @strict_command_thread : !llvm.ptr
    %old = llvm.atomicrmw xchg %slot, %bits acq_rel : !llvm.ptr, i64
    %zero = arith.constant 0 : i64
    %hadOld = arith.cmpi ne, %old, %zero : i64
    cf.cond_br %hadOld, ^close, ^done
  ^close:
    %oldHandle = llvm.inttoptr %old : i64 to !llvm.ptr
    %closed = llvm.call @CloseHandle(%oldHandle) : (!llvm.ptr) -> i32
    cf.br ^done
  ^done:
    return
  }
  // MEMORY_BASIC_INFORMATION: 48 bytes, BaseAddress at 0, RegionSize at 24
  llvm.func @VirtualQuery(!llvm.ptr, !llvm.ptr, i64) -> i64
  // the end of the stack rsp is in: its used part is one region
  func.func private @strict_stack_end(%rsp: i64) -> i64 {
    %words = arith.constant 6 : i64
    %bytes = arith.constant 48 : i64
    %region = llvm.alloca %words x i64 : (i64) -> !llvm.ptr
    %at = llvm.inttoptr %rsp : i64 to !llvm.ptr
    %got = llvm.call @VirtualQuery(%at, %region, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %zero = arith.constant 0 : i64
    %isKnown = arith.cmpi ne, %got, %zero : i64
    cf.cond_br %isKnown, ^known, ^unknown
  ^known:
    %base = llvm.load %region : !llvm.ptr -> i64
    %sizeSlot = llvm.getelementptr %region[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %size = llvm.load %sizeSlot : !llvm.ptr -> i64
    %top = arith.addi %base, %size : i64
    return %top : i64
  ^unknown:
    return %zero : i64
  }
  // a return address follows a call: E8 with 32 bit, or FF /2 with 2, 3, 4, 6 or 7 bytes
  func.func private @strict_after_call(%pc: i64) -> i1 {
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %eight = arith.constant 8 : i64
    %direct = arith.constant -24 : i8
    %indirect = arith.constant -1 : i8
    %middle = arith.constant 56 : i8
    %callBits = arith.constant 16 : i8
    %return = llvm.inttoptr %pc : i64 to !llvm.ptr
    %five = llvm.getelementptr %return[-5] : (!llvm.ptr) -> !llvm.ptr, i8
    %fiveByte = llvm.load %five : !llvm.ptr -> i8
    %isDirect = arith.cmpi eq, %fiveByte, %direct : i8
    cf.br ^length(%two, %isDirect : i64, i1)
  ^length(%back: i64, %found: i1):
    %more = arith.cmpi slt, %back, %eight : i64
    cf.cond_br %more, ^compare, ^done
  ^compare:
    %zero = arith.constant 0 : i64
    %offset = arith.subi %zero, %back : i64
    %opcodeAt = llvm.getelementptr %return[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %opcode = llvm.load %opcodeAt : !llvm.ptr -> i8
    %isIndirect = arith.cmpi eq, %opcode, %indirect : i8
    %operandAt = llvm.getelementptr %opcodeAt[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %operand = llvm.load %operandAt : !llvm.ptr -> i8
    %kind = arith.andi %operand, %middle : i8
    %isCall = arith.cmpi eq, %kind, %callBits : i8
    %isHere = arith.andi %isIndirect, %isCall : i1
    %any = arith.ori %found, %isHere : i1
    %next = arith.addi %back, %one : i64
    cf.br ^length(%next, %any : i64, i1)
  ^done:
    return %found : i1
  }
  // a function with a frame register (UNWIND_INFO byte 3, CONTEXT registers from 120 on) is only unwound when that
  // register points into the stack: a function skipped before it may have changed the register
  func.func private @strict_unwindable(%base: i64, %entry: !llvm.ptr, %context: !llvm.ptr, %rsp: i64, %top: i64) -> i1 {
    %unwindSlot = llvm.getelementptr %entry[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %unwindOffset = llvm.load %unwindSlot : !llvm.ptr -> i32
    %unwindWide = arith.extui %unwindOffset : i32 to i64
    %unwindAt = arith.addi %base, %unwindWide : i64
    %unwind = llvm.inttoptr %unwindAt : i64 to !llvm.ptr
    %frameSlot = llvm.getelementptr %unwind[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %frameByte = llvm.load %frameSlot : !llvm.ptr -> i8
    %frameWide = arith.extui %frameByte : i8 to i64
    %registerMask = arith.constant 15 : i64
    %register = arith.andi %frameWide, %registerMask : i64
    %zero = arith.constant 0 : i64
    %isPlain = arith.cmpi eq, %register, %zero : i64
    %registers = llvm.getelementptr %context[120] : (!llvm.ptr) -> !llvm.ptr, i8
    %valueSlot = llvm.getelementptr %registers[%register] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %value = llvm.load %valueSlot : !llvm.ptr -> i64
    %isAbove = arith.cmpi uge, %value, %rsp : i64
    %isBelow = arith.cmpi ult, %value, %top : i64
    %isInside = arith.andi %isAbove, %isBelow : i1
    %isGood = arith.ori %isPlain, %isInside : i1
    return %isGood : i1
  }
  // function starts of the kept thread's frames (CONTEXT: 1232 bytes, flags at 48, Rsp at 152, Rip at 248). The
  // compiler writes no unwind data for a function that can't throw: its frame is skipped word by word up to the next
  // return address of a function with unwind data
  func.func private @strict_command_stack(%frames: !llvm.ptr, %limit: i64) -> i64 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %eight = arith.constant 8 : i64
    %slot = llvm.mlir.addressof @strict_command_thread : !llvm.ptr
    %bits = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %isKept = arith.cmpi ne, %bits, %zero : i64
    cf.cond_br %isKept, ^suspend, ^none
  ^suspend:
    %thread = llvm.inttoptr %bits : i64 to !llvm.ptr
    %contextWords = arith.constant 154 : i64
    %context = llvm.alloca %contextWords x i64 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %contextBytes = arith.constant 1232 : i64
    %clear = arith.constant 0 : i32
    %cleared = llvm.call @memset(%context, %clear, %contextBytes) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %flagsSlot = llvm.getelementptr %context[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %full = arith.constant 1048587 : i32
    llvm.store %full, %flagsSlot : i32, !llvm.ptr
    %suspended = llvm.call @SuspendThread(%thread) : (!llvm.ptr) -> i32
    %got = llvm.call @GetThreadContext(%thread, %context) : (!llvm.ptr, !llvm.ptr) -> i32
    %baseSlot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %handlerSlot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %frameSlot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %ripSlot = llvm.getelementptr %context[248] : (!llvm.ptr) -> !llvm.ptr, i8
    %rspSlot = llvm.getelementptr %context[152] : (!llvm.ptr) -> !llvm.ptr, i8
    %null = llvm.mlir.zero : !llvm.ptr
    %failed = arith.constant 0 : i32
    %isRead = arith.cmpi ne, %got, %failed : i32
    cf.cond_br %isRead, ^bounds, ^resume(%zero : i64)
  ^bounds:
    %bottom = llvm.load %rspSlot : !llvm.ptr -> i64
    %end = func.call @strict_stack_end(%bottom) : (i64) -> i64
    %top = arith.subi %end, %eight : i64
    cf.br ^frame(%zero : i64)
  ^frame(%at: i64):
    %pc = llvm.load %ripSlot : !llvm.ptr -> i64
    %rsp = llvm.load %rspSlot : !llvm.ptr -> i64
    %more = arith.cmpi slt, %at, %limit : i64
    %isInside = arith.cmpi ult, %rsp, %top : i64
    %going = arith.andi %more, %isInside : i1
    cf.cond_br %going, ^lookup, ^resume(%at : i64)
  ^lookup:
    %entry = llvm.call @RtlLookupFunctionEntry(%pc, %baseSlot, %null) : (i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %isKnown = llvm.icmp "ne" %entry, %null : !llvm.ptr
    cf.cond_br %isKnown, ^known, ^skip(%rsp : i64)
  ^known:
    %base = llvm.load %baseSlot : !llvm.ptr -> i64
    %begin = llvm.load %entry : !llvm.ptr -> i32
    %offset = arith.extui %begin : i32 to i64
    %start = arith.addi %base, %offset : i64
    %target = llvm.getelementptr %frames[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %start, %target : i64, !llvm.ptr
    %next = arith.addi %at, %one : i64
    %isGood = func.call @strict_unwindable(%base, %entry, %context, %rsp, %top) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i1
    cf.cond_br %isGood, ^unwind, ^skipAfter
  ^unwind:
    %handler = llvm.call @RtlVirtualUnwind(%failed, %base, %pc, %entry, %context, %handlerSlot, %frameSlot, %null) : (i32, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %unwound = llvm.load %rspSlot : !llvm.ptr -> i64
    %isHigher = arith.cmpi ugt, %unwound, %rsp : i64
    cf.cond_br %isHigher, ^frame(%next : i64), ^resume(%next : i64)
  ^skipAfter:
    cf.br ^word(%rsp, %next : i64, i64)
  ^skip(%from: i64):
    cf.br ^word(%from, %at : i64, i64)
  ^word(%where: i64, %count: i64):
    %isStack = arith.cmpi ult, %where, %top : i64
    cf.cond_br %isStack, ^read, ^resume(%count : i64)
  ^read:
    %wordAt = llvm.inttoptr %where : i64 to !llvm.ptr
    %word = llvm.load %wordAt : !llvm.ptr -> i64
    %above = arith.addi %where, %eight : i64
    %caller = llvm.call @RtlLookupFunctionEntry(%word, %baseSlot, %null) : (i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %isCode = llvm.icmp "ne" %caller, %null : !llvm.ptr
    cf.cond_br %isCode, ^check, ^word(%above, %count : i64, i64)
  ^check:
    %isReturn = func.call @strict_after_call(%word) : (i64) -> i1
    cf.cond_br %isReturn, ^found, ^word(%above, %count : i64, i64)
  ^found:
    llvm.store %word, %ripSlot : i64, !llvm.ptr
    llvm.store %above, %rspSlot : i64, !llvm.ptr
    cf.br ^frame(%count : i64)
  ^resume(%total: i64):
    %resumed = llvm.call @ResumeThread(%thread) : (!llvm.ptr) -> i32
    return %total : i64
  ^none:
    return %zero : i64
  }
  func.func private @strict_stack_starts(%frames: !llvm.ptr, %limit: i64) -> i64 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %skipped = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %wanted = arith.trunci %limit : i64 to i32
    %captured = llvm.call @RtlCaptureStackBackTrace(%skipped, %wanted, %frames, %null) : (i32, i32, !llvm.ptr, !llvm.ptr) -> i16
    %count = arith.extui %captured : i16 to i64
    %baseSlot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    cf.br ^frame(%zero : i64)
  ^frame(%at: i64):
    %more = arith.cmpi slt, %at, %count : i64
    cf.cond_br %more, ^lookup, ^done
  ^lookup:
    %slot = llvm.getelementptr %frames[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pc = llvm.load %slot : !llvm.ptr -> i64
    %entry = llvm.call @RtlLookupFunctionEntry(%pc, %baseSlot, %null) : (i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %next = arith.addi %at, %one : i64
    %isKnown = llvm.icmp "ne" %entry, %null : !llvm.ptr
    cf.cond_br %isKnown, ^known, ^unknown
  ^known:
    %begin = llvm.load %entry : !llvm.ptr -> i32
    %offset = arith.extui %begin : i32 to i64
    %base = llvm.load %baseSlot : !llvm.ptr -> i64
    %start = arith.addi %base, %offset : i64
    llvm.store %start, %slot : i64, !llvm.ptr
    cf.br ^frame(%next : i64)
  ^unknown:
    llvm.store %zero, %slot : i64, !llvm.ptr
    cf.br ^frame(%next : i64)
  ^done:
    return %count : i64
  }
  func.func private @strict_gc_lane_index() -> i64 attributes {llvm.passthrough = ["alwaysinline"]} {
    %lane = func.call @strict_gc_lane_local() : () -> i64
    return %lane : i64
  }
  func.func private @strict_inside_slot() -> !llvm.ptr attributes {llvm.passthrough = ["alwaysinline"]} {
    %slot = llvm.mlir.addressof @strict_pool_inside : !llvm.ptr
    return %slot : !llvm.ptr
  }
  llvm.func @GetPriorityClass(!llvm.ptr) -> i32
  llvm.func @SetPriorityClass(!llvm.ptr, i32) -> i32
  llvm.mlir.global internal @strict_lowered_from(dense<0> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal @strict_lowered_depth(0 : i64) : i64
  // tests and checks run below normal (0x4000), children inherit it; lowering keeps the class it found and going back
  // restores that one, so a process started below normal stays there
  func.func private @strict_process_lower(%self: f64, %on: f64) -> f64 {
    %process = llvm.call @GetCurrentProcess() : () -> !llvm.ptr
    %depthSlot = llvm.mlir.addressof @strict_lowered_depth : !llvm.ptr
    %depth = llvm.load %depthSlot : !llvm.ptr -> i64
    %stack = llvm.mlir.addressof @strict_lowered_from : !llvm.ptr
    %one = arith.constant 1 : i64
    %none = arith.constant 0.0 : f64
    %isOn = arith.cmpf one, %on, %none : f64
    cf.cond_br %isOn, ^lower, ^restore
  ^lower:
    %limit = arith.constant 8 : i64
    %fits = arith.cmpi ult, %depth, %limit : i64
    cf.cond_br %fits, ^push, ^done
  ^push:
    %class = llvm.call @GetPriorityClass(%process) : (!llvm.ptr) -> i32
    %classWide = arith.extui %class : i32 to i64
    %pushSlot = llvm.getelementptr %stack[0, %depth] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
    llvm.store %classWide, %pushSlot : i64, !llvm.ptr
    %deeper = arith.addi %depth, %one : i64
    llvm.store %deeper, %depthSlot : i64, !llvm.ptr
    %below = arith.constant 16384 : i32
    %idle = arith.constant 64 : i32
    %isBelow = arith.cmpi eq, %class, %below : i32
    %isIdle = arith.cmpi eq, %class, %idle : i32
    %isLow = arith.ori %isBelow, %isIdle : i1
    cf.cond_br %isLow, ^done, ^set
  ^set:
    %lowered = llvm.call @SetPriorityClass(%process, %below) : (!llvm.ptr, i32) -> i32
    cf.br ^done
  ^restore:
    %zero = arith.constant 0 : i64
    %isEmpty = arith.cmpi eq, %depth, %zero : i64
    cf.cond_br %isEmpty, ^done, ^pop
  ^pop:
    %top = arith.subi %depth, %one : i64
    llvm.store %top, %depthSlot : i64, !llvm.ptr
    %popSlot = llvm.getelementptr %stack[0, %top] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
    %saved = llvm.load %popSlot : !llvm.ptr -> i64
    %savedClass = arith.trunci %saved : i64 to i32
    %restored = llvm.call @SetPriorityClass(%process, %savedClass) : (!llvm.ptr, i32) -> i32
    cf.br ^done
  ^done:
    return %none : f64
  }
  func.func private @strict_process_islowered(%self: f64) -> f64 {
    %process = llvm.call @GetCurrentProcess() : () -> !llvm.ptr
    %class = llvm.call @GetPriorityClass(%process) : (!llvm.ptr) -> i32
    %below = arith.constant 16384 : i32
    %idle = arith.constant 64 : i32
    %isBelow = arith.cmpi eq, %class, %below : i32
    %isIdle = arith.cmpi eq, %class, %idle : i32
    %isLow = arith.ori %isBelow, %isIdle : i1
    %yes = arith.constant 1.0 : f64
    %no = arith.constant 0.0 : f64
    %result = arith.select %isLow, %yes, %no : f64
    return %result : f64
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
