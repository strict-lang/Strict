  // the heap the collector reserves (its page table and cards are an 8192th and a 512th of it)
  llvm.mlir.global internal constant @strict_heap_bytes(68719476736 : i64) : i64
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
  func.func private @strict_stack_top(%stack: !llvm.ptr) -> i64 {
    %top = llvm.ptrtoint %stack : !llvm.ptr to i64
    return %top : i64
  }
  // snprintf with one or two numbers, its size is 32 bits in wasm32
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
  llvm.func @mmap(!llvm.ptr, i64, i32, i32, i32, i64) -> !llvm.ptr
  llvm.func @strict_crash_log(%text: !llvm.ptr) {
    llvm.return
  }
  llvm.func @madvise(!llvm.ptr, i64, i32) -> i32
  // a null pointer when the addresses have no free piece of that size
  func.func private @strict_reserve(%size: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %readWrite = arith.constant 3 : i32
    %privateAnonymousNoReserve = arith.constant 16418 : i32
    %noFile = arith.constant -1 : i32
    %noOffset = arith.constant 0 : i64
    %failure = arith.constant -1 : i64
    %reserved = llvm.call @mmap(%null, %size, %readWrite, %privateAnonymousNoReserve, %noFile, %noOffset) : (!llvm.ptr, i64, i32, i32, i32, i64) -> !llvm.ptr
    %address = llvm.ptrtoint %reserved : !llvm.ptr to i64
    %failed = arith.cmpi eq, %address, %failure : i64
    %result = llvm.select %failed, %null, %reserved : i1, !llvm.ptr
    return %result : !llvm.ptr
  }
  llvm.func @getrlimit(i32, !llvm.ptr) -> i32
  llvm.func @setrlimit(i32, !llvm.ptr) -> i32
  // the system gives pages of the reserved heap without a question, only a confined process (strict_confined) has a
  // limit: the memory it uses with the new pages, 0 for none
  llvm.mlir.global internal @strict_memory_limit(0 : i64) : i64
  // no limit of the system counts a process with all it starts, so each keeps its own heap below it
  func.func private @strict_heap_held(%bytes: i64) {
    %limitSlot = llvm.mlir.addressof @strict_memory_limit : !llvm.ptr
    llvm.store %bytes, %limitSlot : i64, !llvm.ptr
    return
  }
  // what was refused, as the line after the one with the limit
  llvm.mlir.global internal constant @strict_details_format("Refused were %lld bytes more\00") : !llvm.array<29 x i8>
  func.func private @strict_held_details(%bytes: i64, %text: !llvm.ptr, %size: i64) {
    %format = llvm.mlir.addressof @strict_details_format : !llvm.ptr
    %written = llvm.call @snprintf(%text, %size, %format, %bytes) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i32
    return
  }
  // whether a limit set outside of strict refused the bytes: only a Windows job tells it
  func.func private @strict_held_outside(%bytes: i64) -> i1 {
    %no = arith.constant false
    return %no : i1
  }
  // whether this process tells the limit of its job: each has a limit of its own here
  func.func private @strict_held_turn() -> i1 {
    %yes = arith.constant true
    return %yes : i1
  }
  func.func private @strict_hold(%bytes: i64, %processes: i32) -> i1 {
    %none = arith.constant 0 : i64
    %isAsking = arith.cmpi slt, %bytes, %none : i64
    cf.cond_br %isAsking, ^unable, ^keep
  ^unable:
    %false = arith.constant false
    return %false : i1
  ^keep:
    func.call @strict_heap_held(%bytes) : (i64) -> ()
    %true = arith.constant true
    return %true : i1
  }
  func.func private @strict_environment_set(%name: !llvm.ptr, %text: !llvm.ptr) {
    %always = arith.constant 1 : i32
    %changed = llvm.call @setenv(%name, %text, %always) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    return
  }
  func.func private @strict_committed(%at: !llvm.ptr, %size: i64) -> i1 {
    %limitSlot = llvm.mlir.addressof @strict_memory_limit : !llvm.ptr
    %limit = llvm.load %limitSlot : !llvm.ptr -> i64
    %unlimited = arith.constant 0 : i64
    %isFree = arith.cmpi eq, %limit, %unlimited : i64
    cf.cond_br %isFree, ^done(%isFree : i1), ^asked
  ^asked:
    %formatLengths = llvm.mlir.addressof @strict_statm_format : !llvm.ptr
    %format = llvm.getelementptr %formatLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %used = func.call @strict_statm_bytes(%format) : (!llvm.ptr) -> i64
    %most = arith.addi %used, %size : i64
    %fits = arith.cmpi sle, %most, %limit : i64
    cf.br ^done(%fits : i1)
  ^done(%committed: i1):
    return %committed : i1
  }
  func.func private @strict_decommit(%at: !llvm.ptr, %size: i64) {
    %dontNeed = arith.constant 4 : i32
    %advised = llvm.call @madvise(%at, %size, %dontNeed) : (!llvm.ptr, i64, i32) -> i32
    return
  }
  llvm.func @opendir(!llvm.ptr) -> !llvm.ptr
  llvm.func @readdir(!llvm.ptr) -> !llvm.ptr
  llvm.func @closedir(!llvm.ptr) -> i32
  llvm.func @mkdir(!llvm.ptr, i32) -> i32
  llvm.func @fnmatch(!llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.func @qsort(!llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @strcasecmp(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @getenv(!llvm.ptr) -> !llvm.ptr
  llvm.func @setenv(!llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.func @unsetenv(!llvm.ptr) -> i32
  llvm.func @access(!llvm.ptr, i32) -> i32
  llvm.func @close(i32) -> i32
  llvm.func @unlink(!llvm.ptr) -> i32
  llvm.func @fork() -> i32
  llvm.func @execl(!llvm.ptr, !llvm.ptr, ...) -> i32
  llvm.func @_exit(i32)
  llvm.func @setsid() -> i32
  llvm.func @prctl(i32, i64, i64, i64, i64) -> i32
  llvm.func @waitpid(i32, !llvm.ptr, i32) -> i32
  llvm.func @wait4(i32, !llvm.ptr, i32, !llvm.ptr) -> i32
  llvm.func @kill(i32, i32) -> i32
  llvm.func @sched_yield() -> i32
  // a thread that waited long gives its processor to a thread that is ready to run
  llvm.func @strict_yield() {
    %switched = llvm.call @sched_yield() : () -> i32
    llvm.return
  }
  llvm.func @readlink(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @stat(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @localtime(!llvm.ptr) -> !llvm.ptr
  llvm.mlir.global internal constant @strict_separator_path("\01\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00/\00") : !llvm.array<18 x i8>
  llvm.mlir.global internal constant @strict_any_file("\01\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00*\00") : !llvm.array<18 x i8>
  // whether a file (no directory) is at name, without opening it
  func.func private @strict_file_reading(%name: !llvm.ptr) -> !llvm.ptr {
    %modeLengths = llvm.mlir.addressof @strict_read_mode : !llvm.ptr
    %mode = llvm.getelementptr %modeLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %file = llvm.call @fopen(%name, %mode) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    return %file : !llvm.ptr
  }
  func.func private @strict_file_present(%name: !llvm.ptr) -> i1 {
    %false = arith.constant false
    %existing = arith.constant 0 : i32
    %checked = llvm.call @access(%name, %existing) : (!llvm.ptr, i32) -> i32
    %found = arith.cmpi eq, %checked, %existing : i32
    cf.cond_br %found, ^kind, ^done(%false : i1)
  ^kind:
    %directory = llvm.call @opendir(%name) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isDirectory = llvm.icmp "ne" %directory, %null : !llvm.ptr
    cf.cond_br %isDirectory, ^close, ^done(%found : i1)
  ^close:
    %closed = llvm.call @closedir(%directory) : (!llvm.ptr) -> i32
    cf.br ^done(%false : i1)
  ^done(%present: i1):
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
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %directory = llvm.call @opendir(%name) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %exists = llvm.icmp "ne" %directory, %null : !llvm.ptr
    cf.cond_br %exists, ^close, ^done
  ^close:
    %closed = llvm.call @closedir(%directory) : (!llvm.ptr) -> i32
    cf.br ^done
  ^done:
    %result = func.call @strict_boolean(%exists) : (i1) -> f64
    return %result : f64
  }
  llvm.func @getcwd(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @fdopen(i32, !llvm.ptr) -> !llvm.ptr
  func.func private @strict_standard_input() -> !llvm.ptr {
    %standardInput = arith.constant 0 : i32
    %modeLengths = llvm.mlir.addressof @strict_read_mode : !llvm.ptr
    %mode = llvm.getelementptr %modeLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %stream = llvm.call @fdopen(%standardInput, %mode) : (i32, !llvm.ptr) -> !llvm.ptr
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
    %size = arith.constant 4096 : i64
    %path = func.call @strict_text_room(%size) : (i64) -> !llvm.ptr
    %terminator = arith.constant 0 : i8
    llvm.store %terminator, %path : i8, !llvm.ptr
    %found = llvm.call @getcwd(%path, %size) : (!llvm.ptr, i64) -> !llvm.ptr
    %system = func.call @strict_text_sealed(%path) : (!llvm.ptr) -> f64
    %result = func.call @strict_folder_current(%system) : (f64) -> f64
    return %result : f64
  }
  func.func private @strict_entry_linked(%name: !llvm.ptr) -> i1 {
    %one = arith.constant 1 : i64
    %none = arith.constant 0 : i64
    %target = llvm.alloca %one x i8 : (i64) -> !llvm.ptr
    %length = llvm.call @readlink(%name, %target, %one) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %result = arith.cmpi sge, %length, %none : i64
    return %result : i1
  }
  func.func private @strict_is_separator(%byte: i8) -> i1 {
    %slash = arith.constant 47 : i8
    %result = arith.cmpi eq, %byte, %slash : i8
    return %result : i1
  }
  // removes a file, an empty folder or a link, not what it leads to
  func.func private @strict_entry_removed(%name: !llvm.ptr) -> i1 {
    %success = arith.constant 0 : i32
    %removed = llvm.call @remove(%name) : (!llvm.ptr) -> i32
    %result = arith.cmpi eq, %removed, %success : i32
    return %result : i1
  }
  func.func private @strict_directory_create(%self: f64, %path: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %mode = arith.constant 511 : i32
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %created = llvm.call @mkdir(%name, %mode) : (!llvm.ptr, i32) -> i32
    %success = arith.constant 0 : i32
    %made = arith.cmpi eq, %created, %success : i32
    %result = func.call @strict_directory_created(%made, %path) : (i1, f64) -> f64
    return %result : f64
  }
  llvm.func @chdir(!llvm.ptr) -> i32
  llvm.func @realpath(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  // this thread changes its folder (strict_folder) and the process folder follows for native libraries, they open
  // relative paths there: threads in one server have to pass paths
  func.func private @strict_directory_change(%self: f64, %path: f64) -> f64 {
    %exists = func.call @strict_directory_exists(%self, %path) : (f64, f64) -> f64
    %no = arith.constant 0.0 : f64
    %yes = arith.constant 1.0 : f64
    %isFolder = arith.cmpf one, %exists, %no : f64
    cf.cond_br %isFolder, ^change, ^done(%no : f64)
  ^change:
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %size = arith.constant 4096 : i64
    %full = func.call @strict_alloc_text(%size) : (i64) -> !llvm.ptr
    %resolved = llvm.call @realpath(%name, %full) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isResolved = llvm.icmp "ne" %resolved, %null : !llvm.ptr
    cf.cond_br %isResolved, ^keep, ^done(%no : f64)
  ^keep:
    func.call @strict_folder_changed(%full) : (!llvm.ptr) -> ()
    %processFolder = llvm.call @chdir(%full) : (!llvm.ptr) -> i32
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
  llvm.func @strict_compare_names(%left: !llvm.ptr, %right: !llvm.ptr) -> i32 {
    %leftName = llvm.load %left : !llvm.ptr -> !llvm.ptr
    %rightName = llvm.load %right : !llvm.ptr -> !llvm.ptr
    %order = llvm.call @strcasecmp(%leftName, %rightName) : (!llvm.ptr, !llvm.ptr) -> i32
    llvm.return %order : i32
  }
  llvm.mlir.global internal constant @strict_itself("\01\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00.\00") : !llvm.array<18 x i8>
  // whether an entry of a listing is a folder: a link counts as what it leads to like on Windows, some file systems
  // give no type at all (0)
  func.func private @strict_entry_folder(%type: i8, %path: f64, %entryName: !llvm.ptr) -> i1 {
    %folderType = arith.constant 4 : i8
    %unknownType = arith.constant 0 : i8
    %linkType = arith.constant 10 : i8
    %existing = arith.constant 0 : i32
    %isFolder = arith.cmpi eq, %type, %folderType : i8
    %isUnknown = arith.cmpi eq, %type, %unknownType : i8
    %isLink = arith.cmpi eq, %type, %linkType : i8
    %isOpen = arith.ori %isUnknown, %isLink : i1
    cf.cond_br %isOpen, ^ask, ^done(%isFolder : i1)
  ^ask:
    %entryText = func.call @strict_text_from(%entryName) : (!llvm.ptr) -> f64
    %itselfLengths = llvm.mlir.addressof @strict_itself : !llvm.ptr
    %itselfText = llvm.getelementptr %itselfLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %itself = func.call @strict_bits(%itselfText) : (!llvm.ptr) -> f64
    %full = func.call @strict_path_join(%path, %entryText) : (f64, f64) -> f64
    %inside = func.call @strict_path_join(%full, %itself) : (f64, f64) -> f64
    %insideName = func.call @strict_named(%inside) : (f64) -> !llvm.ptr
    %checked = llvm.call @access(%insideName, %existing) : (!llvm.ptr, i32) -> i32
    %found = arith.cmpi eq, %checked, %existing : i32
    cf.br ^done(%found : i1)
  ^done(%result: i1):
    return %result : i1
  }
  func.func private @strict_directory_files_listed(%self: f64, %path: f64, %pattern: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %four = arith.constant 4.0 : f64
    %none = arith.constant 0 : i32
    %slotSize = arith.constant 8 : i64
    %anyTextLengths = llvm.mlir.addressof @strict_any_file : !llvm.ptr
    %anyText = llvm.getelementptr %anyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %any = func.call @strict_bits(%anyText) : (!llvm.ptr) -> f64
    %isUnset = arith.cmpf oeq, %pattern, %zero : f64
    %safePattern = arith.select %isUnset, %any, %pattern : f64
    %patternLength = func.call @strict_text_long(%safePattern) : (f64) -> f64
    %isEmpty = arith.cmpf oeq, %patternLength, %zero : f64
    %chosen = arith.select %isEmpty, %any, %safePattern : f64
    %patternText = func.call @strict_text_ptr(%chosen) : (f64) -> !llvm.ptr
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %created = func.call @strict_list_new(%four, %zero) : (f64, f64) -> f64
    %directory = llvm.call @opendir(%name) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %failed = llvm.icmp "eq" %directory, %null : !llvm.ptr
    cf.cond_br %failed, ^done(%created : f64), ^next(%created : f64)
  ^next(%current: f64):
    %entry = llvm.call @readdir(%directory) : (!llvm.ptr) -> !llvm.ptr
    %finished = llvm.icmp "eq" %entry, %null : !llvm.ptr
    cf.cond_br %finished, ^close(%current : f64), ^entry(%current : f64)
  ^entry(%found: f64):
    %typeSlot = llvm.getelementptr %entry[18] : (!llvm.ptr) -> !llvm.ptr, i8
    %type = llvm.load %typeSlot : !llvm.ptr -> i8
    %fileName = llvm.getelementptr %entry[19] : (!llvm.ptr) -> !llvm.ptr, i8
    %matched = llvm.call @fnmatch(%patternText, %fileName, %none) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %isMatch = arith.cmpi eq, %matched, %none : i32
    cf.cond_br %isMatch, ^matched, ^next(%found : f64)
  ^matched:
    %isFolder = func.call @strict_entry_folder(%type, %path, %fileName) : (i8, f64, !llvm.ptr) -> i1
    cf.cond_br %isFolder, ^next(%found : f64), ^add(%found : f64)
  ^add(%before: f64):
    %nameBits = func.call @strict_text_from(%fileName) : (!llvm.ptr) -> f64
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_bits(%emptyText) : (!llvm.ptr) -> f64
    %copied = func.call @strict_text_concat(%nameBits, %empty) : (f64, f64) -> f64
    %full = func.call @strict_path_join(%path, %copied) : (f64, f64) -> f64
    %added = func.call @strict_list_add(%before, %full) : (f64, f64) -> f64
    cf.br ^next(%added : f64)
  ^close(%all: f64):
    %closed = llvm.call @closedir(%directory) : (!llvm.ptr) -> i32
    %length = func.call @strict_list_length(%all) : (f64) -> f64
    %count = arith.fptosi %length : f64 to i64
    %items = func.call @strict_list_items(%all) : (f64) -> !llvm.ptr
    %compare = llvm.mlir.addressof @strict_compare_names : !llvm.ptr
    llvm.call @qsort(%items, %count, %slotSize, %compare) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    cf.br ^done(%all : f64)
  ^done(%result: f64):
    return %result : f64
  }
  // only Windows needs more than the driver to know what other programs hold on the GPU
  llvm.func @getpid() -> i32
  llvm.func @read(i32, !llvm.ptr, i64) -> i64
  llvm.func @ftruncate(i32, i64) -> i32
  llvm.mlir.global internal constant @strict_gpu_lock_folder("/tmp/\00") : !llvm.array<6 x i8>
  llvm.mlir.global internal constant @strict_gpu_lock_executable("\0E\00\00\00\00\00\00\00\0E\00\00\00\00\00\00\00/proc/self/exe\00") : !llvm.array<31 x i8>
  llvm.mlir.global internal constant @strict_gpu_lock_owner("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00 pid %d\00") : !llvm.array<24 x i8>
  // the GPU lock (strict_gpu_lock_take) is a flock on /tmp/StrictGpu.lock (one of strict_gpu_load_begin on another
  // name), its path is in buffer then, its holder writes its executable and process
  // id into it, the descriptor + 1 is the handle (closed by the system when the holder ends); 0 when another process
  // holds it, -1 when the file can not be opened (no lock then)
  func.func private @strict_gpu_lock_try(%buffer: !llvm.ptr, %name: !llvm.ptr) -> i64 {
    %none = arith.constant 0 : i64
    %unlocked = arith.constant -1 : i64
    %folder = llvm.mlir.addressof @strict_gpu_lock_folder : !llvm.ptr
    %folderBytes = arith.constant 5 : i64
    %ending = arith.constant 1 : i64
    %isVolatile = arith.constant false
    llvm.call_intrinsic "llvm.memcpy.p0.p0.i64"(%buffer, %folder, %folderBytes, %isVolatile) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %nameLength = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
    %nameBytes = arith.addi %nameLength, %ending : i64
    %nameAt = llvm.getelementptr %buffer[%folderBytes] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call_intrinsic "llvm.memcpy.p0.p0.i64"(%nameAt, %name, %nameBytes, %isVolatile) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %flags = arith.constant 524354 : i32
    %mode = arith.constant 438 : i32
    %descriptor = llvm.call @open(%buffer, %flags, %mode) vararg(!llvm.func<i32 (ptr, i32, ...)>) : (!llvm.ptr, i32, i32) -> i32
    %zero = arith.constant 0 : i32
    %opened = arith.cmpi sge, %descriptor, %zero : i32
    cf.cond_br %opened, ^lock, ^failed
  ^failed:
    return %unlocked : i64
  ^lock:
    %exclusive = arith.constant 6 : i32
    %locked = llvm.call @flock(%descriptor, %exclusive) : (i32, i32) -> i32
    %isHeld = arith.cmpi eq, %locked, %zero : i32
    cf.cond_br %isHeld, ^owned, ^busy
  ^busy:
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    return %none : i64
  ^owned:
    %emptied = llvm.call @ftruncate(%descriptor, %none) : (i32, i64) -> i32
    %text = llvm.getelementptr %buffer[300] : (!llvm.ptr) -> !llvm.ptr, i8
    %executableLengths = llvm.mlir.addressof @strict_gpu_lock_executable : !llvm.ptr
    %executable = llvm.getelementptr %executableLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %exeSize = arith.constant 260 : i64
    %linked = llvm.call @readlink(%executable, %text, %exeSize) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %isLinked = arith.cmpi sgt, %linked, %none : i64
    %exeLength = arith.select %isLinked, %linked, %none : i64
    %textEnd = llvm.getelementptr %text[%exeLength] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %process = llvm.call @getpid() : () -> i32
    %ownerLengths = llvm.mlir.addressof @strict_gpu_lock_owner : !llvm.ptr
    %owner = llvm.getelementptr %ownerLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %room = arith.constant 40 : i64
    %ownerLength = llvm.call @strict_print_integer(%textEnd, %room, %owner, %process) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    %ownerLength64 = arith.extsi %ownerLength : i32 to i64
    %total = arith.addi %exeLength, %ownerLength64 : i64
    %written = llvm.call @write(%descriptor, %text, %total) : (i32, !llvm.ptr, i64) -> i64
    %wide = arith.extsi %descriptor : i32 to i64
    %one = arith.constant 1 : i64
    %handle = arith.addi %wide, %one : i64
    return %handle : i64
  }
  // the holder of the GPU lock, empty when it can not be read
  func.func private @strict_gpu_lock_holder(%buffer: !llvm.ptr) -> !llvm.ptr {
    %end = arith.constant 0 : i8
    %text = llvm.getelementptr %buffer[300] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %end, %text : i8, !llvm.ptr
    %reading = arith.constant 524288 : i32
    %mode = arith.constant 0 : i32
    %descriptor = llvm.call @open(%buffer, %reading, %mode) vararg(!llvm.func<i32 (ptr, i32, ...)>) : (!llvm.ptr, i32, i32) -> i32
    %zero = arith.constant 0 : i32
    %opened = arith.cmpi sge, %descriptor, %zero : i32
    cf.cond_br %opened, ^read, ^done
  ^read:
    %most = arith.constant 299 : i64
    %count = llvm.call @read(%descriptor, %text, %most) : (i32, !llvm.ptr, i64) -> i64
    %none = arith.constant 0 : i64
    %isRead = arith.cmpi sgt, %count, %none : i64
    %length = arith.select %isRead, %count, %none : i64
    %textEnd = llvm.getelementptr %text[%length] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %end, %textEnd : i8, !llvm.ptr
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    cf.br ^done
  ^done:
    return %text : !llvm.ptr
  }
  func.func private @strict_gpu_lock_give(%handle: i64) {
    %none = arith.constant 0 : i64
    %isOpen = arith.cmpi sgt, %handle, %none : i64
    cf.cond_br %isOpen, ^close, ^done
  ^close:
    %one = arith.constant 1 : i64
    %wide = arith.subi %handle, %one : i64
    %descriptor = arith.trunci %wide : i64 to i32
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    cf.br ^done
  ^done:
    return
  }
  func.func private @strict_gpu_others_free() -> i64 {
    %unknown = arith.constant -1 : i64
    return %unknown : i64
  }
  func.func private @strict_directory_readmodified(%self: f64, %path: f64) -> f64 {
    %isMarked = func.call @strict_marks_wanted(%path) : (f64) -> i1
    cf.cond_br %isMarked, ^marks, ^newest
  ^marks:
    %folder = func.call @strict_marks_folder(%path) : (f64) -> f64
    %marks = func.call @strict_marks_tree(%folder) : (f64) -> i64
    %number = func.call @strict_marks_number(%marks) : (i64) -> f64
    return %number : f64
  ^newest:
    %newest = func.call @strict_directory_newest_tree(%path) : (f64) -> f64
    return %newest : f64
  }
  // newest modification time of the files in a folder matching a pattern (not its subfolders), 0 for none
  func.func private @strict_directory_newest(%self: f64, %path: f64, %pattern: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %isFile = arith.constant false
    %files = func.call @strict_directory_files(%self, %path, %pattern) : (f64, f64, f64) -> f64
    %newest = func.call @strict_newest_in(%files, %zero, %isFile) : (f64, f64, i1) -> f64
    return %newest : f64
  }
  // the last name of a path like the disk spells it: letter case counts here, so it is the given one
  func.func private @strict_directory_spell(%self: f64, %path: f64) -> f64 {
    %name = func.call @strict_path_last(%path) : (f64) -> f64
    return %name : f64
  }
  func.func private @strict_directory_directories_listed(%self: f64, %path: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %four = arith.constant 4.0 : f64
    %slotSize = arith.constant 8 : i64
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %created = func.call @strict_list_new(%four, %zero) : (f64, f64) -> f64
    %directory = llvm.call @opendir(%name) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %failed = llvm.icmp "eq" %directory, %null : !llvm.ptr
    cf.cond_br %failed, ^done(%created : f64), ^next(%created : f64)
  ^next(%current: f64):
    %entry = llvm.call @readdir(%directory) : (!llvm.ptr) -> !llvm.ptr
    %finished = llvm.icmp "eq" %entry, %null : !llvm.ptr
    cf.cond_br %finished, ^close(%current : f64), ^entry(%current : f64)
  ^entry(%found: f64):
    %typeSlot = llvm.getelementptr %entry[18] : (!llvm.ptr) -> !llvm.ptr, i8
    %type = llvm.load %typeSlot : !llvm.ptr -> i8
    %fileName = llvm.getelementptr %entry[19] : (!llvm.ptr) -> !llvm.ptr, i8
    %isDirectory = func.call @strict_entry_folder(%type, %path, %fileName) : (i8, f64, !llvm.ptr) -> i1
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
  ^close(%all: f64):
    %closed = llvm.call @closedir(%directory) : (!llvm.ptr) -> i32
    %length = func.call @strict_list_length(%all) : (f64) -> f64
    %count = arith.fptosi %length : f64 to i64
    %items = func.call @strict_list_items(%all) : (f64) -> !llvm.ptr
    %compare = llvm.mlir.addressof @strict_compare_names : !llvm.ptr
    llvm.call @qsort(%items, %count, %slotSize, %compare) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    cf.br ^done(%all : f64)
  ^done(%result: f64):
    return %result : f64
  }
  llvm.mlir.global internal constant @strict_path_variable("\04\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00PATH\00") : !llvm.array<21 x i8>
  llvm.mlir.global internal constant @strict_shell_name("\02\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00sh\00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_shell_command("\02\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00-c\00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_launch_quiet("\1B\00\00\00\00\00\00\00\1B\00\00\00\00\00\00\00 </dev/null >/dev/null 2>&1\00") : !llvm.array<44 x i8>
  llvm.mlir.global internal constant @strict_start_failed("\10\00\00\00\00\00\00\00\10\00\00\00\00\00\00\00could not start \00") : !llvm.array<33 x i8>
  // tools and downloads stop after 10 minutes (30 s stopped clang in parallel builds and model downloads)
  llvm.mlir.global internal constant @strict_timed_out("\09\00\00\00\00\00\00\00\09\00\00\00\00\00\00\00timed out\00") : !llvm.array<26 x i8>
  func.func private @strict_system_locale(%self: f64) -> f64 {
    %result = func.call @strict_language_setting() : () -> f64
    return %result : f64
  }
  func.func private @strict_process_operatingsystem(%self: f64) -> f64 {
    %nameLengths = llvm.mlir.addressof @strict_linux : !llvm.ptr
    %name = llvm.getelementptr %nameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %result = func.call @strict_bits(%name) : (!llvm.ptr) -> f64
    return %result : f64
  }
  llvm.mlir.global internal constant @strict_self_executable("\0E\00\00\00\00\00\00\00\0E\00\00\00\00\00\00\00/proc/self/exe\00") : !llvm.array<31 x i8>
  func.func private @strict_process_current(%self: f64) -> f64 {
    %size = arith.constant 4096 : i64
    %limit = arith.constant 4095 : i64
    %zero = arith.constant 0 : i64
    %path = func.call @strict_text_room(%size) : (i64) -> !llvm.ptr
    %linkLengths = llvm.mlir.addressof @strict_self_executable : !llvm.ptr
    %link = llvm.getelementptr %linkLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %length = llvm.call @readlink(%link, %path, %limit) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi slt, %length, %zero : i64
    %index = arith.select %failed, %zero, %length : i64
    %end = llvm.getelementptr %path[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %terminator = arith.constant 0 : i8
    llvm.store %terminator, %end : i8, !llvm.ptr
    %result = func.call @strict_text_sealed(%path) : (!llvm.ptr) -> f64
    return %result : f64
  }
  llvm.func @time(!llvm.ptr) -> i64
  llvm.func @clock_gettime(i32, !llvm.ptr) -> i32
  // moves on every 16.8 ms, for strict_parallel_took: CLOCK_MONOTONIC_COARSE reads what the kernel wrote at its last tick
  func.func private @strict_tick() -> i64 {
    %coarse = arith.constant 6 : i32
    %two = arith.constant 2 : i64
    %timespec = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    %read = llvm.call @clock_gettime(%coarse, %timespec) : (i32, !llvm.ptr) -> i32
    %nanosecondsSlot = llvm.getelementptr %timespec[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %seconds = llvm.load %timespec : !llvm.ptr -> i64
    %nanoseconds = llvm.load %nanosecondsSlot : !llvm.ptr -> i64
    %billion = arith.constant 1000000000 : i64
    %whole = arith.muli %seconds, %billion : i64
    %sum = arith.addi %whole, %nanoseconds : i64
    %shift = arith.constant 24 : i64
    %tick = arith.shrui %sum, %shift : i64
    return %tick : i64
  }
  func.func private @strict_clock() -> f64 {
    %monotonic = arith.constant 1 : i32
    %seconds = func.call @strict_clock_read(%monotonic) : (i32) -> f64
    return %seconds : f64
  }
  // CLOCK_MONOTONIC stops while the machine sleeps, the command limit uses the same clock
  func.func private @strict_awake_clock() -> f64 {
    %seconds = func.call @strict_clock() : () -> f64
    return %seconds : f64
  }
  func.func private @strict_time_now(%self: f64) -> f64 {
    %realtime = arith.constant 0 : i32
    %seconds = func.call @strict_clock_read(%realtime) : (i32) -> f64
    return %seconds : f64
  }
  // seconds this thread ran on a core (CLOCK_THREAD_CPUTIME_ID), what a collection really cost while cores were shared
  llvm.func @pthread_getcpuclockid(i64, !llvm.ptr) -> i32
  // the CPU time clock of the current thread other threads can read (a unit test's watchdog), 0 when there is none
  func.func private @strict_thread_clock() -> i64 {
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i32
    %clockSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %thread = llvm.call @pthread_self() : () -> i64
    %failed = llvm.call @pthread_getcpuclockid(%thread, %clockSlot) : (i64, !llvm.ptr) -> i32
    %found = arith.cmpi eq, %failed, %zero : i32
    %clock = llvm.load %clockSlot : !llvm.ptr -> i32
    %bits = arith.extui %clock : i32 to i64
    %marker = arith.constant 1099511627776 : i64
    %token = arith.ori %bits, %marker : i64
    %none = arith.constant 0 : i64
    %result = arith.select %found, %token, %none : i64
    return %result : i64
  }
  func.func private @strict_thread_clock_seconds(%token: i64) -> f64 {
    %clock = arith.trunci %token : i64 to i32
    %seconds = func.call @strict_clock_read(%clock) : (i32) -> f64
    return %seconds : f64
  }
  func.func private @strict_thread_seconds() -> f64 {
    %threadClock = arith.constant 3 : i32
    %seconds = func.call @strict_clock_read(%threadClock) : (i32) -> f64
    return %seconds : f64
  }
  func.func private @strict_clock_read(%clock: i32) -> f64 {
    %two = arith.constant 2 : i64
    %timespec = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    %read = llvm.call @clock_gettime(%clock, %timespec) : (i32, !llvm.ptr) -> i32
    %secondsSlot = llvm.getelementptr %timespec[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %nanosecondsSlot = llvm.getelementptr %timespec[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %whole = llvm.load %secondsSlot : !llvm.ptr -> i64
    %nanoseconds = llvm.load %nanosecondsSlot : !llvm.ptr -> i64
    %wholeFloat = arith.sitofp %whole : i64 to f64
    %nanosecondsFloat = arith.sitofp %nanoseconds : i64 to f64
    %billion = arith.constant 1.0e9 : f64
    %fraction = arith.divf %nanosecondsFloat, %billion : f64
    %seconds = arith.addf %wholeFloat, %fraction : f64
    return %seconds : f64
  }
  func.func private @strict_random_seed() -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %now = llvm.call @time(%null) : (!llvm.ptr) -> i64
    %one = arith.constant 1 : i64
    %slot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %address = llvm.ptrtoint %slot : !llvm.ptr to i64
    %mixed = arith.xori %now, %address : i64
    return %mixed : i64
  }
  llvm.func @open(!llvm.ptr, i32, ...) -> i32
  llvm.func @flock(i32, i32) -> i32
  llvm.func @futimens(i32, !llvm.ptr) -> i32
  // closes the descriptor of a file this process holds with File.HasTakenLock, entries keep descriptor + 1 as 0 means free
  func.func private @strict_file_unlocked(%path: f64) {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %held = func.call @strict_file_lock_taken(%path) : (f64) -> i64
    %found = arith.cmpi ne, %held, %zero : i64
    cf.cond_br %found, ^close, ^done
  ^close:
    %descriptor = arith.subi %held, %one : i64
    %number = arith.trunci %descriptor : i64 to i32
    %closed = llvm.call @close(%number) : (i32) -> i32
    cf.br ^done
  ^done:
    return
  }
  // holds an exclusive lock on the file until File.Delete or the end of this process, an empty file that was left gets
  // the time of now, one with content keeps its time
  func.func private @strict_file_islocked(%path: f64) -> f64 {
    %held = func.call @strict_file_hastakenlock(%path) : (f64) -> f64
    return %held : f64
  }
  func.func private @strict_file_hastakenlock(%path: f64) -> f64 {
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %flags = arith.constant 524354 : i32
    %mode = arith.constant 420 : i32
    %descriptor = llvm.call @open(%name, %flags, %mode) vararg(!llvm.func<i32 (ptr, i32, ...)>) : (!llvm.ptr, i32, i32) -> i32
    %none = arith.constant 0 : i32
    %opened = arith.cmpi sge, %descriptor, %none : i32
    cf.cond_br %opened, ^lock, ^failed
  ^lock:
    %exclusive = arith.constant 6 : i32
    %locked = llvm.call @flock(%descriptor, %exclusive) : (i32, i32) -> i32
    %held = arith.cmpi eq, %locked, %none : i32
    cf.cond_br %held, ^held, ^close
  ^close:
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    cf.br ^failed
  ^failed:
    %no = arith.constant 0.0 : f64
    return %no : f64
  ^held:
    %noBytes = arith.constant 0 : i64
    %bytes = func.call @strict_file_size(%name) : (!llvm.ptr) -> i64
    %isEmpty = arith.cmpi eq, %bytes, %noBytes : i64
    cf.cond_br %isEmpty, ^renew, ^keep
  ^renew:
    %now = llvm.mlir.zero : !llvm.ptr
    %renewed = llvm.call @futimens(%descriptor, %now) : (i32, !llvm.ptr) -> i32
    cf.br ^keep
  ^keep:
    %stored = arith.extsi %descriptor : i32 to i64
    %one = arith.constant 1 : i64
    %kept = arith.addi %stored, %one : i64
    func.call @strict_file_lock_kept(%path, %kept) : (f64, i64) -> ()
    %yes = arith.constant 1.0 : f64
    return %yes : f64
  }
  // adds the bytes at the end of the file in one step: the system puts them behind what other processes wrote until then;
  // 0 when all are written, 1 when the file did not open and 2 when the disk took a part only
  func.func private @strict_file_appended(%name: !llvm.ptr, %data: !llvm.ptr, %bytes: i64) -> i32 {
    %done = arith.constant 0 : i32
    %unopened = arith.constant 1 : i32
    %short = arith.constant 2 : i32
    %nothing = arith.constant 0 : i64
    %flags = arith.constant 525377 : i32
    %mode = arith.constant 438 : i32
    %descriptor = llvm.call @open(%name, %flags, %mode) vararg(!llvm.func<i32 (ptr, i32, ...)>) : (!llvm.ptr, i32, i32) -> i32
    %isOpened = arith.cmpi sge, %descriptor, %done : i32
    cf.cond_br %isOpened, ^left(%nothing : i64), ^failed
  ^failed:
    return %unopened : i32
  ^left(%at: i64):
    %rest = arith.subi %bytes, %at : i64
    %hasRest = arith.cmpi sgt, %rest, %nothing : i64
    cf.cond_br %hasRest, ^write, ^close(%done : i32)
  ^write:
    %from = llvm.getelementptr %data[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %written = llvm.call @write(%descriptor, %from, %rest) : (i32, !llvm.ptr, i64) -> i64
    %isFine = arith.cmpi sgt, %written, %nothing : i64
    %until = arith.addi %at, %written : i64
    cf.cond_br %isFine, ^left(%until : i64), ^close(%short : i32)
  ^close(%state: i32):
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    return %state : i32
  }
  // an open file never keeps another process from writing here
  func.func private @strict_file_held(%attempt: i32, %name: !llvm.ptr) -> i1 {
    %false = arith.constant false
    return %false : i1
  }
  // true when no file is left at name, a missing one too
  func.func private @strict_file_removed(%name: !llvm.ptr) -> i1 {
    %true = arith.constant true
    %success = arith.constant 0 : i32
    %removed = llvm.call @remove(%name) : (!llvm.ptr) -> i32
    %isRemoved = arith.cmpi eq, %removed, %success : i32
    cf.cond_br %isRemoved, ^done(%true : i1), ^look
  ^look:
    %found = llvm.call @access(%name, %success) : (!llvm.ptr, i32) -> i32
    %isMissing = arith.cmpi ne, %found, %success : i32
    cf.br ^done(%isMissing : i1)
  ^done(%result: i1):
    return %result : i1
  }
  func.func private @strict_file_rename(%path: f64, %newPath: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %newName = func.call @strict_named(%newPath) : (f64) -> !llvm.ptr
    %renamed = llvm.call @rename(%name, %newName) : (!llvm.ptr, !llvm.ptr) -> i32
    %done = arith.constant 0 : i32
    %isMoved = arith.cmpi eq, %renamed, %done : i32
    cf.cond_br %isMoved, ^moved, ^unmoved
  ^unmoved:
    %error = func.call @strict_file_unrenamed(%path) : (f64) -> f64
    return %error : f64
  ^moved:
    return %zero : f64
  }
  llvm.func @sigaction(i32, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @sigaltstack(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @write(i32, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @strict_overflow_text("\58\00\00\00\00\00\00\00\58\00\00\00\00\00\00\00Error: StackOverflow, methods called each other without end until the stack was used up\0A\00") : !llvm.array<105 x i8>
  llvm.func @strict_overflow_handler(%signal: i32, %info: !llvm.ptr, %context: !llvm.ptr) {
    %addressSlot = llvm.getelementptr %info[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %address = llvm.load %addressSlot : !llvm.ptr -> i64
    %baseSlot = llvm.mlir.addressof @strict_gc_stack : !llvm.ptr
    %base = llvm.load %baseSlot : !llvm.ptr -> i64
    %below = llvm.sub %base, %address : i64
    %window = llvm.mlir.constant(1073741824 : i64) : i64
    %isStack = llvm.icmp "ult" %below, %window : i64
    cf.cond_br %isStack, ^report, ^crash
  ^report:
    %null = llvm.mlir.zero : !llvm.ptr
    %flushed = llvm.call @fflush(%null) : (!llvm.ptr) -> i32
    %textLengths = llvm.mlir.addressof @strict_overflow_text : !llvm.ptr
    %text = llvm.getelementptr %textLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %length = llvm.mlir.constant(88 : i64) : i64
    %output = llvm.mlir.constant(1 : i32) : i32
    %written = llvm.call @write(%output, %text, %length) : (i32, !llvm.ptr, i64) -> i64
    %code = llvm.mlir.constant(139 : i32) : i32
    llvm.call @_exit(%code) : (i32) -> ()
    llvm.return
  ^crash:
    llvm.return
  }
  func.func private @strict_file_size(%name: !llvm.ptr) -> i64 {
    %size = arith.constant 256 : i64
    %buffer = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %status = llvm.call @stat(%name, %buffer) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %failed = arith.cmpi ne, %status, %none : i32
    %zero = arith.constant 0 : i64
    cf.cond_br %failed, ^done(%zero : i64), ^size
  ^size:
    %sizeSlot = llvm.getelementptr %buffer[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %bytes = llvm.load %sizeSlot : !llvm.ptr -> i64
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
    %size = arith.constant 256 : i64
    %buffer = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %status = llvm.call @stat(%name, %buffer) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %failed = arith.cmpi ne, %status, %none : i32
    %zero = arith.constant 0.0 : f64
    cf.cond_br %failed, ^done(%zero : f64), ^time
  ^time:
    %secondsSlot = llvm.getelementptr %buffer[88] : (!llvm.ptr) -> !llvm.ptr, i8
    %seconds = llvm.load %secondsSlot : !llvm.ptr -> i64
    %nanosecondsSlot = llvm.getelementptr %buffer[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %nanoseconds = llvm.load %nanosecondsSlot : !llvm.ptr -> i64
    %whole = arith.sitofp %seconds : i64 to f64
    %part = arith.sitofp %nanoseconds : i64 to f64
    %billion = arith.constant 1.0e9 : f64
    %fraction = arith.divf %part, %billion : f64
    %time = arith.addf %whole, %fraction : f64
    cf.br ^done(%time : f64)
  ^done(%result: f64):
    return %result : f64
  }
  func.func private @strict_file_changed(%path: f64) -> f64 {
    %overriddenText = func.call @strict_overridden(%path) : (f64) -> f64
    %unsetText = arith.constant 0.0 : f64
    %isOverridden = arith.cmpf one, %overriddenText, %unsetText : f64
    cf.cond_br %isOverridden, ^overridden, ^disk
  ^overridden:
    return %unsetText : f64
  ^disk:
    %size = arith.constant 256 : i64
    %buffer = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %status = llvm.call @stat(%name, %buffer) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %failed = arith.cmpi ne, %status, %none : i32
    %zero = arith.constant 0.0 : f64
    cf.cond_br %failed, ^done(%zero : f64), ^time
  ^time:
    %writeSecondsSlot = llvm.getelementptr %buffer[88] : (!llvm.ptr) -> !llvm.ptr, i8
    %writeSeconds = llvm.load %writeSecondsSlot : !llvm.ptr -> i64
    %writeNanoSlot = llvm.getelementptr %buffer[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %writeNano = llvm.load %writeNanoSlot : !llvm.ptr -> i64
    %changeSecondsSlot = llvm.getelementptr %buffer[104] : (!llvm.ptr) -> !llvm.ptr, i8
    %changeSeconds = llvm.load %changeSecondsSlot : !llvm.ptr -> i64
    %changeNanoSlot = llvm.getelementptr %buffer[112] : (!llvm.ptr) -> !llvm.ptr, i8
    %changeNano = llvm.load %changeNanoSlot : !llvm.ptr -> i64
    %billion = arith.constant 1.0e9 : f64
    %writeWhole = arith.sitofp %writeSeconds : i64 to f64
    %writePart = arith.sitofp %writeNano : i64 to f64
    %writeFraction = arith.divf %writePart, %billion : f64
    %writeTime = arith.addf %writeWhole, %writeFraction : f64
    %changeWhole = arith.sitofp %changeSeconds : i64 to f64
    %changePart = arith.sitofp %changeNano : i64 to f64
    %changeFraction = arith.divf %changePart, %billion : f64
    %changeTime = arith.addf %changeWhole, %changeFraction : f64
    %isNewer = arith.cmpf ogt, %changeTime, %writeTime : f64
    %latest = arith.select %isNewer, %changeTime, %writeTime : f64
    cf.br ^done(%latest : f64)
  ^done(%result: f64):
    return %result : f64
  }
  func.func private @strict_process_built(%self: f64) -> f64 {
    %size = arith.constant 256 : i64
    %buffer = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %path = func.call @strict_text_ptr(%self) : (f64) -> !llvm.ptr
    %status = llvm.call @stat(%path, %buffer) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %failed = arith.cmpi ne, %status, %none : i32
    %null = llvm.mlir.zero : !llvm.ptr
    cf.cond_br %failed, ^done(%null : !llvm.ptr), ^time
  ^time:
    %modified = llvm.getelementptr %buffer[88] : (!llvm.ptr) -> !llvm.ptr, i8
    %local = llvm.call @localtime(%modified) : (!llvm.ptr) -> !llvm.ptr
    cf.br ^done(%local : !llvm.ptr)
  ^done(%time: !llvm.ptr):
    %result = func.call @strict_time_text(%time) : (!llvm.ptr) -> f64
    return %result : f64
  }
  func.func private @strict_tool_path(%name: f64) -> f64 {
    %executable = arith.constant 1 : i32
    %ok = arith.constant 0 : i32
    %slash = arith.constant 47 : i32
    %colon = arith.constant 58 : i32
    %noBytes = arith.constant 0 : i64
    %two = arith.constant 2 : i64
    %slashCharacter = arith.constant 47 : i8
    %terminator = arith.constant 0 : i8
    %file = func.call @strict_name_whole(%name) : (f64) -> !llvm.ptr
    %fileSize = llvm.call @strlen(%file) : (!llvm.ptr) -> i64
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_bits(%emptyText) : (!llvm.ptr) -> f64
    %null = llvm.mlir.zero : !llvm.ptr
    %slashAt = llvm.call @strchr(%file, %slash) : (!llvm.ptr, i32) -> !llvm.ptr
    %isPath = llvm.icmp "ne" %slashAt, %null : !llvm.ptr
    cf.cond_br %isPath, ^direct, ^search
  ^direct:
    %access = llvm.call @access(%file, %executable) : (!llvm.ptr, i32) -> i32
    %isAllowed = arith.cmpi eq, %access, %ok : i32
    %isFile = func.call @strict_file_present(%file) : (!llvm.ptr) -> i1
    %usable = arith.andi %isAllowed, %isFile : i1
    %direct = arith.select %usable, %name, %empty : f64
    return %direct : f64
  ^search:
    %variableLengths = llvm.mlir.addressof @strict_path_variable : !llvm.ptr
    %variable = llvm.getelementptr %variableLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %paths = llvm.call @getenv(%variable) : (!llvm.ptr) -> !llvm.ptr
    %noPath = llvm.icmp "eq" %paths, %null : !llvm.ptr
    cf.cond_br %noPath, ^missing, ^segment(%paths : !llvm.ptr)
  ^segment(%start: !llvm.ptr):
    %end = llvm.call @strchr(%start, %colon) : (!llvm.ptr, i32) -> !llvm.ptr
    %isLast = llvm.icmp "eq" %end, %null : !llvm.ptr
    %restSize = llvm.call @strlen(%start) : (!llvm.ptr) -> i64
    %startAddress = llvm.ptrtoint %start : !llvm.ptr to i64
    %endAddress = llvm.ptrtoint %end : !llvm.ptr to i64
    %segmentSize = arith.subi %endAddress, %startAddress : i64
    %size = arith.select %isLast, %restSize, %segmentSize : i64
    %withName = arith.addi %size, %fileSize : i64
    %bytes = arith.addi %withName, %two : i64
    %candidate = func.call @strict_alloc_text(%bytes) : (i64) -> !llvm.ptr
    %copiedDirectory = llvm.call @memcpy(%candidate, %start, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %slashSlot = llvm.getelementptr %candidate[%size] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %slashCharacter, %slashSlot : i8, !llvm.ptr
    %nameSlot = llvm.getelementptr %slashSlot[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %copiedName = llvm.call @memcpy(%nameSlot, %file, %fileSize) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %terminatorSlot = llvm.getelementptr %nameSlot[%fileSize] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %terminator, %terminatorSlot : i8, !llvm.ptr
    %found = llvm.call @access(%candidate, %executable) : (!llvm.ptr, i32) -> i32
    %isFound = arith.cmpi eq, %found, %ok : i32
    %notEmpty = arith.cmpi ne, %size, %noBytes : i64
    %usableCandidate = arith.andi %isFound, %notEmpty : i1
    cf.cond_br %usableCandidate, ^kind, ^advance
  ^kind:
    %isTool = func.call @strict_file_present(%candidate) : (!llvm.ptr) -> i1
    cf.cond_br %isTool, ^located(%candidate : !llvm.ptr), ^advance
  ^advance:
    %following = llvm.getelementptr %end[1] : (!llvm.ptr) -> !llvm.ptr, i8
    cf.cond_br %isLast, ^missing, ^segment(%following : !llvm.ptr)
  ^located(%path: !llvm.ptr):
    %located = func.call @strict_text_from(%path) : (!llvm.ptr) -> f64
    return %located : f64
  ^missing:
    return %empty : f64
  }
  llvm.mlir.global internal constant @strict_export_threads("\16\00\00\00\00\00\00\00\16\00\00\00\00\00\00\00export STRICT_THREADS=\00") : !llvm.array<39 x i8>
  llvm.mlir.global internal constant @strict_export_end("\02\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00; \00") : !llvm.array<19 x i8>
  // the start of a tool's shell command: exports STRICT_THREADS for a child of a tool batch (a share above 0)
  func.func private @strict_tool_prefix() -> f64 {
    %zero = arith.constant 0 : i64
    %slot = llvm.mlir.addressof @strict_tool_threads : !llvm.ptr
    %share = llvm.load %slot : !llvm.ptr -> i64
    %sharing = arith.cmpi sgt, %share, %zero : i64
    cf.cond_br %sharing, ^export, ^none
  ^none:
    %emptyTextLengths = llvm.mlir.addressof @strict_empty_text : !llvm.ptr
    %emptyText = llvm.getelementptr %emptyTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = func.call @strict_text_of(%emptyText) : (!llvm.ptr) -> f64
    return %empty : f64
  ^export:
    %exportTextLengths = llvm.mlir.addressof @strict_export_threads : !llvm.ptr
    %exportText = llvm.getelementptr %exportTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %export = func.call @strict_text_of(%exportText) : (!llvm.ptr) -> f64
    %number = arith.sitofp %share : i64 to f64
    %value = func.call @strict_number_text(%number) : (f64) -> f64
    %assigned = func.call @strict_text_concat(%export, %value) : (f64, f64) -> f64
    %endTextLengths = llvm.mlir.addressof @strict_export_end : !llvm.ptr
    %endText = llvm.getelementptr %endTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %end = func.call @strict_text_of(%endText) : (!llvm.ptr) -> f64
    %started = func.call @strict_text_concat(%assigned, %end) : (f64, f64) -> f64
    return %started : f64
  }
  func.func private @strict_text_of(%global: !llvm.ptr) -> f64 {
    %bits = func.call @strict_bits(%global) : (!llvm.ptr) -> f64
    return %bits : f64
  }
  llvm.func @getppid() -> i32
  // the child ends with its parent (PR_SET_PDEATHSIG, SIGKILL): no child can keep running without the strict that waits
  // for it, the setting stays through the exec of the shell and of a single command it runs. A parent that ended before
  // the call sends no signal any more, the child has another parent then and ends itself
  func.func private @strict_child_bound(%parent: i32) {
    %option = arith.constant 1 : i32
    %signal = arith.constant 9 : i64
    %zero = arith.constant 0 : i64
    %set = llvm.call @prctl(%option, %signal, %zero, %zero, %zero) : (i32, i64, i64, i64, i64) -> i32
    %now = llvm.call @getppid() : () -> i32
    %isSame = arith.cmpi eq, %now, %parent : i32
    cf.cond_br %isSame, ^done, ^end
  ^end:
    %killed = arith.constant 137 : i32
    llvm.call @_exit(%killed) : (i32) -> ()
    llvm.unreachable
  ^done:
    return
  }
  // a child keeps its input, output and errors: any other descriptor, a listening port or a locked file too, would stay
  // open as long as the child lives
  func.func private @strict_child_closed() {
    %two = arith.constant 2 : i64
    %limits = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    %descriptors = arith.constant 7 : i32
    %first = arith.constant 3 : i64
    %one = arith.constant 1 : i64
    %most = arith.constant 65536 : i64
    llvm.store %most, %limits : i64, !llvm.ptr
    %got = llvm.call @getrlimit(%descriptors, %limits) : (i32, !llvm.ptr) -> i32
    %limit = llvm.load %limits : !llvm.ptr -> i64
    %end = arith.minui %limit, %most : i64
    cf.br ^next(%first : i64)
  ^next(%at: i64):
    %isLeft = arith.cmpi slt, %at, %end : i64
    cf.cond_br %isLeft, ^close, ^done
  ^close:
    %descriptor = arith.trunci %at : i64 to i32
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    %after = arith.addi %at, %one : i64
    cf.br ^next(%after : i64)
  ^done:
    return
  }
  // runs a program with the console of this one (its output appears right away) and returns its exit code
  func.func private @strict_process_start(%path: f64, %arguments: f64) -> f64 {
    %pathLength = func.call @strict_text_long(%path) : (f64) -> f64
    %noLength = arith.constant 0.0 : f64
    %isMissing = arith.cmpf oeq, %pathLength, %noLength : f64
    cf.cond_br %isMissing, ^missing, ^start
  ^missing:
    %notFound = arith.constant 127.0 : f64
    return %notFound : f64
  ^start:
    %eight = arith.constant 8 : i32
    %byte = arith.constant 255 : i32
    %signals = arith.constant 127 : i32
    %none = arith.constant 0 : i32
    %signaled = arith.constant 128 : i32
    %located = func.call @strict_program_joined(%path) : (f64) -> f64
    %command = func.call @strict_shell_call(%located, %arguments) : (f64, f64) -> f64
    %isUncallable = func.call @strict_is_failure(%command) : (f64) -> i1
    cf.cond_br %isUncallable, ^uncallable, ^callable
  ^uncallable:
    %refusedArguments = func.call @strict_arguments_error(%path) : (f64) -> f64
    return %refusedArguments : f64
  ^callable:
    %placed = func.call @strict_folder_command(%command) : (f64) -> f64
    %commandText = func.call @strict_text_ptr(%placed) : (f64) -> !llvm.ptr
    %shellLengths = llvm.mlir.addressof @strict_shell : !llvm.ptr
    %shell = llvm.getelementptr %shellLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shellNameLengths = llvm.mlir.addressof @strict_shell_name : !llvm.ptr
    %shellName = llvm.getelementptr %shellNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shellCommandLengths = llvm.mlir.addressof @strict_shell_command : !llvm.ptr
    %shellCommand = llvm.getelementptr %shellCommandLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %null = llvm.mlir.zero : !llvm.ptr
    %one = arith.constant 1 : i64
    %statusSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    llvm.store %none, %statusSlot : i32, !llvm.ptr
    func.call @strict_flush() : () -> ()
    %parent = llvm.call @getpid() : () -> i32
    %child = llvm.call @fork() : () -> i32
    %isChild = arith.cmpi eq, %child, %none : i32
    cf.cond_br %isChild, ^child, ^parent
  ^child:
    func.call @strict_child_bound(%parent) : (i32) -> ()
    func.call @strict_child_closed() : () -> ()
    %executed = llvm.call @execl(%shell, %shellName, %shellCommand, %commandText, %null) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %failure = arith.constant 127 : i32
    llvm.call @_exit(%failure) : (i32) -> ()
    llvm.unreachable
  ^parent:
    %notStarted = arith.cmpi slt, %child, %none : i32
    cf.cond_br %notStarted, ^missing, ^wait
  ^wait:
    %ended = llvm.call @wait4(%child, %statusSlot, %none, %null) : (i32, !llvm.ptr, i32, !llvm.ptr) -> i32
    %interrupted = arith.cmpi ne, %ended, %child : i32
    %alive = llvm.call @kill(%child, %none) : (i32, i32) -> i32
    %isAlive = arith.cmpi eq, %alive, %none : i32
    %retry = arith.andi %interrupted, %isAlive : i1
    cf.cond_br %retry, ^wait, ^exited
  ^exited:
    %status = llvm.load %statusSlot : !llvm.ptr -> i32
    %signal = arith.andi %status, %signals : i32
    %shifted = arith.shrui %status, %eight : i32
    %exited = arith.andi %shifted, %byte : i32
    %isSignaled = arith.cmpi ne, %signal, %none : i32
    %killed = arith.addi %signal, %signaled : i32
    %code = arith.select %isSignaled, %killed, %exited : i32
    %number = arith.sitofp %code : i32 to f64
    return %number : f64
  }
  // Process.Launched: a forked child in its own session runs the program through the shell with no terminal, unwaited
  // kills the process of id (0 is none) and reaps it when it is a child
  func.func private @strict_process_ended(%child: i32) -> i1 {
    %none = arith.constant 0 : i32
    %no = arith.constant false
    %isChild = arith.cmpi ne, %child, %none : i32
    cf.cond_br %isChild, ^kill, ^done
  ^kill:
    %killSignal = arith.constant 9 : i32
    %killed = llvm.call @kill(%child, %killSignal) : (i32, i32) -> i32
    %isKilled = arith.cmpi eq, %killed, %none : i32
    cf.cond_br %isKilled, ^reap, ^done
  ^reap:
    %null = llvm.mlir.zero : !llvm.ptr
    %reaped = llvm.call @waitpid(%child, %null, %none) : (i32, !llvm.ptr, i32) -> i32
    %yes = arith.constant true
    return %yes : i1
  ^done:
    return %no : i1
  }
  // the variables of this process, NAME=value each, a zero pointer ends them
  llvm.mlir.global external @environ() : !llvm.ptr
  func.func private @strict_environment_entries() -> !llvm.ptr {
    %place = llvm.mlir.addressof @environ : !llvm.ptr
    %entries = llvm.load %place : !llvm.ptr -> !llvm.ptr
    return %entries : !llvm.ptr
  }
  // children started afterwards inherit it, an empty value removes the variable
  func.func private @strict_process_changevariable(%self: f64, %name: f64, %value: f64) -> f64 {
    %key = func.call @strict_name_whole(%name) : (f64) -> !llvm.ptr
    %setting = func.call @strict_text_ptr(%value) : (f64) -> !llvm.ptr
    %first = llvm.load %setting : !llvm.ptr -> i8
    %end = arith.constant 0 : i8
    %isEmpty = arith.cmpi eq, %first, %end : i8
    cf.cond_br %isEmpty, ^remove, ^set
  ^remove:
    %removed = llvm.call @unsetenv(%key) : (!llvm.ptr) -> i32
    cf.br ^done
  ^set:
    %replace = arith.constant 1 : i32
    %changed = llvm.call @setenv(%key, %setting, %replace) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    cf.br ^done
  ^done:
    %none = arith.constant 0.0 : f64
    return %none : f64
  }
  func.func private @strict_process_launch(%path: f64, %arguments: f64) -> f64 {
    %none = arith.constant 0 : i32
    %failure = arith.constant 127 : i32
    %noProcess = arith.constant 0.0 : f64
    %located = func.call @strict_program_joined(%path) : (f64) -> f64
    %startable = func.call @strict_tool_path(%located) : (f64) -> f64
    %pathLength = func.call @strict_text_long(%startable) : (f64) -> f64
    %isMissing = arith.cmpf oeq, %pathLength, %noProcess : f64
    cf.cond_br %isMissing, ^failed, ^start
  ^start:
    %quietLengths = llvm.mlir.addressof @strict_launch_quiet : !llvm.ptr
    %quiet = llvm.getelementptr %quietLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %quietText = func.call @strict_text_of(%quiet) : (!llvm.ptr) -> f64
    %called = func.call @strict_shell_call(%located, %arguments) : (f64, f64) -> f64
    %isUncallable = func.call @strict_is_failure(%called) : (f64) -> i1
    cf.cond_br %isUncallable, ^uncallable, ^callable
  ^uncallable:
    %refusedArguments = func.call @strict_arguments_error(%path) : (f64) -> f64
    return %refusedArguments : f64
  ^callable:
    %command = func.call @strict_text_concat(%called, %quietText) : (f64, f64) -> f64
    %placed = func.call @strict_folder_command(%command) : (f64) -> f64
    %commandText = func.call @strict_text_ptr(%placed) : (f64) -> !llvm.ptr
    %shellLengths = llvm.mlir.addressof @strict_shell : !llvm.ptr
    %shell = llvm.getelementptr %shellLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shellNameLengths = llvm.mlir.addressof @strict_shell_name : !llvm.ptr
    %shellName = llvm.getelementptr %shellNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shellCommandLengths = llvm.mlir.addressof @strict_shell_command : !llvm.ptr
    %shellCommand = llvm.getelementptr %shellCommandLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %null = llvm.mlir.zero : !llvm.ptr
    %flushed = llvm.call @fflush(%null) : (!llvm.ptr) -> i32
    %child = llvm.call @fork() : () -> i32
    %isChild = arith.cmpi eq, %child, %none : i32
    cf.cond_br %isChild, ^child, ^parent
  ^child:
    %session = llvm.call @setsid() : () -> i32
    func.call @strict_child_closed() : () -> ()
    %executed = llvm.call @execl(%shell, %shellName, %shellCommand, %commandText, %null) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    llvm.call @_exit(%failure) : (i32) -> ()
    llvm.unreachable
  ^parent:
    %notStarted = arith.cmpi slt, %child, %none : i32
    cf.cond_br %notStarted, ^failed, ^started
  ^started:
    %id = arith.sitofp %child : i32 to f64
    return %id : f64
  ^failed:
    %notStartedLengths = llvm.mlir.addressof @strict_process_not_started : !llvm.ptr
    %startError = func.call @strict_file_error(%notStartedLengths, %path) : (!llvm.ptr, f64) -> f64
    return %startError : f64
  }
  llvm.func @fcntl(i32, i32, ...) -> i32
  llvm.func @pipe(!llvm.ptr) -> i32
  llvm.func @dup2(i32, i32) -> i32
  // the standard streams of a tool are pipes. An end below 3 (this program runs with a closed standard stream) moves up,
  // the child puts its ends at 0, 1 and 2 one after the other
  func.func private @strict_pipe_end(%end: i32) -> i32 {
    %first = arith.constant 3 : i32
    %duplicate = arith.constant 0 : i32
    %isFree = arith.cmpi sge, %end, %first : i32
    cf.cond_br %isFree, ^done(%end : i32), ^move
  ^move:
    %moved = llvm.call @fcntl(%end, %duplicate, %first) vararg(!llvm.func<i32 (i32, i32, ...)>) : (i32, i32, i32) -> i32
    %closed = llvm.call @close(%end) : (i32) -> i32
    cf.br ^done(%moved : i32)
  ^done(%result: i32):
    return %result : i32
  }
  // the end of the child is word 0, this one never waits in a read or write
  func.func private @strict_pipe_opened(%streams: !llvm.ptr, %index: i64) -> i1 {
    %none = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i32
    %handleWord = arith.constant 4 : i64
    %openWord = arith.constant 8 : i64
    %ends = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %made = llvm.call @pipe(%ends) : (!llvm.ptr) -> i32
    %isMade = arith.cmpi eq, %made, %zero : i32
    cf.cond_br %isMade, ^place, ^done
  ^place:
    %lastSlot = llvm.getelementptr %ends[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %reading = llvm.load %ends : !llvm.ptr -> i32
    %writing = llvm.load %lastSlot : !llvm.ptr -> i32
    %readEnd = func.call @strict_pipe_end(%reading) : (i32) -> i32
    %writeEnd = func.call @strict_pipe_end(%writing) : (i32) -> i32
    %isInput = arith.cmpi eq, %index, %none : i64
    %child = arith.select %isInput, %readEnd, %writeEnd : i32
    %own = arith.select %isInput, %writeEnd, %readEnd : i32
    %childSlot = func.call @strict_tool_stream_slot(%streams, %index, %none) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %ownSlot = func.call @strict_tool_stream_slot(%streams, %index, %handleWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.store %child, %childSlot : i32, !llvm.ptr
    llvm.store %own, %ownSlot : i32, !llvm.ptr
    llvm.store %one, %openSlot : i64, !llvm.ptr
    %setFlags = arith.constant 4 : i32
    %withoutWaiting = arith.constant 2048 : i32
    %set = llvm.call @fcntl(%own, %setFlags, %withoutWaiting) vararg(!llvm.func<i32 (i32, i32, ...)>) : (i32, i32, i32) -> i32
    cf.br ^done
  ^done:
    return %isMade : i1
  }
  // the pipes of a tool, the input only when the ToolOptions hold one, answers if all are there
  func.func private @strict_pipes_opened(%streams: !llvm.ptr) -> i1 {
    %none = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %yes = arith.constant true
    %hasInput = func.call @strict_tool_streams_made(%streams) : (!llvm.ptr) -> i1
    cf.cond_br %hasInput, ^input, ^outputs(%yes : i1)
  ^input:
    %isInputOpen = func.call @strict_pipe_opened(%streams, %none) : (!llvm.ptr, i64) -> i1
    cf.br ^outputs(%isInputOpen : i1)
  ^outputs(%isReady: i1):
    %isOutputOpen = func.call @strict_pipe_opened(%streams, %one) : (!llvm.ptr, i64) -> i1
    %isErrorOpen = func.call @strict_pipe_opened(%streams, %two) : (!llvm.ptr, i64) -> i1
    %isWritable = arith.andi %isOutputOpen, %isErrorOpen : i1
    %isWhole = arith.andi %isReady, %isWritable : i1
    return %isWhole : i1
  }
  // each end of the tool: the child puts it at its place, the parent closes it
  func.func private @strict_pipes_given(%streams: !llvm.ptr, %isChild: i1) {
    %none = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %three = arith.constant 3 : i64
    %openWord = arith.constant 8 : i64
    cf.br ^next(%none : i64)
  ^next(%index: i64):
    %isLeft = arith.cmpi slt, %index, %three : i64
    cf.cond_br %isLeft, ^look, ^done
  ^look:
    %after = arith.addi %index, %one : i64
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %opened = llvm.load %openSlot : !llvm.ptr -> i64
    %isOpen = arith.cmpi ne, %opened, %none : i64
    cf.cond_br %isOpen, ^give, ^next(%after : i64)
  ^give:
    %endSlot = func.call @strict_tool_stream_slot(%streams, %index, %none) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %end = llvm.load %endSlot : !llvm.ptr -> i32
    cf.cond_br %isChild, ^place, ^close
  ^place:
    %standard = arith.trunci %index : i64 to i32
    %placed = llvm.call @dup2(%end, %standard) : (i32, i32) -> i32
    cf.br ^next(%after : i64)
  ^close:
    %closed = llvm.call @close(%end) : (i32) -> i32
    cf.br ^next(%after : i64)
  ^done:
    return
  }
  func.func private @strict_pipe_closed(%streams: !llvm.ptr, %index: i64) {
    %none = arith.constant 0 : i64
    %handleWord = arith.constant 4 : i64
    %openWord = arith.constant 8 : i64
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %opened = llvm.load %openSlot : !llvm.ptr -> i64
    %isOpen = arith.cmpi ne, %opened, %none : i64
    cf.cond_br %isOpen, ^close, ^closed
  ^close:
    %handleSlot = func.call @strict_tool_stream_slot(%streams, %index, %handleWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %handle = llvm.load %handleSlot : !llvm.ptr -> i32
    %ended = llvm.call @close(%handle) : (i32) -> i32
    llvm.store %none, %openSlot : i64, !llvm.ptr
    cf.br ^closed
  ^closed:
    return
  }
  // reads what an output holds or writes what fits of the input, answers if something went through. All input written
  // or an output without a writer closes it
  func.func private @strict_pipe_pumped(%streams: !llvm.ptr, %index: i64) -> i1 {
    %none = arith.constant 0 : i64
    %no = arith.constant false
    %yes = arith.constant true
    %handleWord = arith.constant 4 : i64
    %openWord = arith.constant 8 : i64
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %opened = llvm.load %openSlot : !llvm.ptr -> i64
    %isOpen = arith.cmpi ne, %opened, %none : i64
    cf.cond_br %isOpen, ^look, ^still
  ^still:
    return %no : i1
  ^look:
    %handleSlot = func.call @strict_tool_stream_slot(%streams, %index, %handleWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %handle = llvm.load %handleSlot : !llvm.ptr -> i32
    %next, %count = func.call @strict_tool_stream_next(%streams, %index) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %isInput = arith.cmpi eq, %index, %none : i64
    cf.cond_br %isInput, ^rest, ^read
  ^rest:
    %isWritten = arith.cmpi eq, %count, %none : i64
    cf.cond_br %isWritten, ^close, ^write
  ^write:
    %written = llvm.call @write(%handle, %next, %count) : (i32, !llvm.ptr, i64) -> i64
    cf.br ^moved(%written, %no : i64, i1)
  ^read:
    %read = llvm.call @read(%handle, %next, %count) : (i32, !llvm.ptr, i64) -> i64
    %isOver = arith.cmpi eq, %read, %none : i64
    cf.br ^moved(%read, %isOver : i64, i1)
  ^moved(%bytes: i64, %isEnd: i1):
    cf.cond_br %isEnd, ^close, ^count
  ^close:
    func.call @strict_pipe_closed(%streams, %index) : (!llvm.ptr, i64) -> ()
    return %no : i1
  ^count:
    %isMoved = arith.cmpi sgt, %bytes, %none : i64
    cf.cond_br %isMoved, ^add, ^still
  ^add:
    func.call @strict_tool_stream_moved(%streams, %index, %bytes) : (!llvm.ptr, i64, i64) -> ()
    return %yes : i1
  }
  llvm.func @poll(!llvm.ptr, i64, i32) -> i32
  // until a stream of the tool can go on, at most a millisecond. An input nobody reads any more is closed, it would
  // never wait again
  func.func private @strict_pipes_awaited(%streams: !llvm.ptr) {
    %none = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %three = arith.constant 3 : i64
    %handleWord = arith.constant 4 : i64
    %openWord = arith.constant 8 : i64
    %closedHandle = arith.constant -1 : i32
    %reads = arith.constant 1 : i32
    %writes = arith.constant 4 : i32
    %asked = llvm.alloca %three x i64 : (i64) -> !llvm.ptr
    cf.br ^next(%none : i64)
  ^next(%index: i64):
    %isLeft = arith.cmpi slt, %index, %three : i64
    cf.cond_br %isLeft, ^add, ^wait
  ^add:
    %openSlot = func.call @strict_tool_stream_slot(%streams, %index, %openWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %handleSlot = func.call @strict_tool_stream_slot(%streams, %index, %handleWord) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %opened = llvm.load %openSlot : !llvm.ptr -> i64
    %handle = llvm.load %handleSlot : !llvm.ptr -> i32
    %isOpen = arith.cmpi ne, %opened, %none : i64
    %isInput = arith.cmpi eq, %index, %none : i64
    %asking = arith.select %isOpen, %handle, %closedHandle : i32
    %events = arith.select %isInput, %writes, %reads : i32
    %entry = llvm.getelementptr %asked[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %eventsSlot = llvm.getelementptr %entry[1] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %asking, %entry : i32, !llvm.ptr
    llvm.store %events, %eventsSlot : i32, !llvm.ptr
    %after = arith.addi %index, %one : i64
    cf.br ^next(%after : i64)
  ^wait:
    %millisecond = arith.constant 1 : i32
    %ready = llvm.call @poll(%asked, %three, %millisecond) : (!llvm.ptr, i64, i32) -> i32
    %answerSlot = llvm.getelementptr %asked[3] : (!llvm.ptr) -> !llvm.ptr, i16
    %answer = llvm.load %answerSlot : !llvm.ptr -> i16
    %left = arith.constant 8 : i16
    %noAnswer = arith.constant 0 : i16
    %leaving = arith.andi %answer, %left : i16
    %isLeaving = arith.cmpi ne, %leaving, %noAnswer : i16
    cf.cond_br %isLeaving, ^close, ^done
  ^close:
    func.call @strict_pipe_closed(%streams, %none) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^done:
    return
  }
  // everything an ended tool wrote: the pipe holds at most a part of it, a program it left running can go on writing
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
  func.func private @strict_process_execute(%path: f64, %arguments: f64, %seconds: f64) -> f64 {
    %none = arith.constant 0 : i32
    %noHang = arith.constant 1 : i32
    %killSignal = arith.constant 9 : i32
    %failure = arith.constant 127 : i32
    %inputStream = arith.constant 0 : i64
    %outputStream = arith.constant 1 : i64
    %errorStream = arith.constant 2 : i64
    %streamWords = arith.constant 27 : i64
    %streams = llvm.alloca %streamWords x i64 : (i64) -> !llvm.ptr
    %step = arith.constant 1 : i32
    %statusSize = arith.constant 8 : i64
    %toolPrefix = func.call @strict_tool_prefix() : () -> f64
    %located = func.call @strict_program_joined(%path) : (f64) -> f64
    %call = func.call @strict_shell_call(%located, %arguments) : (f64, f64) -> f64
    %isUncallable = func.call @strict_is_failure(%call) : (f64) -> i1
    cf.cond_br %isUncallable, ^uncallable, ^callable
  ^uncallable:
    %refusedArguments = func.call @strict_arguments_result(%path) : (f64) -> f64
    return %refusedArguments : f64
  ^callable:
    %listed = func.call @strict_text_concat(%toolPrefix, %call) : (f64, f64) -> f64
    %placed = func.call @strict_folder_command(%listed) : (f64) -> f64
    %commandText = func.call @strict_text_ptr(%placed) : (f64) -> !llvm.ptr
    %shellLengths = llvm.mlir.addressof @strict_shell : !llvm.ptr
    %shell = llvm.getelementptr %shellLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shellNameLengths = llvm.mlir.addressof @strict_shell_name : !llvm.ptr
    %shellName = llvm.getelementptr %shellNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shellCommandLengths = llvm.mlir.addressof @strict_shell_command : !llvm.ptr
    %shellCommand = llvm.getelementptr %shellCommandLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %null = llvm.mlir.zero : !llvm.ptr
    %status = func.call @strict_alloc_text(%statusSize) : (i64) -> !llvm.ptr
    %flushed = llvm.call @fflush(%null) : (!llvm.ptr) -> i32
    %usageWords = arith.constant 18 : i64
    %usage = llvm.alloca %usageWords x i64 : (i64) -> !llvm.ptr
    %usageBytes = arith.constant 144 : i64
    %usageCleared = llvm.call @memset(%usage, %none, %usageBytes) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %startedAt = func.call @strict_clock() : () -> f64
    %parent = llvm.call @getpid() : () -> i32
    %isPiped = func.call @strict_pipes_opened(%streams) : (!llvm.ptr) -> i1
    cf.cond_br %isPiped, ^start, ^startFailed
  ^start:
    %child = llvm.call @fork() : () -> i32
    %isChild = arith.cmpi eq, %child, %none : i32
    cf.cond_br %isChild, ^child, ^parent
  ^child:
    %inChild = arith.constant true
    func.call @strict_pipes_given(%streams, %inChild) : (!llvm.ptr, i1) -> ()
    func.call @strict_child_bound(%parent) : (i32) -> ()
    func.call @strict_child_closed() : () -> ()
    %executed = llvm.call @execl(%shell, %shellName, %shellCommand, %commandText, %null) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    llvm.call @_exit(%failure) : (i32) -> ()
    llvm.unreachable
  ^parent:
    %notStarted = arith.cmpi slt, %child, %none : i32
    %inParent = arith.constant false
    func.call @strict_pipes_given(%streams, %inParent) : (!llvm.ptr, i1) -> ()
    cf.cond_br %notStarted, ^startFailed, ^wait(%none : i32)
  ^startFailed:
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
  ^wait(%waited: i32):
    %ended = llvm.call @wait4(%child, %status, %noHang, %usage) : (i32, !llvm.ptr, i32, !llvm.ptr) -> i32
    %hasEnded = arith.cmpi eq, %ended, %child : i32
    cf.cond_br %hasEnded, ^exited, ^check(%waited : i32)
  ^check(%elapsed: i32):
    %lateClock = func.call @strict_clock() : () -> f64
    %running = arith.subf %lateClock, %startedAt : f64
    %timedOut = arith.cmpf oge, %running, %seconds : f64
    cf.cond_br %timedOut, ^late, ^ask(%elapsed : i32)
  ^late:
    %timeoutCode = arith.constant 124.0 : f64
    %timedOutTextLengths = llvm.mlir.addressof @strict_timed_out : !llvm.ptr
    %timedOutText = llvm.getelementptr %timedOutTextLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %timedOutMessage = func.call @strict_bits(%timedOutText) : (!llvm.ptr) -> f64
    cf.br ^kill(%timeoutCode, %timedOutMessage : f64, f64)
  ^ask(%asked: i32):
    %quarter = arith.constant 250 : i32
    %part = arith.remsi %asked, %quarter : i32
    %isQuarter = arith.cmpi eq, %part, %none : i32
    cf.cond_br %isQuarter, ^memory(%asked : i32), ^sleep(%asked : i32)
  ^memory(%measured: i32):
    %isCrowded = func.call @strict_tool_crowded() : () -> i1
    cf.cond_br %isCrowded, ^short, ^sleep(%measured : i32)
  ^short:
    %shortCode = arith.constant 137.0 : f64
    %shortLengths = llvm.mlir.addressof @strict_tool_short : !llvm.ptr
    %shortText = llvm.getelementptr %shortLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shortMessage = func.call @strict_bits(%shortText) : (!llvm.ptr) -> f64
    cf.br ^kill(%shortCode, %shortMessage : f64, f64)
  ^sleep(%sleeping: i32):
    %inputMoved = func.call @strict_pipe_pumped(%streams, %inputStream) : (!llvm.ptr, i64) -> i1
    %outputMoved = func.call @strict_pipe_pumped(%streams, %outputStream) : (!llvm.ptr, i64) -> i1
    %errorMoved = func.call @strict_pipe_pumped(%streams, %errorStream) : (!llvm.ptr, i64) -> i1
    %streamMoved = arith.ori %outputMoved, %errorMoved : i1
    %isMoved = arith.ori %inputMoved, %streamMoved : i1
    %later = arith.addi %sleeping, %step : i32
    cf.cond_br %isMoved, ^wait(%later : i32), ^pause
  ^pause:
    func.call @strict_pipes_awaited(%streams) : (!llvm.ptr) -> ()
    cf.br ^wait(%later : i32)
  ^kill(%killedCode: f64, %killedMessage: f64):
    %killed = llvm.call @kill(%child, %killSignal) : (i32, i32) -> i32
    %reaped = llvm.call @wait4(%child, %status, %none, %usage) : (i32, !llvm.ptr, i32, !llvm.ptr) -> i32
    cf.br ^collect(%killedCode, %killedMessage, %step : f64, f64, i32)
  ^exited:
    %rawStatus = llvm.load %status : !llvm.ptr -> i32
    %eight = arith.constant 8 : i32
    %byteMask = arith.constant 255 : i32
    %signalMask = arith.constant 127 : i32
    %signalBase = arith.constant 128 : i32
    %shifted = arith.shrui %rawStatus, %eight : i32
    %exitCode = arith.andi %shifted, %byteMask : i32
    %signal = arith.andi %rawStatus, %signalMask : i32
    %wasSignaled = arith.cmpi ne, %signal, %none : i32
    %signalCode = arith.addi %signalBase, %signal : i32
    %code = arith.select %wasSignaled, %signalCode, %exitCode : i32
    %exitNumber = arith.sitofp %code : i32 to f64
    %noMessage = arith.constant 0.0 : f64
    cf.br ^collect(%exitNumber, %noMessage, %none : f64, f64, i32)
  ^collect(%result: f64, %override: f64, %hasOverride: i32):
    func.call @strict_pipe_closed(%streams, %inputStream) : (!llvm.ptr, i64) -> ()
    %written = func.call @strict_pipe_text(%streams, %outputStream) : (!llvm.ptr, i64) -> f64
    %reported = func.call @strict_pipe_text(%streams, %errorStream) : (!llvm.ptr, i64) -> f64
    %useOverride = arith.cmpi ne, %hasOverride, %none : i32
    %message = arith.select %useOverride, %override, %reported : f64
    %finishedAt = func.call @strict_clock() : () -> f64
    %wallSeconds = arith.subf %finishedAt, %startedAt : f64
    %userWhole = llvm.load %usage : !llvm.ptr -> i64
    %userMicroSlot = llvm.getelementptr %usage[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %userMicro = llvm.load %userMicroSlot : !llvm.ptr -> i32
    %systemWholeSlot = llvm.getelementptr %usage[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %systemWhole = llvm.load %systemWholeSlot : !llvm.ptr -> i64
    %systemMicroSlot = llvm.getelementptr %usage[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %systemMicro = llvm.load %systemMicroSlot : !llvm.ptr -> i32
    %wholeSeconds = arith.addi %userWhole, %systemWhole : i64
    %microSeconds = arith.addi %userMicro, %systemMicro : i32
    %wholeNumber = arith.sitofp %wholeSeconds : i64 to f64
    %microNumber = arith.sitofp %microSeconds : i32 to f64
    %perMicro = arith.constant 1.0e-6 : f64
    %fraction = arith.mulf %microNumber, %perMicro : f64
    %processorSeconds = arith.addf %wholeNumber, %fraction : f64
    %processResult = func.call @strict_process_result(%result, %written, %message, %wallSeconds, %processorSeconds) : (f64, f64, f64, f64, f64) -> f64
    return %processResult : f64
  }
  llvm.func @dlopen(!llvm.ptr, i32) -> !llvm.ptr
  llvm.func @dlsym(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @strict_library_call(%path: f64, %symbol: f64, %arguments: f64) -> f64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %cachedFn = func.call @strict_library_cached(%path, %symbol) : (f64, f64) -> !llvm.ptr
    %isCached = llvm.icmp "ne" %cachedFn, %null : !llvm.ptr
    cf.cond_br %isCached, ^found(%cachedFn : !llvm.ptr), ^load
  ^load:
    %name = func.call @strict_named(%path) : (f64) -> !llvm.ptr
    %now = arith.constant 2 : i32
    %library = llvm.call @dlopen(%name, %now) : (!llvm.ptr, i32) -> !llvm.ptr
    %isMissing = llvm.icmp "eq" %library, %null : !llvm.ptr
    cf.cond_br %isMissing, ^noLibrary, ^loaded
  ^noLibrary:
    %libraryMessageLengths = llvm.mlir.addressof @strict_library_missing : !llvm.ptr
    %libraryMessage = llvm.getelementptr %libraryMessageLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %libraryError = func.call @strict_error_named(%libraryMessage) : (!llvm.ptr) -> f64
    return %libraryError : f64
  ^loaded:
    %symbolName = func.call @strict_text_ptr(%symbol) : (f64) -> !llvm.ptr
    %function = llvm.call @dlsym(%library, %symbolName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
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
  llvm.func @sysconf(i32) -> i64
  llvm.func @strrchr(!llvm.ptr, i32) -> !llvm.ptr
  llvm.mlir.global internal constant @strict_group_self("/proc/self/cgroup\00") : !llvm.array<18 x i8>
  llvm.mlir.global internal constant @strict_group_line("0::/\00") : !llvm.array<5 x i8>
  llvm.mlir.global internal constant @strict_group_format("/sys/fs/cgroup%s/%s\00") : !llvm.array<20 x i8>
  llvm.mlir.global internal constant @strict_group_max("memory.max\00") : !llvm.array<11 x i8>
  llvm.mlir.global internal constant @strict_group_current("memory.current\00") : !llvm.array<15 x i8>
  llvm.mlir.global internal constant @strict_group_stat("memory.stat\00") : !llvm.array<12 x i8>
  llvm.mlir.global internal constant @strict_group_cache("\0Ainactive_file \00") : !llvm.array<16 x i8>
  // the first 4095 bytes of a small system file as text, false when it can not be opened
  func.func private @strict_system_file(%path: !llvm.ptr, %buffer: !llvm.ptr) -> i1 {
    %zero = arith.constant 0 : i64
    %zero32 = arith.constant 0 : i32
    %descriptor = llvm.call @open(%path, %zero32) vararg(!llvm.func<i32 (ptr, i32, ...)>) : (!llvm.ptr, i32) -> i32
    %opened = arith.cmpi sge, %descriptor, %zero32 : i32
    cf.cond_br %opened, ^read, ^done
  ^read:
    %limit = arith.constant 4095 : i64
    %count = llvm.call @read(%descriptor, %buffer, %limit) : (i32, !llvm.ptr, i64) -> i64
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    %length = arith.maxsi %count, %zero : i64
    %end = llvm.getelementptr %buffer[%length] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %terminator = arith.constant 0 : i8
    llvm.store %terminator, %end : i8, !llvm.ptr
    cf.br ^done
  ^done:
    return %opened : i1
  }
  // the number a file of this control group starts with or that follows a word in it, 0 without the file or for "max"
  func.func private @strict_group_number(%folder: !llvm.ptr, %name: !llvm.ptr, %word: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.constant 0 : i64
    %path = llvm.alloca %one x !llvm.array<4096 x i8> : (i64) -> !llvm.ptr
    %content = llvm.alloca %one x !llvm.array<4096 x i8> : (i64) -> !llvm.ptr
    %size = arith.constant 4096 : i64
    %format = llvm.mlir.addressof @strict_group_format : !llvm.ptr
    %written = llvm.call @snprintf(%path, %size, %format, %folder, %name) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %isRead = func.call @strict_system_file(%path, %content) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %isRead, ^search, ^done(%none : i64)
  ^search:
    %isFirst = llvm.icmp "eq" %word, %null : !llvm.ptr
    cf.cond_br %isFirst, ^number(%content : !llvm.ptr), ^find
  ^find:
    %found = llvm.call @strstr(%content, %word) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %isMissing = llvm.icmp "eq" %found, %null : !llvm.ptr
    %length = llvm.call @strlen(%word) : (!llvm.ptr) -> i64
    %after = llvm.getelementptr %found[%length] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.cond_br %isMissing, ^done(%none : i64), ^number(%after : !llvm.ptr)
  ^number(%at: !llvm.ptr):
    %value = llvm.call @strtod(%at, %null) : (!llvm.ptr, !llvm.ptr) -> f64
    %whole = arith.fptosi %value : f64 to i64
    cf.br ^done(%whole : i64)
  ^done(%result: i64):
    return %result : i64
  }
  // the memory limit of the control group of this process (a container or a service with MemoryMax) and of the groups
  // around it, the smallest counts: all of it or what is left of it, 0 without a limit. Files the kernel keeps in memory
  // without need (inactive_file) are left too, it gives them back first
  func.func private @strict_group_memory(%isLeft: i1) -> i64 {
    %one = arith.constant 1 : i64
    %none = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %terminator = arith.constant 0 : i8
    %slash = arith.constant 47 : i32
    %lineEnd = arith.constant 10 : i32
    %groups = llvm.alloca %one x !llvm.array<4096 x i8> : (i64) -> !llvm.ptr
    %self = llvm.mlir.addressof @strict_group_self : !llvm.ptr
    %isRead = func.call @strict_system_file(%self, %groups) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %isRead, ^find, ^done(%none : i64)
  ^find:
    %lineStart = llvm.mlir.addressof @strict_group_line : !llvm.ptr
    %line = llvm.call @strstr(%groups, %lineStart) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %folder = llvm.getelementptr %line[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %isMissing = llvm.icmp "eq" %line, %null : !llvm.ptr
    cf.cond_br %isMissing, ^done(%none : i64), ^cut
  ^cut:
    %end = llvm.call @strchr(%folder, %lineEnd) : (!llvm.ptr, i32) -> !llvm.ptr
    %isOpen = llvm.icmp "eq" %end, %null : !llvm.ptr
    cf.cond_br %isOpen, ^level(%none : i64), ^close
  ^close:
    llvm.store %terminator, %end : i8, !llvm.ptr
    cf.br ^level(%none : i64)
  ^level(%least: i64):
    %maxName = llvm.mlir.addressof @strict_group_max : !llvm.ptr
    %limit = func.call @strict_group_number(%folder, %maxName, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %isLimited = arith.cmpi sgt, %limit, %none : i64
    cf.cond_br %isLimited, ^limited, ^up(%least : i64)
  ^limited:
    cf.cond_br %isLeft, ^measure, ^compare(%limit : i64)
  ^measure:
    %currentName = llvm.mlir.addressof @strict_group_current : !llvm.ptr
    %used = func.call @strict_group_number(%folder, %currentName, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %statName = llvm.mlir.addressof @strict_group_stat : !llvm.ptr
    %cacheWord = llvm.mlir.addressof @strict_group_cache : !llvm.ptr
    %cached = func.call @strict_group_number(%folder, %statName, %cacheWord) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %unused = arith.subi %limit, %used : i64
    %spare = arith.addi %unused, %cached : i64
    %atMost = arith.minsi %spare, %limit : i64
    %left = arith.maxsi %atMost, %one : i64
    cf.br ^compare(%left : i64)
  ^compare(%own: i64):
    %isFirst = arith.cmpi eq, %least, %none : i64
    %lower = arith.minsi %least, %own : i64
    %next = arith.select %isFirst, %own, %lower : i64
    cf.br ^up(%next : i64)
  ^up(%known: i64):
    %last = llvm.call @strrchr(%folder, %slash) : (!llvm.ptr, i32) -> !llvm.ptr
    %isTop = llvm.icmp "eq" %last, %null : !llvm.ptr
    cf.cond_br %isTop, ^done(%known : i64), ^parent
  ^parent:
    llvm.store %terminator, %last : i8, !llvm.ptr
    cf.br ^level(%known : i64)
  ^done(%result: i64):
    return %result : i64
  }
  func.func private @strict_group_limit() -> i64 {
    %all = arith.constant false
    %limit = func.call @strict_group_memory(%all) : (i1) -> i64
    return %limit : i64
  }
  // free RAM for GpuMemory.HostAvailable: the free pages (sysconf _SC_AVPHYS_PAGES, 86) times their size (_SC_PAGESIZE, 30),
  // less when a control group leaves less
  func.func private @strict_memory_available() -> f64 {
    %freePages = arith.constant 86 : i32
    %pageSize = arith.constant 30 : i32
    %pages = llvm.call @sysconf(%freePages) : (i32) -> i64
    %size = llvm.call @sysconf(%pageSize) : (i32) -> i64
    %none = arith.constant 0 : i64
    %known = arith.cmpi sgt, %pages, %none : i64
    %bytes = arith.muli %pages, %size : i64
    %counted = arith.select %known, %bytes, %none : i64
    %isLeft = arith.constant true
    %left = func.call @strict_group_memory(%isLeft) : (i1) -> i64
    %isLimited = arith.cmpi sgt, %left, %none : i64
    %isSmaller = arith.cmpi slt, %left, %counted : i64
    %isUnknown = arith.cmpi eq, %counted, %none : i64
    %isLess = arith.ori %isSmaller, %isUnknown : i1
    %isGroup = arith.andi %isLimited, %isLess : i1
    %chosen = arith.select %isGroup, %left, %counted : i64
    %result = arith.sitofp %chosen : i64 to f64
    return %result : f64
  }
  // never asked for a full collection or an end: the free pages leave out the file cache the kernel gives back, it ends a program itself when memory runs out
  func.func private @strict_memory_short(%left: i64) -> i1 {
    %no = arith.constant false
    return %no : i1
  }
  llvm.func @pthread_self() -> i64
  llvm.func @pthread_getattr_np(i64, !llvm.ptr) -> i32
  llvm.func @pthread_attr_getstack(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @pthread_attr_destroy(!llvm.ptr) -> i32
  // the lowest address of this thread's stack, pthread_getattr_np also knows it for threads Strict did not start
  func.func private @strict_thread_stack_lowest(%stack: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i64
    %attributes = llvm.alloca %one x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %address = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %size = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %thread = llvm.call @pthread_self() : () -> i64
    %got = llvm.call @pthread_getattr_np(%thread, %attributes) : (i64, !llvm.ptr) -> i32
    %success = arith.constant 0 : i32
    %failed = arith.cmpi ne, %got, %success : i32
    cf.cond_br %failed, ^fail, ^read
  ^read:
    %read = llvm.call @pthread_attr_getstack(%attributes, %address, %size) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %destroyed = llvm.call @pthread_attr_destroy(%attributes) : (!llvm.ptr) -> i32
    %unreadable = arith.cmpi ne, %read, %success : i32
    cf.cond_br %unreadable, ^fail, ^done
  ^fail:
    func.call @strict_gc_fail() : () -> ()
    %fallback = llvm.ptrtoint %stack : !llvm.ptr to i64
    return %fallback : i64
  ^done:
    %base = llvm.load %address : !llvm.ptr -> !llvm.ptr
    %lowest = llvm.ptrtoint %base : !llvm.ptr to i64
    return %lowest : i64
  }
  llvm.func @pthread_attr_init(!llvm.ptr) -> i32
  llvm.func @pthread_attr_setstacksize(!llvm.ptr, i64) -> i32
  llvm.func @pthread_create(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @pthread_mutex_lock(!llvm.ptr) -> i32
  llvm.func @pthread_mutex_unlock(!llvm.ptr) -> i32
  llvm.func @pthread_cond_wait(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @pthread_cond_broadcast(!llvm.ptr) -> i32
  llvm.func @pthread_cond_signal(!llvm.ptr) -> i32
  llvm.mlir.global internal @strict_library_lock(dense<0> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.func @strict_library_wait() {
    %lock = llvm.mlir.addressof @strict_library_lock : !llvm.ptr
    %locked = llvm.call @pthread_mutex_lock(%lock) : (!llvm.ptr) -> i32
    llvm.return
  }
  llvm.func @strict_library_end() {
    %lock = llvm.mlir.addressof @strict_library_lock : !llvm.ptr
    %unlocked = llvm.call @pthread_mutex_unlock(%lock) : (!llvm.ptr) -> i32
    llvm.return
  }
  llvm.mlir.global internal @strict_pool_lock(dense<0> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal @strict_pool_signal(dense<0> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal @strict_pool_late_signal(dense<0> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal @strict_pool_finish(dense<0> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal @strict_pool_awaiting(0 : i64) : i64
  llvm.func @strict_pool_thread(%argument: !llvm.ptr) -> !llvm.ptr {
    llvm.call @strict_pool_serve() : () -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.return %null : !llvm.ptr
  }
  llvm.func @strict_gpu_thread(%argument: !llvm.ptr) -> !llvm.ptr {
    func.call @strict_gpu_warming() : () -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.return %null : !llvm.ptr
  }
  func.func private @strict_gpu_spawn() -> i1 {
    %zero32 = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %procedure = llvm.mlir.addressof @strict_gpu_thread : !llvm.ptr
    %handle = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %created = llvm.call @pthread_create(%handle, %null, %procedure, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %spawned = arith.cmpi eq, %created, %zero32 : i32
    return %spawned : i1
  }
  // bytes of physical memory, 0 when unknown
  func.func private @strict_host_memory() -> i64 {
    %pagesSlot = llvm.mlir.addressof @strict_physical_pages : !llvm.ptr
    %pagesName = llvm.load %pagesSlot : !llvm.ptr -> i32
    %sizeSlot = llvm.mlir.addressof @strict_page_size : !llvm.ptr
    %sizeName = llvm.load %sizeSlot : !llvm.ptr -> i32
    %pages = llvm.call @sysconf(%pagesName) : (i32) -> i64
    %size = llvm.call @sysconf(%sizeName) : (i32) -> i64
    %zero = arith.constant 0 : i64
    %product = arith.muli %pages, %size : i64
    %bytes = arith.maxsi %product, %zero : i64
    return %bytes : i64
  }
  llvm.mlir.global internal constant @strict_statm_path("\10\00\00\00\00\00\00\00\10\00\00\00\00\00\00\00/proc/self/statm\00") : !llvm.array<33 x i8>
  llvm.mlir.global internal constant @strict_statm_format("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00%*s %ld\00") : !llvm.array<24 x i8>
  llvm.func @sscanf(!llvm.ptr, !llvm.ptr, ...) -> i32
  // Process.Id: the id of this process, a strict.exe self-build skips its own server when it restarts them
  func.func private @strict_process_id(%self: f64) -> f64 {
    %process = llvm.call @getpid() : () -> i32
    %id = arith.sitofp %process : i32 to f64
    return %id : f64
  }
  // Process.MemoryUsed: the resident set, 0 when unknown
  func.func private @strict_process_memoryused(%self: f64) -> f64 {
    %formatLengths = llvm.mlir.addressof @strict_statm_format : !llvm.ptr
    %format = llvm.getelementptr %formatLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %resident = func.call @strict_statm_bytes(%format) : (!llvm.ptr) -> i64
    %bytes = arith.uitofp %resident : i64 to f64
    return %bytes : f64
  }
  // one of the numbers of /proc/self/statm, which are pages, as bytes
  func.func private @strict_statm_bytes(%format: !llvm.ptr) -> i64 {
    %zero = arith.constant 0 : i64
    %zero32 = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %buffer = llvm.alloca %one x !llvm.array<128 x i8> : (i64) -> !llvm.ptr
    %pages = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    llvm.store %zero, %pages : i64, !llvm.ptr
    %pathLengths = llvm.mlir.addressof @strict_statm_path : !llvm.ptr
    %path = llvm.getelementptr %pathLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %descriptor = llvm.call @open(%path, %zero32) vararg(!llvm.func<i32 (ptr, i32, ...)>) : (!llvm.ptr, i32) -> i32
    %opened = arith.cmpi sge, %descriptor, %zero32 : i32
    cf.cond_br %opened, ^read, ^done
  ^read:
    %limit = arith.constant 127 : i64
    %count = llvm.call @read(%descriptor, %buffer, %limit) : (i32, !llvm.ptr, i64) -> i64
    %closed = llvm.call @close(%descriptor) : (i32) -> i32
    %length = arith.maxsi %count, %zero : i64
    %end = llvm.getelementptr %buffer[%length] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %terminator = arith.constant 0 : i8
    llvm.store %terminator, %end : i8, !llvm.ptr
    %scanned = llvm.call @sscanf(%buffer, %format, %pages) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    cf.br ^done
  ^done:
    %resident = llvm.load %pages : !llvm.ptr -> i64
    %sizeSlot = llvm.mlir.addressof @strict_page_size : !llvm.ptr
    %sizeName = llvm.load %sizeSlot : !llvm.ptr -> i32
    %size = llvm.call @sysconf(%sizeName) : (i32) -> i64
    %bytes = arith.muli %resident, %size : i64
    return %bytes : i64
  }
  llvm.mlir.global internal constant @strict_num_processors_var("\14\00\00\00\00\00\00\00\14\00\00\00\00\00\00\00NUMBER_OF_PROCESSORS\00") : !llvm.array<37 x i8>
  llvm.mlir.global internal constant @strict_int_format("\02\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00%d\00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_cpu_core_path("\1A\00\00\00\00\00\00\00\1A\00\00\00\00\00\00\00/sys/devices/cpu_core/cpus\00") : !llvm.array<43 x i8>
  llvm.mlir.global internal constant @strict_cpufreq_format("\36\00\00\00\00\00\00\00\36\00\00\00\00\00\00\00/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq\00") : !llvm.array<71 x i8>
  // detects hybrid P-core logical processor count on Linux (/sys/devices/cpu_core/cpus or heterogeneous cpufreq max cluster)
  func.func private @strict_posix_hybrid(%processors: i64) -> i64 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %zero32 = arith.constant 0 : i32
    %end = arith.constant 0 : i8
    %envOverride = func.call @strict_hybrid_env(%processors) : (i64) -> i64
    %hasEnv = arith.cmpi sge, %envOverride, %zero : i64
    cf.cond_br %hasEnv, ^done(%envOverride : i64), ^sysCpuCore
  ^sysCpuCore:
    %bufSize = arith.constant 256 : i64
    %readMax = arith.constant 255 : i64
    %buf = llvm.alloca %bufSize x i8 : (i64) -> !llvm.ptr
    %coreLengths = llvm.mlir.addressof @strict_cpu_core_path : !llvm.ptr
    %corePath = llvm.getelementptr %coreLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %fd = llvm.call @open(%corePath, %zero32) vararg(!llvm.func<i32 (ptr, i32, ...)>) : (!llvm.ptr, i32) -> i32
    %opened = arith.cmpi sge, %fd, %zero32 : i32
    cf.cond_br %opened, ^readCore(%fd : i32), ^scanFreq
  ^readCore(%coreFd: i32):
    %got = llvm.call @read(%coreFd, %buf, %readMax) : (i32, !llvm.ptr, i64) -> i64
    %closed = llvm.call @close(%coreFd) : (i32) -> i32
    %safeLen = arith.maxsi %got, %zero : i64
    %endSlot = llvm.getelementptr %buf[%safeLen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %end, %endSlot : i8, !llvm.ptr
    %coreCount = func.call @strict_cpulist_count(%buf) : (!llvm.ptr) -> i64
    %posCore = arith.cmpi sgt, %coreCount, %zero : i64
    %lessCore = arith.cmpi slt, %coreCount, %processors : i64
    %validCore = arith.andi %posCore, %lessCore : i1
    cf.cond_br %validCore, ^done(%coreCount : i64), ^scanFreq
  ^scanFreq:
    %cap = arith.constant 512 : i64
    %limit = arith.minsi %processors, %cap : i64
    %huge = arith.constant 9223372036854775807 : i64
    %pathBuf = llvm.alloca %bufSize x i8 : (i64) -> !llvm.ptr
    %fmtLengths = llvm.mlir.addressof @strict_cpufreq_format : !llvm.ptr
    %fmt = llvm.getelementptr %fmtLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    cf.br ^freqLoop(%zero, %huge, %zero, %zero : i64, i64, i64, i64)
  ^freqLoop(%cpu: i64, %minF: i64, %maxF: i64, %maxCnt: i64):
    %more = arith.cmpi slt, %cpu, %limit : i64
    cf.cond_br %more, ^freqOne(%cpu, %minF, %maxF, %maxCnt : i64, i64, i64, i64), ^freqDone(%minF, %maxF, %maxCnt : i64, i64, i64)
  ^freqOne(%cpuAt: i64, %minAt: i64, %maxAt: i64, %cntAt: i64):
    %cpu32 = arith.trunci %cpuAt : i64 to i32
    %printed = llvm.call @strict_print_integer(%pathBuf, %bufSize, %fmt, %cpu32) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    %ffd = llvm.call @open(%pathBuf, %zero32) vararg(!llvm.func<i32 (ptr, i32, ...)>) : (!llvm.ptr, i32) -> i32
    %fOpen = arith.cmpi sge, %ffd, %zero32 : i32
    %nextCpu = arith.addi %cpuAt, %one : i64
    cf.cond_br %fOpen, ^readFreq(%ffd, %nextCpu, %minAt, %maxAt, %cntAt : i32, i64, i64, i64, i64), ^freqLoop(%nextCpu, %minAt, %maxAt, %cntAt : i64, i64, i64, i64)
  ^readFreq(%freqFd: i32, %nCpu: i64, %minCur: i64, %maxCur: i64, %cntCur: i64):
    %fBytes = arith.constant 31 : i64
    %fGot = llvm.call @read(%freqFd, %buf, %fBytes) : (i32, !llvm.ptr, i64) -> i64
    %fClosed = llvm.call @close(%freqFd) : (i32) -> i32
    %fSafe = arith.maxsi %fGot, %zero : i64
    %fEnd = llvm.getelementptr %buf[%fSafe] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %end, %fEnd : i8, !llvm.ptr
    %freq = llvm.call @atoll(%buf) : (!llvm.ptr) -> i64
    %hasFreq = arith.cmpi sgt, %freq, %zero : i64
    cf.cond_br %hasFreq, ^updFreq(%freq, %nCpu, %minCur, %maxCur, %cntCur : i64, i64, i64, i64, i64), ^freqLoop(%nCpu, %minCur, %maxCur, %cntCur : i64, i64, i64, i64)
  ^updFreq(%fVal: i64, %nCpuU: i64, %minU: i64, %maxU: i64, %cntU: i64):
    %nextMin = arith.minsi %minU, %fVal : i64
    %isHigher = arith.cmpi sgt, %fVal, %maxU : i64
    %isEqual = arith.cmpi eq, %fVal, %maxU : i64
    %incCnt = arith.addi %cntU, %one : i64
    %eqCnt = arith.select %isEqual, %incCnt, %cntU : i64
    %nextCnt = arith.select %isHigher, %one, %eqCnt : i64
    %nextMax = arith.maxsi %maxU, %fVal : i64
    cf.br ^freqLoop(%nCpuU, %nextMin, %nextMax, %nextCnt : i64, i64, i64, i64)
  ^freqDone(%finalMinF: i64, %finalMaxF: i64, %finalCnt: i64):
    %diffF = arith.cmpi sgt, %finalMaxF, %finalMinF : i64
    %posCnt = arith.cmpi sgt, %finalCnt, %zero : i64
    %lessCnt = arith.cmpi slt, %finalCnt, %processors : i64
    %okF1 = arith.andi %diffF, %posCnt : i1
    %okF = arith.andi %okF1, %lessCnt : i1
    %resF = arith.select %okF, %finalCnt, %zero : i64
    cf.br ^done(%resF : i64)
  ^done(%result: i64):
    return %result : i64
  }
  func.func private @strict_pool_planned() -> i64 {
    %onlineSlot = llvm.mlir.addressof @strict_online : !llvm.ptr
    %online = llvm.load %onlineSlot : !llvm.ptr -> i32
    %processors = llvm.call @sysconf(%online) : (i32) -> i64
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %zero32 = arith.constant 0 : i32
    %numBufSize = arith.constant 32 : i64
    %numBuf = llvm.alloca %numBufSize x i8 : (i64) -> !llvm.ptr
    %proc32 = arith.trunci %processors : i64 to i32
    %intFmtLengths = llvm.mlir.addressof @strict_int_format : !llvm.ptr
    %intFmt = llvm.getelementptr %intFmtLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %numPrinted = llvm.call @strict_print_integer(%numBuf, %numBufSize, %intFmt, %proc32) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    %varLengths = llvm.mlir.addressof @strict_num_processors_var : !llvm.ptr
    %varName = llvm.getelementptr %varLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %exported = llvm.call @setenv(%varName, %numBuf, %zero32) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    // hybrid CPUs cap the parallel pool at P-core threads (16 of 32) while tool/link waves read NUMBER_OF_PROCESSORS (32);
    // homogeneous CPUs share strict_pool_share
    %two = arith.constant 2 : i64
    %uniformStandard = func.call @strict_pool_share(%processors) : (i64) -> i64
    %hybrid = func.call @strict_posix_hybrid(%processors) : (i64) -> i64
    %isHybrid = arith.cmpi sgt, %hybrid, %zero : i64
    %hybridStandard = arith.maxsi %hybrid, %two : i64
    %standard = arith.select %isHybrid, %hybridStandard, %uniformStandard : i64
    %threads = func.call @strict_pool_size(%standard, %processors) : (i64, i64) -> i64
    %workers = arith.subi %threads, %one : i64
    return %workers : i64
  }
  // the pool threads [from, to), every one looks for the current job itself
  func.func private @strict_pool_spawn(%from: i64, %to: i64) {
    %one = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %procedure = llvm.mlir.addressof @strict_pool_thread : !llvm.ptr
    %handle = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %attributes = llvm.alloca %one x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %initialized = llvm.call @pthread_attr_init(%attributes) : (!llvm.ptr) -> i32
    // 64 MB per worker like the main thread and Windows (the default is RLIMIT_STACK, usually 8 MB)
    %stackBytes = arith.constant 67108864 : i64
    %sized = llvm.call @pthread_attr_setstacksize(%attributes, %stackBytes) : (!llvm.ptr, i64) -> i32
    cf.br ^check(%from : i64)
  ^check(%index: i64):
    %more = arith.cmpi slt, %index, %to : i64
    cf.cond_br %more, ^spawn, ^done
  ^spawn:
    %created = llvm.call @pthread_create(%handle, %attributes, %procedure, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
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
    %locked = llvm.call @pthread_mutex_lock(%lock) : (!llvm.ptr) -> i32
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
    %waited = llvm.call @pthread_cond_wait(%signal, %lock) : (!llvm.ptr, !llvm.ptr) -> i32
    cf.br ^check
  ^leave:
    %awake = llvm.atomicrmw sub %sleepersSlot, %one seq_cst : !llvm.ptr, i64
    %unlocked = llvm.call @pthread_mutex_unlock(%lock) : (!llvm.ptr) -> i32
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
    %locked = llvm.call @pthread_mutex_lock(%lock) : (!llvm.ptr) -> i32
    %unlocked = llvm.call @pthread_mutex_unlock(%lock) : (!llvm.ptr) -> i32
    %everyone = llvm.icmp "sge" %helpers, %sleepers : i64
    cf.cond_br %everyone, ^all, ^some(%zero : i64)
  ^all:
    %broadcasted = llvm.call @pthread_cond_broadcast(%signal) : (!llvm.ptr) -> i32
    llvm.return
  ^some(%woken: i64):
    %more = llvm.icmp "slt" %woken, %helpers : i64
    cf.cond_br %more, ^single, ^leave
  ^single:
    %signaled = llvm.call @pthread_cond_signal(%signal) : (!llvm.ptr) -> i32
    %next = llvm.add %woken, %one : i64
    cf.br ^some(%next : i64)
  ^leave:
    llvm.return
  }
  // the caller of a job sleeps here until its last chunk is done instead of spinning through a slow chunk
  // (a folder test's caller spun a core for the slowest child), strict_pool_finished of that chunk wakes it
  llvm.func @strict_pool_await(%count: i64) {
    %lock = llvm.mlir.addressof @strict_pool_lock : !llvm.ptr
    %signal = llvm.mlir.addressof @strict_pool_finish : !llvm.ptr
    %doneSlot = llvm.mlir.addressof @strict_pool_done : !llvm.ptr
    %awaitingSlot = llvm.mlir.addressof @strict_pool_awaiting : !llvm.ptr
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %locked = llvm.call @pthread_mutex_lock(%lock) : (!llvm.ptr) -> i32
    llvm.store %one, %awaitingSlot atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^check
  ^check:
    %done = llvm.load %doneSlot atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %finished = llvm.icmp "sge" %done, %count : i64
    cf.cond_br %finished, ^leave, ^sleep
  ^sleep:
    %waited = llvm.call @pthread_cond_wait(%signal, %lock) : (!llvm.ptr, !llvm.ptr) -> i32
    cf.br ^check
  ^leave:
    llvm.store %zero, %awaitingSlot atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %unlocked = llvm.call @pthread_mutex_unlock(%lock) : (!llvm.ptr) -> i32
    llvm.return
  }
  llvm.func @strict_pool_finished() {
    %lock = llvm.mlir.addressof @strict_pool_lock : !llvm.ptr
    %signal = llvm.mlir.addressof @strict_pool_finish : !llvm.ptr
    %awaitingSlot = llvm.mlir.addressof @strict_pool_awaiting : !llvm.ptr
    %zero = llvm.mlir.constant(0 : i64) : i64
    %awaiting = llvm.load %awaitingSlot atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %asleep = llvm.icmp "ne" %awaiting, %zero : i64
    cf.cond_br %asleep, ^wake, ^leave
  ^wake:
    %locked = llvm.call @pthread_mutex_lock(%lock) : (!llvm.ptr) -> i32
    %unlocked = llvm.call @pthread_mutex_unlock(%lock) : (!llvm.ptr) -> i32
    %signaled = llvm.call @pthread_cond_signal(%signal) : (!llvm.ptr) -> i32
    llvm.return
  ^leave:
    llvm.return
  }
  llvm.mlir.global internal constant @strict_gpu_driver("\0C\00\00\00\00\00\00\00\0C\00\00\00\00\00\00\00libcuda.so.1\00") : !llvm.array<29 x i8>
  llvm.mlir.global internal constant @strict_gpu_amd_driver("\0E\00\00\00\00\00\00\00\0E\00\00\00\00\00\00\00libamdhip64.so\00") : !llvm.array<31 x i8>
  func.func private @strict_gpu_lookup(%library: !llvm.ptr, %name: !llvm.ptr) -> !llvm.ptr {
    %function = llvm.call @dlsym(%library, %name) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    return %function : !llvm.ptr
  }
  llvm.mlir.global internal constant @strict_gpu_ptx_ending("\04\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00.ptx\00") : !llvm.array<21 x i8>
  llvm.mlir.global internal constant @strict_gpu_older_ending("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00.older.ptx\00") : !llvm.array<27 x i8>

  llvm.func @nanosleep(!llvm.ptr, !llvm.ptr) -> i32
  // Process.Wait: blocks this thread for the given seconds
  func.func private @strict_process_wait(%self: f64, %seconds: f64) -> f64 {
    %two = arith.constant 2 : i64
    %billion = arith.constant 1.0e9 : f64
    %delay = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    %whole = arith.fptosi %seconds : f64 to i64
    llvm.store %whole, %delay : i64, !llvm.ptr
    %wholeSeconds = arith.sitofp %whole : i64 to f64
    %rest = arith.subf %seconds, %wholeSeconds : f64
    %restNanoseconds = arith.mulf %rest, %billion : f64
    %nanoseconds = arith.fptosi %restNanoseconds : f64 to i64
    %fraction = llvm.getelementptr %delay[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %nanoseconds, %fraction : i64, !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %paused = llvm.call @nanosleep(%delay, %null) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0.0 : f64
    return %none : f64
  }
  func.func private @strict_test_pause() {
    %two = arith.constant 2 : i64
    %zero = arith.constant 0 : i64
    %millisecond = arith.constant 1000000 : i64
    %delay = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    llvm.store %zero, %delay : i64, !llvm.ptr
    %fraction = llvm.getelementptr %delay[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %millisecond, %fraction : i64, !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %paused = llvm.call @nanosleep(%delay, %null) : (!llvm.ptr, !llvm.ptr) -> i32
    return
  }
  llvm.func @strict_test_thread(%argument: !llvm.ptr) -> !llvm.ptr {
    func.call @strict_test_watch() : () -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.return %null : !llvm.ptr
  }
  func.func private @strict_test_spawn() -> i1 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %procedure = llvm.mlir.addressof @strict_test_thread : !llvm.ptr
    %handle = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %created = llvm.call @pthread_create(%handle, %null, %procedure, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %spawned = arith.cmpi eq, %created, %zero : i32
    return %spawned : i1
  }

  func.func private @strict_test_quit() {
    %failure = arith.constant 1 : i32
    llvm.call @_exit(%failure) : (i32) -> ()
    return
  }
  llvm.func @recv(i32, !llvm.ptr, i64, i32) -> i64
  // whether the peer closed the socket: a peek without waiting reads the end (a served request's caller went away)
  func.func private @strict_test_hungup(%socket: i64) -> i1 {
    %one = arith.constant 1 : i64
    %byte = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %descriptor = arith.trunci %socket : i64 to i32
    %flags = arith.constant 66 : i32
    %got = llvm.call @recv(%descriptor, %byte, %one, %flags) : (i32, !llvm.ptr, i64, i32) -> i64
    %zero = arith.constant 0 : i64
    %closed = arith.cmpi eq, %got, %zero : i64
    return %closed : i1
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
    %descriptor = arith.trunci %handle : i64 to i32
    %result = llvm.call @write(%descriptor, %buffer, %length) : (i32, !llvm.ptr, i64) -> i64
    return
  }
  // the start addresses of the functions of the stack frames for strict_places_print, from the unwind tables: the
  // unwinder calls strict_stack_frame per frame with the state (frames, count, limit), 0 for a frame of no function
  llvm.func @_Unwind_Backtrace(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @_Unwind_GetIP(!llvm.ptr) -> i64
  llvm.func @_Unwind_FindEnclosingFunction(!llvm.ptr) -> !llvm.ptr
  llvm.func @strict_stack_frame(%context: !llvm.ptr, %state: !llvm.ptr) -> i32 {
    %one = llvm.mlir.constant(1 : i64) : i64
    %going = llvm.mlir.constant(0 : i32) : i32
    %ended = llvm.mlir.constant(5 : i32) : i32
    %countSlot = llvm.getelementptr %state[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %count = llvm.load %countSlot : !llvm.ptr -> i64
    %limitSlot = llvm.getelementptr %state[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %limit = llvm.load %limitSlot : !llvm.ptr -> i64
    %isFull = llvm.icmp "sge" %count, %limit : i64
    cf.cond_br %isFull, ^full, ^frame
  ^full:
    llvm.return %ended : i32
  ^frame:
    %returned = llvm.call @_Unwind_GetIP(%context) : (!llvm.ptr) -> i64
    %inside = llvm.sub %returned, %one : i64
    %address = llvm.inttoptr %inside : i64 to !llvm.ptr
    %start = llvm.call @_Unwind_FindEnclosingFunction(%address) : (!llvm.ptr) -> !llvm.ptr
    %startBits = llvm.ptrtoint %start : !llvm.ptr to i64
    %framesBits = llvm.load %state : !llvm.ptr -> i64
    %frames = llvm.inttoptr %framesBits : i64 to !llvm.ptr
    %slot = llvm.getelementptr %frames[%count] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %startBits, %slot : i64, !llvm.ptr
    %next = llvm.add %count, %one : i64
    llvm.store %next, %countSlot : i64, !llvm.ptr
    llvm.return %going : i32
  }
  // a command past its limit shows where it is stuck only on Windows (strict_command_stack there)
  func.func private @strict_command_thread_keep() {
    return
  }
  func.func private @strict_command_stack(%frames: !llvm.ptr, %limit: i64) -> i64 {
    %none = arith.constant 0 : i64
    return %none : i64
  }
  func.func private @strict_stack_starts(%frames: !llvm.ptr, %limit: i64) -> i64 {
    %none = arith.constant 0 : i64
    %three = arith.constant 3 : i64
    %state = llvm.alloca %three x i64 : (i64) -> !llvm.ptr
    %framesBits = llvm.ptrtoint %frames : !llvm.ptr to i64
    llvm.store %framesBits, %state : i64, !llvm.ptr
    %countSlot = llvm.getelementptr %state[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %none, %countSlot : i64, !llvm.ptr
    %limitSlot = llvm.getelementptr %state[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %limit, %limitSlot : i64, !llvm.ptr
    %callback = llvm.mlir.addressof @strict_stack_frame : !llvm.ptr
    %walked = llvm.call @_Unwind_Backtrace(%callback, %state) : (!llvm.ptr, !llvm.ptr) -> i32
    %count = llvm.load %countSlot : !llvm.ptr -> i64
    return %count : i64
  }
  // the priority stays as it is: a raised nice value cannot be lowered again without privileges
  func.func private @strict_process_lower(%self: f64, %on: f64) -> f64 {
    %none = arith.constant 0.0 : f64
    return %none : f64
  }
  func.func private @strict_process_islowered(%self: f64) -> f64 {
    %no = arith.constant 0.0 : f64
    return %no : f64
  }
