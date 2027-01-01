  // the heap the collector reserves (its page table and cards are an 8192th and a 512th of it), the pause while spinning
  // and the registers the collector reads are in NativeRuntimeMacOSX64.mlir and NativeRuntimeArm64.mlir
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
  // a null pointer when the addresses have no free piece of that size
  func.func private @strict_reserve(%size: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %readWrite = arith.constant 3 : i32
    %privateAnonymous = arith.constant 4098 : i32
    %noFile = arith.constant -1 : i32
    %noOffset = arith.constant 0 : i64
    %failure = arith.constant -1 : i64
    %reserved = llvm.call @mmap(%null, %size, %readWrite, %privateAnonymous, %noFile, %noOffset) : (!llvm.ptr, i64, i32, i32, i32, i64) -> !llvm.ptr
    %address = llvm.ptrtoint %reserved : !llvm.ptr to i64
    %failed = arith.cmpi eq, %address, %failure : i64
    %result = llvm.select %failed, %null, %reserved : i1, !llvm.ptr
    return %result : !llvm.ptr
  }
  llvm.func @pthread_self() -> !llvm.ptr
  llvm.func @pthread_get_stacksize_np(!llvm.ptr) -> i64
  // the main stack has the size it was linked with (-stack_size, RLIMIT_STACK does not show it), at most 64 MB counted
  func.func private @strict_stack_lowest(%stack: !llvm.ptr) -> i64 {
    %most = arith.constant 67108864 : i64
    %thread = llvm.call @pthread_self() : () -> !llvm.ptr
    %current = llvm.call @pthread_get_stacksize_np(%thread) : (!llvm.ptr) -> i64
    %size = arith.minui %current, %most : i64
    %top = llvm.ptrtoint %stack : !llvm.ptr to i64
    %lowest = arith.subi %top, %size : i64
    return %lowest : i64
  }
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
    %reserved, %used = func.call @strict_memory_sizes() : () -> (i64, i64)
    %most = arith.addi %used, %size : i64
    %fits = arith.cmpi sle, %most, %limit : i64
    cf.br ^done(%fits : i1)
  ^done(%committed: i1):
    return %committed : i1
  }
  // virtual_size and phys_footprint of task_vm_info (flavor 22, 38 words): all addresses in use and the memory written,
  // with what the system compressed or swapped, which the resident size leaves out. 0 when unknown
  func.func private @strict_memory_sizes() -> (i64, i64) {
    %none = arith.constant 0 : i32
    %one = arith.constant 1 : i64
    %longs = arith.constant 19 : i64
    %bytes = arith.constant 152 : i64
    %information = llvm.alloca %longs x i64 : (i64) -> !llvm.ptr
    %cleared = llvm.call @memset(%information, %none, %bytes) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %countSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %words = arith.constant 38 : i32
    llvm.store %words, %countSlot : i32, !llvm.ptr
    %task = llvm.call @mach_task_self() : () -> i32
    %flavor = arith.constant 22 : i32
    %read = llvm.call @task_info(%task, %flavor, %information, %countSlot) : (i32, i32, !llvm.ptr, !llvm.ptr) -> i32
    %reserved = llvm.load %information : !llvm.ptr -> i64
    %usedSlot = llvm.getelementptr %information[18] : (!llvm.ptr) -> !llvm.ptr, i64
    %used = llvm.load %usedSlot : !llvm.ptr -> i64
    return %reserved, %used : i64, i64
  }
  // madvise does not zero pages on Darwin, mapping them again does
  func.func private @strict_decommit(%at: !llvm.ptr, %size: i64) {
    %readWrite = arith.constant 3 : i32
    %fixedPrivateAnonymous = arith.constant 4114 : i32
    %noFile = arith.constant -1 : i32
    %noOffset = arith.constant 0 : i64
    %mapped = llvm.call @mmap(%at, %size, %readWrite, %fixedPrivateAnonymous, %noFile, %noOffset) : (!llvm.ptr, i64, i32, i32, i32, i64) -> !llvm.ptr
    return
  }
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
  llvm.func @_exit(i32)
  llvm.func @setsid() -> i32
  llvm.func @waitpid(i32, !llvm.ptr, i32) -> i32
  llvm.func @wait4(i32, !llvm.ptr, i32, !llvm.ptr) -> i32
  llvm.func @kill(i32, i32) -> i32
  llvm.func @usleep(i32) -> i32
  llvm.func @sched_yield() -> i32
  // a thread that waited long gives its processor to a thread that is ready to run
  llvm.func @strict_yield() {
    %switched = llvm.call @sched_yield() : () -> i32
    llvm.return
  }
  // stat64 has the 64 bit inode layout on Intel and arm64, opendir and readdir differ
  llvm.func @stat64(!llvm.ptr, !llvm.ptr) -> i32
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
    %directory = llvm.call @strict_opendir(%name) : (!llvm.ptr) -> !llvm.ptr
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
    %directory = llvm.call @strict_opendir(%name) : (!llvm.ptr) -> !llvm.ptr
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
  llvm.func @readlink(!llvm.ptr, !llvm.ptr, i64) -> i64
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
    %directory = llvm.call @strict_opendir(%name) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %failed = llvm.icmp "eq" %directory, %null : !llvm.ptr
    cf.cond_br %failed, ^done(%created : f64), ^next(%created : f64)
  ^next(%current: f64):
    %entry = llvm.call @strict_readdir(%directory) : (!llvm.ptr) -> !llvm.ptr
    %finished = llvm.icmp "eq" %entry, %null : !llvm.ptr
    cf.cond_br %finished, ^close(%current : f64), ^entry(%current : f64)
  ^entry(%found: f64):
    %typeSlot = llvm.getelementptr %entry[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %type = llvm.load %typeSlot : !llvm.ptr -> i8
    %fileName = llvm.getelementptr %entry[21] : (!llvm.ptr) -> !llvm.ptr, i8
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
  // no CUDA here, the GPU lock (strict_gpu_lock_take) is always free
  func.func private @strict_gpu_lock_try(%buffer: !llvm.ptr, %name: !llvm.ptr) -> i64 {
    %free = arith.constant -1 : i64
    return %free : i64
  }
  func.func private @strict_gpu_lock_holder(%buffer: !llvm.ptr) -> !llvm.ptr {
    return %buffer : !llvm.ptr
  }
  func.func private @strict_gpu_lock_give(%handle: i64) {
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
    %directory = llvm.call @strict_opendir(%name) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %failed = llvm.icmp "eq" %directory, %null : !llvm.ptr
    cf.cond_br %failed, ^done(%created : f64), ^next(%created : f64)
  ^next(%current: f64):
    %entry = llvm.call @strict_readdir(%directory) : (!llvm.ptr) -> !llvm.ptr
    %finished = llvm.icmp "eq" %entry, %null : !llvm.ptr
    cf.cond_br %finished, ^close(%current : f64), ^entry(%current : f64)
  ^entry(%found: f64):
    %typeSlot = llvm.getelementptr %entry[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %type = llvm.load %typeSlot : !llvm.ptr -> i8
    %fileName = llvm.getelementptr %entry[21] : (!llvm.ptr) -> !llvm.ptr, i8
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
  llvm.mlir.global internal constant @strict_shell("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00/bin/sh\00") : !llvm.array<24 x i8>
  llvm.mlir.global internal constant @strict_shell_name("\02\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00sh\00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_shell_command("\02\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00-c\00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_launch_quiet("\1B\00\00\00\00\00\00\00\1B\00\00\00\00\00\00\00 </dev/null >/dev/null 2>&1\00") : !llvm.array<44 x i8>
  llvm.mlir.global internal constant @strict_start_failed("\10\00\00\00\00\00\00\00\10\00\00\00\00\00\00\00could not start \00") : !llvm.array<33 x i8>
  // tools and downloads stop after 10 minutes (30 s stopped clang in parallel builds and model downloads)
  llvm.mlir.global internal constant @strict_timed_out("\09\00\00\00\00\00\00\00\09\00\00\00\00\00\00\00timed out\00") : !llvm.array<26 x i8>
  llvm.mlir.global internal constant @strict_core_foundation("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation\00") : !llvm.array<67 x i8>
  llvm.mlir.global internal constant @strict_preferred_languages("CFLocaleCopyPreferredLanguages\00") : !llvm.array<31 x i8>
  llvm.mlir.global internal constant @strict_array_count("CFArrayGetCount\00") : !llvm.array<16 x i8>
  llvm.mlir.global internal constant @strict_array_value("CFArrayGetValueAtIndex\00") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @strict_string_bytes("CFStringGetCString\00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @strict_foundation_release("CFRelease\00") : !llvm.array<10 x i8>
  // LANG of a terminal, else the first language of the system settings like de-DE: a program started from the Dock, by
  // another program or from the home screen of a phone has no LANG
  func.func private @strict_system_locale(%self: f64) -> f64 {
    %setting = func.call @strict_language_setting() : () -> f64
    %key = llvm.mlir.addressof @strict_language_variable : !llvm.ptr
    %given = llvm.call @getenv(%key) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %isUnset = llvm.icmp "eq" %given, %null : !llvm.ptr
    cf.cond_br %isUnset, ^ask, ^given
  ^given:
    %first = llvm.load %given : !llvm.ptr -> i8
    %end = arith.constant 0 : i8
    %isEmpty = arith.cmpi eq, %first, %end : i8
    cf.cond_br %isEmpty, ^ask, ^done(%setting : f64)
  ^ask:
    %path = llvm.mlir.addressof @strict_core_foundation : !llvm.ptr
    %now = arith.constant 2 : i32
    %library = llvm.call @dlopen(%path, %now) : (!llvm.ptr, i32) -> !llvm.ptr
    %isMissing = llvm.icmp "eq" %library, %null : !llvm.ptr
    cf.cond_br %isMissing, ^done(%setting : f64), ^opened
  ^opened:
    %languagesName = llvm.mlir.addressof @strict_preferred_languages : !llvm.ptr
    %languages = llvm.call @dlsym(%library, %languagesName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %countName = llvm.mlir.addressof @strict_array_count : !llvm.ptr
    %count = llvm.call @dlsym(%library, %countName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %valueName = llvm.mlir.addressof @strict_array_value : !llvm.ptr
    %value = llvm.call @dlsym(%library, %valueName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %bytesName = llvm.mlir.addressof @strict_string_bytes : !llvm.ptr
    %bytes = llvm.call @dlsym(%library, %bytesName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %releaseName = llvm.mlir.addressof @strict_foundation_release : !llvm.ptr
    %release = llvm.call @dlsym(%library, %releaseName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %list = llvm.call %languages() : !llvm.ptr, () -> !llvm.ptr
    %hasNone = llvm.icmp "eq" %list, %null : !llvm.ptr
    cf.cond_br %hasNone, ^done(%setting : f64), ^listed
  ^listed:
    %none = arith.constant 0 : i64
    %length = llvm.call %count(%list) : !llvm.ptr, (!llvm.ptr) -> i64
    %hasOne = arith.cmpi sgt, %length, %none : i64
    cf.cond_br %hasOne, ^read, ^released(%setting : f64)
  ^read:
    %name = llvm.call %value(%list, %none) : !llvm.ptr, (!llvm.ptr, i64) -> !llvm.ptr
    %one = arith.constant 1 : i64
    %size = arith.constant 64 : i64
    %buffer = llvm.alloca %one x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %utf8 = arith.constant 134217984 : i32
    %written = llvm.call %bytes(%name, %buffer, %size, %utf8) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i32) -> i8
    %refused = arith.constant 0 : i8
    %isWritten = arith.cmpi ne, %written, %refused : i8
    cf.cond_br %isWritten, ^named, ^released(%setting : f64)
  ^named:
    %language = func.call @strict_text_from(%buffer) : (!llvm.ptr) -> f64
    cf.br ^released(%language : f64)
  ^released(%found: f64):
    llvm.call %release(%list) : !llvm.ptr, (!llvm.ptr) -> ()
    cf.br ^done(%found : f64)
  ^done(%result: f64):
    return %result : f64
  }
  func.func private @strict_process_operatingsystem(%self: f64) -> f64 {
    %nameLengths = llvm.mlir.addressof @strict_macos : !llvm.ptr
    %name = llvm.getelementptr %nameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %result = func.call @strict_bits(%name) : (!llvm.ptr) -> f64
    return %result : f64
  }
  llvm.func @_NSGetExecutablePath(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @realpath(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @strict_process_current(%self: f64) -> f64 {
    %one = arith.constant 1 : i64
    %size = arith.constant 4096 : i64
    %limit = arith.constant 4095 : i32
    %terminator = arith.constant 0 : i8
    %launched = func.call @strict_alloc_text(%size) : (i64) -> !llvm.ptr
    llvm.store %terminator, %launched : i8, !llvm.ptr
    %sizeSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    llvm.store %limit, %sizeSlot : i32, !llvm.ptr
    %got = llvm.call @_NSGetExecutablePath(%launched, %sizeSlot) : (!llvm.ptr, !llvm.ptr) -> i32
    %path = func.call @strict_alloc_text(%size) : (i64) -> !llvm.ptr
    llvm.store %terminator, %path : i8, !llvm.ptr
    %resolved = llvm.call @realpath(%launched, %path) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %failed = llvm.icmp "eq" %resolved, %null : !llvm.ptr
    %chosen = arith.select %failed, %launched, %path : !llvm.ptr
    %result = func.call @strict_text_from(%chosen) : (!llvm.ptr) -> f64
    return %result : f64
  }
  llvm.func @time(!llvm.ptr) -> i64
  llvm.func @clock_gettime(i32, !llvm.ptr) -> i32
  llvm.func @clock_gettime_nsec_np(i32) -> i64
  // moves on every 16.8 ms, for strict_parallel_took: CLOCK_UPTIME_RAW_APPROX reads what the kernel wrote last
  func.func private @strict_tick() -> i64 {
    %approximate = arith.constant 9 : i32
    %sum = llvm.call @clock_gettime_nsec_np(%approximate) : (i32) -> i64
    %shift = arith.constant 24 : i64
    %tick = arith.shrui %sum, %shift : i64
    return %tick : i64
  }
  func.func private @strict_clock() -> f64 {
    %monotonic = arith.constant 6 : i32
    %seconds = func.call @strict_clock_read(%monotonic) : (i32) -> f64
    return %seconds : f64
  }
  // CLOCK_UPTIME_RAW stops while the machine sleeps, CLOCK_MONOTONIC does not
  func.func private @strict_awake_clock() -> f64 {
    %uptime = arith.constant 8 : i32
    %seconds = func.call @strict_clock_read(%uptime) : (i32) -> f64
    return %seconds : f64
  }
  func.func private @strict_time_now(%self: f64) -> f64 {
    %realtime = arith.constant 0 : i32
    %seconds = func.call @strict_clock_read(%realtime) : (i32) -> f64
    return %seconds : f64
  }
  llvm.func @pthread_mach_thread_np(!llvm.ptr) -> i32
  llvm.func @thread_info(i32, i32, !llvm.ptr, !llvm.ptr) -> i32
  // the mach port of the current thread, other threads read its CPU time with it (a unit test's watchdog)
  func.func private @strict_thread_clock() -> i64 {
    %thread = llvm.call @pthread_self() : () -> !llvm.ptr
    %port = llvm.call @pthread_mach_thread_np(%thread) : (!llvm.ptr) -> i32
    %token = arith.extui %port : i32 to i64
    return %token : i64
  }
  // user and system time (seconds, microseconds) lead thread_basic_info (flavor 3, 10 words), 0 once the thread ended
  func.func private @strict_thread_clock_seconds(%token: i64) -> f64 {
    %one = arith.constant 1 : i64
    %ten = arith.constant 10 : i64
    %zeros = arith.constant dense<0> : vector<4xi32>
    %information = llvm.alloca %ten x i32 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    llvm.store %zeros, %information : vector<4xi32>, !llvm.ptr
    %countSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %words = arith.constant 10 : i32
    llvm.store %words, %countSlot : i32, !llvm.ptr
    %port = arith.trunci %token : i64 to i32
    %flavor = arith.constant 3 : i32
    %read = llvm.call @thread_info(%port, %flavor, %information, %countSlot) : (i32, i32, !llvm.ptr, !llvm.ptr) -> i32
    %userMicrosSlot = llvm.getelementptr %information[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %systemSlot = llvm.getelementptr %information[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %systemMicrosSlot = llvm.getelementptr %information[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %user = llvm.load %information : !llvm.ptr -> i32
    %userMicros = llvm.load %userMicrosSlot : !llvm.ptr -> i32
    %system = llvm.load %systemSlot : !llvm.ptr -> i32
    %systemMicros = llvm.load %systemMicrosSlot : !llvm.ptr -> i32
    %whole = arith.addi %user, %system : i32
    %micros = arith.addi %userMicros, %systemMicros : i32
    %wholeFloat = arith.sitofp %whole : i32 to f64
    %microsFloat = arith.sitofp %micros : i32 to f64
    %million = arith.constant 1.0e6 : f64
    %fraction = arith.divf %microsFloat, %million : f64
    %seconds = arith.addf %wholeFloat, %fraction : f64
    return %seconds : f64
  }
  // seconds this thread ran on a core (CLOCK_THREAD_CPUTIME_ID), what a collection really cost while cores were shared
  func.func private @strict_thread_seconds() -> f64 {
    %threadClock = arith.constant 16 : i32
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
    %flags = arith.constant 16777730 : i32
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
    %flags = arith.constant 16777737 : i32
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
    %addressSlot = llvm.getelementptr %info[24] : (!llvm.ptr) -> !llvm.ptr, i8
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
    %stackFlags = llvm.getelementptr %alternate[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %noFlags = arith.constant 0 : i32
    llvm.store %noFlags, %stackFlags : i32, !llvm.ptr
    %stackSize = llvm.getelementptr %alternate[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %stackBytes, %stackSize : i64, !llvm.ptr
    %alternated = llvm.call @sigaltstack(%alternate, %null) : (!llvm.ptr, !llvm.ptr) -> i32
    %action = llvm.alloca %one x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %actionBytes = arith.constant 16 : i64
    %cleared = llvm.call @memset(%action, %noFlags, %actionBytes) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %handler = llvm.mlir.addressof @strict_overflow_handler : !llvm.ptr
    llvm.store %handler, %action : !llvm.ptr, !llvm.ptr
    %actionFlags = llvm.getelementptr %action[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %resetOnStackWithInfo = arith.constant 69 : i32
    llvm.store %resetOnStackWithInfo, %actionFlags : i32, !llvm.ptr
    %segmentation = arith.constant 11 : i32
    %installed = llvm.call @sigaction(%segmentation, %action, %null) : (i32, !llvm.ptr, !llvm.ptr) -> i32
    %bus = arith.constant 10 : i32
    %busInstalled = llvm.call @sigaction(%bus, %action, %null) : (i32, !llvm.ptr, !llvm.ptr) -> i32
    return
  }
  func.func private @strict_file_size(%name: !llvm.ptr) -> i64 {
    %size = arith.constant 256 : i64
    %buffer = llvm.alloca %size x i8 : (i64) -> !llvm.ptr
    %status = llvm.call @stat64(%name, %buffer) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %failed = arith.cmpi ne, %status, %none : i32
    %zero = arith.constant 0 : i64
    cf.cond_br %failed, ^done(%zero : i64), ^size
  ^size:
    %sizeSlot = llvm.getelementptr %buffer[96] : (!llvm.ptr) -> !llvm.ptr, i8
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
    %status = llvm.call @stat64(%name, %buffer) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %failed = arith.cmpi ne, %status, %none : i32
    %zero = arith.constant 0.0 : f64
    cf.cond_br %failed, ^done(%zero : f64), ^time
  ^time:
    %secondsSlot = llvm.getelementptr %buffer[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %seconds = llvm.load %secondsSlot : !llvm.ptr -> i64
    %nanosecondsSlot = llvm.getelementptr %buffer[56] : (!llvm.ptr) -> !llvm.ptr, i8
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
    %status = llvm.call @stat64(%name, %buffer) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %failed = arith.cmpi ne, %status, %none : i32
    %zero = arith.constant 0.0 : f64
    cf.cond_br %failed, ^done(%zero : f64), ^time
  ^time:
    %writeSecondsSlot = llvm.getelementptr %buffer[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %writeSeconds = llvm.load %writeSecondsSlot : !llvm.ptr -> i64
    %writeNanoSlot = llvm.getelementptr %buffer[56] : (!llvm.ptr) -> !llvm.ptr, i8
    %writeNano = llvm.load %writeNanoSlot : !llvm.ptr -> i64
    %changeSecondsSlot = llvm.getelementptr %buffer[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %changeSeconds = llvm.load %changeSecondsSlot : !llvm.ptr -> i64
    %changeNanoSlot = llvm.getelementptr %buffer[72] : (!llvm.ptr) -> !llvm.ptr, i8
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
    %status = llvm.call @stat64(%path, %buffer) : (!llvm.ptr, !llvm.ptr) -> i32
    %none = arith.constant 0 : i32
    %failed = arith.cmpi ne, %status, %none : i32
    %null = llvm.mlir.zero : !llvm.ptr
    cf.cond_br %failed, ^done(%null : !llvm.ptr), ^time
  ^time:
    %modified = llvm.getelementptr %buffer[48] : (!llvm.ptr) -> !llvm.ptr, i8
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
  llvm.mlir.global internal constant @strict_watch_script("l=; while read s c; do case $s in +) l=\22$l $c\22;; *) k=; for i in $l; do [ $i = $c ] || k=\22$k $i\22; done; l=$k;; esac; done; [ -z \22$l\22 ] || kill -9 $l\00") : !llvm.array<149 x i8>
  llvm.mlir.global internal constant @strict_watch_started("+ %d\0A\00") : !llvm.array<6 x i8>
  llvm.mlir.global internal constant @strict_watch_ended("- %d\0A\00") : !llvm.array<6 x i8>
  llvm.mlir.global internal @strict_watch_once(dense<[816954554, 0]> : tensor<2xi64>) : !llvm.array<2 x i64>
  llvm.mlir.global internal @strict_watch_line(-1 : i32) : i32
  llvm.func @fcntl(i32, i32, ...) -> i32
  llvm.func @pthread_once(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @read(i32, !llvm.ptr, i64) -> i64
  llvm.func @pipe(!llvm.ptr) -> i32
  llvm.func @dup2(i32, i32) -> i32
  llvm.func @dprintf(i32, !llvm.ptr, ...) -> i32
  llvm.func @posix_spawn(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @posix_spawnattr_init(!llvm.ptr) -> i32
  llvm.func @posix_spawnattr_setflags(!llvm.ptr, i16) -> i32
  llvm.func @posix_spawn_file_actions_init(!llvm.ptr) -> i32
  llvm.func @posix_spawn_file_actions_addinherit_np(!llvm.ptr, i32) -> i32
  llvm.func @_NSGetEnviron() -> !llvm.ptr
  // turns the forked child into the shell with this command (POSIX_SPAWN_SETEXEC). It keeps its input, output and
  // errors, the system closes any other descriptor (POSIX_SPAWN_CLOEXEC_DEFAULT): a listening port or a locked file
  // would stay open as long as the child lives, and closing up to the limit of descriptors one by one took 30 ms
  func.func private @strict_child_executed(%command: !llvm.ptr) {
    %none = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %three = arith.constant 3 : i32
    %words = arith.constant 4 : i64
    %word = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %shellLengths = llvm.mlir.addressof @strict_shell : !llvm.ptr
    %shell = llvm.getelementptr %shellLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shellNameLengths = llvm.mlir.addressof @strict_shell_name : !llvm.ptr
    %shellName = llvm.getelementptr %shellNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %shellCommandLengths = llvm.mlir.addressof @strict_shell_command : !llvm.ptr
    %shellCommand = llvm.getelementptr %shellCommandLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %arguments = llvm.alloca %words x !llvm.ptr : (i64) -> !llvm.ptr
    %second = llvm.getelementptr %arguments[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %third = llvm.getelementptr %arguments[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %last = llvm.getelementptr %arguments[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %shellName, %arguments : !llvm.ptr, !llvm.ptr
    llvm.store %shellCommand, %second : !llvm.ptr, !llvm.ptr
    llvm.store %command, %third : !llvm.ptr, !llvm.ptr
    llvm.store %null, %last : !llvm.ptr, !llvm.ptr
    %attributes = llvm.alloca %word x !llvm.ptr : (i64) -> !llvm.ptr
    %actions = llvm.alloca %word x !llvm.ptr : (i64) -> !llvm.ptr
    %flags = arith.constant 16448 : i16
    %attributesMade = llvm.call @posix_spawnattr_init(%attributes) : (!llvm.ptr) -> i32
    %flagged = llvm.call @posix_spawnattr_setflags(%attributes, %flags) : (!llvm.ptr, i16) -> i32
    %actionsMade = llvm.call @posix_spawn_file_actions_init(%actions) : (!llvm.ptr) -> i32
    cf.br ^next(%none : i32)
  ^next(%descriptor: i32):
    %isLeft = arith.cmpi slt, %descriptor, %three : i32
    cf.cond_br %isLeft, ^look, ^execute
  ^look:
    %known = llvm.call @fcntl(%descriptor, %one) vararg(!llvm.func<i32 (i32, i32, ...)>) : (i32, i32) -> i32
    %isOpen = arith.cmpi sge, %known, %none : i32
    %after = arith.addi %descriptor, %one : i32
    cf.cond_br %isOpen, ^keep, ^next(%after : i32)
  ^keep:
    %kept = llvm.call @posix_spawn_file_actions_addinherit_np(%actions, %descriptor) : (!llvm.ptr, i32) -> i32
    cf.br ^next(%after : i32)
  ^execute:
    %variablesSlot = llvm.call @_NSGetEnviron() : () -> !llvm.ptr
    %variables = llvm.load %variablesSlot : !llvm.ptr -> !llvm.ptr
    %failed = llvm.call @posix_spawn(%null, %shell, %actions, %attributes, %arguments, %variables) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
    %failure = arith.constant 127 : i32
    llvm.call @_exit(%failure) : (i32) -> ()
    return
  }
  // macOS has no PR_SET_PDEATHSIG: one small shell for all children of this program reads their ids from a pipe that
  // only this program holds. The pipe ends with this program however it ends, the shell kills the children still listed
  // then. It is started with the first child, has its own session (no Ctrl+C) and none of the descriptors
  llvm.func @strict_watch_open() {
    %none = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %count = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ends = llvm.alloca %count x i64 : (i64) -> !llvm.ptr
    %made = llvm.call @pipe(%ends) : (!llvm.ptr) -> i32
    %isMade = arith.cmpi eq, %made, %none : i32
    cf.cond_br %isMade, ^start, ^done
  ^start:
    %input = llvm.load %ends : !llvm.ptr -> i32
    %lineSlot = llvm.getelementptr %ends[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %line = llvm.load %lineSlot : !llvm.ptr -> i32
    %child = llvm.call @fork() : () -> i32
    %isChild = arith.cmpi eq, %child, %none : i32
    cf.cond_br %isChild, ^child, ^parent
  ^child:
    %session = llvm.call @setsid() : () -> i32
    %placed = llvm.call @dup2(%input, %none) : (i32, i32) -> i32
    %outputClosed = llvm.call @close(%one) : (i32) -> i32
    %errorClosed = llvm.call @close(%two) : (i32) -> i32
    %script = llvm.mlir.addressof @strict_watch_script : !llvm.ptr
    func.call @strict_child_executed(%script) : (!llvm.ptr) -> ()
    llvm.unreachable
  ^parent:
    // the line is closed in every program this one executes (FD_CLOEXEC) and raises no SIGPIPE (F_SETNOSIGPIPE)
    %inputClosed = llvm.call @close(%input) : (i32) -> i32
    %quiet = arith.constant 73 : i32
    %isClosing = llvm.call @fcntl(%line, %two, %one) vararg(!llvm.func<i32 (i32, i32, ...)>) : (i32, i32, i32) -> i32
    %isQuiet = llvm.call @fcntl(%line, %quiet, %one) vararg(!llvm.func<i32 (i32, i32, ...)>) : (i32, i32, i32) -> i32
    %slot = llvm.mlir.addressof @strict_watch_line : !llvm.ptr
    llvm.store %line, %slot : i32, !llvm.ptr
    cf.br ^done
  ^done:
    llvm.return
  }
  func.func private @strict_child_watched() {
    %once = llvm.mlir.addressof @strict_watch_once : !llvm.ptr
    %open = llvm.mlir.addressof @strict_watch_open : !llvm.ptr
    %opened = llvm.call @pthread_once(%once, %open) : (!llvm.ptr, !llvm.ptr) -> i32
    return
  }
  // the child lists itself while it still holds the pipe: its parent can end at any moment and the shell knows it
  func.func private @strict_child_bound() {
    %slot = llvm.mlir.addressof @strict_watch_line : !llvm.ptr
    %line = llvm.load %slot : !llvm.ptr -> i32
    %format = llvm.mlir.addressof @strict_watch_started : !llvm.ptr
    %process = llvm.call @getpid() : () -> i32
    %listed = llvm.call @dprintf(%line, %format, %process) vararg(!llvm.func<i32 (i32, ptr, ...)>) : (i32, !llvm.ptr, i32) -> i32
    return
  }
  func.func private @strict_child_released(%child: i32) {
    %slot = llvm.mlir.addressof @strict_watch_line : !llvm.ptr
    %line = llvm.load %slot : !llvm.ptr -> i32
    %format = llvm.mlir.addressof @strict_watch_ended : !llvm.ptr
    %removed = llvm.call @dprintf(%line, %format, %child) vararg(!llvm.func<i32 (i32, ptr, ...)>) : (i32, !llvm.ptr, i32) -> i32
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
    %null = llvm.mlir.zero : !llvm.ptr
    %one = arith.constant 1 : i64
    %statusSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    llvm.store %none, %statusSlot : i32, !llvm.ptr
    func.call @strict_flush() : () -> ()
    func.call @strict_child_watched() : () -> ()
    %child = llvm.call @fork() : () -> i32
    %isChild = arith.cmpi eq, %child, %none : i32
    cf.cond_br %isChild, ^child, ^parent
  ^child:
    func.call @strict_child_bound() : () -> ()
    func.call @strict_child_executed(%commandText) : (!llvm.ptr) -> ()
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
    func.call @strict_child_released(%child) : (i32) -> ()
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
  func.func private @strict_environment_entries() -> !llvm.ptr {
    %place = llvm.call @_NSGetEnviron() : () -> !llvm.ptr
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
    %null = llvm.mlir.zero : !llvm.ptr
    %flushed = llvm.call @fflush(%null) : (!llvm.ptr) -> i32
    %child = llvm.call @fork() : () -> i32
    %isChild = arith.cmpi eq, %child, %none : i32
    cf.cond_br %isChild, ^child, ^parent
  ^child:
    %session = llvm.call @setsid() : () -> i32
    func.call @strict_child_executed(%commandText) : (!llvm.ptr) -> ()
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
    %withoutWaiting = arith.constant 4 : i32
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
    %millisecond = arith.constant 1000 : i32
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
    %null = llvm.mlir.zero : !llvm.ptr
    %status = func.call @strict_alloc_text(%statusSize) : (i64) -> !llvm.ptr
    %flushed = llvm.call @fflush(%null) : (!llvm.ptr) -> i32
    %usageWords = arith.constant 18 : i64
    %usage = llvm.alloca %usageWords x i64 : (i64) -> !llvm.ptr
    %usageBytes = arith.constant 144 : i64
    %usageCleared = llvm.call @memset(%usage, %none, %usageBytes) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %startedAt = func.call @strict_clock() : () -> f64
    func.call @strict_child_watched() : () -> ()
    %isPiped = func.call @strict_pipes_opened(%streams) : (!llvm.ptr) -> i1
    cf.cond_br %isPiped, ^start, ^startFailed
  ^start:
    %child = llvm.call @fork() : () -> i32
    %isChild = arith.cmpi eq, %child, %none : i32
    cf.cond_br %isChild, ^child, ^parent
  ^child:
    %inChild = arith.constant true
    func.call @strict_pipes_given(%streams, %inChild) : (!llvm.ptr, i1) -> ()
    func.call @strict_child_bound() : () -> ()
    func.call @strict_child_executed(%commandText) : (!llvm.ptr) -> ()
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
    %slept = llvm.call @usleep(%millisecond) : (i32) -> i32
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
    func.call @strict_child_released(%child) : (i32) -> ()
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
  // no control groups here
  func.func private @strict_group_limit() -> i64 {
    %none = arith.constant 0 : i64
    return %none : i64
  }
  // free RAM for GpuMemory.HostAvailable: macOS has no free page count in sysconf, 0 (unknown)
  func.func private @strict_memory_available() -> f64 {
    %zero = arith.constant 0.0 : f64
    return %zero : f64
  }
  // never asked for a full collection or an end: free memory is unknown, the system ends a program itself when memory runs out
  func.func private @strict_memory_short(%left: i64) -> i1 {
    %no = arith.constant false
    return %no : i1
  }
  llvm.func @pthread_attr_init(!llvm.ptr) -> i32
  llvm.func @pthread_attr_setstacksize(!llvm.ptr, i64) -> i32
  llvm.func @pthread_create(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @pthread_mutex_lock(!llvm.ptr) -> i32
  llvm.func @pthread_mutex_unlock(!llvm.ptr) -> i32
  llvm.func @pthread_cond_wait(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @pthread_cond_broadcast(!llvm.ptr) -> i32
  llvm.func @pthread_cond_signal(!llvm.ptr) -> i32
  llvm.mlir.global internal @strict_library_lock(dense<[850045863, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi64>) : !llvm.array<8 x i64>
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
  // PTHREAD_MUTEX_INITIALIZER and PTHREAD_COND_INITIALIZER start with their signature on Darwin
  llvm.mlir.global internal @strict_pool_lock(dense<[850045863, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal @strict_pool_signal(dense<[1018212795, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal @strict_pool_late_signal(dense<[1018212795, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal @strict_pool_finish(dense<[1018212795, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi64>) : !llvm.array<8 x i64>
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
    %pagesName = arith.constant 200 : i32
    %sizeName = arith.constant 29 : i32
    %pages = llvm.call @sysconf(%pagesName) : (i32) -> i64
    %size = llvm.call @sysconf(%sizeName) : (i32) -> i64
    %zero = arith.constant 0 : i64
    %product = arith.muli %pages, %size : i64
    %bytes = arith.maxsi %product, %zero : i64
    return %bytes : i64
  }
  llvm.func @mach_task_self() -> i32
  llvm.func @task_info(i32, i32, !llvm.ptr, !llvm.ptr) -> i32
  llvm.func @getpid() -> i32
  // Process.Id: the id of this process, a strict.exe self-build skips its own server when it restarts them
  func.func private @strict_process_id(%self: f64) -> f64 {
    %process = llvm.call @getpid() : () -> i32
    %id = arith.sitofp %process : i32 to f64
    return %id : f64
  }
  // Process.MemoryUsed: resident_size at byte 8 of mach_task_basic_info (flavor 20, 12 words), 0 when unknown
  func.func private @strict_process_memoryused(%self: f64) -> f64 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %six = arith.constant 6 : i64
    %information = llvm.alloca %six x i64 : (i64) -> !llvm.ptr
    %residentSlot = llvm.getelementptr %information[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %zero, %residentSlot : i64, !llvm.ptr
    %countSlot = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    %words = arith.constant 12 : i32
    llvm.store %words, %countSlot : i32, !llvm.ptr
    %task = llvm.call @mach_task_self() : () -> i32
    %flavor = arith.constant 20 : i32
    %read = llvm.call @task_info(%task, %flavor, %information, %countSlot) : (i32, i32, !llvm.ptr, !llvm.ptr) -> i32
    %resident = llvm.load %residentSlot : !llvm.ptr -> i64
    %bytes = arith.uitofp %resident : i64 to f64
    return %bytes : f64
  }
  llvm.mlir.global internal constant @strict_num_processors_var("NUMBER_OF_PROCESSORS\00") : !llvm.array<21 x i8>
  llvm.mlir.global internal constant @strict_int_format("%d\00") : !llvm.array<3 x i8>
  func.func private @strict_pool_planned() -> i64 {
    %online = arith.constant 58 : i32
    %processors = llvm.call @sysconf(%online) : (i32) -> i64
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    // tool and link waves read NUMBER_OF_PROCESSORS like on Windows and Linux, a value from outside stays
    %keep = arith.constant 0 : i32
    %room = arith.constant 32 : i64
    %number = llvm.alloca %room x i8 : (i64) -> !llvm.ptr
    %count = arith.trunci %processors : i64 to i32
    %format = llvm.mlir.addressof @strict_int_format : !llvm.ptr
    %printed = llvm.call @strict_print_integer(%number, %room, %format, %count) : (!llvm.ptr, i64, !llvm.ptr, i32) -> i32
    %name = llvm.mlir.addressof @strict_num_processors_var : !llvm.ptr
    %exported = llvm.call @setenv(%name, %number, %keep) : (!llvm.ptr, !llvm.ptr, i32) -> i32
    %standard = func.call @strict_pool_share(%processors) : (i64) -> i64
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
    // 64 MB per worker like the main thread and Windows (the default is 512 KB)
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
  llvm.mlir.global internal constant @strict_gpu_ptx_ending("\06\00\00\00\00\00\00\00\06\00\00\00\00\00\00\00.metal\00") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @strict_gpu_older_ending("\0C\00\00\00\00\00\00\00\0C\00\00\00\00\00\00\00.older.metal\00") : !llvm.array<29 x i8>
  llvm.mlir.global internal constant @strict_metal_s_objectAtIndex("\0E\00\00\00\00\00\00\00\0E\00\00\00\00\00\00\00objectAtIndex:\00") : !llvm.array<31 x i8>
  llvm.mlir.global internal constant @strict_metal_s_newCommandQueue("\0F\00\00\00\00\00\00\00\0F\00\00\00\00\00\00\00newCommandQueue\00") : !llvm.array<32 x i8>
  llvm.mlir.global internal constant @strict_metal_s_recommendedMaxWorkingSetSize("\1C\00\00\00\00\00\00\00\1C\00\00\00\00\00\00\00recommendedMaxWorkingSetSize\00") : !llvm.array<45 x i8>
  llvm.mlir.global internal constant @strict_metal_s_maxBufferLength("\0F\00\00\00\00\00\00\00\0F\00\00\00\00\00\00\00maxBufferLength\00") : !llvm.array<32 x i8>
  llvm.mlir.global internal constant @strict_metal_s_newBufferWithLength_options("\1C\00\00\00\00\00\00\00\1C\00\00\00\00\00\00\00newBufferWithLength:options:\00") : !llvm.array<45 x i8>
  llvm.mlir.global internal constant @strict_metal_s_contents("\08\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00contents\00") : !llvm.array<25 x i8>
  llvm.mlir.global internal constant @strict_metal_s_gpuAddress("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00gpuAddress\00") : !llvm.array<27 x i8>
  llvm.mlir.global internal constant @strict_metal_s_stringWithUTF8String("\15\00\00\00\00\00\00\00\15\00\00\00\00\00\00\00stringWithUTF8String:\00") : !llvm.array<38 x i8>
  llvm.mlir.global internal constant @strict_metal_s_new("\03\00\00\00\00\00\00\00\03\00\00\00\00\00\00\00new\00") : !llvm.array<20 x i8>
  llvm.mlir.global internal constant @strict_metal_s_setFastMathEnabled("\13\00\00\00\00\00\00\00\13\00\00\00\00\00\00\00setFastMathEnabled:\00") : !llvm.array<36 x i8>
  llvm.mlir.global internal constant @strict_metal_s_newLibraryWithSource_options_error("\23\00\00\00\00\00\00\00\23\00\00\00\00\00\00\00newLibraryWithSource:options:error:\00") : !llvm.array<52 x i8>
  llvm.mlir.global internal constant @strict_metal_s_newFunctionWithName("\14\00\00\00\00\00\00\00\14\00\00\00\00\00\00\00newFunctionWithName:\00") : !llvm.array<37 x i8>
  llvm.mlir.global internal constant @strict_metal_s_newComputePipelineStateWithFunction_error("\2A\00\00\00\00\00\00\00\2A\00\00\00\00\00\00\00newComputePipelineStateWithFunction:error:\00") : !llvm.array<59 x i8>
  llvm.mlir.global internal constant @strict_metal_s_commandBuffer("\0D\00\00\00\00\00\00\00\0D\00\00\00\00\00\00\00commandBuffer\00") : !llvm.array<30 x i8>
  llvm.mlir.global internal constant @strict_metal_s_computeCommandEncoder("\15\00\00\00\00\00\00\00\15\00\00\00\00\00\00\00computeCommandEncoder\00") : !llvm.array<38 x i8>
  llvm.mlir.global internal constant @strict_metal_s_setComputePipelineState("\18\00\00\00\00\00\00\00\18\00\00\00\00\00\00\00setComputePipelineState:\00") : !llvm.array<41 x i8>
  llvm.mlir.global internal constant @strict_metal_s_setBytes_length_atIndex("\18\00\00\00\00\00\00\00\18\00\00\00\00\00\00\00setBytes:length:atIndex:\00") : !llvm.array<41 x i8>
  llvm.mlir.global internal constant @strict_metal_s_useResource_usage("\12\00\00\00\00\00\00\00\12\00\00\00\00\00\00\00useResource:usage:\00") : !llvm.array<35 x i8>
  llvm.mlir.global internal constant @strict_metal_s_dispatchThreadgroups_threadsPerThreadgroup("\2B\00\00\00\00\00\00\00\2B\00\00\00\00\00\00\00dispatchThreadgroups:threadsPerThreadgroup:\00") : !llvm.array<60 x i8>
  llvm.mlir.global internal constant @strict_metal_s_endEncoding("\0B\00\00\00\00\00\00\00\0B\00\00\00\00\00\00\00endEncoding\00") : !llvm.array<28 x i8>
  llvm.mlir.global internal constant @strict_metal_s_commit("\06\00\00\00\00\00\00\00\06\00\00\00\00\00\00\00commit\00") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @strict_metal_s_count("\05\00\00\00\00\00\00\00\05\00\00\00\00\00\00\00count\00") : !llvm.array<22 x i8>
  llvm.mlir.global internal constant @strict_metal_s_respondsToSelector("\13\00\00\00\00\00\00\00\13\00\00\00\00\00\00\00respondsToSelector:\00") : !llvm.array<36 x i8>
  llvm.mlir.global internal constant @strict_metal_s_retain("\06\00\00\00\00\00\00\00\06\00\00\00\00\00\00\00retain\00") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @strict_metal_s_release("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00release\00") : !llvm.array<24 x i8>
  llvm.mlir.global internal constant @strict_metal_s_waitUntilCompleted("\12\00\00\00\00\00\00\00\12\00\00\00\00\00\00\00waitUntilCompleted\00") : !llvm.array<35 x i8>
  llvm.mlir.global internal constant @strict_metal_s_status("\06\00\00\00\00\00\00\00\06\00\00\00\00\00\00\00status\00") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @strict_metal_s_GPUEndTime("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00GPUEndTime\00") : !llvm.array<27 x i8>
  llvm.mlir.global internal constant @strict_metal_s_localizedDescription("\14\00\00\00\00\00\00\00\14\00\00\00\00\00\00\00localizedDescription\00") : !llvm.array<37 x i8>
  llvm.mlir.global internal constant @strict_metal_s_UTF8String("\0A\00\00\00\00\00\00\00\0A\00\00\00\00\00\00\00UTF8String\00") : !llvm.array<27 x i8>
  llvm.mlir.global internal constant @strict_metal_n_library("\30\00\00\00\00\00\00\00\30\00\00\00\00\00\00\00/System/Library/Frameworks/Metal.framework/Metal\00") : !llvm.array<65 x i8>
  llvm.mlir.global internal constant @strict_metal_n_send("\0C\00\00\00\00\00\00\00\0C\00\00\00\00\00\00\00objc_msgSend\00") : !llvm.array<29 x i8>
  llvm.mlir.global internal constant @strict_metal_n_register("\10\00\00\00\00\00\00\00\10\00\00\00\00\00\00\00sel_registerName\00") : !llvm.array<33 x i8>
  llvm.mlir.global internal constant @strict_metal_n_class("\0D\00\00\00\00\00\00\00\0D\00\00\00\00\00\00\00objc_getClass\00") : !llvm.array<30 x i8>
  llvm.mlir.global internal constant @strict_metal_n_push("\18\00\00\00\00\00\00\00\18\00\00\00\00\00\00\00objc_autoreleasePoolPush\00") : !llvm.array<41 x i8>
  llvm.mlir.global internal constant @strict_metal_n_pop("\17\00\00\00\00\00\00\00\17\00\00\00\00\00\00\00objc_autoreleasePoolPop\00") : !llvm.array<40 x i8>
  llvm.mlir.global internal constant @strict_metal_n_devices("\11\00\00\00\00\00\00\00\11\00\00\00\00\00\00\00MTLCopyAllDevices\00") : !llvm.array<34 x i8>
  llvm.mlir.global internal constant @strict_metal_n_string("\08\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00NSString\00") : !llvm.array<25 x i8>
  llvm.mlir.global internal constant @strict_metal_n_options("\11\00\00\00\00\00\00\00\11\00\00\00\00\00\00\00MTLCompileOptions\00") : !llvm.array<34 x i8>
  llvm.mlir.global internal constant @strict_metal_marker("\11\00\00\00\00\00\00\00\11\00\00\00\00\00\00\00// parameters %s \00") : !llvm.array<34 x i8>
  llvm.mlir.global internal constant @strict_metal_failed("\07\00\00\00\00\00\00\00\07\00\00\00\00\00\00\00Metal: \00") : !llvm.array<24 x i8>
  llvm.mlir.global internal constant @strict_metal_newline("\01\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\0A\00") : !llvm.array<18 x i8>
  llvm.mlir.global internal constant @strict_metal_command_failed("\1F\00\00\00\00\00\00\00\1F\00\00\00\00\00\00\00Metal: a command buffer failed\0A\00") : !llvm.array<48 x i8>
  // the CUDA driver functions NativeRuntime.mlir calls, done with Metal (macOS has no CUDA): kernels are the Metal
  // source MetalShader.strict writes next to the executable, device memory is one shared buffer (addresses are its
  // gpuAddress plus an offset, freed all at once when nothing is allocated anymore), launches run right away in one
  // queue (captured graphs are empty), copies wait for the last command buffer
  // slots: objc_msgSend, sel_registerName, objc_getClass, autorelease push and pop, device, queue, buffer, contents,
  // gpu address, size, top, live allocations, last command buffer, Metal library
  llvm.mlir.global internal @strict_metal(dense<0> : tensor<16xi64>) : !llvm.array<16 x i64>
  llvm.func @strict_metal_get(%index: i64) -> i64 {
    %state = llvm.mlir.addressof @strict_metal : !llvm.ptr
    %slot = llvm.getelementptr %state[0, %index] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i64>
    %value = llvm.load %slot : !llvm.ptr -> i64
    llvm.return %value : i64
  }
  llvm.func @strict_metal_put(%index: i64, %value: i64) {
    %state = llvm.mlir.addressof @strict_metal : !llvm.ptr
    %slot = llvm.getelementptr %state[0, %index] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i64>
    llvm.store %value, %slot : i64, !llvm.ptr
    llvm.return
  }
  llvm.func @strict_metal_pointer(%index: i64) -> !llvm.ptr {
    %value = llvm.call @strict_metal_get(%index) : (i64) -> i64
    %pointer = llvm.inttoptr %value : i64 to !llvm.ptr
    llvm.return %pointer : !llvm.ptr
  }
  llvm.func @strict_metal_selector(%name: !llvm.ptr) -> !llvm.ptr {
    %one = llvm.mlir.constant(1 : i64) : i64
    %register = llvm.call @strict_metal_pointer(%one) : (i64) -> !llvm.ptr
    %selector = llvm.call %register(%name) : !llvm.ptr, (!llvm.ptr) -> !llvm.ptr
    llvm.return %selector : !llvm.ptr
  }
  llvm.func @strict_metal_class(%name: !llvm.ptr) -> !llvm.ptr {
    %two = llvm.mlir.constant(2 : i64) : i64
    %lookup = llvm.call @strict_metal_pointer(%two) : (i64) -> !llvm.ptr
    %class = llvm.call %lookup(%name) : !llvm.ptr, (!llvm.ptr) -> !llvm.ptr
    llvm.return %class : !llvm.ptr
  }
  // a message without arguments that returns an object, a pointer or an integer (all come back in the same register)
  llvm.func @strict_metal_message(%object: !llvm.ptr, %name: !llvm.ptr) -> !llvm.ptr {
    %zero = llvm.mlir.constant(0 : i64) : i64
    %send = llvm.call @strict_metal_pointer(%zero) : (i64) -> !llvm.ptr
    %selector = llvm.call @strict_metal_selector(%name) : (!llvm.ptr) -> !llvm.ptr
    %result = llvm.call %send(%object, %selector) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    llvm.return %result : !llvm.ptr
  }
  llvm.func @strict_metal_number(%object: !llvm.ptr, %name: !llvm.ptr) -> i64 {
    %result = llvm.call @strict_metal_message(%object, %name) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %number = llvm.ptrtoint %result : !llvm.ptr to i64
    llvm.return %number : i64
  }
  llvm.func @strict_metal_with(%object: !llvm.ptr, %name: !llvm.ptr, %argument: !llvm.ptr) -> !llvm.ptr {
    %zero = llvm.mlir.constant(0 : i64) : i64
    %send = llvm.call @strict_metal_pointer(%zero) : (i64) -> !llvm.ptr
    %selector = llvm.call @strict_metal_selector(%name) : (!llvm.ptr) -> !llvm.ptr
    %result = llvm.call %send(%object, %selector, %argument) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    llvm.return %result : !llvm.ptr
  }
  llvm.func @strict_metal_text(%text: !llvm.ptr) -> !llvm.ptr {
    %classNameLengths = llvm.mlir.addressof @strict_metal_n_string : !llvm.ptr
    %className = llvm.getelementptr %classNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %class = llvm.call @strict_metal_class(%className) : (!llvm.ptr) -> !llvm.ptr
    %nameLengths = llvm.mlir.addressof @strict_metal_s_stringWithUTF8String : !llvm.ptr
    %name = llvm.getelementptr %nameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %string = llvm.call @strict_metal_with(%class, %name, %text) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    llvm.return %string : !llvm.ptr
  }
  llvm.func @strict_metal_push() -> !llvm.ptr {
    %three = llvm.mlir.constant(3 : i64) : i64
    %push = llvm.call @strict_metal_pointer(%three) : (i64) -> !llvm.ptr
    %pool = llvm.call %push() : !llvm.ptr, () -> !llvm.ptr
    llvm.return %pool : !llvm.ptr
  }
  llvm.func @strict_metal_pop(%pool: !llvm.ptr) {
    %four = llvm.mlir.constant(4 : i64) : i64
    %pop = llvm.call @strict_metal_pointer(%four) : (i64) -> !llvm.ptr
    llvm.call %pop(%pool) : !llvm.ptr, (!llvm.ptr) -> ()
    llvm.return
  }
  // writes "Metal: " and the description of an NSError to the error output
  llvm.func @strict_metal_report(%error: !llvm.ptr) {
    %output = llvm.mlir.constant(2 : i32) : i32
    %prefixLengths = llvm.mlir.addressof @strict_metal_failed : !llvm.ptr
    %prefix = llvm.getelementptr %prefixLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %prefixLength = llvm.call @strlen(%prefix) : (!llvm.ptr) -> i64
    %wrotePrefix = llvm.call @write(%output, %prefix, %prefixLength) : (i32, !llvm.ptr, i64) -> i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hasError = llvm.icmp "ne" %error, %null : !llvm.ptr
    cf.cond_br %hasError, ^described, ^done
  ^described:
    %describeLengths = llvm.mlir.addressof @strict_metal_s_localizedDescription : !llvm.ptr
    %describe = llvm.getelementptr %describeLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %description = llvm.call @strict_metal_message(%error, %describe) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %utf8Lengths = llvm.mlir.addressof @strict_metal_s_UTF8String : !llvm.ptr
    %utf8 = llvm.getelementptr %utf8Lengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %text = llvm.call @strict_metal_message(%description, %utf8) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %length = llvm.call @strlen(%text) : (!llvm.ptr) -> i64
    %wrote = llvm.call @write(%output, %text, %length) : (i32, !llvm.ptr, i64) -> i64
    cf.br ^done
  ^done:
    %newlineLengths = llvm.mlir.addressof @strict_metal_newline : !llvm.ptr
    %newline = llvm.getelementptr %newlineLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %one = llvm.mlir.constant(1 : i64) : i64
    %ended = llvm.call @write(%output, %newline, %one) : (i32, !llvm.ptr, i64) -> i64
    llvm.return
  }
  llvm.func @strict_metal_host(%device: i64) -> !llvm.ptr {
    %eight = llvm.mlir.constant(8 : i64) : i64
    %nine = llvm.mlir.constant(9 : i64) : i64
    %contents = llvm.call @strict_metal_pointer(%eight) : (i64) -> !llvm.ptr
    %base = llvm.call @strict_metal_get(%nine) : (i64) -> i64
    %offset = llvm.sub %device, %base : i64
    %host = llvm.getelementptr %contents[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.return %host : !llvm.ptr
  }
  // waits for the last command buffer, the queue runs them in order
  llvm.func @strict_metal_wait() -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %failure = llvm.mlir.constant(1 : i32) : i32
    %lastIndex = llvm.mlir.constant(13 : i64) : i64
    %last = llvm.call @strict_metal_pointer(%lastIndex) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %last, %null : !llvm.ptr
    cf.cond_br %none, ^done(%success : i32), ^wait
  ^wait:
    %waitNameLengths = llvm.mlir.addressof @strict_metal_s_waitUntilCompleted : !llvm.ptr
    %waitName = llvm.getelementptr %waitNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %waited = llvm.call @strict_metal_message(%last, %waitName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %statusNameLengths = llvm.mlir.addressof @strict_metal_s_status : !llvm.ptr
    %statusName = llvm.getelementptr %statusNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %status = llvm.call @strict_metal_number(%last, %statusName) : (!llvm.ptr, !llvm.ptr) -> i64
    %errorStatus = llvm.mlir.constant(5 : i64) : i64
    %failed = llvm.icmp "eq" %status, %errorStatus : i64
    cf.cond_br %failed, ^report, ^done(%success : i32)
  ^report:
    %output = llvm.mlir.constant(2 : i32) : i32
    %messageLengths = llvm.mlir.addressof @strict_metal_command_failed : !llvm.ptr
    %message = llvm.getelementptr %messageLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %length = llvm.call @strlen(%message) : (!llvm.ptr) -> i64
    %wrote = llvm.call @write(%output, %message, %length) : (i32, !llvm.ptr, i64) -> i64
    cf.br ^done(%failure : i32)
  ^done(%result: i32):
    llvm.return %result : i32
  }
  llvm.func @strict_metal_succeeded() -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    llvm.return %success : i32
  }
  llvm.func @strict_metal_cuInit(%flags: i32) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuDeviceGet(%device: !llvm.ptr, %ordinal: i32) -> i32 {
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.store %zero, %device : i32, !llvm.ptr
    llvm.return %zero : i32
  }
  // the first Metal device (MTLCreateSystemDefaultDevice has none without a window server connection), its queue and
  // a shared buffer of a quarter of its recommended working set, Metal 3 GPUs only (gpuAddress)
  llvm.func @strict_metal_cuDevicePrimaryCtxRetain(%context: !llvm.ptr, %ordinal: i32) -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %noDevice = llvm.mlir.constant(100 : i32) : i32
    %zero = llvm.mlir.constant(0 : i64) : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %libraryIndex = llvm.mlir.constant(14 : i64) : i64
    %library = llvm.call @strict_metal_pointer(%libraryIndex) : (i64) -> !llvm.ptr
    %copyNameLengths = llvm.mlir.addressof @strict_metal_n_devices : !llvm.ptr
    %copyName = llvm.getelementptr %copyNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %copy = llvm.call @dlsym(%library, %copyName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %noCopy = llvm.icmp "eq" %copy, %null : !llvm.ptr
    cf.cond_br %noCopy, ^failed, ^copy
  ^copy:
    %devices = llvm.call %copy() : !llvm.ptr, () -> !llvm.ptr
    %countNameLengths = llvm.mlir.addressof @strict_metal_s_count : !llvm.ptr
    %countName = llvm.getelementptr %countNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %count = llvm.call @strict_metal_number(%devices, %countName) : (!llvm.ptr, !llvm.ptr) -> i64
    %empty = llvm.icmp "eq" %count, %zero : i64
    cf.cond_br %empty, ^failed, ^first
  ^first:
    %send = llvm.call @strict_metal_pointer(%zero) : (i64) -> !llvm.ptr
    %atNameLengths = llvm.mlir.addressof @strict_metal_s_objectAtIndex : !llvm.ptr
    %atName = llvm.getelementptr %atNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %at = llvm.call @strict_metal_selector(%atName) : (!llvm.ptr) -> !llvm.ptr
    %device = llvm.call %send(%devices, %at, %zero) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %respondsNameLengths = llvm.mlir.addressof @strict_metal_s_respondsToSelector : !llvm.ptr
    %respondsName = llvm.getelementptr %respondsNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %responds = llvm.call @strict_metal_selector(%respondsName) : (!llvm.ptr) -> !llvm.ptr
    %addressNameLengths = llvm.mlir.addressof @strict_metal_s_gpuAddress : !llvm.ptr
    %addressName = llvm.getelementptr %addressNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %addressSelector = llvm.call @strict_metal_selector(%addressName) : (!llvm.ptr) -> !llvm.ptr
    %queueNameLengths = llvm.mlir.addressof @strict_metal_s_newCommandQueue : !llvm.ptr
    %queueName = llvm.getelementptr %queueNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %queue = llvm.call @strict_metal_message(%device, %queueName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %workingNameLengths = llvm.mlir.addressof @strict_metal_s_recommendedMaxWorkingSetSize : !llvm.ptr
    %workingName = llvm.getelementptr %workingNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %working = llvm.call @strict_metal_number(%device, %workingName) : (!llvm.ptr, !llvm.ptr) -> i64
    %longestNameLengths = llvm.mlir.addressof @strict_metal_s_maxBufferLength : !llvm.ptr
    %longestName = llvm.getelementptr %longestNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %longest = llvm.call @strict_metal_number(%device, %longestName) : (!llvm.ptr, !llvm.ptr) -> i64
    %two = llvm.mlir.constant(2 : i64) : i64
    %quarter = llvm.lshr %working, %two : i64
    %size = llvm.intr.umin(%quarter, %longest) : (i64, i64) -> i64
    %bufferNameLengths = llvm.mlir.addressof @strict_metal_s_newBufferWithLength_options : !llvm.ptr
    %bufferName = llvm.getelementptr %bufferNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %newBuffer = llvm.call @strict_metal_selector(%bufferName) : (!llvm.ptr) -> !llvm.ptr
    %buffer = llvm.call %send(%device, %newBuffer, %size, %zero) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %noBuffer = llvm.icmp "eq" %buffer, %null : !llvm.ptr
    cf.cond_br %noBuffer, ^failed, ^addressed
  ^addressed:
    %canAddress = llvm.call %send(%buffer, %responds, %addressSelector) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i8
    %noAddress = llvm.mlir.constant(0 : i8) : i8
    %isOld = llvm.icmp "eq" %canAddress, %noAddress : i8
    cf.cond_br %isOld, ^failed, ^ready
  ^ready:
    %contentsNameLengths = llvm.mlir.addressof @strict_metal_s_contents : !llvm.ptr
    %contentsName = llvm.getelementptr %contentsNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %contents = llvm.call @strict_metal_number(%buffer, %contentsName) : (!llvm.ptr, !llvm.ptr) -> i64
    %base = llvm.call @strict_metal_number(%buffer, %addressName) : (!llvm.ptr, !llvm.ptr) -> i64
    %deviceBits = llvm.ptrtoint %device : !llvm.ptr to i64
    %queueBits = llvm.ptrtoint %queue : !llvm.ptr to i64
    %bufferBits = llvm.ptrtoint %buffer : !llvm.ptr to i64
    %five = llvm.mlir.constant(5 : i64) : i64
    %six = llvm.mlir.constant(6 : i64) : i64
    %seven = llvm.mlir.constant(7 : i64) : i64
    %eight = llvm.mlir.constant(8 : i64) : i64
    %nine = llvm.mlir.constant(9 : i64) : i64
    %ten = llvm.mlir.constant(10 : i64) : i64
    llvm.call @strict_metal_put(%five, %deviceBits) : (i64, i64) -> ()
    llvm.call @strict_metal_put(%six, %queueBits) : (i64, i64) -> ()
    llvm.call @strict_metal_put(%seven, %bufferBits) : (i64, i64) -> ()
    llvm.call @strict_metal_put(%eight, %contents) : (i64, i64) -> ()
    llvm.call @strict_metal_put(%nine, %base) : (i64, i64) -> ()
    llvm.call @strict_metal_put(%ten, %size) : (i64, i64) -> ()
    llvm.store %device, %context : !llvm.ptr, !llvm.ptr
    %yieldsSlot = llvm.mlir.addressof @strict_gpu_yields : !llvm.ptr
    %yielding = llvm.mlir.constant(1 : i64) : i64
    llvm.store %yielding, %yieldsSlot : i64, !llvm.ptr
    llvm.return %success : i32
  ^failed:
    llvm.return %noDevice : i32
  }
  llvm.func @strict_metal_cuCtxSetCurrent(%context: !llvm.ptr) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  // compiles the Metal source (without fast math, Strict keeps NaN and infinity), keeps a copy for the parameter
  // counts, CUDA's JIT options are ignored
  llvm.func @strict_metal_cuModuleLoadDataEx(%module: !llvm.ptr, %image: !llvm.ptr, %optionCount: i32, %options: !llvm.ptr, %values: !llvm.ptr) -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %invalid = llvm.mlir.constant(200 : i32) : i32
    %one = llvm.mlir.constant(1 : i64) : i64
    %zero = llvm.mlir.constant(0 : i64) : i64
    %five = llvm.mlir.constant(5 : i64) : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %first = llvm.load %image : !llvm.ptr -> i8
    %nothing = llvm.mlir.constant(0 : i8) : i8
    %isEmpty = llvm.icmp "eq" %first, %nothing : i8
    cf.cond_br %isEmpty, ^empty, ^compile
  ^empty:
    llvm.return %invalid : i32
  ^compile:
    %pool = llvm.call @strict_metal_push() : () -> !llvm.ptr
    %source = llvm.call @strict_metal_text(%image) : (!llvm.ptr) -> !llvm.ptr
    %optionsClassNameLengths = llvm.mlir.addressof @strict_metal_n_options : !llvm.ptr
    %optionsClassName = llvm.getelementptr %optionsClassNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %optionsClass = llvm.call @strict_metal_class(%optionsClassName) : (!llvm.ptr) -> !llvm.ptr
    %newNameLengths = llvm.mlir.addressof @strict_metal_s_new : !llvm.ptr
    %newName = llvm.getelementptr %newNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %compileOptions = llvm.call @strict_metal_message(%optionsClass, %newName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %send = llvm.call @strict_metal_pointer(%zero) : (i64) -> !llvm.ptr
    %fastNameLengths = llvm.mlir.addressof @strict_metal_s_setFastMathEnabled : !llvm.ptr
    %fastName = llvm.getelementptr %fastNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %fast = llvm.call @strict_metal_selector(%fastName) : (!llvm.ptr) -> !llvm.ptr
    llvm.call %send(%compileOptions, %fast, %nothing) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i8) -> ()
    %errorSlot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %errorSlot : !llvm.ptr, !llvm.ptr
    %device = llvm.call @strict_metal_pointer(%five) : (i64) -> !llvm.ptr
    %compileNameLengths = llvm.mlir.addressof @strict_metal_s_newLibraryWithSource_options_error : !llvm.ptr
    %compileName = llvm.getelementptr %compileNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %compile = llvm.call @strict_metal_selector(%compileName) : (!llvm.ptr) -> !llvm.ptr
    %library = llvm.call %send(%device, %compile, %source, %compileOptions, %errorSlot) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %failed = llvm.icmp "eq" %library, %null : !llvm.ptr
    cf.cond_br %failed, ^report, ^keep
  ^report:
    %error = llvm.load %errorSlot : !llvm.ptr -> !llvm.ptr
    llvm.call @strict_metal_report(%error) : (!llvm.ptr) -> ()
    llvm.call @strict_metal_pop(%pool) : (!llvm.ptr) -> ()
    llvm.return %invalid : i32
  ^keep:
    %length = llvm.call @strlen(%image) : (!llvm.ptr) -> i64
    %size = llvm.add %length, %one : i64
    %copy = llvm.call @malloc(%size) : (i64) -> !llvm.ptr
    %copied = llvm.call @memcpy(%copy, %image, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %sixteen = llvm.mlir.constant(16 : i64) : i64
    %record = llvm.call @malloc(%sixteen) : (i64) -> !llvm.ptr
    llvm.store %library, %record : !llvm.ptr, !llvm.ptr
    %copySlot = llvm.getelementptr %record[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %copy, %copySlot : !llvm.ptr, !llvm.ptr
    llvm.store %record, %module : !llvm.ptr, !llvm.ptr
    llvm.call @strict_metal_pop(%pool) : (!llvm.ptr) -> ()
    llvm.return %success : i32
  }
  // a kernel the source names in "// parameters Name count": its pipeline and the number of its 8 byte parameters
  llvm.func @strict_metal_cuModuleGetFunction(%function: !llvm.ptr, %module: !llvm.ptr, %name: !llvm.ptr) -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %notFound = llvm.mlir.constant(500 : i32) : i32
    %one = llvm.mlir.constant(1 : i64) : i64
    %five = llvm.mlir.constant(5 : i64) : i64
    %ten = llvm.mlir.constant(10 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %library = llvm.load %module : !llvm.ptr -> !llvm.ptr
    %sourceSlot = llvm.getelementptr %module[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %source = llvm.load %sourceSlot : !llvm.ptr -> !llvm.ptr
    %patternSize = llvm.mlir.constant(512 : i64) : i64
    %pattern = llvm.alloca %patternSize x i8 : (i64) -> !llvm.ptr
    %formatLengths = llvm.mlir.addressof @strict_metal_marker : !llvm.ptr
    %format = llvm.getelementptr %formatLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %written = llvm.call @snprintf(%pattern, %patternSize, %format, %name) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i32
    %found = llvm.call @strstr(%source, %pattern) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %missing = llvm.icmp "eq" %found, %null : !llvm.ptr
    cf.cond_br %missing, ^missing, ^named
  ^missing:
    llvm.return %notFound : i32
  ^named:
    %patternLength = llvm.call @strlen(%pattern) : (!llvm.ptr) -> i64
    %digits = llvm.getelementptr %found[%patternLength] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %count = llvm.call @strtol(%digits, %null, %ten) : (!llvm.ptr, !llvm.ptr, i32) -> i64
    %pool = llvm.call @strict_metal_push() : () -> !llvm.ptr
    %nameText = llvm.call @strict_metal_text(%name) : (!llvm.ptr) -> !llvm.ptr
    %functionNameLengths = llvm.mlir.addressof @strict_metal_s_newFunctionWithName : !llvm.ptr
    %functionName = llvm.getelementptr %functionNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %metalFunction = llvm.call @strict_metal_with(%library, %functionName, %nameText) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %noFunction = llvm.icmp "eq" %metalFunction, %null : !llvm.ptr
    cf.cond_br %noFunction, ^failed(%null : !llvm.ptr), ^pipeline
  ^pipeline:
    %errorSlot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %errorSlot : !llvm.ptr, !llvm.ptr
    %zero = llvm.mlir.constant(0 : i64) : i64
    %send = llvm.call @strict_metal_pointer(%zero) : (i64) -> !llvm.ptr
    %device = llvm.call @strict_metal_pointer(%five) : (i64) -> !llvm.ptr
    %pipelineNameLengths = llvm.mlir.addressof @strict_metal_s_newComputePipelineStateWithFunction_error : !llvm.ptr
    %pipelineName = llvm.getelementptr %pipelineNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %newPipeline = llvm.call @strict_metal_selector(%pipelineName) : (!llvm.ptr) -> !llvm.ptr
    %pipeline = llvm.call %send(%device, %newPipeline, %metalFunction, %errorSlot) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %noPipeline = llvm.icmp "eq" %pipeline, %null : !llvm.ptr
    %error = llvm.load %errorSlot : !llvm.ptr -> !llvm.ptr
    cf.cond_br %noPipeline, ^failed(%error : !llvm.ptr), ^made
  ^failed(%reported: !llvm.ptr):
    llvm.call @strict_metal_report(%reported) : (!llvm.ptr) -> ()
    llvm.call @strict_metal_pop(%pool) : (!llvm.ptr) -> ()
    llvm.return %notFound : i32
  ^made:
    %sixteen = llvm.mlir.constant(16 : i64) : i64
    %record = llvm.call @malloc(%sixteen) : (i64) -> !llvm.ptr
    llvm.store %pipeline, %record : !llvm.ptr, !llvm.ptr
    %countSlot = llvm.getelementptr %record[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %count, %countSlot : i64, !llvm.ptr
    llvm.store %record, %function : !llvm.ptr, !llvm.ptr
    llvm.call @strict_metal_pop(%pool) : (!llvm.ptr) -> ()
    llvm.return %success : i32
  }
  llvm.func @strict_metal_cuMemAlloc_v2(%pointer: !llvm.ptr, %bytes: i64) -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %outOfMemory = llvm.mlir.constant(2 : i32) : i32
    %one = llvm.mlir.constant(1 : i64) : i64
    %nine = llvm.mlir.constant(9 : i64) : i64
    %ten = llvm.mlir.constant(10 : i64) : i64
    %eleven = llvm.mlir.constant(11 : i64) : i64
    %twelve = llvm.mlir.constant(12 : i64) : i64
    %rest = llvm.mlir.constant(255 : i64) : i64
    %mask = llvm.mlir.constant(-256 : i64) : i64
    %top = llvm.call @strict_metal_get(%eleven) : (i64) -> i64
    %padded = llvm.add %top, %rest : i64
    %aligned = llvm.and %padded, %mask : i64
    %end = llvm.add %aligned, %bytes : i64
    %size = llvm.call @strict_metal_get(%ten) : (i64) -> i64
    %tooBig = llvm.icmp "ugt" %end, %size : i64
    cf.cond_br %tooBig, ^full, ^taken
  ^full:
    llvm.return %outOfMemory : i32
  ^taken:
    llvm.call @strict_metal_put(%eleven, %end) : (i64, i64) -> ()
    %live = llvm.call @strict_metal_get(%twelve) : (i64) -> i64
    %more = llvm.add %live, %one : i64
    llvm.call @strict_metal_put(%twelve, %more) : (i64, i64) -> ()
    %base = llvm.call @strict_metal_get(%nine) : (i64) -> i64
    %address = llvm.add %base, %aligned : i64
    llvm.store %address, %pointer : i64, !llvm.ptr
    llvm.return %success : i32
  }
  llvm.func @strict_metal_cuMemFree_v2(%device: i64) -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %eleven = llvm.mlir.constant(11 : i64) : i64
    %twelve = llvm.mlir.constant(12 : i64) : i64
    %live = llvm.call @strict_metal_get(%twelve) : (i64) -> i64
    %fewer = llvm.sub %live, %one : i64
    llvm.call @strict_metal_put(%twelve, %fewer) : (i64, i64) -> ()
    %none = llvm.icmp "eq" %fewer, %zero : i64
    cf.cond_br %none, ^reset, ^done
  ^reset:
    llvm.call @strict_metal_put(%eleven, %zero) : (i64, i64) -> ()
    cf.br ^done
  ^done:
    llvm.return %success : i32
  }
  llvm.func @strict_metal_cuMemcpyHtoD_v2(%device: i64, %host: !llvm.ptr, %bytes: i64) -> i32 {
    %waited = llvm.call @strict_metal_wait() : () -> i32
    %target = llvm.call @strict_metal_host(%device) : (i64) -> !llvm.ptr
    %copied = llvm.call @memcpy(%target, %host, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.return %waited : i32
  }
  llvm.func @strict_metal_cuMemcpyDtoH_v2(%host: !llvm.ptr, %device: i64, %bytes: i64) -> i32 {
    %waited = llvm.call @strict_metal_wait() : () -> i32
    %source = llvm.call @strict_metal_host(%device) : (i64) -> !llvm.ptr
    %copied = llvm.call @memcpy(%host, %source, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.return %waited : i32
  }
  // one command buffer per launch, its parameters copied into the encoder; dynamic shared memory is not supported
  llvm.func @strict_metal_cuLaunchKernel(%function: !llvm.ptr, %gridX: i32, %gridY: i32, %gridZ: i32, %groupX: i32, %groupY: i32, %groupZ: i32, %shared: i32, %stream: !llvm.ptr, %parameters: !llvm.ptr, %extra: !llvm.ptr) -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %unsupported = llvm.mlir.constant(801 : i32) : i32
    %noShared = llvm.mlir.constant(0 : i32) : i32
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %hasShared = llvm.icmp "ne" %shared, %noShared : i32
    cf.cond_br %hasShared, ^refused, ^start
  ^refused:
    llvm.return %unsupported : i32
  ^start:
    %pipeline = llvm.load %function : !llvm.ptr -> !llvm.ptr
    %countSlot = llvm.getelementptr %function[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %count = llvm.load %countSlot : !llvm.ptr -> i64
    %slotCount = llvm.mlir.constant(64 : i64) : i64
    %slots = llvm.alloca %slotCount x i64 : (i64) -> !llvm.ptr
    cf.br ^copy(%zero : i64)
  ^copy(%index: i64):
    %more = llvm.icmp "slt" %index, %count : i64
    cf.cond_br %more, ^parameter, ^encode
  ^parameter:
    %pointerSlot = llvm.getelementptr %parameters[%index] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %pointer = llvm.load %pointerSlot : !llvm.ptr -> !llvm.ptr
    %value = llvm.load %pointer : !llvm.ptr -> i64
    %slot = llvm.getelementptr %slots[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %value, %slot : i64, !llvm.ptr
    %next = llvm.add %index, %one : i64
    cf.br ^copy(%next : i64)
  ^encode:
    %pool = llvm.call @strict_metal_push() : () -> !llvm.ptr
    %send = llvm.call @strict_metal_pointer(%zero) : (i64) -> !llvm.ptr
    %six = llvm.mlir.constant(6 : i64) : i64
    %queue = llvm.call @strict_metal_pointer(%six) : (i64) -> !llvm.ptr
    %bufferNameLengths = llvm.mlir.addressof @strict_metal_s_commandBuffer : !llvm.ptr
    %bufferName = llvm.getelementptr %bufferNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %commands = llvm.call @strict_metal_message(%queue, %bufferName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %encoderNameLengths = llvm.mlir.addressof @strict_metal_s_computeCommandEncoder : !llvm.ptr
    %encoderName = llvm.getelementptr %encoderNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %encoder = llvm.call @strict_metal_message(%commands, %encoderName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %stateNameLengths = llvm.mlir.addressof @strict_metal_s_setComputePipelineState : !llvm.ptr
    %stateName = llvm.getelementptr %stateNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %stated = llvm.call @strict_metal_with(%encoder, %stateName, %pipeline) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %eight = llvm.mlir.constant(8 : i64) : i64
    %used = llvm.intr.smax(%count, %one) : (i64, i64) -> i64
    %bytes = llvm.mul %used, %eight : i64
    %bytesNameLengths = llvm.mlir.addressof @strict_metal_s_setBytes_length_atIndex : !llvm.ptr
    %bytesName = llvm.getelementptr %bytesNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %setBytes = llvm.call @strict_metal_selector(%bytesName) : (!llvm.ptr) -> !llvm.ptr
    llvm.call %send(%encoder, %setBytes, %slots, %bytes, %zero) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %seven = llvm.mlir.constant(7 : i64) : i64
    %buffer = llvm.call @strict_metal_pointer(%seven) : (i64) -> !llvm.ptr
    %useNameLengths = llvm.mlir.addressof @strict_metal_s_useResource_usage : !llvm.ptr
    %useName = llvm.getelementptr %useNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %use = llvm.call @strict_metal_selector(%useName) : (!llvm.ptr) -> !llvm.ptr
    %readWrite = llvm.mlir.constant(3 : i64) : i64
    llvm.call %send(%encoder, %use, %buffer, %readWrite) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %three = llvm.mlir.constant(3 : i64) : i64
    %grid = llvm.alloca %three x i64 : (i64) -> !llvm.ptr
    %group = llvm.alloca %three x i64 : (i64) -> !llvm.ptr
    llvm.call @strict_metal_size(%grid, %gridX, %gridY, %gridZ) : (!llvm.ptr, i32, i32, i32) -> ()
    llvm.call @strict_metal_size(%group, %groupX, %groupY, %groupZ) : (!llvm.ptr, i32, i32, i32) -> ()
    %dispatchNameLengths = llvm.mlir.addressof @strict_metal_s_dispatchThreadgroups_threadsPerThreadgroup : !llvm.ptr
    %dispatchName = llvm.getelementptr %dispatchNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %dispatch = llvm.call @strict_metal_selector(%dispatchName) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @strict_metal_dispatch(%send, %encoder, %dispatch, %grid, %group) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %endNameLengths = llvm.mlir.addressof @strict_metal_s_endEncoding : !llvm.ptr
    %endName = llvm.getelementptr %endNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %ended = llvm.call @strict_metal_message(%encoder, %endName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %commitNameLengths = llvm.mlir.addressof @strict_metal_s_commit : !llvm.ptr
    %commitName = llvm.getelementptr %commitNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %committed = llvm.call @strict_metal_message(%commands, %commitName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    llvm.call @strict_metal_remember(%commands) : (!llvm.ptr) -> ()
    llvm.call @strict_metal_pop(%pool) : (!llvm.ptr) -> ()
    llvm.return %success : i32
  }
  llvm.func @strict_metal_size(%size: !llvm.ptr, %width: i32, %height: i32, %depth: i32) {
    %first = llvm.zext %width : i32 to i64
    %second = llvm.zext %height : i32 to i64
    %third = llvm.zext %depth : i32 to i64
    llvm.store %first, %size : i64, !llvm.ptr
    %heightSlot = llvm.getelementptr %size[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %second, %heightSlot : i64, !llvm.ptr
    %depthSlot = llvm.getelementptr %size[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %third, %depthSlot : i64, !llvm.ptr
    llvm.return
  }
  // keeps the command buffer (autoreleased) as the last one, releasing the one before
  llvm.func @strict_metal_remember(%commands: !llvm.ptr) {
    %lastIndex = llvm.mlir.constant(13 : i64) : i64
    %retainNameLengths = llvm.mlir.addressof @strict_metal_s_retain : !llvm.ptr
    %retainName = llvm.getelementptr %retainNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %kept = llvm.call @strict_metal_message(%commands, %retainName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %old = llvm.call @strict_metal_pointer(%lastIndex) : (i64) -> !llvm.ptr
    %keptBits = llvm.ptrtoint %kept : !llvm.ptr to i64
    llvm.call @strict_metal_put(%lastIndex, %keptBits) : (i64, i64) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %hadOld = llvm.icmp "ne" %old, %null : !llvm.ptr
    cf.cond_br %hadOld, ^release, ^done
  ^release:
    %releaseNameLengths = llvm.mlir.addressof @strict_metal_s_release : !llvm.ptr
    %releaseName = llvm.getelementptr %releaseNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %released = llvm.call @strict_metal_message(%old, %releaseName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    cf.br ^done
  ^done:
    llvm.return
  }
  llvm.func @strict_metal_cuCtxSynchronize() -> i32 {
    %waited = llvm.call @strict_metal_wait() : () -> i32
    llvm.return %waited : i32
  }
  llvm.func @strict_metal_cuMemAllocHost_v2(%pointer: !llvm.ptr, %bytes: i64) -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %outOfMemory = llvm.mlir.constant(2 : i32) : i32
    %host = llvm.call @malloc(%bytes) : (i64) -> !llvm.ptr
    llvm.store %host, %pointer : !llvm.ptr, !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %failed = llvm.icmp "eq" %host, %null : !llvm.ptr
    %result = llvm.select %failed, %outOfMemory, %success : i1, i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuMemFreeHost(%host: !llvm.ptr) -> i32 {
    llvm.call @free(%host) : (!llvm.ptr) -> ()
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuMemcpyHtoDAsync_v2(%device: i64, %host: !llvm.ptr, %bytes: i64, %stream: !llvm.ptr) -> i32 {
    %result = llvm.call @strict_metal_cuMemcpyHtoD_v2(%device, %host, %bytes) : (i64, !llvm.ptr, i64) -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuMemcpyDtoDAsync_v2(%target: i64, %source: i64, %bytes: i64, %stream: !llvm.ptr) -> i32 {
    %waited = llvm.call @strict_metal_wait() : () -> i32
    %to = llvm.call @strict_metal_host(%target) : (i64) -> !llvm.ptr
    %from = llvm.call @strict_metal_host(%source) : (i64) -> !llvm.ptr
    %copied = llvm.call @memcpy(%to, %from, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.return %waited : i32
  }
  llvm.func @strict_metal_handle(%slot: !llvm.ptr) -> i32 {
    %one = llvm.mlir.constant(1 : i64) : i64
    %handle = llvm.inttoptr %one : i64 to !llvm.ptr
    llvm.store %handle, %slot : !llvm.ptr, !llvm.ptr
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuStreamCreate(%stream: !llvm.ptr, %flags: i32) -> i32 {
    %result = llvm.call @strict_metal_handle(%stream) : (!llvm.ptr) -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuStreamBeginCapture_v2(%stream: !llvm.ptr, %mode: i32) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuStreamEndCapture(%stream: !llvm.ptr, %graph: !llvm.ptr) -> i32 {
    %result = llvm.call @strict_metal_handle(%graph) : (!llvm.ptr) -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuGraphInstantiateWithFlags(%executable: !llvm.ptr, %graph: !llvm.ptr, %flags: i64) -> i32 {
    %result = llvm.call @strict_metal_handle(%executable) : (!llvm.ptr) -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuGraphExecUpdate_v2(%executable: !llvm.ptr, %graph: !llvm.ptr, %information: !llvm.ptr) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuGraphLaunch(%executable: !llvm.ptr, %stream: !llvm.ptr) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuGraphDestroy(%graph: !llvm.ptr) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuGraphExecDestroy(%executable: !llvm.ptr) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  // the buffer belongs to this program alone, the 1.5 GB the callers leave to other programs come on top
  llvm.func @strict_metal_cuMemGetInfo_v2(%free: !llvm.ptr, %total: !llvm.ptr) -> i32 {
    %ten = llvm.mlir.constant(10 : i64) : i64
    %eleven = llvm.mlir.constant(11 : i64) : i64
    %size = llvm.call @strict_metal_get(%ten) : (i64) -> i64
    %top = llvm.call @strict_metal_get(%eleven) : (i64) -> i64
    %left = llvm.sub %size, %top : i64
    %others = llvm.mlir.constant(1610612736 : i64) : i64
    %reported = llvm.add %left, %others : i64
    llvm.store %reported, %free : i64, !llvm.ptr
    %whole = llvm.add %size, %others : i64
    llvm.store %whole, %total : i64, !llvm.ptr
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuStreamQuery(%stream: !llvm.ptr) -> i32 {
    %lastIndex = llvm.mlir.constant(13 : i64) : i64
    %last = llvm.call @strict_metal_pointer(%lastIndex) : (i64) -> !llvm.ptr
    %result = llvm.call @strict_metal_finished(%last) : (!llvm.ptr) -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_finished(%last: !llvm.ptr) -> i32 {
    %success = llvm.mlir.constant(0 : i32) : i32
    %notReady = llvm.mlir.constant(600 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %last, %null : !llvm.ptr
    cf.cond_br %none, ^done(%success : i32), ^status
  ^status:
    %statusNameLengths = llvm.mlir.addressof @strict_metal_s_status : !llvm.ptr
    %statusName = llvm.getelementptr %statusNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %status = llvm.call @strict_metal_number(%last, %statusName) : (!llvm.ptr, !llvm.ptr) -> i64
    %completed = llvm.mlir.constant(4 : i64) : i64
    %finished = llvm.icmp "sge" %status, %completed : i64
    %result = llvm.select %finished, %success, %notReady : i1, i32
    cf.br ^done(%result : i32)
  ^done(%answer: i32):
    llvm.return %answer : i32
  }
  // the one Metal queue runs every command buffer in order
  llvm.func @strict_metal_cuStreamWaitEvent(%stream: !llvm.ptr, %event: !llvm.ptr, %flags: i32) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuEventCreate(%event: !llvm.ptr, %flags: i32) -> i32 {
    %sixteen = llvm.mlir.constant(16 : i64) : i64
    %record = llvm.call @malloc(%sixteen) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %null, %record : !llvm.ptr, !llvm.ptr
    llvm.store %record, %event : !llvm.ptr, !llvm.ptr
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  // an event is the last command buffer when it was recorded and the seconds then, for an event without one
  llvm.func @strict_metal_cuEventRecord(%event: !llvm.ptr, %stream: !llvm.ptr) -> i32 {
    %lastIndex = llvm.mlir.constant(13 : i64) : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %last = llvm.call @strict_metal_pointer(%lastIndex) : (i64) -> !llvm.ptr
    %old = llvm.load %event : !llvm.ptr -> !llvm.ptr
    %hasLast = llvm.icmp "ne" %last, %null : !llvm.ptr
    cf.cond_br %hasLast, ^retain, ^store(%null : !llvm.ptr)
  ^retain:
    %retainNameLengths = llvm.mlir.addressof @strict_metal_s_retain : !llvm.ptr
    %retainName = llvm.getelementptr %retainNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %kept = llvm.call @strict_metal_message(%last, %retainName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    cf.br ^store(%kept : !llvm.ptr)
  ^store(%recorded: !llvm.ptr):
    llvm.store %recorded, %event : !llvm.ptr, !llvm.ptr
    %now = llvm.call @strict_metal_now() : () -> f64
    %nowSlot = llvm.getelementptr %event[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %now, %nowSlot : f64, !llvm.ptr
    %hadOld = llvm.icmp "ne" %old, %null : !llvm.ptr
    cf.cond_br %hadOld, ^release, ^done
  ^release:
    %releaseNameLengths = llvm.mlir.addressof @strict_metal_s_release : !llvm.ptr
    %releaseName = llvm.getelementptr %releaseNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %released = llvm.call @strict_metal_message(%old, %releaseName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    cf.br ^done
  ^done:
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuEventSynchronize(%event: !llvm.ptr) -> i32 {
    %recorded = llvm.load %event : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %recorded, %null : !llvm.ptr
    cf.cond_br %none, ^done, ^wait
  ^wait:
    %waitNameLengths = llvm.mlir.addressof @strict_metal_s_waitUntilCompleted : !llvm.ptr
    %waitName = llvm.getelementptr %waitNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %waited = llvm.call @strict_metal_message(%recorded, %waitName) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    cf.br ^done
  ^done:
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuEventQuery(%event: !llvm.ptr) -> i32 {
    %recorded = llvm.load %event : !llvm.ptr -> !llvm.ptr
    %result = llvm.call @strict_metal_finished(%recorded) : (!llvm.ptr) -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuEventElapsedTime(%milliseconds: !llvm.ptr, %start: !llvm.ptr, %end: !llvm.ptr) -> i32 {
    %thousand = llvm.mlir.constant(1.0e3 : f64) : f64
    %from = llvm.call @strict_metal_moment(%start) : (!llvm.ptr) -> f64
    %to = llvm.call @strict_metal_moment(%end) : (!llvm.ptr) -> f64
    %seconds = llvm.fsub %to, %from : f64
    %wide = llvm.fmul %seconds, %thousand : f64
    %elapsed = llvm.fptrunc %wide : f64 to f32
    llvm.store %elapsed, %milliseconds : f32, !llvm.ptr
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  // the seconds since the start of the computer (CLOCK_UPTIME_RAW), the clock GPUEndTime counts in
  llvm.func @strict_metal_now() -> f64 {
    %clock = llvm.mlir.constant(8 : i32) : i32
    %two = llvm.mlir.constant(2 : i64) : i64
    %billion = llvm.mlir.constant(1.0e9 : f64) : f64
    %time = llvm.alloca %two x i64 : (i64) -> !llvm.ptr
    %read = llvm.call @clock_gettime(%clock, %time) : (i32, !llvm.ptr) -> i32
    %whole = llvm.load %time : !llvm.ptr -> i64
    %fractionSlot = llvm.getelementptr %time[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %fraction = llvm.load %fractionSlot : !llvm.ptr -> i64
    %wholeSeconds = llvm.sitofp %whole : i64 to f64
    %nanoseconds = llvm.sitofp %fraction : i64 to f64
    %rest = llvm.fdiv %nanoseconds, %billion : f64
    %now = llvm.fadd %wholeSeconds, %rest : f64
    llvm.return %now : f64
  }
  llvm.func @strict_metal_moment(%event: !llvm.ptr) -> f64 {
    %recorded = llvm.load %event : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %recorded, %null : !llvm.ptr
    cf.cond_br %none, ^noted, ^ended
  ^noted:
    %nowSlot = llvm.getelementptr %event[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %now = llvm.load %nowSlot : !llvm.ptr -> f64
    llvm.return %now : f64
  ^ended:
    %zero = llvm.mlir.constant(0 : i64) : i64
    %send = llvm.call @strict_metal_pointer(%zero) : (i64) -> !llvm.ptr
    %endNameLengths = llvm.mlir.addressof @strict_metal_s_GPUEndTime : !llvm.ptr
    %endName = llvm.getelementptr %endNameLengths[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %selector = llvm.call @strict_metal_selector(%endName) : (!llvm.ptr) -> !llvm.ptr
    %end = llvm.call %send(%recorded, %selector) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> f64
    llvm.return %end : f64
  }
  llvm.func @strict_metal_cuMemcpyDtoHAsync_v2(%host: !llvm.ptr, %device: i64, %bytes: i64, %stream: !llvm.ptr) -> i32 {
    %result = llvm.call @strict_metal_cuMemcpyDtoH_v2(%host, %device, %bytes) : (!llvm.ptr, i64, i64) -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuStreamSynchronize(%stream: !llvm.ptr) -> i32 {
    %waited = llvm.call @strict_metal_wait() : () -> i32
    llvm.return %waited : i32
  }
  llvm.func @strict_metal_cuFuncSetAttribute(%function: !llvm.ptr, %attribute: i32, %value: i32) -> i32 {
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  llvm.func @strict_metal_cuDeviceGetAttribute(%value: !llvm.ptr, %attribute: i32, %device: i32) -> i32 {
    %eight = llvm.mlir.constant(8 : i32) : i32
    llvm.store %eight, %value : i32, !llvm.ptr
    %result = llvm.call @strict_metal_succeeded() : () -> i32
    llvm.return %result : i32
  }
  // Metal and the Objective-C runtime it loads, the functions above take the place of the CUDA driver
  func.func private @strict_metal_resolve(%library: !llvm.ptr, %name: !llvm.ptr, %index: i64) -> i1 {
    %function = llvm.call @dlsym(%library, %name) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %bits = llvm.ptrtoint %function : !llvm.ptr to i64
    llvm.call @strict_metal_put(%index, %bits) : (i64, i64) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %found = llvm.icmp "ne" %function, %null : !llvm.ptr
    return %found : i1
  }
  // the Metal function for a CUDA driver function name of strict_gpu_names
  func.func private @strict_gpu_lookup(%library: !llvm.ptr, %name: !llvm.ptr) -> !llvm.ptr {
    %index = func.call @strict_metal_index(%name) : (!llvm.ptr) -> i64
    %function = llvm.call @strict_metal_function(%index) : (i64) -> !llvm.ptr
    return %function : !llvm.ptr
  }
  func.func private @strict_metal_index(%name: !llvm.ptr) -> i64 {
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %count = arith.constant 36 : i64
    %none = arith.constant 0 : i32
    %names = llvm.mlir.addressof @strict_gpu_names : !llvm.ptr
    cf.br ^check(%zero, %names : i64, !llvm.ptr)
  ^check(%index: i64, %candidate: !llvm.ptr):
    %more = arith.cmpi slt, %index, %count : i64
    cf.cond_br %more, ^compare, ^done(%count : i64)
  ^compare:
    %order = llvm.call @strcmp(%name, %candidate) : (!llvm.ptr, !llvm.ptr) -> i32
    %same = arith.cmpi eq, %order, %none : i32
    %length = llvm.call @strlen(%candidate) : (!llvm.ptr) -> i64
    %skipped = arith.addi %length, %one : i64
    %following = llvm.getelementptr %candidate[%skipped] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %next = arith.addi %index, %one : i64
    cf.cond_br %same, ^done(%index : i64), ^check(%next, %following : i64, !llvm.ptr)
  ^done(%found: i64):
    return %found : i64
  }
  llvm.func @strict_metal_function(%index: i64) -> !llvm.ptr {
    llvm.switch %index : i64, ^none [
      0: ^c0,
      1: ^c1,
      2: ^c2,
      3: ^c3,
      4: ^c4,
      5: ^c5,
      6: ^c6,
      7: ^c7,
      8: ^c8,
      9: ^c9,
      10: ^c10,
      11: ^c11,
      12: ^c12,
      13: ^c13,
      14: ^c14,
      15: ^c15,
      16: ^c16,
      17: ^c17,
      18: ^c18,
      19: ^c19,
      20: ^c20,
      21: ^c21,
      22: ^c22,
      23: ^c23,
      24: ^c24,
      25: ^c25,
      26: ^c26,
      27: ^c27,
      28: ^c28,
      29: ^c29,
      30: ^c30,
      31: ^c31,
      32: ^c32,
      33: ^c33,
      34: ^c34,
      35: ^c35
    ]
  ^none:
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.return %null : !llvm.ptr
  ^c0:
    %f0 = llvm.mlir.addressof @strict_metal_cuInit : !llvm.ptr
    llvm.return %f0 : !llvm.ptr
  ^c1:
    %f1 = llvm.mlir.addressof @strict_metal_cuDeviceGet : !llvm.ptr
    llvm.return %f1 : !llvm.ptr
  ^c2:
    %f2 = llvm.mlir.addressof @strict_metal_cuDevicePrimaryCtxRetain : !llvm.ptr
    llvm.return %f2 : !llvm.ptr
  ^c3:
    %f3 = llvm.mlir.addressof @strict_metal_cuCtxSetCurrent : !llvm.ptr
    llvm.return %f3 : !llvm.ptr
  ^c4:
    %f4 = llvm.mlir.addressof @strict_metal_cuModuleLoadDataEx : !llvm.ptr
    llvm.return %f4 : !llvm.ptr
  ^c5:
    %f5 = llvm.mlir.addressof @strict_metal_cuModuleGetFunction : !llvm.ptr
    llvm.return %f5 : !llvm.ptr
  ^c6:
    %f6 = llvm.mlir.addressof @strict_metal_cuMemAlloc_v2 : !llvm.ptr
    llvm.return %f6 : !llvm.ptr
  ^c7:
    %f7 = llvm.mlir.addressof @strict_metal_cuMemFree_v2 : !llvm.ptr
    llvm.return %f7 : !llvm.ptr
  ^c8:
    %f8 = llvm.mlir.addressof @strict_metal_cuMemcpyHtoD_v2 : !llvm.ptr
    llvm.return %f8 : !llvm.ptr
  ^c9:
    %f9 = llvm.mlir.addressof @strict_metal_cuMemcpyDtoH_v2 : !llvm.ptr
    llvm.return %f9 : !llvm.ptr
  ^c10:
    %f10 = llvm.mlir.addressof @strict_metal_cuLaunchKernel : !llvm.ptr
    llvm.return %f10 : !llvm.ptr
  ^c11:
    %f11 = llvm.mlir.addressof @strict_metal_cuCtxSynchronize : !llvm.ptr
    llvm.return %f11 : !llvm.ptr
  ^c12:
    %f12 = llvm.mlir.addressof @strict_metal_cuMemAllocHost_v2 : !llvm.ptr
    llvm.return %f12 : !llvm.ptr
  ^c13:
    %f13 = llvm.mlir.addressof @strict_metal_cuMemFreeHost : !llvm.ptr
    llvm.return %f13 : !llvm.ptr
  ^c14:
    %f14 = llvm.mlir.addressof @strict_metal_cuMemcpyHtoDAsync_v2 : !llvm.ptr
    llvm.return %f14 : !llvm.ptr
  ^c15:
    %f15 = llvm.mlir.addressof @strict_metal_cuMemcpyDtoDAsync_v2 : !llvm.ptr
    llvm.return %f15 : !llvm.ptr
  ^c16:
    %f16 = llvm.mlir.addressof @strict_metal_cuStreamCreate : !llvm.ptr
    llvm.return %f16 : !llvm.ptr
  ^c17:
    %f17 = llvm.mlir.addressof @strict_metal_cuStreamBeginCapture_v2 : !llvm.ptr
    llvm.return %f17 : !llvm.ptr
  ^c18:
    %f18 = llvm.mlir.addressof @strict_metal_cuStreamEndCapture : !llvm.ptr
    llvm.return %f18 : !llvm.ptr
  ^c19:
    %f19 = llvm.mlir.addressof @strict_metal_cuGraphInstantiateWithFlags : !llvm.ptr
    llvm.return %f19 : !llvm.ptr
  ^c20:
    %f20 = llvm.mlir.addressof @strict_metal_cuGraphExecUpdate_v2 : !llvm.ptr
    llvm.return %f20 : !llvm.ptr
  ^c21:
    %f21 = llvm.mlir.addressof @strict_metal_cuGraphLaunch : !llvm.ptr
    llvm.return %f21 : !llvm.ptr
  ^c22:
    %f22 = llvm.mlir.addressof @strict_metal_cuGraphDestroy : !llvm.ptr
    llvm.return %f22 : !llvm.ptr
  ^c23:
    %f23 = llvm.mlir.addressof @strict_metal_cuGraphExecDestroy : !llvm.ptr
    llvm.return %f23 : !llvm.ptr
  ^c24:
    %f24 = llvm.mlir.addressof @strict_metal_cuMemGetInfo_v2 : !llvm.ptr
    llvm.return %f24 : !llvm.ptr
  ^c25:
    %f25 = llvm.mlir.addressof @strict_metal_cuStreamQuery : !llvm.ptr
    llvm.return %f25 : !llvm.ptr
  ^c26:
    %f26 = llvm.mlir.addressof @strict_metal_cuEventCreate : !llvm.ptr
    llvm.return %f26 : !llvm.ptr
  ^c27:
    %f27 = llvm.mlir.addressof @strict_metal_cuEventRecord : !llvm.ptr
    llvm.return %f27 : !llvm.ptr
  ^c28:
    %f28 = llvm.mlir.addressof @strict_metal_cuEventSynchronize : !llvm.ptr
    llvm.return %f28 : !llvm.ptr
  ^c29:
    %f29 = llvm.mlir.addressof @strict_metal_cuMemcpyDtoHAsync_v2 : !llvm.ptr
    llvm.return %f29 : !llvm.ptr
  ^c30:
    %f30 = llvm.mlir.addressof @strict_metal_cuStreamSynchronize : !llvm.ptr
    llvm.return %f30 : !llvm.ptr
  ^c31:
    %f31 = llvm.mlir.addressof @strict_metal_cuFuncSetAttribute : !llvm.ptr
    llvm.return %f31 : !llvm.ptr
  ^c32:
    %f32 = llvm.mlir.addressof @strict_metal_cuDeviceGetAttribute : !llvm.ptr
    llvm.return %f32 : !llvm.ptr
  ^c33:
    %f33 = llvm.mlir.addressof @strict_metal_cuStreamWaitEvent : !llvm.ptr
    llvm.return %f33 : !llvm.ptr
  ^c34:
    %f34 = llvm.mlir.addressof @strict_metal_cuEventQuery : !llvm.ptr
    llvm.return %f34 : !llvm.ptr
  ^c35:
    %f35 = llvm.mlir.addressof @strict_metal_cuEventElapsedTime : !llvm.ptr
    llvm.return %f35 : !llvm.ptr
  }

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
    %flags = arith.constant 130 : i32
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
  func.func private @strict_gc_lane_index() -> i64 attributes {llvm.passthrough = ["alwaysinline"]} {
    %lane = func.call @strict_gc_lane_local() : () -> i64
    return %lane : i64
  }
  func.func private @strict_inside_slot() -> !llvm.ptr attributes {llvm.passthrough = ["alwaysinline"]} {
    %slot = llvm.mlir.addressof @strict_pool_inside : !llvm.ptr
    return %slot : !llvm.ptr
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
