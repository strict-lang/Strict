module {
  llvm.func @fclose(!llvm.ptr) -> i32
  llvm.func @fopen(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @fread(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @fseek(!llvm.ptr, i64, i32) -> i32
  llvm.func @ftell(!llvm.ptr) -> i64
  llvm.func @fwrite(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @malloc(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @printf(!llvm.ptr, ...) -> i32
  llvm.func @realloc(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @snprintf(!llvm.ptr, i64, !llvm.ptr, ...) -> i32
  llvm.func @strchr(!llvm.ptr, i32) -> !llvm.ptr
  llvm.func @strcmp(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @strncmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strstr(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @strtod(!llvm.ptr, !llvm.ptr) -> f64
  llvm.func @strtol(!llvm.ptr, !llvm.ptr, i32) -> i64
  llvm.func @tolower(i32) -> i32
  llvm.func @toupper(i32) -> i32
  llvm.mlir.global external constant @strict_empty() : !llvm.array<1 x i8>
  llvm.mlir.global external constant @strict_gpu_ptx() : !llvm.array<1 x i8>
  llvm.mlir.global external @strict_places() : !llvm.array<1 x i64>
  func.func private @strict_places_fill() -> i64
