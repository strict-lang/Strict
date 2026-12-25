  // x19 to x28 and d8 to d15 are saved by the callee, so values can stay in them across the collector's call
  llvm.mlir.global internal @strict_spilled_registers(dense<0> : tensor<18xi64>) : !llvm.array<18 x i64>
  llvm.func @strict_pause() attributes {passthrough = ["alwaysinline"]} {
    %yield = llvm.mlir.constant(1 : i32) : i32
    llvm.call_intrinsic "llvm.aarch64.hint"(%yield) : (i32) -> ()
    llvm.return
  }
  func.func private @strict_registers_spilled() -> (i64, i64) {
    %buffer = llvm.mlir.addressof @strict_spilled_registers : !llvm.ptr
    llvm.inline_asm has_side_effects "stp x19, x20, [$0]\0Astp x21, x22, [$0, #16]\0Astp x23, x24, [$0, #32]\0Astp x25, x26, [$0, #48]\0Astp x27, x28, [$0, #64]\0Astp d8, d9, [$0, #80]\0Astp d10, d11, [$0, #96]\0Astp d12, d13, [$0, #112]\0Astp d14, d15, [$0, #128]", "r,~{memory}" %buffer : (!llvm.ptr) -> ()
    %start = llvm.ptrtoint %buffer : !llvm.ptr to i64
    %bytes = arith.constant 144 : i64
    %end = arith.addi %start, %bytes : i64
    return %start, %end : i64, i64
  }
  // MTLSize has 24 bytes, more than 16 go as a pointer to a copy
  llvm.func @strict_metal_dispatch(%send: !llvm.ptr, %encoder: !llvm.ptr, %selector: !llvm.ptr, %grid: !llvm.ptr, %group: !llvm.ptr) {
    llvm.call %send(%encoder, %selector, %grid, %group) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }
  func.func private @strict_cpu_has_avx2_fma() -> i1 {
    %no = arith.constant false
    return %no : i1
  }
  func.func private @strict_gemm_6x16_fma(%kc: i64, %ac: !llvm.ptr, %bc: !llvm.ptr, %c: !llvm.ptr, %ldc: i64, %firstK: i1) {
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    func.call @strict_gemm_f32_edge(%c6, %c16, %kc, %ac, %bc, %c, %ldc, %firstK) : (i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return
  }
  func.func private @strict_gemm_4x8_f64_avx2(%kc: i64, %ac: !llvm.ptr, %bc: !llvm.ptr, %c: !llvm.ptr, %ldc: i64, %firstK: i1) {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    func.call @strict_gemm_f64_edge(%c4, %c8, %kc, %ac, %bc, %c, %ldc, %firstK) : (i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return
  }
