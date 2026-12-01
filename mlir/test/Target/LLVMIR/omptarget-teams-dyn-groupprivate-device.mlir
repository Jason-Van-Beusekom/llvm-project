// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// On the device the block comes with the kernel launch; teams pushes nothing.
module attributes {omp.is_target_device = true, omp.is_gpu = true, llvm.target_triple = "amdgcn-amd-amdhsa",
                   dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"dlti.alloca_memory_space", 5 : ui32>>} {
  llvm.func @target_teams_dyn_groupprivate_device(%size : i32, %p : !llvm.ptr) {
    %map = omp.map.info var_ptr(%p : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("n") -> !llvm.ptr
    omp.target kernel_type(generic) dyn_groupprivate(%size : i32) map_entries(%map -> %arg0 : !llvm.ptr) {
      %n = llvm.load %arg0 : !llvm.ptr -> i32
      omp.teams dyn_groupprivate(%n : i32) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }
}

// CHECK-NOT: __kmpc_push_dyn_groupprivate
// CHECK: define {{.*}} amdgpu_kernel void @__omp_offloading_{{.*}}_target_teams_dyn_groupprivate_device_{{.*}}(
// CHECK-NOT: __kmpc_push_dyn_groupprivate
