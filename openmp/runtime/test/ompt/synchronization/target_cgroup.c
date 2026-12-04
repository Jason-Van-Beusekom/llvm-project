// clang-format off
// RUN:  %libomp-compile-and-run | %sort-threads | FileCheck %s
// REQUIRES: ompt
// UNSUPPORTED: gcc-4, gcc-5, gcc-6, gcc-7
// clang-format on

// The taskgroup of a target region executed on the host is reported at the
// target construct, not inside the runtime.

#include "callback.h"
#include <stdint.h>

extern int32_t __kmpc_global_thread_num(void *loc);
extern void __kmpc_target_cgroup_begin(void *loc, int32_t gtid);
extern void __kmpc_target_cgroup_end(void *loc, int32_t gtid);

int main() {
  int32_t gtid = __kmpc_global_thread_num(NULL);
  __kmpc_target_cgroup_begin(NULL, gtid);
  print_current_address(1);
  __kmpc_target_cgroup_end(NULL, gtid);
  print_current_address(2);

  // clang-format off
  // CHECK: {{^}}0: NULL_POINTER=[[NULL:.*$]]

  // CHECK: {{^}}[[MASTER_ID:[0-9]+]]: ompt_event_taskgroup_begin: parallel_id={{[0-9]+}}, task_id={{[0-9]+}}, codeptr_ra=[[RETURN_ADDRESS:(0x)?[0-f]+]]
  // CHECK-NEXT: {{^}}[[MASTER_ID]]: current_address={{.*}}[[RETURN_ADDRESS]]
  // CHECK: {{^}}[[MASTER_ID]]: ompt_event_taskgroup_end: parallel_id={{[0-9]+}}, task_id={{[0-9]+}}, codeptr_ra=[[RETURN_ADDRESS:(0x)?[0-f]+]]
  // CHECK-NEXT: {{^}}[[MASTER_ID]]: current_address={{.*}}[[RETURN_ADDRESS]]
  // clang-format on

  return 0;
}
