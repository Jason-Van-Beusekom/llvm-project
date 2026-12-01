// RUN: %libomp-compile-and-run
// RUN: %libomp-compile && env KMP_HOT_TEAMS_MODE=1 KMP_HOT_TEAMS_MAX_LEVEL=2 %libomp-run
// UNSUPPORTED: gcc-4, gcc-5, gcc-6, gcc-7, gcc-8
// UNSUPPORTED: icc

// Test __kmpc_push_dyn_groupprivate and the omp_get_dyn_gprivate_* routines:
// one block per contention group created by teams or a host target region.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

typedef int32_t kmp_int32;
typedef void *ident_t;

#ifdef __cplusplus
extern "C" {
#endif
extern kmp_int32 __kmpc_global_thread_num(ident_t *loc);
extern void __kmpc_push_dyn_groupprivate(ident_t *loc, kmp_int32 gtid,
                                         size_t size, kmp_int32 fallback);
extern void __kmpc_target_cgroup_begin(ident_t *loc, kmp_int32 gtid);
extern void __kmpc_target_cgroup_end(ident_t *loc, kmp_int32 gtid);
#ifdef __cplusplus
}
#endif

// Must match llvm::omp::OMPDynGroupprivateFallbackType.
enum { FALLBACK_ABORT = 0, FALLBACK_NULL = 1, FALLBACK_DEFAULT_MEM = 2 };

#define NUM_TEAMS 4
#define NUM_THREADS_PER_TEAM 3
#define BLOCK_SIZE 1024

static int check_no_block(const char *where) {
  int errors = 0;
  if (omp_get_dyn_gprivate_ptr(0, omp_access_cgroup) != NULL ||
      omp_get_dyn_gprivate_nofb_ptr(0, omp_access_cgroup) != NULL ||
      omp_get_dyn_gprivate_size(omp_access_cgroup) != 0 ||
      omp_get_dyn_gprivate_memspace(omp_access_cgroup) != omp_null_mem_space) {
    fprintf(stderr, "error: unexpected dynamic groupprivate block (%s)\n",
            where);
    errors++;
  }
  return errors;
}

// Returns the current contention group's block.
static unsigned char *check_block(const char *where, int *errors) {
  unsigned char *p =
      (unsigned char *)omp_get_dyn_gprivate_ptr(0, omp_access_cgroup);
  if (p == NULL) {
    fprintf(stderr, "error: no dynamic groupprivate block (%s)\n", where);
    (*errors)++;
    return NULL;
  }
  if (omp_get_dyn_gprivate_ptr(16, omp_access_cgroup) != (void *)(p + 16) ||
      omp_get_dyn_gprivate_nofb_ptr(0, omp_access_cgroup) != (void *)p ||
      omp_get_dyn_gprivate_nofb_ptr(16, omp_access_cgroup) !=
          (void *)(p + 16)) {
    fprintf(stderr, "error: inconsistent block pointers (%s)\n", where);
    (*errors)++;
  }
  if (omp_get_dyn_gprivate_size(omp_access_cgroup) != BLOCK_SIZE) {
    fprintf(stderr, "error: block size %zu, expected %d (%s)\n",
            omp_get_dyn_gprivate_size(omp_access_cgroup), BLOCK_SIZE, where);
    (*errors)++;
  }
  if (omp_get_dyn_gprivate_memspace(omp_access_cgroup) !=
      omp_cgroup_mem_space) {
    fprintf(stderr, "error: unexpected memory space (%s)\n", where);
    (*errors)++;
  }
  if (omp_get_dyn_gprivate_ptr(0, omp_access_pteam) != NULL ||
      omp_get_dyn_gprivate_size(omp_access_pteam) != 0) {
    fprintf(stderr, "error: block reported for pteam access group (%s)\n",
            where);
    (*errors)++;
  }
  return p;
}

int main(void) {
  int errors = 0;
  kmp_int32 gtid = __kmpc_global_thread_num(NULL);
  void *team_blocks[NUM_TEAMS];
  int t, rep;

  if (omp_get_gprivate_limit(omp_initial_device, omp_access_cgroup) == 0 ||
      omp_get_gprivate_limit(omp_get_initial_device(), omp_access_cgroup) ==
          0) {
    fprintf(stderr, "error: zero groupprivate limit for the host device\n");
    errors++;
  }
  if (omp_get_gprivate_limit(omp_initial_device, omp_access_pteam) != 0)
    errors++;

  errors += check_no_block("program");

  for (rep = 0; rep < 2; ++rep) {
    for (t = 0; t < NUM_TEAMS; ++t)
      team_blocks[t] = NULL;

    __kmpc_push_dyn_groupprivate(NULL, gtid, BLOCK_SIZE, FALLBACK_DEFAULT_MEM);
#pragma omp teams num_teams(NUM_TEAMS) reduction(+ : errors)
    {
      int team = omp_get_team_num();
      unsigned char *p = check_block("teams", &errors);
      if (omp_get_num_teams() > NUM_TEAMS) {
        fprintf(stderr, "error: too many teams\n");
        exit(1);
      }
      if (p) {
        int i;
        team_blocks[team] = p;
        memset(p, team + 1, BLOCK_SIZE);
#pragma omp parallel num_threads(NUM_THREADS_PER_TEAM) reduction(+ : errors)
        {
          if (omp_get_dyn_gprivate_ptr(0, omp_access_cgroup) != (void *)p ||
              omp_get_dyn_gprivate_size(omp_access_cgroup) != BLOCK_SIZE)
            errors++;
        }
        for (i = 0; i < BLOCK_SIZE; ++i)
          if (p[i] != team + 1) {
            fprintf(stderr, "error: team %d: block overwritten\n", team);
            errors++;
            break;
          }
      }
    }
    for (t = 0; t < NUM_TEAMS; ++t) {
      int t2;
      for (t2 = t + 1; t2 < NUM_TEAMS; ++t2)
        if (team_blocks[t] && team_blocks[t] == team_blocks[t2]) {
          fprintf(stderr, "error: teams %d and %d share a block\n", t, t2);
          errors++;
        }
    }
    errors += check_no_block("after teams");

#pragma omp teams num_teams(NUM_TEAMS) reduction(+ : errors)
    errors += check_no_block("teams without clause");

    __kmpc_push_dyn_groupprivate(NULL, gtid, BLOCK_SIZE, FALLBACK_ABORT);
    __kmpc_target_cgroup_begin(NULL, gtid);
    {
      unsigned char *p = check_block("target", &errors);
      if (p) {
        memset(p, 42, BLOCK_SIZE);
        // Teams nested in the target without the clause use the target's, as
        // on the device: each team has its own block.
#pragma omp teams num_teams(2) reduction(+ : errors)
        {
          unsigned char *tp = check_block("teams in target", &errors);
          if (tp == p)
            errors++;
        }
        // An explicit clause, even of size 0, overrides it.
        __kmpc_push_dyn_groupprivate(NULL, gtid, 0, FALLBACK_NULL);
#pragma omp teams num_teams(2) reduction(+ : errors)
        errors += check_no_block("teams in target with size 0");
        if (p[0] != 42 || p[BLOCK_SIZE - 1] != 42)
          errors++;
        if (omp_get_dyn_gprivate_ptr(0, omp_access_cgroup) != (void *)p)
          errors++;
        // Tasks may run on other threads.
        {
          int task_errors = 0;
          int t;
#pragma omp parallel num_threads(NUM_THREADS_PER_TEAM)
#pragma omp single
          for (t = 0; t < 16; ++t) {
#pragma omp task shared(task_errors, p)
            {
              if (omp_get_dyn_gprivate_ptr(0, omp_access_cgroup) != (void *)p ||
                  omp_get_dyn_gprivate_size(omp_access_cgroup) != BLOCK_SIZE) {
#pragma omp atomic
                task_errors++;
              }
            }
          }
          errors += task_errors;
        }
      }
    }
    __kmpc_target_cgroup_end(NULL, gtid);
    errors += check_no_block("after target");

    __kmpc_push_dyn_groupprivate(NULL, gtid, 0, FALLBACK_NULL);
    __kmpc_target_cgroup_begin(NULL, gtid);
    errors += check_no_block("target with size 0");
    __kmpc_target_cgroup_end(NULL, gtid);
  }

  if (errors) {
    fprintf(stderr, "FAILED with %d errors\n", errors);
    return EXIT_FAILURE;
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}
