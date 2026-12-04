// RUN: %libomp-compile-and-run
// Hot team workers must join the contention group of each new teams region.
// RUN: %libomp-compile && env KMP_HOT_TEAMS_MODE=1 KMP_HOT_TEAMS_MAX_LEVEL=2 %libomp-run
// UNSUPPORTED: gcc-4, gcc-5, gcc-6, gcc-7, gcc-8
// UNSUPPORTED: icc

// Test __kmpc_groupprivate and __kmpc_target_cgroup_begin/end: one copy per
// contention group (program, each team, each host target region), shared by
// all threads and tasks of the group.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>
#include "omp_testsuite.h"

typedef int32_t kmp_int32;
typedef void *ident_t;

#ifdef __cplusplus
extern "C" {
#endif
extern kmp_int32 __kmpc_global_thread_num(ident_t *loc);
extern void *__kmpc_groupprivate(ident_t *loc, kmp_int32 gtid, void *data,
                                 size_t size);
extern void __kmpc_target_cgroup_begin(ident_t *loc, kmp_int32 gtid);
extern void __kmpc_target_cgroup_end(ident_t *loc, kmp_int32 gtid);
#ifdef __cplusplus
}
#endif

#define NUM_TEAMS 4
#define NUM_THREADS_PER_TEAM 3
#define NUM_REPEATS 3

static int gp_a;
static double gp_b[8];
static int gp_init = 42;

static void *lookup(void *data, size_t size) {
  return __kmpc_groupprivate(NULL, __kmpc_global_thread_num(NULL), data, size);
}

// Not lexically nested in the regions that call it.
static void bump_a(void) {
  int *a = (int *)lookup(&gp_a, sizeof(gp_a));
  *a += 1;
}

// The implicit tasks of a parallel region forked by a task inherit its group,
// whichever thread executes the task.
static int nested_parallel_errors(void *expected) {
  int errs = 0;
#pragma omp parallel num_threads(2) reduction(+ : errs)
  if (lookup(&gp_a, sizeof(gp_a)) != expected)
    errs++;
  return errs;
}

// What the compiler emits for a target region executed on the host.
static void host_target_region(int *errors) {
  kmp_int32 gtid = __kmpc_global_thread_num(NULL);
  int *outer = (int *)lookup(&gp_a, sizeof(gp_a));
  int outer_val = *outer;
  __kmpc_target_cgroup_begin(NULL, gtid);
  {
    int *a = (int *)lookup(&gp_a, sizeof(gp_a));
    if (a == outer) {
      fprintf(stderr, "error: target region shares the encountering copy\n");
      (*errors)++;
    }
    *a = 777;
    int nested_errors = 0;
#pragma omp parallel num_threads(NUM_THREADS_PER_TEAM)                         \
    reduction(+ : nested_errors)
    {
      if (lookup(&gp_a, sizeof(gp_a)) != a)
        nested_errors++;
    }
    *errors += nested_errors;
    bump_a();
    if (*a != 778)
      (*errors)++;
    // Tasks of the region may run on other threads.
    {
      int task_errors = 0;
      int t;
      for (t = 0; t < 16; ++t) {
#pragma omp task shared(task_errors, a)
        {
          if (lookup(&gp_a, sizeof(gp_a)) != a || nested_parallel_errors(a)) {
#pragma omp atomic
            task_errors++;
          }
        }
      }
#pragma omp taskwait
      if (task_errors) {
        fprintf(stderr, "error: %d target region tasks used another copy\n",
                task_errors);
        *errors += task_errors;
      }
    }
    // Outer tasks run here must keep their copy (see main).
    for (int y = 0; y < 100; ++y) {
#pragma omp taskyield
    }
  }
  __kmpc_target_cgroup_end(NULL, gtid);
  if (lookup(&gp_a, sizeof(gp_a)) != outer || *outer != outer_val) {
    fprintf(stderr, "error: encountering copy affected by target region\n");
    (*errors)++;
  }
}

// A foreign root thread is its own contention group, with its own copy that
// starts from the initial value. Its root team may come from the team pool: it
// must not keep the CG of a team forked inside a target region that has ended.
static int foreign_errors;
static void *foreign_thread(void *arg) {
  int errs = 0;
  int *mine = (int *)lookup(&gp_a, sizeof(gp_a));
  (void)arg;
  if (mine == &gp_a || *mine != 0)
    errs++;
  *mine = 99;
  errs += nested_parallel_errors(mine);
#pragma omp atomic
  foreign_errors += errs;
  return NULL;
}

int main(void) {
  int errors = 0;
  int rep;

  // The program's contention group uses the original variable.
  if (lookup(&gp_a, sizeof(gp_a)) != (void *)&gp_a) {
    fprintf(stderr, "error: outermost contention group must use the original "
                    "variable\n");
    errors++;
  }
#pragma omp parallel num_threads(NUM_THREADS_PER_TEAM) reduction(+ : errors)
  {
    if (lookup(&gp_a, sizeof(gp_a)) != (void *)&gp_a)
      errors++;
    if (lookup(gp_b, sizeof(gp_b)) != (void *)gp_b)
      errors++;
  }

  // New copies start from the value at the first lookup, not the current one.
  {
    int *orig = (int *)lookup(&gp_init, sizeof(gp_init));
    *orig = 7;
#pragma omp teams num_teams(NUM_TEAMS) reduction(+ : errors)
    {
      int *copy = (int *)lookup(&gp_init, sizeof(gp_init));
      if (copy == orig || *copy != 42)
        errors++;
    }
  }

  gp_a = 12345;
  memset(gp_b, 0, sizeof(gp_b));

  host_target_region(&errors);
  if (gp_a != 12345)
    errors++;

  // Outer tasks executed during the target region keep the program's copy.
#pragma omp parallel num_threads(2) reduction(+ : errors)
  {
#pragma omp single
    {
      int outer_errors = 0;
      int t;
      for (t = 0; t < 2000; ++t) {
#pragma omp task untied shared(outer_errors)
        {
          if (lookup(&gp_a, sizeof(gp_a)) != (void *)&gp_a ||
              nested_parallel_errors(&gp_a)) {
#pragma omp atomic
            outer_errors++;
          }
        }
      }
      host_target_region(&errors);
#pragma omp taskwait
      if (outer_errors) {
        fprintf(stderr, "error: %d outer tasks used the target's copy\n",
                outer_errors);
        errors += outer_errors;
      }
    }
  }
  if (gp_a != 12345)
    errors++;

  for (rep = 0; rep < NUM_REPEATS; ++rep) {
    void *team_copies[NUM_TEAMS];
    int t;
    for (t = 0; t < NUM_TEAMS; ++t)
      team_copies[t] = NULL;

#pragma omp teams num_teams(NUM_TEAMS) reduction(+ : errors)
    {
      int team = omp_get_team_num();
      int nteams = omp_get_num_teams();
      int *a = (int *)lookup(&gp_a, sizeof(gp_a));
      double *b = (double *)lookup(gp_b, sizeof(gp_b));
      int i;

      if (nteams > NUM_TEAMS) {
        fprintf(stderr, "error: too many teams: %d\n", nteams);
        exit(1);
      }
      if (a == &gp_a || (void *)b == (void *)gp_b) {
        fprintf(stderr, "error: team %d uses the original variable\n", team);
        errors++;
      }
      if (lookup(&gp_a, sizeof(gp_a)) != a) {
        fprintf(stderr, "error: team %d: repeated lookup differs\n", team);
        errors++;
      }
      team_copies[team] = a;

      *a = team * 100;
      for (i = 0; i < 8; ++i)
        b[i] = team + 0.5 * i;

      int nthreads = 0;
#pragma omp parallel num_threads(NUM_THREADS_PER_TEAM) reduction(+ : errors)
      {
        int *pa = (int *)lookup(&gp_a, sizeof(gp_a));
        double *pb = (double *)lookup(gp_b, sizeof(gp_b));
        if (pa != a || pb != b) {
          fprintf(stderr, "error: team %d thread %d sees a different copy\n",
                  team, omp_get_thread_num());
          errors++;
        }
#pragma omp atomic
        *pa += 1;
        // bump_a in the task below is not atomic.
#pragma omp barrier
#pragma omp single
        {
          nthreads = omp_get_num_threads();
#pragma omp task shared(errors, a)
          {
            if (lookup(&gp_a, sizeof(gp_a)) != a)
              errors++;
            bump_a();
          }
#pragma omp taskwait
        }
      }

      if (*a != team * 100 + nthreads + 1) {
        fprintf(stderr, "error: team %d: a = %d, expected %d\n", team, *a,
                team * 100 + nthreads + 1);
        errors++;
      }

      // target may not be closely nested in teams.
#pragma omp parallel num_threads(2) reduction(+ : errors)
      {
#pragma omp single
        host_target_region(&errors);
      }
      if (*a != team * 100 + nthreads + 1)
        errors++;
      for (i = 0; i < 8; ++i) {
        if (b[i] != team + 0.5 * i) {
          fprintf(stderr, "error: team %d: b[%d] = %f\n", team, i, b[i]);
          errors++;
        }
      }
    }

    {
      int t1, t2;
      for (t1 = 0; t1 < NUM_TEAMS; ++t1)
        for (t2 = t1 + 1; t2 < NUM_TEAMS; ++t2)
          if (team_copies[t1] && team_copies[t1] == team_copies[t2]) {
            fprintf(stderr, "error: teams %d and %d share a copy\n", t1, t2);
            errors++;
          }
    }

    if (gp_a != 12345) {
      fprintf(stderr, "error: original variable modified: %d\n", gp_a);
      errors++;
    }
    {
      int i;
      for (i = 0; i < 8; ++i)
        if (gp_b[i] != 0.0) {
          fprintf(stderr, "error: original array modified\n");
          errors++;
          break;
        }
    }
  }

  // Non-hot nested teams forked by the target region's tasks on other threads
  // go to the pool.
  omp_set_max_active_levels(2);
#pragma omp parallel num_threads(4)
#pragma omp single
  {
    kmp_int32 gtid = __kmpc_global_thread_num(NULL);
    int t;
    __kmpc_target_cgroup_begin(NULL, gtid);
    void *a = lookup(&gp_a, sizeof(gp_a));
    for (t = 0; t < 64; ++t) {
#pragma omp task shared(errors, a)
      {
        int errs = nested_parallel_errors(a);
#pragma omp atomic
        errors += errs;
      }
    }
    __kmpc_target_cgroup_end(NULL, gtid);
  }
  {
    pthread_t threads[8];
    int t;
    for (t = 0; t < 8; ++t)
      pthread_create(&threads[t], NULL, foreign_thread, NULL);
    for (t = 0; t < 8; ++t)
      pthread_join(threads[t], NULL);
    if (foreign_errors) {
      fprintf(stderr, "error: %d wrong copies in foreign threads\n",
              foreign_errors);
      errors += foreign_errors;
    }
  }

  if (errors) {
    fprintf(stderr, "FAILED with %d errors\n", errors);
    return EXIT_FAILURE;
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}
