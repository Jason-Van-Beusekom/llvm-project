! RUN: %flang %flags %openmp_flags -fopenmp-version=60 %s -o %t.exe
! RUN: %t.exe | FileCheck %s
! Hot team workers must see the copy of each new team.
! RUN: env KMP_HOT_TEAMS_MODE=1 KMP_HOT_TEAMS_MAX_LEVEL=2 %t.exe | FileCheck %s

! groupprivate on the host: one copy per contention group (program, each team,
! each host target region), seen by all its threads, tasks and procedures.

module gp_vars
  implicit none
  integer :: gp_scalar
  real :: gp_array(4)
  integer :: cb_a, cb_b
  common /gp_blk/ cb_a, cb_b
  !$omp groupprivate(gp_scalar, gp_array)
  !$omp groupprivate(/gp_blk/)
  integer :: gp_host_only
  !$omp groupprivate(gp_host_only) device_type(host)
  type alloc_comp
    integer, allocatable :: v(:)
  end type alloc_comp
  ! New copies start from the initial value: unallocated.
  integer, allocatable :: gp_alloc(:)
  character(len=:), allocatable :: gp_str
  type(alloc_comp) :: gp_comp
  !$omp groupprivate(gp_alloc, gp_str, gp_comp)
contains
  ! Not lexically nested in the regions that call it.
  subroutine bump(by)
    integer, intent(in) :: by
    gp_scalar = gp_scalar + by
    gp_array = gp_array + real(by)
    cb_a = cb_a + by
    cb_b = cb_b - by
    gp_host_only = gp_host_only + by
  end subroutine bump

  ! Does the lookup in the calling task.
  integer function read_scalar()
    read_scalar = gp_scalar
  end function read_scalar

  function team_copy_ok(team, nthreads) result(ok)
    integer, intent(in) :: team, nthreads
    logical :: ok
    ok = gp_scalar == team * 100 + nthreads + 1 .and. &
         all(gp_array == real(team) + 1.0) .and. &
         cb_a == team + 1 .and. cb_b == -team - 1 .and. &
         gp_host_only == team * 10 + 1
  end function team_copy_ok
end module gp_vars

program groupprivate_host
  use gp_vars
  use omp_lib
  implicit none
  integer, parameter :: num_teams = 4
  integer, parameter :: num_repeats = 3
  integer, save :: prog_var
  !$omp groupprivate(prog_var)
  integer :: nbad, rep, team, nthreads
  integer(8) :: spin, i

  nbad = 0
  gp_scalar = 12345
  gp_array = -1.0
  cb_a = 7
  cb_b = 8
  gp_host_only = 9
  prog_var = 42

  !$omp parallel num_threads(3) reduction(+:nbad)
    if (gp_scalar /= 12345 .or. prog_var /= 42 .or. cb_a /= 7) nbad = nbad + 1
  !$omp end parallel

  do rep = 1, num_repeats
    !$omp teams num_teams(num_teams) private(team, nthreads, spin, i) &
    !$omp&      reduction(+:nbad)
      team = omp_get_team_num()
      if (omp_get_num_teams() > num_teams) nbad = nbad + 1

      ! Each copy is uninitialized; write before reading.
      gp_scalar = team * 100
      gp_array = real(team)
      cb_a = team
      cb_b = -team
      gp_host_only = team * 10
      prog_var = team + 1000

      ! Give other teams time to overwrite a shared copy.
      spin = 0
      do i = 1, 500000
        spin = spin + mod(i, 7_8)
      end do
      if (spin < 0) nbad = nbad + 1

      ! Other threads may already have incremented it.
      nthreads = 0
      !$omp parallel num_threads(4) reduction(+:nbad) shared(nthreads)
        if (gp_scalar < team * 100 .or. gp_scalar > team * 100 + 4 .or. &
            prog_var /= team + 1000) nbad = nbad + 1
        !$omp atomic
        gp_scalar = gp_scalar + 1
        !$omp single
          nthreads = omp_get_num_threads()
        !$omp end single
      !$omp end parallel

      call bump(1)
      if (.not. team_copy_ok(team, nthreads)) nbad = nbad + 1
      if (prog_var /= team + 1000) nbad = nbad + 1
    !$omp end teams

    if (gp_scalar /= 12345 .or. any(gp_array /= -1.0) .or. cb_a /= 7 .or. &
        cb_b /= 8 .or. gp_host_only /= 9 .or. prog_var /= 42) nbad = nbad + 1
  end do

  !$omp target map(tofrom: nbad)
    gp_scalar = 4242
    gp_array = 5.0
    cb_a = 1
    prog_var = 2
    call bump(1)
    !$omp parallel num_threads(2) reduction(+:nbad)
      if (gp_scalar /= 4243 .or. cb_a /= 2 .or. prog_var /= 2 .or. &
          any(gp_array /= 6.0)) nbad = nbad + 1
    !$omp end parallel
  !$omp end target
  if (gp_scalar /= 12345 .or. cb_a /= 7 .or. prog_var /= 42 .or. &
      any(gp_array /= -1.0)) nbad = nbad + 1

  ! Tasks of a host target region run on other threads, and its thread runs
  ! outer tasks; each must keep its own copy.
  !$omp parallel num_threads(4)
  !$omp single
    do i = 1, 500
      !$omp task untied shared(nbad)
        if (read_scalar() /= 12345) then
          !$omp atomic
          nbad = nbad + 1
        end if
      !$omp end task
    end do
    !$omp target map(tofrom: nbad)
      gp_scalar = 777
      do i = 1, 64
        !$omp task shared(nbad)
          if (read_scalar() /= 777) then
            !$omp atomic
            nbad = nbad + 1
          end if
        !$omp end task
      end do
      do i = 1, 100
        !$omp taskyield
      end do
      !$omp taskwait
      if (gp_scalar /= 777) nbad = nbad + 1
    !$omp end target
    !$omp taskwait
  !$omp end single
  !$omp end parallel
  if (gp_scalar /= 12345) nbad = nbad + 1

  ! Assignments reallocate the copies; the original's allocation is unaffected.
  gp_alloc = [1, 2, 3]
  gp_str = 'program'
  gp_comp%v = [4]
  !$omp teams num_teams(num_teams) reduction(+:nbad)
    if (allocated(gp_alloc) .or. allocated(gp_str) .or. &
        allocated(gp_comp%v)) nbad = nbad + 1
    gp_alloc = [omp_get_team_num(), 0]
    gp_str = 'team'
    gp_comp%v = [omp_get_team_num()]
    if (size(gp_alloc) /= 2 .or. gp_alloc(1) /= omp_get_team_num() .or. &
        gp_str /= 'team' .or. gp_comp%v(1) /= omp_get_team_num()) &
      nbad = nbad + 1
    deallocate(gp_alloc, gp_str, gp_comp%v)
  !$omp end teams
  if (size(gp_alloc) /= 3 .or. gp_str /= 'program' .or. &
      gp_comp%v(1) /= 4) nbad = nbad + 1

  ! A private copy from a data-sharing clause hides the group's copy, which
  ! procedures called from the region still see (new copies start at zero).
  !$omp teams num_teams(num_teams) firstprivate(gp_scalar) private(gp_array) &
  !$omp& reduction(+:nbad)
    if (gp_scalar /= 12345) nbad = nbad + 1
    call bump(omp_get_team_num() + 1)
    if (gp_scalar /= 12345) nbad = nbad + 1
    gp_array = 1.0
    if (read_scalar() /= omp_get_team_num() + 1) nbad = nbad + 1
  !$omp end teams
  !$omp target private(gp_scalar) map(tofrom: nbad)
    gp_scalar = 1
    call bump(5)
    if (gp_scalar /= 1 .or. read_scalar() /= 5) nbad = nbad + 1
  !$omp end target
  if (gp_scalar /= 12345 .or. any(gp_array /= -1.0)) nbad = nbad + 1

  if (nbad == 0) then
    print '(A)', 'PASS'
  else
    print '(A,I0)', 'FAIL nbad=', nbad
  end if
  ! CHECK: PASS
end program groupprivate_host
