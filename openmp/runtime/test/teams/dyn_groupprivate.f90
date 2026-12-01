! RUN: %flang %flags %openmp_flags -fopenmp-version=61 %s -o %t.exe
! RUN: %t.exe | FileCheck %s
! RUN: env KMP_HOT_TEAMS_MODE=1 KMP_HOT_TEAMS_MAX_LEVEL=2 %t.exe | FileCheck %s

! dyn_groupprivate on the host: one block per contention group created by a
! teams or target construct with the clause.

module helpers
  use omp_lib
  use, intrinsic :: iso_c_binding
  implicit none
contains
  ! Not lexically nested in the regions that call it.
  logical function block_ok(expected_size)
    integer(c_size_t), intent(in) :: expected_size
    type(c_ptr) :: p, p16
    block_ok = .true.
    p = omp_get_dyn_gprivate_ptr()
    p16 = omp_get_dyn_gprivate_ptr(16_c_size_t)
    if (.not. c_associated(p)) block_ok = .false.
    if (.not. c_associated(omp_get_dyn_gprivate_nofb_ptr())) block_ok = .false.
    if (omp_get_dyn_gprivate_size() /= expected_size) block_ok = .false.
    if (omp_get_dyn_gprivate_memspace() /= omp_cgroup_mem_space) block_ok = .false.
    if (c_associated(p16, p)) block_ok = .false.
    if (c_associated(omp_get_dyn_gprivate_ptr(0_c_size_t, omp_access_pteam))) &
      block_ok = .false.
  end function block_ok

  logical function no_block()
    no_block = .not. c_associated(omp_get_dyn_gprivate_ptr()) .and. &
               omp_get_dyn_gprivate_size() == 0_c_size_t .and. &
               omp_get_dyn_gprivate_memspace() == omp_null_mem_space
  end function no_block
end module helpers

program dyn_groupprivate_host
  use helpers
  implicit none
  integer, parameter :: nbytes = 1024
  integer :: nbad, team, rep, i
  integer(c_int), pointer :: blk(:)
  type(c_ptr) :: p

  nbad = 0
  if (omp_get_gprivate_limit(omp_initial_device) == 0_c_size_t) nbad = nbad + 1
  if (.not. no_block()) nbad = nbad + 1

  do rep = 1, 2
    !$omp teams num_teams(4) dyn_groupprivate(nbytes) private(team, p, blk, i) &
    !$omp&      reduction(+:nbad)
      team = omp_get_team_num()
      if (.not. block_ok(int(nbytes, c_size_t))) nbad = nbad + 1
      p = omp_get_dyn_gprivate_ptr()
      call c_f_pointer(p, blk, [nbytes / 4])
      blk = team
      !$omp parallel num_threads(3) reduction(+:nbad)
        if (.not. c_associated(omp_get_dyn_gprivate_ptr(), p)) nbad = nbad + 1
      !$omp end parallel
      do i = 1, 10000000
        if (blk(mod(i, nbytes / 4) + 1) /= team) then
          nbad = nbad + 1
          exit
        end if
      end do
    !$omp end teams
    if (.not. no_block()) nbad = nbad + 1

    !$omp teams num_teams(2) reduction(+:nbad)
      if (.not. no_block()) nbad = nbad + 1
    !$omp end teams

    !$omp target dyn_groupprivate(fallback(abort): nbytes) map(tofrom: nbad)
      if (.not. block_ok(int(nbytes, c_size_t))) nbad = nbad + 1
      !$omp parallel num_threads(2) reduction(+:nbad)
        if (.not. block_ok(int(nbytes, c_size_t))) nbad = nbad + 1
      !$omp end parallel
    !$omp end target
    if (.not. no_block()) nbad = nbad + 1

    ! The teams' blocks are independent of the target region's.
    !$omp target map(tofrom: nbad)
      !$omp teams num_teams(2) dyn_groupprivate(2 * nbytes) reduction(+:nbad)
        if (.not. block_ok(int(2 * nbytes, c_size_t))) nbad = nbad + 1
      !$omp end teams
    !$omp end target

    !$omp target teams num_teams(2) dyn_groupprivate(nbytes) reduction(+:nbad)
      if (.not. block_ok(int(nbytes, c_size_t))) nbad = nbad + 1
    !$omp end target teams

    !$omp teams num_teams(2) dyn_groupprivate(fallback(null): 0) reduction(+:nbad)
      if (.not. no_block()) nbad = nbad + 1
    !$omp end teams
  end do

  if (nbad == 0) then
    print '(A)', 'PASS'
  else
    print '(A,I0)', 'FAIL nbad=', nbad
  end if
  ! CHECK: PASS
end program dyn_groupprivate_host
