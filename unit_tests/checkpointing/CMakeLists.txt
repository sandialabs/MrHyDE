# Unit tests for trajectory checkpointing: the Revolve and two-level schedules, the trajectory file, the chooser,
# the memory query and the stores' slot pool. The memory and pool tests need MPI; only the pool test links Trilinos.

INCLUDE_DIRECTORIES ( ./
  ../../src/tools
)

ADD_EXECUTABLE(revolve
revolve.cpp)

# State the standard on the target rather than inheriting it from the parent
# build, so this test compiles the same way wherever it is dropped in.
SET_TARGET_PROPERTIES(revolve PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)

ADD_TEST(NAME checkpointing_revolve COMMAND revolve)

ADD_EXECUTABLE(trajectory
trajectory.cpp)

SET_TARGET_PROPERTIES(trajectory PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)

ADD_TEST(NAME checkpointing_trajectory COMMAND trajectory)

ADD_EXECUTABLE(two_level
two_level.cpp)

SET_TARGET_PROPERTIES(two_level PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)

ADD_TEST(NAME checkpointing_two_level COMMAND two_level)

ADD_EXECUTABLE(trajectory_file
trajectory_file.cpp)

SET_TARGET_PROPERTIES(trajectory_file PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)

ADD_TEST(NAME checkpointing_trajectory_file COMMAND trajectory_file ${CMAKE_CURRENT_BINARY_DIR})

ADD_EXECUTABLE(chooser
chooser.cpp)

SET_TARGET_PROPERTIES(chooser PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)

ADD_TEST(NAME checkpointing_chooser COMMAND chooser)

# memoryInfo.hpp includes mpi.h, which the Trilinos compiler set at the top level provides
ADD_EXECUTABLE(memory_parse
memory_parse.cpp)

SET_TARGET_PROPERTIES(memory_parse PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)

ADD_TEST(NAME checkpointing_memory_parse COMMAND memory_parse ${CMAKE_CURRENT_BINARY_DIR}/memory_parse_root)

ADD_EXECUTABLE(memory_info
memory_info.cpp)

SET_TARGET_PROPERTIES(memory_info PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)

# the test expects every rank on one node
IF (Trilinos_MPI_EXEC)
  SET(CHECKPOINTING_MPIEXEC ${Trilinos_MPI_EXEC})
ELSE()
  FIND_PROGRAM(CHECKPOINTING_MPIEXEC NAMES mpiexec mpirun)
ENDIF()
ADD_TEST(NAME checkpointing_memory_info_np1 COMMAND ${CHECKPOINTING_MPIEXEC} -n 1 $<TARGET_FILE:memory_info>)
ADD_TEST(NAME checkpointing_memory_info_np2 COMMAND ${CHECKPOINTING_MPIEXEC} -n 2 $<TARGET_FILE:memory_info>)

ADD_EXECUTABLE(slot_pool
slot_pool.cpp)

TARGET_INCLUDE_DIRECTORIES(slot_pool PRIVATE ../../src ../../src/managers/solver
  ${Trilinos_INCLUDE_DIRS} ${Trilinos_TPL_INCLUDE_DIRS})
TARGET_LINK_LIBRARIES(slot_pool ${Trilinos_LIBRARIES} ${Trilinos_TPL_LIBRARIES})

# the Trilinos headers need C++20
SET_TARGET_PROPERTIES(slot_pool PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON)

ADD_TEST(NAME checkpointing_slot_pool COMMAND ${CHECKPOINTING_MPIEXEC} -n 2 $<TARGET_FILE:slot_pool>)
