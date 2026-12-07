# BuildTestU01: fetch TestU01 source and build the necessary libraries.
# The source archive is downloaded from GitHub (umontreal-simul/TestU01-2009, master as of 2026/12/07: commit 57e98bf of
# 2026/04/11).
#
# Libraries probdist and mylib of TestU01 are built from its source by its own configure and make, with the C compiler
# and flags of CMake. Defines the target testu01_external, which builds it into ${CMAKE_CURRENT_BINARY_DIR}/testu01, and
# the imported targets TestU01::probdist (with the include directory) and TestU01::mylib of its static libraries
# (position independent, for a shared testu01_gpu too).

include(ExternalProject)

set(TESTU01_GPU_TESTU01_URL
  "https://github.com/umontreal-simul/TestU01-2009/archive/57e98bf33880daedc930739c81e39b89a8d24dba.tar.gz"
  CACHE STRING "the source archive of TestU01, built when TESTU01_GPU_BUILD_TESTU01 is ON"
)
set(TESTU01_GPU_TESTU01_SHA256
  "8765c359c7cde77731c12d037221a31a29cf4f9e59a9414976cffa2022a91687"
  CACHE STRING "SHA-256 checksum of the source archive"
)

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
  # the timestamps of the archive (the default before CMake 3.24), so that make doesn't run autotools again
  list(APPEND testu01_options DOWNLOAD_EXTRACT_TIMESTAMP ON)
endif()

find_program(TESTU01_GPU_MAKE NAMES gmake make REQUIRED)
mark_as_advanced(TESTU01_GPU_MAKE)

set(testu01_prefix ${CMAKE_CURRENT_BINARY_DIR}/testu01)

string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type)
string(STRIP "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_${build_type}}" testu01_cflags)

set(make ${TESTU01_GPU_MAKE})
ExternalProject_Add(testu01_external
  URL ${TESTU01_GPU_TESTU01_URL}
  URL_HASH SHA256=${TESTU01_GPU_TESTU01_SHA256}
  ${testu01_options}
  PREFIX ${testu01_prefix}/work
  INSTALL_DIR ${testu01_prefix}
  BUILD_IN_SOURCE ON  # (its Makefiles run tcode from the source directory)
  # install-sh is not executable in the archive, and configure takes it for mkdir -p if it doesn't know the mkdir of
  # the system (e.g. that of uutils coreutils)
  PATCH_COMMAND chmod +x <SOURCE_DIR>/install-sh
  CONFIGURE_COMMAND <SOURCE_DIR>/configure --prefix=<INSTALL_DIR> --disable-shared --with-pic
                    "CC=${CMAKE_C_COMPILER}" "CFLAGS=${testu01_cflags}"
  BUILD_COMMAND ${make} tcode
        COMMAND ${make} -C include
        COMMAND ${make} -C mylib
        COMMAND ${make} -C probdist
  INSTALL_COMMAND ${make} -C include install
          COMMAND ${make} -C mylib install
          COMMAND ${make} -C probdist install
  BUILD_BYPRODUCTS <INSTALL_DIR>/lib/libprobdist.a <INSTALL_DIR>/lib/libmylib.a
  LOG_CONFIGURE ON
  LOG_BUILD ON
  LOG_INSTALL ON
  LOG_OUTPUT_ON_FAILURE ON
)

# an include directory of a target must exist when it is defined
file(MAKE_DIRECTORY ${testu01_prefix}/include)

add_library(TestU01::mylib STATIC IMPORTED)
set_target_properties(TestU01::mylib PROPERTIES
  IMPORTED_LOCATION ${testu01_prefix}/lib/libmylib.a
  INTERFACE_INCLUDE_DIRECTORIES ${testu01_prefix}/include
)
add_dependencies(TestU01::mylib testu01_external)

add_library(TestU01::probdist STATIC IMPORTED)
set_target_properties(TestU01::probdist PROPERTIES
  IMPORTED_LOCATION ${testu01_prefix}/lib/libprobdist.a
  INTERFACE_INCLUDE_DIRECTORIES ${testu01_prefix}/include
  INTERFACE_LINK_LIBRARIES "TestU01::mylib;m"
)
add_dependencies(TestU01::probdist testu01_external)
