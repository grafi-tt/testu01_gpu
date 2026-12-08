# FindTestU01: the headers and the libraries probdist and mylib of TestU01 (TestU01_ROOT: its installation
# prefix), and with the component testu01 (find_package(TestU01 COMPONENTS testu01)) its library testu01 too (the
# batteries). Defines TestU01_FOUND, TestU01_INCLUDE_DIR and the imported targets TestU01::probdist (with the include
# directory), TestU01::mylib, and TestU01::testu01 if that is found. Besides the layout of TestU01 itself, that of the
# packages of Debian and Ubuntu (libtestu01-0-dev) is found: the headers in include/testu01, the libraries
# testu01probdist and testu01mylib.
find_path(TestU01_INCLUDE_DIR NAMES gofs.h fdist.h unif01.h PATH_SUFFIXES testu01)
find_library(TestU01_probdist_LIBRARY NAMES probdist testu01probdist)
find_library(TestU01_mylib_LIBRARY NAMES mylib testu01mylib)
find_library(TestU01_testu01_LIBRARY NAMES testu01)
if(TestU01_testu01_LIBRARY)
  set(TestU01_testu01_FOUND TRUE)
else()
  set(TestU01_testu01_FOUND FALSE)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(TestU01 REQUIRED_VARS TestU01_probdist_LIBRARY TestU01_mylib_LIBRARY
                                                        TestU01_INCLUDE_DIR
                                          HANDLE_COMPONENTS)
mark_as_advanced(TestU01_INCLUDE_DIR TestU01_probdist_LIBRARY TestU01_mylib_LIBRARY TestU01_testu01_LIBRARY)

if(TestU01_FOUND)
  if(NOT TARGET TestU01::mylib)
    add_library(TestU01::mylib UNKNOWN IMPORTED)
    set_target_properties(TestU01::mylib PROPERTIES IMPORTED_LOCATION ${TestU01_mylib_LIBRARY}
                                                    INTERFACE_INCLUDE_DIRECTORIES ${TestU01_INCLUDE_DIR})
  endif()
  if(NOT TARGET TestU01::probdist)
    add_library(TestU01::probdist UNKNOWN IMPORTED)
    set_target_properties(TestU01::probdist PROPERTIES IMPORTED_LOCATION ${TestU01_probdist_LIBRARY}
                                                       INTERFACE_INCLUDE_DIRECTORIES ${TestU01_INCLUDE_DIR}
                                                       INTERFACE_LINK_LIBRARIES "TestU01::mylib;m")
  endif()
  if(TestU01_testu01_FOUND AND NOT TARGET TestU01::testu01)
    add_library(TestU01::testu01 UNKNOWN IMPORTED)
    set_target_properties(TestU01::testu01 PROPERTIES IMPORTED_LOCATION ${TestU01_testu01_LIBRARY}
                                                      INTERFACE_INCLUDE_DIRECTORIES ${TestU01_INCLUDE_DIR}
                                                      INTERFACE_LINK_LIBRARIES "TestU01::probdist;TestU01::mylib;m")
  endif()
endif()
