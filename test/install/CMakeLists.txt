# A project that uses an installed FFCL and nothing else: InstallTest configures it with the install prefix in
# CMAKE_PREFIX_PATH.
cmake_minimum_required(VERSION 3.14)

project(ffcl_install_consumer CXX)

find_package(ffcl REQUIRED)

add_executable(ffcl_install_consumer main.cpp)
target_link_libraries(ffcl_install_consumer PRIVATE ffcl::ffcl)
