find_package(PkgConfig QUIET)
if (PkgConfig_FOUND)
    pkg_check_modules(GLACIAL_GRPC QUIET IMPORTED_TARGET grpc++ protobuf)
endif()
find_program(GLACIAL_PROTOC protoc)
find_program(GLACIAL_GRPC_CPP_PLUGIN grpc_cpp_plugin)

if (NOT GLACIAL_GRPC_FOUND OR NOT GLACIAL_PROTOC OR NOT GLACIAL_GRPC_CPP_PLUGIN)
    message(STATUS "glacial-worker: gRPC C++ or protoc not found, not building it")
    return()
endif()

set(TARGET glacial-worker)
set(PROTO ${CMAKE_CURRENT_SOURCE_DIR}/compute.proto)
set(GEN ${CMAKE_CURRENT_BINARY_DIR})
set(GEN_SRCS ${GEN}/compute.pb.cc ${GEN}/compute.grpc.pb.cc)

add_custom_command(
    OUTPUT ${GEN_SRCS} ${GEN}/compute.pb.h ${GEN}/compute.grpc.pb.h
    COMMAND ${GLACIAL_PROTOC} --proto_path=${CMAKE_CURRENT_SOURCE_DIR} --cpp_out=${GEN} --grpc_out=${GEN} --plugin=protoc-gen-grpc=${GLACIAL_GRPC_CPP_PLUGIN} ${PROTO}
    DEPENDS ${PROTO})

add_executable(${TARGET} glacial-worker.cpp ${GEN_SRCS})
target_include_directories(${TARGET} PRIVATE ${GEN})
target_link_libraries(${TARGET} PRIVATE llama ggml PkgConfig::GLACIAL_GRPC ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
install(TARGETS ${TARGET} RUNTIME)
