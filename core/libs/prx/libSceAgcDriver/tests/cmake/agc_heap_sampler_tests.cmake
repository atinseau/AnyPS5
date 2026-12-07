if(BUILD_TESTING AND WIN32)
    add_test_executable(agc_heap_sampler_tests tests/HeapSampler.cpp Execution/src/HeapSampler.cpp)
    target_include_directories(agc_heap_sampler_tests PRIVATE ${LIBS_INCLUDE_DIR})
    target_link_libraries(agc_heap_sampler_tests PRIVATE libc)
    configure_windows_unwind(agc_heap_sampler_tests)
    add_test(NAME agc_heap_sampler COMMAND agc_heap_sampler_tests sampled)
    set_tests_properties(agc_heap_sampler PROPERTIES TIMEOUT 60 ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>;APS5_HEAP_SAMPLE_KIB=unset:")
    add_test(NAME agc_heap_sampler_environment COMMAND agc_heap_sampler_tests environment)
    set_tests_properties(agc_heap_sampler_environment PROPERTIES TIMEOUT 60 ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>;APS5_HEAP_SAMPLE_KIB=set:96")
endif()
