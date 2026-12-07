if(BUILD_TESTING)
    add_test_executable(agc_draw_cache_backoff_tests tests/DrawCacheBackoff.cpp)
    target_include_directories(agc_draw_cache_backoff_tests PRIVATE
            ${LIBS_INCLUDE_DIR}
            $<TARGET_PROPERTY:shader_recompiler_agc_driver,INTERFACE_INCLUDE_DIRECTORIES>
            ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
    target_link_libraries(agc_draw_cache_backoff_tests PRIVATE libSceAgcDriver libc)
    set_target_properties(agc_draw_cache_backoff_tests PROPERTIES CXX_EXTENSIONS OFF)
    configure_windows_unwind(agc_draw_cache_backoff_tests)
    add_test(NAME agc_draw_cache_backoff COMMAND agc_draw_cache_backoff_tests)
    set_tests_properties(agc_draw_cache_backoff PROPERTIES TIMEOUT 30 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_draw_cache_backoff PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
