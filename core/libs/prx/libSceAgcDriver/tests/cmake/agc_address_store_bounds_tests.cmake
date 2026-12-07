add_test_executable(agc_address_store_bounds_tests EXCLUDE_FROM_ALL
        tests/AddressStoreBounds.cpp
        Graphics/src/AddressStoreBounds.cpp
)
target_include_directories(agc_address_store_bounds_tests PRIVATE ${LIBS_INCLUDE_DIR})
target_link_libraries(agc_address_store_bounds_tests PRIVATE shader_recompiler_agc_driver libc)
set_target_properties(agc_address_store_bounds_tests PROPERTIES CXX_EXTENSIONS OFF)
configure_windows_unwind(agc_address_store_bounds_tests)

if(BUILD_TESTING)
    set_target_properties(agc_address_store_bounds_tests PROPERTIES EXCLUDE_FROM_ALL OFF)
    add_test(NAME agc_address_store_bounds COMMAND agc_address_store_bounds_tests)
    set_tests_properties(agc_address_store_bounds PROPERTIES TIMEOUT 60)
    if(WIN32)
        set_tests_properties(agc_address_store_bounds PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
