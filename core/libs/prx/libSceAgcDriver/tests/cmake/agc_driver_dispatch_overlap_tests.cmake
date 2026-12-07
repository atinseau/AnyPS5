if(BUILD_TESTING)
    add_test(NAME agc_driver_dispatch_overlap_off COMMAND agc_driver_dispatch_overlap_tests --off)
    set_tests_properties(agc_driver_dispatch_overlap_off PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_NO_DISPATCH_OVERLAP=1" SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_dispatch_overlap_off PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
    add_test(NAME agc_driver_dispatch_overlap_host_at_submit COMMAND agc_driver_dispatch_overlap_tests --host-at-submit)
    set_tests_properties(agc_driver_dispatch_overlap_host_at_submit PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_DISPATCH_HOST_READ_AT_SUBMIT=1" SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_dispatch_overlap_off_host_at_submit COMMAND agc_driver_dispatch_overlap_tests --off --host-at-submit)
    set_tests_properties(agc_driver_dispatch_overlap_off_host_at_submit PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_NO_DISPATCH_OVERLAP=1;APS5_DISPATCH_HOST_READ_AT_SUBMIT=1" SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_dispatch_overlap_host_at_submit agc_driver_dispatch_overlap_off_host_at_submit PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
