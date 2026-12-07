# libSceAgcDriver

## add Functional

- [Skipped indirect dispatch prebuilds](../../../core/libs/prx/libSceAgcDriver/Execution/src/Driver/Dispatch/IndirectDispatch.cpp) (libSceAgcDriver) - an empty GPU indirect dispatch skipped while its pipeline is cold offers only the base compute pipeline to the background pool, at most 64 offers or 256 MiB of SPIR-V at a time and 4 variants per program address; the store-pages and workgroup-base specializations are still built at first use, and a counted dispatch that arrives while the offered build runs waits for it.
