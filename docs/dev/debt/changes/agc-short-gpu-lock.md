# libSceAgcDriver

## add Opt-in draw paths

- [Split buffer commit](../../../core/libs/prx/libSceAgcDriver/Graphics/src/ShaderResources.cpp) (`APS5_SPLIT_BUFFER_COMMIT`, `APS5_SHORT_GPU_LOCK`) - opt-in. Only the stage A of an address-based compute build leaves the GPU mutex, and only while the cached address space stays current: a registry generation or imports epoch change, a due import growth, an owed heap import or a heap mirror retry between stage A and the commit sends the build back under the mutex, and so does every build until a locked build has cached the space again after a registry change. Guest memory copies, mirror refreshes, stage B's image lookups, a cached object's `Revalidate` and the record stay under the mutex. It closes when a run of PPSA38500 with `APS5_VERIFY_SPLIT_BUFFER_COMMIT` shows no difference and the `[split-buffer]` and `[lock-held]` lines decide whether it becomes the default.
