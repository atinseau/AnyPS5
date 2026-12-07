# libSceAgcDriver

## add Functional

- [Block refresh of cached guest buffer uploads](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (libSceAgcDriver) - off unless `APS5_UPLOAD_COPY_BLOCK_KIB` is set. A sparse upload is still copied whole, and an entry keeps one spare buffer, so while recorded work holds both the cached buffer and its spare the upload is copied whole again. A buffer counts as free when the cache holds its only reference, which relies on every recorded use keeping the buffer until its batch completes. The block size and the expected gain come from the counters of one title (PPSA38500 on an RTX 4090 under Windows), not from a measurement of the change.
