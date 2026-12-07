# libSceAgcDriver

## add Opt-in draw paths

- [Upload cache checks once per collect epoch](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (`APS5_EPOCH_UPLOAD_CHECKS`) - opt-in. A CPU store into a cached read-only upload of a write-watched range, made after the first write-watch collect of a collect epoch without an ordering point of its own, and a host write that does not end through `GuestArenaEndHostWrite`, are seen one epoch later, as the write-watch memo already does. A driver store, a mapping or registration change, a recorded GPU write or a finished host write still makes the next build collect. It closes when a run of PPSA38500 with `APS5_VERIFY_EPOCH_UPLOAD_CHECKS` shows no unexplained refusal and decides whether it becomes the default.
