# libSceAgcDriver

## add Opt-in draw paths

- [Epoch uploads](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (`APS5_EPOCH_UPLOADS`) - opt-in. A CPU store made after a collect epoch's ordering point without an ordering point of its own, and a host write that does not end through `GuestArenaEndHostWrite`, are seen one epoch later in a range that has no host import and no working write watch, as the write-watch memo already does for watched memory. The builds of one epoch share the CPU copy of such a range, and a recorded GPU write, a finished host write, a driver store, a mapping change or a new epoch copies it again. `APS5_EPOCH_UPLOADS_FIRST` takes the held copies before the import search. Import refusals are only counted (`[import-failures]`). It closes when a run of PPSA38500 with `APS5_VERIFY_EPOCH_UPLOADS` shows no unexplained mismatch and decides whether it becomes the default, or when the refused ranges are imported and the copies disappear.
