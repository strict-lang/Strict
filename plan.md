# Plan

## Background compilation

- Trial one frequently used, unchanged method such as NavigationMap.Grass or Checking.Find. Compile it in the background. Reuse the Library.Call symbol cache. Show that the compiled method runs. The first HotMethods trial never used it.
- Run edited or unready methods on the VM immediately. Preserve behavior and diagnostics. See [parity and failure tests](Development.md#proposed-native-fast-path).
- Compare ten paired VmCompare runs on DeltaEngine, Ben and Solver against [the baseline](benchmarks.md#vm-and-native-baseline). Stop below 10% gain on DeltaEngine or above 50% of savings lost to marshaling.

## Mobile

- Test SoulCraft touch, drag, audio, rotation, background and resume in the simulator. Write saves in Documents. Read Content from the signed bundle.
- With a current signing identity on the MacMini, test a physical arm64 device. Verify startup, temporary files, stack bounds, memory pressure, collection and source-linked errors. Calibrate the 1 GiB reservation.
- Confirm the released app identity and signing in App Store Connect. Never infer them from the SoulCraft 3 prototype. Restore save compatibility and platform services. Configure icons, launch, entitlements and provisioning in Xcode.
- Combine simulator and device archives with `xcodebuild -create-xcframework`. Archive and validate before an approved TestFlight deployment. Never copy credentials or profiles into this repository. See [iOS](Compiler/IOS.md).
