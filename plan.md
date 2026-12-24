# Plan

## Background compilation

- Trial one frequently used, unchanged method such as NavigationMap.Grass or Checking.Find. Compile it in the background. Reuse the Library.Call symbol cache. Show that the compiled method runs. The first HotMethods trial never used it.
- Run edited or unready methods on the VM immediately. Preserve behavior and diagnostics. See [parity and failure tests](Development.md#proposed-native-fast-path).
- Compare ten paired VmCompare runs on DeltaEngine, Ben and Solver against [the baseline](benchmarks.md#vm-and-native-baseline). Stop below 10% gain on DeltaEngine or above 50% of savings lost to marshaling.

## Next seed

- When Compiler/Bootstrap.mlir is made again: remove strict_process_lowered from the four platform runtimes, it stands beside strict_process_lower only because the old seed still calls it.

## Mobile

- Test SoulCraft touch, drag, audio, rotation, background and resume in the simulator. Write saves in Documents. Read Content from the signed bundle.
- With a current signing identity on the MacMini, test a physical arm64 device. Verify startup, temporary files, stack bounds, memory pressure, collection and source-linked errors. Calibrate the 1 GiB reservation.
- Confirm the released app identity and signing in App Store Connect. Never infer them from the SoulCraft 3 prototype. Restore save compatibility and platform services. Configure icons, launch, entitlements and provisioning in Xcode.
- Combine simulator and device archives with `xcodebuild -create-xcframework`. Archive and validate before an approved TestFlight deployment. Never copy credentials or profiles into this repository. See [iOS](Compiler/IOS.md).

## StrictComfy models

From 23 December 2026. Speeds are the makers' claims, nothing was tried. No release is planned; every download over 1 GB and every new model needs the owner's yes.

- First: Kromoss, a finetune of MOSS-Image-Base with the same architecture, text encoder and VAE (Apache 2.0, int8 5.4 GB). Our Moss code should run it unchanged. Compare five images with today's model.
- Largest possible gain: Spark sparse attention for H3 `fast` (Apache 2.0, in ComfyUI since 0.48.0), claimed 2.2 to 3.1 times faster at 1344x768 and 14 s. Try its grouping of similar tokens in our routed attention kernel, that choice cost us quality. No new model needed.
- Look again in January: SANA-Video 2.5, video with sound (16B, Apache 2.0). No ComfyUI files or figures for 24 GB cards yet.
- Owner's decision: the MiniMax H3 licence excludes the EU, the UK, South Korea and the USA, also for using the results there. MiniMax offers separate licences. Moss is Apache 2.0.
- ComfyUI is at 0.49.0, our comparisons used 0.45.0 or older. Measure again before quoting them.
