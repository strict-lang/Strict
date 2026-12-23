# iOS compiler and MacMini handoff

`strict build <file> ios` builds an arm64 static archive for iOS 15.0 devices, `strict build <file> ios simulator` one for the Simulator of the host (x86_64 on Intel Macs, arm64 on Apple Silicon). Generated compute loops keep their CPU fallback. The exported C entry point is `int strict_main(int argc, char **argv)`.

Release output is `Release/iOS/<Name>.ios.a`, `Release/iOS/<Name>.simulator.a` and `Release/iOS/Content`. Add the archive and content to an Xcode app target. This is an input to an app build, not a signed app or IPA. Plain Strict programs can produce their device archive on Windows using LLVM without an Apple SDK.

Native packages require macOS, full Xcode and a working `xcrun --sdk iphoneos --show-sdk-path` (`iphonesimulator` for the Simulator). Their `native/iOS.flags` supply include paths, definitions and extra C/Objective-C sources (`-Wl,` options are for the app's link). Host LLVM compiles Strict IR, Xcode Clang compiles native sources against the SDK, and `llvm-ar` creates the archive. Missing tools or SDKs fail the build. The x86_64 Simulator is compiled for `x86-64-v2` (without SSE4.1 `llvm.roundeven` becomes a libm call the iOS SDK does not have).

The runtime shares Darwin facilities with macOS (`NativeRuntimeDarwin`, the 64 bit inode `NativeRuntimeDirectories`) and the register spilling of its architecture (`NativeRuntimeArm64`, `NativeRuntimeX64`). iOS identifies itself separately, uses the app's `TMPDIR` for temporary files, reports temporary-file creation failures, disables desktop GPU loading and reserves a provisional 1 GiB virtual heap. Device memory limits, pointer tagging and collector behavior still require real-device checks.

## DeltaEngine games

`Frameworks/native/IOSWindow.m` is the UIKit host linked from the archive: it owns `main`, changes into the app bundle (Content is read from there), creates an OpenGL ES 3 context on a `CAEAGLLayer` view (Retina, rotation reallocates the framebuffer) and calls `strict_main` on the main thread. `Window_Frame` presents and runs the main run loop until the next `CADisplayLink` refresh, so touches (`IOS_OnTouch`, in pixels) and lifecycle events arrive between frames and a game in the background waits there without touching OpenGL. miniaudio's iOS backend is Objective-C, so `IOSWindow.m` includes `Audio.c`. `Platform/ApplePackage.strict` in DeltaEngine makes the Xcode project and the app for any game (see its Development.md). By hand the Xcode app target needs no sources: the archive, `Content` as a folder reference, an Info.plist (landscape, `UILaunchScreen`, `UIApplicationSceneManifest`) and the frameworks of `Frameworks/native/iOS.flags`.

## Verified on the MacMini (Intel, macOS 15.8, Xcode 26.3, 2026-10-26)

Sum linked for arm64 with the iPhoneOS 26.2 SDK and printed 35 in the iOS 17 simulator.
SoulCraft linked for arm64. Its ad-hoc signed simulator app rendered the menu, hero, fonts and textures on iPhone 15.
Audio opened. Background and resume kept rendering.
Touch input and rotation work in the Simulator, physical devices remain unverified. The MacMini lacks a signing identity.
The signed bundle is read-only. Games save into Library/Application Support (`WindowPlacement.DataFolder`). `IOSWindow.m` also works in that folder, for games with relative save paths, and links `Content` there to the bundle. Starfall Defense saved there and read it back after a restart in the iPhone Simulator (iOS 26.3, 2026-12-23).
`IOSWindow.m` uses the `UIScene` lifecycle: the Info.plist of the app needs `UIApplicationSceneManifest` with `UIApplicationSupportsMultipleScenes` false. A game behind the home or lock screen waits silently in `Window_Frame`.
When `simctl install` hangs even with an empty app, stop the `CoreSimulatorService` process, start the device again and wait until the load is low. See [mobile milestones](../plan.md#mobile).

## Legacy references

- `DeltaEngine.Frameworks.IOS` in the old C# DeltaEngine checkout: `RootViewController.cs` owns the GLK view, frame callback and Retina scaling; `IOSWindow.cs`, `Input/IOSTouch.cs`, `Multimedia/*`, `Authentication/*` and `Achievements/*` show the previous bindings. Its current project targets plain `net10.0`; this is reference code, not a verified working iOS build.
- `//AiServer/code/MacOSCodeFolderSafe2018/code/SoulCraft3IOS/SoulCraft/Info.plist`: `de.mobilebits.soulcraft3`, version 1.0, minimum iOS 8.0. This identifies an old SoulCraft 3 project, not necessarily the released SoulCraft app.
- `//AiServer/code/MacOSCodeFolderSafe2018/code/SoulCraft1` and `code/HeroesOfSoulCraftIOS`: older engine/game sources. The backup also contains old IPA files and provisioning material; treat these as historical references, not current signing assets.

Apple documents static libraries and separate platform variants in [Creating a multiplatform binary framework bundle](https://developer.apple.com/documentation/xcode/creating-a-multi-platform-binary-framework-bundle).
