/* The runtime files of the strict that is being built, inside its executable: an edited or missing file never reaches
   the programs other projects build with it. Line ends are \n however the files were checked out. */
#include <stdlib.h>
#include <string.h>
#include "strict.h"
#pragma clang diagnostic ignored "-Wc23-extensions"
#ifndef __has_embed
#error "strict itself needs clang 19 or gcc 15 (#embed), bootstrap.sh gets a clang of its own, other programs build with older ones"
#endif

static const unsigned char nativeRuntime_mlir[] = {
#embed "../../NativeRuntime.mlir"
};
static const unsigned char nativeRuntimeAmd_mlir[] = {
#embed "../../NativeRuntimeAmd.mlir"
};
static const unsigned char nativeRuntimeAndroid_mlir[] = {
#embed "../../NativeRuntimeAndroid.mlir"
};
static const unsigned char nativeRuntimeArm64_mlir[] = {
#embed "../../NativeRuntimeArm64.mlir"
};
static const unsigned char nativeRuntimeAttention_mlir[] = {
#embed "../../NativeRuntimeAttention.mlir"
};
static const unsigned char nativeRuntimeConvolution_mlir[] = {
#embed "../../NativeRuntimeConvolution.mlir"
};
static const unsigned char nativeRuntimeDarwin_mlir[] = {
#embed "../../NativeRuntimeDarwin.mlir"
};
static const unsigned char nativeRuntimeDevice_mlir[] = {
#embed "../../NativeRuntimeDevice.mlir"
};
static const unsigned char nativeRuntimeDirectories_mlir[] = {
#embed "../../NativeRuntimeDirectories.mlir"
};
static const unsigned char nativeRuntimeHadamard_mlir[] = {
#embed "../../NativeRuntimeHadamard.mlir"
};
static const unsigned char nativeRuntimeHeadRotated_mlir[] = {
#embed "../../NativeRuntimeHeadRotated.mlir"
};
static const unsigned char nativeRuntimeIOS_mlir[] = {
#embed "../../NativeRuntimeIOS.mlir"
};
static const unsigned char nativeRuntimeLinux_mlir[] = {
#embed "../../NativeRuntimeLinux.mlir"
};
static const unsigned char nativeRuntimeMacOS_mlir[] = {
#embed "../../NativeRuntimeMacOS.mlir"
};
static const unsigned char nativeRuntimeMacOSX64_mlir[] = {
#embed "../../NativeRuntimeMacOSX64.mlir"
};
static const unsigned char nativeRuntimeNvidia_mlir[] = {
#embed "../../NativeRuntimeNvidia.mlir"
};
static const unsigned char nativeRuntimePosix_mlir[] = {
#embed "../../NativeRuntimePosix.mlir"
};
static const unsigned char nativeRuntimeProducts_mlir[] = {
#embed "../../NativeRuntimeProducts.mlir"
};
static const unsigned char nativeRuntimeRopeRotated_mlir[] = {
#embed "../../NativeRuntimeRopeRotated.mlir"
};
static const unsigned char nativeRuntimeRowModulated_mlir[] = {
#embed "../../NativeRuntimeRowModulated.mlir"
};
static const unsigned char nativeRuntimeSylvester_mlir[] = {
#embed "../../NativeRuntimeSylvester.mlir"
};
static const unsigned char nativeRuntimeTokenModulated_mlir[] = {
#embed "../../NativeRuntimeTokenModulated.mlir"
};
static const unsigned char nativeRuntimeTokens_mlir[] = {
#embed "../../NativeRuntimeTokens.mlir"
};
static const unsigned char nativeRuntimeWeb_mlir[] = {
#embed "../../NativeRuntimeWeb.mlir"
};
static const unsigned char nativeRuntimeWindows_mlir[] = {
#embed "../../NativeRuntimeWindows.mlir"
};
static const unsigned char nativeRuntimeX64_mlir[] = {
#embed "../../NativeRuntimeX64.mlir"
};
static const unsigned char nativeRuntimeWgsl_js[] = {
#embed "../../NativeRuntimeWgsl.js"
};
static const unsigned char webRuntime_js[] = {
#embed "../../WebRuntime.js"
};
static const unsigned char webShell_html[] = {
#embed "../../WebShell.html"
};
static const unsigned char metalPrelude_metal[] = {
#embed "../../MetalPrelude.metal"
};
static const unsigned char tools_sh[] = {
#embed "../../Tools.sh"
};
static const unsigned char tools_cmd[] = {
#embed "../../Tools.cmd"
};

typedef struct { const char* name; const unsigned char* bytes; size_t count; } included_file;
#define INCLUDED(file, name) { name, file, sizeof file }
static const included_file included_files[] = {
	INCLUDED(nativeRuntime_mlir, "NativeRuntime.mlir"),
	INCLUDED(nativeRuntimeAmd_mlir, "NativeRuntimeAmd.mlir"),
	INCLUDED(nativeRuntimeAndroid_mlir, "NativeRuntimeAndroid.mlir"),
	INCLUDED(nativeRuntimeArm64_mlir, "NativeRuntimeArm64.mlir"),
	INCLUDED(nativeRuntimeAttention_mlir, "NativeRuntimeAttention.mlir"),
	INCLUDED(nativeRuntimeConvolution_mlir, "NativeRuntimeConvolution.mlir"),
	INCLUDED(nativeRuntimeDarwin_mlir, "NativeRuntimeDarwin.mlir"),
	INCLUDED(nativeRuntimeDevice_mlir, "NativeRuntimeDevice.mlir"),
	INCLUDED(nativeRuntimeDirectories_mlir, "NativeRuntimeDirectories.mlir"),
	INCLUDED(nativeRuntimeHadamard_mlir, "NativeRuntimeHadamard.mlir"),
	INCLUDED(nativeRuntimeHeadRotated_mlir, "NativeRuntimeHeadRotated.mlir"),
	INCLUDED(nativeRuntimeIOS_mlir, "NativeRuntimeIOS.mlir"),
	INCLUDED(nativeRuntimeLinux_mlir, "NativeRuntimeLinux.mlir"),
	INCLUDED(nativeRuntimeMacOS_mlir, "NativeRuntimeMacOS.mlir"),
	INCLUDED(nativeRuntimeMacOSX64_mlir, "NativeRuntimeMacOSX64.mlir"),
	INCLUDED(nativeRuntimeNvidia_mlir, "NativeRuntimeNvidia.mlir"),
	INCLUDED(nativeRuntimePosix_mlir, "NativeRuntimePosix.mlir"),
	INCLUDED(nativeRuntimeProducts_mlir, "NativeRuntimeProducts.mlir"),
	INCLUDED(nativeRuntimeRopeRotated_mlir, "NativeRuntimeRopeRotated.mlir"),
	INCLUDED(nativeRuntimeRowModulated_mlir, "NativeRuntimeRowModulated.mlir"),
	INCLUDED(nativeRuntimeSylvester_mlir, "NativeRuntimeSylvester.mlir"),
	INCLUDED(nativeRuntimeTokenModulated_mlir, "NativeRuntimeTokenModulated.mlir"),
	INCLUDED(nativeRuntimeTokens_mlir, "NativeRuntimeTokens.mlir"),
	INCLUDED(nativeRuntimeWeb_mlir, "NativeRuntimeWeb.mlir"),
	INCLUDED(nativeRuntimeWindows_mlir, "NativeRuntimeWindows.mlir"),
	INCLUDED(nativeRuntimeX64_mlir, "NativeRuntimeX64.mlir"),
	INCLUDED(nativeRuntimeWgsl_js, "NativeRuntimeWgsl.js"),
	INCLUDED(webRuntime_js, "WebRuntime.js"),
	INCLUDED(webShell_html, "WebShell.html"),
	INCLUDED(metalPrelude_metal, "MetalPrelude.metal"),
	INCLUDED(tools_sh, "Tools.sh"),
	INCLUDED(tools_cmd, "Tools.cmd")
};

/* the text of a file, empty when there is none of that name */
STRICT_EXPORT double Included_Read(double self, double name)
{
	static _Thread_local char* text;
	const char* wanted = strict_text(name);
	free(text);
	text = 0;
	for (size_t index = 0; index < sizeof included_files / sizeof *included_files; index++)
	{
		const included_file* file = included_files + index;
		if (strcmp(file->name, wanted))
			continue;
		text = malloc(file->count + 1);
		if (!text)
			break;
		size_t length = 0;
		for (size_t at = 0; at < file->count; at++)
		{
			text[length] = (char)file->bytes[at];
			length += file->bytes[at] != '\r';
		}
		text[length] = 0;
	}
	return strict_text_result(text ? text : "");
}
