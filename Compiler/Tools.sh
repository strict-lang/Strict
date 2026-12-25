#!/bin/sh
# Downloads LLVM 23.1.3 for Linux or macOS into Tools beside the Compiler folder: sh Tools.sh <folder of Strict>. bootstrap.sh calls
# it, and strict itself has it inside (RuntimeFiles). Every download is compared with the SHA-256 beside its address before anything
# of it is unpacked, a different file is deleted and nothing goes on
set -e
cd "$1"
mkdir -p Tools
# fetch <address> <SHA-256> <file>
fetch() {
	echo "Downloading $1"
	curl -fsSL "$1" -o "$3" || {
		echo "Could not download $1"
		exit 1
	}
	if command -v sha256sum >/dev/null; then sum=$(sha256sum "$3"); else sum=$(shasum -a 256 "$3"); fi
	sum=${sum%% *}
	if [ "$sum" != "$2" ]; then
		rm -f "$3"
		echo "$1 is not the expected file, its SHA-256 is $sum instead of $2. It was deleted and nothing of it was unpacked."
		exit 1
	fi
}
if [ "$(uname)" = Linux ]; then
	llvm=LLVM-23.1.3-Linux-X64
	bin=$llvm/bin
	fetch https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.3/$llvm.tar.xz ca9fe385a5d9e2d88132dc0e23a00e9f87f38fa75f67207b5e457d208e71d013 Tools/$llvm.tar.xz
	XZ_OPT=-T0 tar -xJf Tools/$llvm.tar.xz --occurrence -C Tools $bin/clang $bin/clang-23 $bin/mlir-opt $bin/mlir-translate $bin/llvm-split $bin/opt $bin/llc $bin/lld $bin/ld.lld $bin/clang-offload-bundler $bin/amdgpu-arch $llvm/lib/clang/23/include
	rm Tools/$llvm.tar.xz
	exit 0
fi
mamba=Tools/micromamba
release=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1
mkdir -p "$mamba"
if [ "$(uname -m)" = arm64 ]; then
	fetch $release/micromamba-osx-arm64.tar.bz2 9288bb5412a65b1f71ee0651292750fe53c91bd49561707a5d4d164d6afdeb6f "$mamba.tar.bz2"
	packages="
noarch/ca-certificates-2026.11.20-hbd8a1cb_0.conda#8c104262bf331b14478e36c6cedd63b558d4b7ff96f218742a91878353edeed1
noarch/compiler-rt23_osx-arm64-23.1.3-hb8825d9_0.conda#ea2c5c54a06304677fc1821184ea5c74c5fab99d44b2ee064192fee116a31f21
noarch/compiler-rt_osx-arm64-23.1.3-hce30654_0.conda#8e319234cfa83e2c4f56a3b2ebaa4cca4ddf325e2d37dc09f85c2a482f552955
osx-arm64/cctools-1030.6.3-llvm23_1_h54b4f4b_6.conda#5d3b24d769c70de6a8d2169936b50794008b8a8aacced77e954f694c2b37343e
osx-arm64/cctools_impl_osx-arm64-1030.6.3-llvm23_1_hf5e010b_6.conda#e917665c2f89249598c12562c81b6536e40ac30563b2bfbe1f4a9f506bffc967
osx-arm64/clang-23-23.1.3-default_h885965d_1.conda#bbf460f3f5ae0a0f755630a88d1bf4dbb3fd13c7790edca52761e5a7a6adb19b
osx-arm64/clang-23.1.3-default_cfg_hacdace8_1.conda#520895190a3e2d7a3ecb71e9908d765971d8c0298309d789fe8a4488919d5c56
osx-arm64/clang_impl_osx-arm64-23.1.3-default_h79071a4_1.conda#b1f5448350128e28d8581dee97419424868546600b8a62b7880feb96964fb084
osx-arm64/compiler-rt-23.1.3-hce30654_0.conda#1cd5f575ff358538f25685aa3507ab7252f8c57ea196e34980bdff67ffcf1599
osx-arm64/compiler-rt23-23.1.3-hdb3d66b_0.conda#9157b86a2a4c9f61b856e53efe914cb66654edb4e86572bc2838b6f098279f4a
osx-arm64/ld64-956.6-llvm23_1_hd841b0c_6.conda#aa34de810767f7d92721aeab004479672853f2fb9235a3e9c350db41c0c86112
osx-arm64/ld64_osx-arm64-956.6-llvm23_1_hc8058f9_6.conda#857ab8bf793d29a4d94af0c9eb536d1bb5a56ab9c4b5fb7a4100b24c35e96446
osx-arm64/libclang-cpp23.1-23.1.3-default_h79071a4_1.conda#2ee57db24f1477cf54e84dc81dcab584cd067e2d08f41d66a6c8744009127b04
osx-arm64/libcompiler-rt-23.1.3-hdb3d66b_0.conda#e71a69beeab97112b7f6fe34c6f24e7b422b707d614f9258a7f085d837956894
osx-arm64/libcxx-23.1.7-hc645fd0_0.conda#16f8f5fff8f2c67b46309dff79388bcb0967790dca51204cf4e862bad80e0964
osx-arm64/libiconv-1.18-he4c29f2_3.conda#689a14968267f2f97c07112fca5636e7d756036b9aee969911267c20bd3eea1f
osx-arm64/libllvm23-23.1.3-h759d1ac_0.conda#e1a0f238487d15d018b9e5a75b937164d25fd28b4408e96b1a4af321f4f73181
osx-arm64/liblzma-5.8.5-hd9a3630_0.conda#f56c8d1f6e7ec1bc37642a5c9d00f161320130f0f496d9a552d8b4d3a548d601
osx-arm64/libmlir23-23.1.3-hdb3d66b_0.conda#ab086564b6c5d9455a7500204d0e6182be28a1007c486e1248839125ea35a10e
osx-arm64/libsigtool-0.1.3-h9e94f85_2.conda#bd5aa53f6c18098efa3ca773fcaf033b6ab7808a464805b13fc250e2f0331d06
osx-arm64/libxml2-16-2.15.4-h01de95e_2.conda#e218a354fe2f9887d595aa76b0c8a2ce9659a249fbc0d176f7291731526b8e18
osx-arm64/libxml2-2.15.4-hbf2ecac_2.conda#a338c001197e1c044c3a73ef0d090f94909a7fbfff762994387285f50321f311
osx-arm64/libzlib-1.3.2-hd9a3630_4.conda#0e4f1c06ab6a229b88e87ae0bb0359303cd6ee0d61e26bdeb93fd63e4c321d6e
osx-arm64/lld-23.1.3-h98a3de6_0.conda#8b41228d44c1b1e49e7b25d462ba638fb2ffa2d5d16df6253a2df5cd6f70de8b
osx-arm64/llvm-openmp-23.1.7-ha11b98b_0.conda#dab8d391ac3e5f1fcc4ed03fa6a15a44063a578a0fc8f6c8b914a506e987239b
osx-arm64/llvm-tools-23-23.1.3-h79441dc_0.conda#6eac5cfd4f73208494a97641879a023f3009fec51a1b47cb8bc3d7f811d56847
osx-arm64/llvm-tools-23.1.3-hdb3d66b_0.conda#62d6da7964ba98c3adcd75a1fd9d4a38f606896e562cfc783cb5b793b59aa523
osx-arm64/llvmdev-23.1.3-h79441dc_0.conda#ecdf0f46b427d63cb2b7f275ce54be1390163b8b0100847f6f6d2dba2e6183a9
osx-arm64/mlir-23.1.3-h33ce73f_0.conda#e44d4e3cd46391a6ca33cafdb3416a68278d2e962ae683b324de5367c558684b
osx-arm64/ncurses-6.6-he64c551_1.conda#7024a48c8c0d0114ed4ab53c76bf9275d50e91ba7cea367a9aead638d3c29c68
osx-arm64/openssl-4.1.1-hbc83236_0.conda#d3aa1378466c6b31acbbeaada4bbe61ed6cc7ceed6f4f57d4c3ee9fb5b8189e8
osx-arm64/sigtool-codesign-0.1.3-h9e94f85_2.conda#26d26969bfb90c92d4ab9f0a88bbc151643ce8e0e6e5b78705900bd42a43713d
osx-arm64/tapi-1600.0.11.8-hb561403_4.conda#6effea9587f049e702c838e8e57d98ac92b89ca1f3f1edd51c78dd252d24e83b
osx-arm64/zstd-1.5.7-hf451053_7.conda#da867f5092eb0cb746d353694f0098031fd9817a4ce7d5743121209ae0f406ca
"
else
	fetch $release/micromamba-osx-64.tar.bz2 535116f6c9ef426f43ca9500615954951fc6f0664f98d43f0d20bc02d6ee8acf "$mamba.tar.bz2"
	packages="
noarch/ca-certificates-2026.11.20-hbd8a1cb_0.conda#8c104262bf331b14478e36c6cedd63b558d4b7ff96f218742a91878353edeed1
noarch/compiler-rt23_osx-64-23.1.3-h8d5f570_0.conda#efa7cfb68b0983c8fb73a863d735a9576d1177847866013574a03bcbc5fb50e6
noarch/compiler-rt_osx-64-23.1.3-h694c41f_0.conda#35927ab686575ed01899971b1d975bff89ebca91e718275f5844e1e832e3c695
osx-64/cctools-1030.6.3-llvm23_1_h254e556_6.conda#386336eab60ff2cbd2dbd510c015400b7d9f6263411c0297860e508261c68ed6
osx-64/cctools_impl_osx-64-1030.6.3-llvm23_1_h3bd330e_6.conda#318a4ce9253a4808283b35dd09e1db36e07751a1a4ce1dc00312b00ae932e3c8
osx-64/clang-23-23.1.3-default_h3732b42_1.conda#59824b5d7d706533ab573af18f46c5224454974ce12f0a17883072e342f2967b
osx-64/clang-23.1.3-default_cfg_hf5c1761_1.conda#79af1219dfd3ab4e800d20b6e088e4d50e1e1de663c0efe6816ff0cebef139a4
osx-64/clang_impl_osx-64-23.1.3-default_h6e863b9_1.conda#022de27bb28c5fd2560bb3faa8d8ab5b481c8d039ef312f48dbacf573b9824dd
osx-64/compiler-rt-23.1.3-h694c41f_0.conda#5205770aa81e122224565de7d065d8b8f7e3d27ab0c835943244707a49a2defe
osx-64/compiler-rt23-23.1.3-h8c1e6b9_0.conda#8f2b1d54e2f29d045d0e0f4ceb6b6fc679167793455a999f91e0760641d36aa3
osx-64/icu-79.1-py314h75928e5_0.conda#7fa4934226d42b1afb09734dc6269b1e03d15693568fbdc672e95e67e3bb24b9
osx-64/ld64-956.6-llvm23_1_h0b736ef_6.conda#11a6c36fd6207683a57d5e91533d3ce1756c1fc7e2a30504de8686ac867a8f0b
osx-64/ld64_osx-64-956.6-llvm23_1_h484b24f_6.conda#36c603caf2a7f65ae9f0ce4acbf7afde49357bdcea65b28ca7aefd9cf46c1f5a
osx-64/libclang-cpp23.1-23.1.3-default_h6e863b9_1.conda#03382786be31253b07e45a1e11e257fe903cdd093a19e676d4e993d8479cf639
osx-64/libcompiler-rt-23.1.3-h8c1e6b9_0.conda#2d768c4ed78ef9b7df88d7d5288fae1fb49b42d24e687a409bdd08166b9fa4ca
osx-64/libcxx-23.1.7-h88b51c2_0.conda#6c6399d61bc61263ef82a345d2672e3a03745d94d2d5dea3e3a1df2e3baae772
osx-64/libiconv-1.18-h4ae439b_3.conda#2389e03a58ed0f5e8f2469eb4d4ba80d0af378b38854ae5eee65e5b641244082
osx-64/libllvm23-23.1.3-hd11396f_0.conda#f490ade9e9ecce88a292c6c26d212e7ae758b92982b5cf4275af75acba87a40b
osx-64/liblzma-5.8.5-ha1762fc_0.conda#f3239ace7b17f953b8e736d20e3c0f6ca6cd560bbcd75f9f37c96c9c4b97ff4f
osx-64/libmlir23-23.1.3-h8c1e6b9_0.conda#0bd5fbc8c207bf2c98f83573bdd549da518c4c7e06d301e8660d961283245c4c
osx-64/libsigtool-0.1.3-h52da363_2.conda#1e8081c902412814a76ab9e06a361eff803fa4e6408934217913734bd1ef88ee
osx-64/libxml2-16-2.15.4-h80a421c_2.conda#5aec985f2a46eee0293a8dcfb0432d2b52962cf713341268e838dc50a915eba6
osx-64/libxml2-2.15.4-h10ed765_2.conda#3acf83af93c57310487df479618bc0ba9ea6a9cd028f43081a4293aff00e1012
osx-64/libzlib-1.3.2-ha1762fc_4.conda#6251fd09aed83011533d5ad3aa5ea3734a4f6bf930284129bc95c7963cb45e05
osx-64/lld-23.1.3-h9313d6c_0.conda#31fd0b5abe0cd8c353711fd3ba0781f1e478c711524e181a5e7ccec00ffca5fd
osx-64/llvm-openmp-23.1.7-h6158462_0.conda#127c799086f485fb6d742cd15d6c0645b490d5ceb49da0a007a6822578f38fc1
osx-64/llvm-tools-23-23.1.3-h36529c3_0.conda#c38fe2fd75f4fbf3a4aa32039d256ef230fc84a23ff6380729e90bf7d3a56539
osx-64/llvm-tools-23.1.3-h8c1e6b9_0.conda#2676e8505668a11d4413294d2a7eb7d7292c5572f2847b07964e1df1b98ff8b0
osx-64/llvmdev-23.1.3-h36529c3_0.conda#a3389fb7ee2740b08d9da748663dfac581fc9d5cfbb6151cdd1773a474e6d3a2
osx-64/mlir-23.1.3-h6cdaf14_0.conda#169b0ea77fdc785b13cf00c90499749f1adf777a48f6764a371900eab4bc2030
osx-64/ncurses-6.6-hcc0dc9a_1.conda#12c1d676b9a0e8109b576672519312c5428308f3f3d7706f8717e2f536d5d9e7
osx-64/openssl-4.1.1-hcf23c39_0.conda#7f11bd831882c7e82fa80319803db6cf2999c54defda2f347a0c1c5bfadb8727
osx-64/sigtool-codesign-0.1.3-h52da363_2.conda#5bbf88e8e0534cd76dce7e78723fbb5c06d9d769239837fb48aaf1407b1f9515
osx-64/tapi-1600.0.11.8-h44950e2_4.conda#045e62838ec78ad75974552ebeeccbee5a4a843272da47c7a67e99fd9cc25d8d
osx-64/zstd-1.5.7-hbc1a06c_7.conda#5277886d9704a624dc9b79ac985861e1e431bdb39a57c082507ab577a138ec6c
"
fi
tar -xjf "$mamba.tar.bz2" -C "$mamba" bin/micromamba
rm "$mamba.tar.bz2"
# micromamba compares each package with the SHA-256 behind its # before it unpacks it
echo @EXPLICIT > "$mamba/packages.txt"
for package in $packages; do
	echo "https://conda.anaconda.org/conda-forge/$package" >> "$mamba/packages.txt"
done
MAMBA_ROOT_PREFIX="$mamba" "$mamba/bin/micromamba" create -y -q --no-rc -p Tools/LLVM-23.1.3-MacOS -f "$mamba/packages.txt" || {
	echo "The LLVM packages were not installed: a download failed or a package is not the expected file (SHA-256)."
	exit 1
}
