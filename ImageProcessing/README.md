# Strict.ImageProcessing
Images with `Size` (`Width`, `Height`) and flat RGBA `0..255` `pixels` (`Image`, `Color`, `ColorValue`). `Image.Load(path)` reads and `image.Save(path)` writes PNG, JPG and PPM through one API (`Loader` and `ImageSaver` wrap the same path; PNG and JPG use `ImageCodec`, native code around the public domain [stb_image](https://github.com/nothings/stb) in `native/vendor`, so they work the same on every platform).

`ImageCodec.SaveJpeg(path, pixels, width, quality)` writes JPG from flat RGB Numbers in [0,1], clamped and rounded (in the browser the file is offered as a download).

Start with `ProcessImage.strict`: `strict build ImageProcessing/ProcessImage.strict`, then `ImageProcessing/ProcessImage.exe ImageProcessing/test_image.jpg` decodes the 400x300 progressive JPG, brightens every pixel (`AdjustBrightness`) and saves `test_image_output.png`.

Every pixel is computed on its own, so the loops over pixels, rows and 8x8 blocks run in parallel on all CPU cores, with SIMD or on the GPU. `BenchBrightness.strict` runs the brightness loop alone on a blank image.

`BenchBlur.strict` is a 9x9 box blur of the 4096x2048 landscape written plainly (`Neighbors(image, colors, index).Average`, no mutables), compared with the same blur in other languages in `Compare/`, all giving the same bytes.

## Blur comparison

Every program loads `Compare/Landscape.ppm` (4096x2048 RGB, made from the Armies of Steel landscape in the DeltaEngine repository), blurs it with a 9x9 box per color channel (edges kept), prints the time of the blur and writes `Landscape.<language>.ppm`. All outputs are byte for byte the same.

Create the input once in `Compare/` (Python with Pillow): `python -c "from PIL import Image; Image.open('../../../DeltaEngine/Games/ArmiesOfSteel/Content/LandscapeAll.jpg').convert('RGB').save('Landscape.ppm')"`

| Language | Run in `Compare/` |
|---|---|
| Strict | `strict build ImageProcessing/BenchBlur.strict` in the repository root, then `ImageProcessing/BenchBlur.exe` there (`STRICT_THREADS=1` for one thread, `STRICT_GPU=0` for the CPU only) |
| C | `clang -O3 -march=native blur.c` (add `-fopenmp` for the rows on all cores) |
| Rust | `rustc -C opt-level=3 -C target-cpu=native blur.rs` (`blur_parallel.rs` splits the rows over all cores with scoped threads) |
| Goose | `goose build blur.goose --cc clang -o blur_goose.exe` ([goose](https://github.com/aardappel/goose) built with CMake) |
| C# | `dotnet run -c Release blur.cs` (`blur_parallel.cs` uses `Parallel.For`) |
| TypeScript | `node blur.ts` |

Every version blurs the raw RGBA bytes (a PPM has no alpha, it is loaded as 255) with the same loop and no hand optimizations. Strict averages the Colors of the neighbors inside the image (`Neighbors(image, colors, index).Average`), the compiler turns that into one loop with a sum per member, keeps a Color as one whole number and picks the threads.
