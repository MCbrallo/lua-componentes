# Lua components

The model files and the speech-to-text program that Lua, a video editor for Windows and Mac, uses. Lua downloads most of them
the first time a feature needs them, and three go inside its installer. The models belong to their authors and keep
their open licenses, which are in `licenses`. This repository keeps a fixed copy so that every version of Lua always
finds the same file. Lua checks the SHA-256 of each file after downloading it.

The files are in [Releases](../../releases).

`latest.json` holds the number of Lua's newest version. Installed copies read it once a day to offer the update.
Release `ffmpeg-n8.1.4` keeps a copy of the FFmpeg build inside Lua's Windows installer.

| File | What it is | Source | License | SHA-256 |
|---|---|---|---|---|
| `modnet.onnx` | MODNet, the outline of a person | Zhanghan Ke and others, [ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet). ONNX from [Xenova/modnet](https://huggingface.co/Xenova/modnet) | Apache 2.0 | `07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9` |
| `background_fine.onnx` | BiRefNet lite, the outline with more detail | Peng Zheng and others, [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet). Part of the ONNX from [onnx-community](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) | MIT | `9df02ade798c90c698cb39f28f7758d0f45107e5c1e7d064eea57c6eeec622f1` |
| `whisper_turbo.bin` | Whisper large v3 turbo, writes down what is said | OpenAI, [openai/whisper](https://github.com/openai/whisper). In the format of [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) | MIT | `394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2` |
| `whisper_small.bin` | Whisper small, the same for modest computers | OpenAI. In the format of [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) | Apache 2.0 | `49c8fb02b65e6049d5fa6c04f81f53b867b5ec9540406812c643f177317f779f` |
| `whisper_turbo_gl.bin` | Whisper large v3 turbo fine-tuned for Galician | Proxecto Nós, [proxectonos/whisper-large-v3-turbo-gl-v1.0](https://huggingface.co/proxectonos/whisper-large-v3-turbo-gl-v1.0) | Apache 2.0 | `6b180ed8fdae26db3fa476797df347374b7959c799440af9341ece0bb5e8e8af` |
| `align_es.onnx` | The time of each word in Spanish | Jonatas Grosman, [wav2vec2-large-xlsr-53-spanish](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-spanish) | Apache 2.0 | `808d18ec64464a71f82bf318653b4d0ba6c5444bf8080ad1472ee2e635419f2b` |
| `align_en.onnx` | The time of each word in English | Jonatas Grosman, [wav2vec2-large-xlsr-53-english](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-english) | Apache 2.0 | `c13fbb32afc939c1bcb220faf2bd0aefe6e49b45478a03e45a739db8708fb4dc` |
| `align_gl.onnx` | The time of each word in Galician | Proxecto Nós, [Nos_ASR-wav2vec2-large-xlsr-53-gl-with-lm](https://huggingface.co/proxectonos/Nos_ASR-wav2vec2-large-xlsr-53-gl-with-lm) | Apache 2.0 | `c7c350dd96416a344fd8998053ebebbf50bb3dad3a48dc920cb3a556ecfa8afc` |
| `speech_program_3.zip` | The program that runs the Whisper models, for 64-bit Windows | [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) v1.9.6 built with Vulkan and `transcribe.cpp`. It also carries [Silero VAD](https://github.com/snakers4/silero-vad), the aligners' alphabets and the Microsoft C++ libraries | MIT | `a24f5de8348e4658be724546c53e1c47374946f497bb9f3729200d7ebb8c9647` |
| `upscale_x4.onnx` | Real-ESRGAN general x4 v3, upscales photos by 4. Goes inside Lua's installer | Xintao Wang and others, [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD 3-Clause | `3f6d95e607c04e0478d23defa40783d8d7453aa3e81ffbfcc14ab647de0c0e28` |
| `face_detection_yunet_2023mar.onnx` | YuNet, finds faces. Goes inside Lua's installer | Shiqi Yu and others, [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `object_tracking_vittrack_2023sep.onnx` | VitTrack, follows an object through a shot. Goes inside Lua's installer | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/object_tracking_vittrack) | Apache 2.0 | `2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d` |
| `rife_v4.25.zip` | Practical-RIFE 4.25, makes the frames in between for smooth slow motion | hzwer, [hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE) | MIT | `e63d481b7ae5d4a4e6ad7ac5b410ff78f3bf7be3b51b2e38ca8152747abde5b4` |

## What was changed

`modnet.onnx` is unchanged.

`background_fine.onnx` has the same weights in 16 bits with a rewritten graph. The deformable convolutions use row by
row GridSample instead of GatherND, so the model fits on graphics cards of any brand with DirectML. Its output is
between 0 and 1. `scripts/background_fine.py` makes it.

`whisper_turbo.bin` and `whisper_small.bin` are as whisper.cpp publishes them, in 5 and 8 bits.

`whisper_turbo_gl.bin` has the Proxecto Nós weights in the whisper.cpp format and 5 bits, made with
`scripts/hf_to_ggml.py`.

The `align_*.onnx` files come from the original weights with `scripts/export_aligner.py` and `scripts/shrink_onnx.py`.
They are ONNX with 8-bit matrices and give the log probability of each character every 20 ms. The voice goes in at 16 kHz
with mean 0 and standard deviation 1. Their alphabets are in `speech/`.
The published files were exported when the script still named the input `voz` and the output `letras`. Lua reads
the input name from the file, so a file exported today, with `voice` and `letters`, works the same.

`speech_program_3.zip` is built by `.github/workflows/speech-program.yml` from `transcribe.cpp`, a small program on top of
whisper.cpp that Lua talks to through standard input and output.

`upscale_x4.onnx` has the Real-ESRGAN weights unchanged, in 32 bits, exported by `scripts/upscale_x4.py`. The two
OpenCV Zoo models are unchanged. `rife_v4.25.zip` is the Practical-RIFE release as it is. `.github/workflows/models.yml`
makes and publishes these four.

## License

The scripts and `transcribe.cpp` are under the [MIT license](LICENSE). Each model keeps its own, in `licenses`.

## How it was made

The scripts and `transcribe.cpp` were written by AI coding agents working from my instructions. I checked every published
file. Lua itself is at [MCbrallo/lua-video-editor](https://github.com/MCbrallo/lua-video-editor).
