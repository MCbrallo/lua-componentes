# Componentes de Lua

Los modelos que Lua, un editor de vídeo para Windows, baja cuando hacen falta. Todos son de otras personas y de licencia libre. Aquí hay una copia fija para que cada versión de Lua encuentre siempre el mismo archivo. Lua comprueba su huella al bajarlo.

Los archivos están en [Releases](../../releases).

| Archivo | Qué es | De quién | Licencia | SHA256 |
|---|---|---|---|---|
| `modnet.onnx` | MODNet, la silueta de una persona | Zhanghan Ke y otros, [ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet). ONNX de [Xenova/modnet](https://huggingface.co/Xenova/modnet) | Apache 2.0 | `07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9` |
| `fondo_fino.onnx` | BiRefNet lite, la silueta con más detalle | Peng Zheng y otros, [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet). Parte del ONNX de [onnx-community](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) | MIT | `9df02ade798c90c698cb39f28f7758d0f45107e5c1e7d064eea57c6eeec622f1` |
| `voz_mejor.bin` | Whisper large v3 turbo, escribe lo que se dice | OpenAI, [openai/whisper](https://github.com/openai/whisper). En el formato de [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) | MIT | `394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2` |
| `voz_ligera.bin` | Whisper small, lo mismo para equipos modestos | OpenAI. En el formato de [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) | Apache 2.0 | `49c8fb02b65e6049d5fa6c04f81f53b867b5ec9540406812c643f177317f779f` |
| `voz_gallego.bin` | Whisper large v3 turbo afinado en gallego | Proxecto Nós, [proxectonos/whisper-large-v3-turbo-gl-v1.0](https://huggingface.co/proxectonos/whisper-large-v3-turbo-gl-v1.0) | Apache 2.0 | `6b180ed8fdae26db3fa476797df347374b7959c799440af9341ece0bb5e8e8af` |
| `tiempos_es.onnx` | El tiempo de cada palabra en español | Jonatas Grosman, [wav2vec2-large-xlsr-53-spanish](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-spanish) | Apache 2.0 | `808d18ec64464a71f82bf318653b4d0ba6c5444bf8080ad1472ee2e635419f2b` |
| `tiempos_en.onnx` | El tiempo de cada palabra en inglés | Jonatas Grosman, [wav2vec2-large-xlsr-53-english](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-english) | Apache 2.0 | `c13fbb32afc939c1bcb220faf2bd0aefe6e49b45478a03e45a739db8708fb4dc` |
| `tiempos_gl.onnx` | El tiempo de cada palabra en gallego | Proxecto Nós, [Nos_ASR-wav2vec2-large-xlsr-53-gl-with-lm](https://huggingface.co/proxectonos/Nos_ASR-wav2vec2-large-xlsr-53-gl-with-lm) | Apache 2.0 | `c7c350dd96416a344fd8998053ebebbf50bb3dad3a48dc920cb3a556ecfa8afc` |
| `programa_voz_2.zip` | El programa que mueve los tres primeros, para Windows de 64 bits | [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) v1.9.6 compilado con Vulkan y con `escribir.cpp`. Lleva también [Silero VAD](https://github.com/snakers4/silero-vad) y las librerías de C++ de Microsoft | MIT | `76c64c7a3beedcd21cde0c7bdd9b9c417a43de1507f0f5dd78af741488719f11` |

## Qué se ha cambiado

`modnet.onnx` está tal cual.

`fondo_fino.onnx` tiene los mismos pesos, pasados a 16 bits, con el grafo reescrito. Las convoluciones deformables van con GridSample fila a fila, en vez de con GatherND, para que quepan en tarjetas de cualquier marca con DirectML. Da el resultado de salida entre 0 y 1. Lo hace `fondo_fino.py`, que está aquí.

`voz_mejor.bin` y `voz_ligera.bin` están tal cual los publica whisper.cpp, en 5 y 8 bits.

`voz_gallego.bin` tiene los pesos del Proxecto Nós pasados al formato de whisper.cpp y a 5 bits con `a_ggml.py`, que está aquí.

Los `tiempos_*.onnx` salen de los pesos originales con `alineador.py` y `achicar.py`. Van en ONNX, con las matrices en 8 bits, y dan el logaritmo de la probabilidad de cada letra cada 20 ms. La voz entra a 16 kHz con media 0 y desviación 1.

## Licencia

Los scripts y `escribir.cpp` están bajo la [licencia MIT](LICENSE). Cada modelo conserva la suya, que está en `licencias`.

## Cómo se hizo

Los scripts y `escribir.cpp` se escribieron con agentes de IA a partir de mis instrucciones. Yo comprobé cada archivo antes de publicarlo. Este repositorio es una copia pública. El trabajo se hace en un repositorio privado.

## In English

Model files downloaded on demand by Lua, a video editor for Windows. They belong to their authors and keep their original licenses, included in `licencias`. `fondo_fino.onnx` is BiRefNet lite with the same weights in fp16 and its deformable convolutions rewritten with GridSample. The `voz_*` files are Whisper models in whisper.cpp format. `voz_gallego.bin` is the Galician fine tune by Proxecto Nós, converted and quantized to 5 bits. The `tiempos_*` files are wav2vec2 CTC aligners exported to ONNX with 8 bit weights. The scripts that produce the modified files are in this repository, together with `escribir.cpp`, the small program on top of whisper.cpp that Lua talks to through standard input and output. The scripts were written by AI coding agents working from my instructions, and I checked every published file. The scripts and `escribir.cpp` are under the MIT licence. Each model keeps its own licence.
