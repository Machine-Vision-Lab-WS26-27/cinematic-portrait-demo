# Cinematic Portrait: Web-Demo

Echtzeit-Hintergrundunschärfe mit der Selfie-Kamera, komplett im Browser auf dem Handy. Kein
Server, kein Bild verlässt das Gerät. Projekt aus dem Machine-Vision-Labor (WS 26/27).

Pipeline wie in der Python-App: Depth Anything Small (Tiefe), eigenes `PersonSegNet`
(Segmentierung) und Robust Video Matting, danach Ensemble, Nah-Gate, Feathering, Hintergrund-Blur
und Compositing als WebGL2-Shader. Laufzeit: onnxruntime-web mit WebGPU, sonst WebAssembly.

Diese Dateien werden aus dem Projekt-Repo erzeugt, Änderungen bitte dort.

## Lizenzen

| Teil | Quelle | Lizenz |
|---|---|---|
| Seite und eigenes Modell `person_seg_portrait.onnx` | Projekt-Repo | GPL-3.0-or-later (`LICENSE`) |
| `rvm_mobilenetv3_fp32.onnx` | [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting), Release v1.0.0, Faltungen für WebGPU aufgefüllt | GPL-3.0 (`LICENSE`) |
| `depth_anything_small_q4.onnx` | [Xenova/depth-anything-small-hf](https://huggingface.co/Xenova/depth-anything-small-hf) (`onnx/model_q4.onnx`), Gewichte von LiheYoung/depth-anything-small-hf | Apache-2.0 (`licenses/Apache-2.0.txt`) |
| `vendor/ort/` | [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) 1.31.1 | MIT (`licenses/onnxruntime-MIT.txt`) |

Das eigene Modell ist auf COCO (Personen) und P3M-10k trainiert.
