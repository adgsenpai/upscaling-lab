# Upscaling Lab

ADGSTUDIOS research into browser-native video super-resolution, frame interpolation and HDR.

- `paper/main.tex`: initial mathematical research proposal.
- `experiments/`: planned reproducible benchmarks.
- `ultravision/`: browser upscaler (WebGL2, WebGPU), training and evaluation.
- `paper/v1/`: preprint about UltraVision.

The preprint reports quality on 18 held-out images and timings on two GPUs: [10.5281/zenodo.25810318](https://doi.org/10.5281/zenodo.25810318). The story behind it, including the bug our benchmark hid, is on the [ADGSTUDIOS blog](https://adgstudios.co.za/blog/browser-video-upscaling-tiny-neural-network). Tests on moving video and with viewers remain to be done. Compile the paper with `pdflatex main.tex` from the paper directory.

