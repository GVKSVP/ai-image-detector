# About these weights

Trained weights of the AI vs Real Image Detector: an average of three models.

- **Research and education only, no commercial use.** The models were trained partly on datasets with non-commercial licenses (OpenFake: CC-BY-NC-4.0, Tiny-GenImage: CC-BY-NC-SA-4.0). Some other training sets state no license. The full list is in the project README.
- `v2-best.pt` and `v6-best.pt` are fine-tuned from OpenAI's CLIP ViT-B/16 (timm: `vit_base_patch16_clip_224.openai`).
- `dinov3-best.pt` is a derivative of Meta's DINOv3 ViT-B/16 (timm: `vit_base_patch16_dinov3.lvd1689m`) and is distributed under the DINOv3 License. A copy is in `DINOv3-LICENSE.md`.
- The detector makes mistakes in both directions. Do not use a verdict as the only proof against anyone.
