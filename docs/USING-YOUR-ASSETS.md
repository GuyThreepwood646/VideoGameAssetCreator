# What you can do with what you make

Can you sell a game that uses these assets? For the models the app uses unless you choose otherwise, we found no licence that forbids it. Some choices add conditions, and a few points are not settled. Read those before you rely on them.

Licences were read on 2026-11-28. They can change, and your copy of a model is under the terms it came with.

## Check these before you sell

1. **Hunyuan3D (3D builder, only if you choose it).** The licence does not apply in the European Union, the United Kingdom or South Korea, and it forbids using or distributing what the model makes outside its permitted territory, which excludes those places. A game sold worldwide would reach them. It also requires a licence from Tencent if your products had more than 1 million monthly active users in the month before the model's release (January 2025), and forbids using its results to improve other AI models. Its use policy also asks that machine-made content placed in public be identified as such. [Licence](https://huggingface.co/tencent/Hunyuan3D-2mv/raw/main/LICENSE).
2. **Anima (anime-style picture model, only if you choose it).** The licence says you may use the pictures commercially, and its model page names assets for a paid video game as allowed. The model itself is for non-commercial use only: you may not host it for pay, put it inside a paid product, or use it to power a feature of one without a separate licence. [Licence](https://huggingface.co/circlestone-labs/Anima/raw/main/LICENSE.md), [model page](https://huggingface.co/circlestone-labs/Anima).
3. **DINOv3 (part of both default 3D builders).** Meta's licence sets no commercial limit that we found, but it does not mention commercial use or who owns what is made with it. It bars military, weapons, nuclear and espionage uses and use under trade sanctions. The app asks you to type a sentence accepting it before it first downloads these files. [Licence](https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md).
4. **SkinToken (rigging, used for every skeleton).** Published as MIT. Its model page says it was trained partly on VRoid Hub and ModelsResource material, and a [public question about the rights and commercial use](https://github.com/VAST-AI-Research/SkinTokens/issues/9) was still open. A collaborator answered only about the code: that one source subfolder alone is marked GPL. The separate ComfyUI add-on that runs it [has no licence file](https://github.com/Rizzlord/ComfyUI-SkinToken).

A licence that lets you sell something does not promise that it is free of other people's rights, or that you hold copyright in it. Some countries give little or no copyright to machine-made work. Names, characters, trademarks, real people's likenesses and the pictures, models, add-ons, hairstyles and animations you bring in are yours to clear.

## Which choices change the answer

| Choice in the app | Effect |
|---|---|
| The default picture models and 3D builders | Items 3 and 4 above are the open points |
| The Anima picture model, if you choose it | Item 2 applies. Keep another picture model to avoid it |
| Hunyuan 3D engine (step 3) | Item 1 applies. Keep the default builder to avoid it |
| "Upscale it" on a photo or Realistic picture | Uses a CC BY 4.0 model; see the table |
| Picture judge (Gemma 3), if installed | Looks at pictures and does not draw them; its use policy applies to you |
| Your own model file or add-on in place of a listed one | Its licence applies instead. A file with a similar name can have very different terms |

Each exported asset has a `provenance.json` that lists the models its steps used, so you can check what went into it. It is a guide, not a full list of every supporting file in the table below.

## Model by model

"Yes" under selling means the licence we read does not stop you selling what you make. Where a row says Apache-2.0 or MIT, that is the licence named on the linked page; neither licence has a clause limiting what you make with the software.

| Model, tool or data | Used for | Licence, as read at | Selling what you make | Notes |
|---|---|---|---|---|
| Z-Image Turbo | First picture (default for most looks) | [Apache-2.0](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Yes | |
| Z-Image base | First picture (Realistic look) | [Apache-2.0](https://huggingface.co/Tongyi-MAI/Z-Image) | Yes | |
| FLUX.2 Klein 4B | First picture (Clay look, or by choice); evens out the light a second time | [Apache-2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8) | Yes | This is the 4B model. Other FLUX.2 Klein sizes can have different terms |
| Chroma1-HD | First picture (choice) | [Apache-2.0](https://huggingface.co/lodestones/Chroma1-HD) | Yes | |
| Anima Turbo, with its text encoder | First picture (choice) | [CircleStone Non-Commercial v1.2](https://huggingface.co/circlestone-labs/Anima/raw/main/LICENSE.md) | Yes for the pictures, with conditions | See item 2. Also built on an [NVIDIA model](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/), whose licence claims no ownership of outputs |
| Z-Image Turbo pose control | Holds a character's pose | [Apache-2.0](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1) | Yes | |
| Qwen-Image-Edit 2511 | Side views and picture changes | [Apache-2.0](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Yes | |
| Qwen Lightning add-on | Side views | [Apache-2.0](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) | Yes | |
| Marigold V2 albedo, three files | Evens out the light in the model's colours (on by itself for people) | [Apache-2.0](https://huggingface.co/Comfy-Org/marigold-v2-0) | Yes | Trained on Hypersim (CC BY-SA 3.0); neither model page attaches a condition to the weights or to what they make |
| Multiple-angles add-on | Side views | [Apache-2.0](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) | Yes | |
| Turnaround sheet add-on | Side views (choice) | [Apache-2.0](https://huggingface.co/tarn59/character_turnaround_sheet_qwen_edit_2511) | Yes | |
| Camera-angle add-on | Prop views (choice) | [Apache-2.0](https://huggingface.co/berkerdooo/qwen-image-edit-2511-camera-angle-lora) | Yes | Its page says it was trained on CC BY 4.0 and CC0 3D objects |
| Stylised 3D add-on | Picture look (choice) | [Apache-2.0](https://huggingface.co/artificialguybr/3DRenderStyle-REDMOND-ZIMAGE) | Yes | |
| Clay add-on | Picture look (choice) | [Apache-2.0](https://huggingface.co/artificialguybr/ClayAnimation-Redmond-ZIMAGE) | Yes | |
| Retro low-poly add-on | Picture look (Retro 64) | [Apache-2.0](https://huggingface.co/artificialguybr/PS1Graphics-Redmond-ZimageTURBO) | Yes | The licence covers the add-on, not any console maker's names or designs |
| Text encoders and image decoders (Qwen, T5, FLUX) | Parts the picture models load | Apache-2.0: [Qwen 3](https://huggingface.co/Qwen/Qwen3-4B), [Qwen 2.5 VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [Qwen files](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI), [T5](https://huggingface.co/comfyanonymous/flux_text_encoders), [ae](https://huggingface.co/Comfy-Org/z_image_turbo), [FLUX.2](https://huggingface.co/Comfy-Org/flux2-klein-4b) | Yes | |
| BiRefNet | Cuts out the background | [MIT](https://raw.githubusercontent.com/ZhengPeng7/BiRefNet/main/LICENSE) | Yes | |
| 4xRealWebPhoto v4 | "Upscale it" for photos and Realistic | [CC BY 4.0](https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2) ([terms](https://creativecommons.org/licenses/by/4.0/)) | Yes, credit advised | Unclear whether enlarged pictures need the credit. Crediting Philip Hofmann is the safe choice |
| Real-ESRGAN x2plus | "Upscale it" for drawn looks | [BSD-3-Clause](https://raw.githubusercontent.com/xinntao/Real-ESRGAN/master/LICENSE) | Yes | |
| 4x-PBRify UpscalerV4 | Wood textures | [CC0](https://github.com/Kim2091/Kim2091-Models/releases/tag/4x-PBRify_UpscalerV4) | Yes | |
| TRELLIS.2 and its decoders | 3D model (default) | [MIT](https://raw.githubusercontent.com/microsoft/TRELLIS.2/main/LICENSE) | Yes | |
| DINOv3 image encoder | Part of TRELLIS.2 and Pixal3D | [DINOv3 License](https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md) | No limit found; not stated | See item 3. Some download pages label their repackaged copy MIT; we go by Meta's licence |
| Pixal3D | 3D model from four views (default for people when installed) | [MIT](https://huggingface.co/TencentARC/Pixal3D/raw/main/LICENSE), [third parts](https://huggingface.co/TencentARC/Pixal3D/raw/main/NOTICE) | Yes, with DINOv3's terms | |
| MoGe-2 and NAF | Parts of Pixal3D | [MIT](https://raw.githubusercontent.com/microsoft/MoGe/main/LICENSE), [Apache-2.0](https://raw.githubusercontent.com/valeoai/NAF/main/LICENSE) | Yes | |
| Hunyuan3D-2mv | 3D model (choice) | [Tencent Hunyuan 3D 2.0 Community](https://huggingface.co/tencent/Hunyuan3D-2mv/raw/main/LICENSE) | Only with conditions, and not in the EU, UK or South Korea | See item 1. Tencent claims no rights in what you make |
| SkinToken | Skeleton and skin weights | [MIT](https://huggingface.co/VAST-AI/SkinTokens) ([code](https://raw.githubusercontent.com/VAST-AI-Research/SkinTokens/main/LICENSE)) | Yes as published; rights question open | See item 4 |
| ComfyUI-SkinToken add-on | Runs SkinToken | [No licence file](https://github.com/Rizzlord/ComfyUI-SkinToken) | Unclear | |
| Gemma 3 12B | Local picture judge (optional) | [Gemma Terms of Use](https://ai.google.dev/gemma/terms), [use policy](https://ai.google.dev/gemma/prohibited_use_policy) | Yes | Google claims no rights in outputs. You accept the terms yourself |
| MediaPipe landmarkers | Find face, pose and hands | [Apache-2.0](https://huggingface.co/Comfy-Org/mediapipe) ([project](https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/LICENSE)) | Yes | They measure pictures and do not draw them |
| Grounding DINO tiny and SAM 2.1 small | Suggest worn items (optional) | Apache-2.0: [DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-small) | Yes | |
| ComfyUI | Runs the models | [GPL-3.0](https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/LICENSE) | Yes | The GPL covers output only if the output itself is a work based on the program |
| Blender | Clean-up, detail levels, export | [GNU GPL](https://raw.githubusercontent.com/blender/blender/main/doc/license/GPL-license.txt) | Yes | Same rule for output as above |
| VGAC itself and its ComfyUI nodes | The app | [GPL-3.0-or-later](../LICENSE) | Yes | Files copied into your Unity project are MIT: keep the notice at the top of each |
| Unity Editor | Prefab and showcase (optional) | [Unity Editor Software Terms](https://unity.com/legal/editor-terms-of-service/software) | Under your Unity plan | Unity Personal is not allowed above 200,000 US dollars of total finances in 12 months |
| Universal Animation Library 1 and 2 | Human moves | CC0: [1](https://quaternius.com/packs/universalanimationlibrary.html), [2](https://quaternius.com/packs/universalanimationlibrary2.html) | Yes | No credit needed |
| Mesh2Motion clips | Animal moves | [CC0](https://github.com/Mesh2Motion/mesh2motion-app) | Yes | No credit needed |
| Hair library: Quaternius, MakeHuman and the app's own styles | Hairstyles | CC0: [Quaternius](https://quaternius.com/packs/universalbasecharacters.html), [MakeHuman system](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html), [hair01](https://static.makehumancommunity.org/assets/assetpacks/hair01.html) ([terms](https://creativecommons.org/publicdomain/zero/1.0/)) | Yes | The app's own styles are listed as CC0 in [CREDITS.md](../CREDITS.md) |
| Poly Haven light pictures | Lighting in the viewer and previews | [CC0](https://polyhaven.com/license) | Yes | |

The software libraries the app is built from do not go into your assets; they are listed in [THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md).

This page is information, not legal advice. If a lot depends on it, read the licences and ask a lawyer.
