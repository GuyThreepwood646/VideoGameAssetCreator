# Credits

Copyright (C) 2026 Runtime Forge LLC. Licensed under the GNU General Public License, version 3 or any later version (see LICENSE).

Video Game Asset Creator is built on the work below. This page is information, not legal advice. Licences are the authors' own terms; read the linked ones if a lot depends on it.

## If you share the app with other people, what you must do

- Keep THIRD-PARTY-NOTICES.md (every package that ships with the app, with its licence) and CREDITS.md with the app. The licences of the libraries (MIT, BSD and similar) require their notices to travel with it.
- The AI models are not shipped with the app. Each person downloads them, so each model's own licence applies to that person, including Hunyuan3D, Anima and Gemma (Google's Gemma Terms of Use, with a use policy).
- Blender and ComfyUI are GPL (a licence that requires sharing changes to the program itself) tools. The app calls them but does not include them. If you ever bundle either one, its licence text and source offer must come with it.

## Before you share the app (licence choices and what they rest on)

- The app itself is licensed GPL-3.0-or-later (the LICENSE file at the root). Anyone who passes it on must give recipients the source and keep your copyright notices; nobody may add restrictions or charge a share of what others earn. Copies already shared stay under it. You have decided not to take a revenue share. As sole copyright holder you could still license your own later versions differently, but code others contribute would need their agreement first.
- Blender is GPL, and the app's own Blender scripts (backend/vgac/blender/) use its Python interface. Blender's FAQ (https://www.blender.org/support/faq/, checked 2026-11-06) says Python scripts that use that interface, if shared or published, must be made available licensed as GNU GPL. The app is GPL-3.0-or-later, so this is met. This is a reading of Blender's own published position, not legal advice.
- ComfyUI is GPL-3.0 and the app's own node pack (vgac-nodes) runs inside it, so it is GPL-3.0-or-later too. Its source is in this repository (comfy-nodes/vgac-nodes/); copy it into ComfyUI's custom_nodes folder to install it.
- Models are not shipped with the app: each person downloads them and each model's own licence applies to that person. Hunyuan3D (limits on where and how its results may be used, and a 1-million-monthly-users clause) and Anima (model non-commercial) deserve a read before anyone relies on them.

## What you must credit in a game made with these assets

- As recorded, nothing that ends up inside an exported asset needs a credit, except one small thing: the importer, spring-bone script and hair shaders the app copies into your Unity project are MIT and must keep the copyright notice at the top of each file. The animations and hairstyles are CC0 (public domain dedication: free to use with no conditions), and for the models the app uses unless you choose otherwise we found no licence that forbids selling what they make. Some model licences also set terms for what is made: see docs/USING-YOUR-ASSETS.md.
- Crediting is still polite, and this page lists everyone so you can copy it.
- Two exceptions are recorded. Hunyuan3D (the optional second 3D model) is under the Tencent Hunyuan Community Licence, and its licence limits what you do with what it makes: not in the European Union, the United Kingdom or South Korea, and not to improve other AI models. It also has a 1-million-monthly-users clause. Read it before shipping anything made with it. Anima (the anime-style picture model) is a non-commercial model, but what it makes is usable commercially.
- Unity is its own licence (Personal or Pro): the game you build in it falls under Unity's terms, not this app's.

## AI models (the trained files that make pictures and 3D shapes)

These run on your computer. Their files are not part of your game; what they make is.

| Name | What it does here | Author | Licence | Credit required | In your assets |
|---|---|---|---|---|---|
| [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Paints the first concept picture quickly. | Tongyi-MAI (Alibaba) | Apache-2.0 | no | no |
| [Z-Image base](https://huggingface.co/Tongyi-MAI/Z-Image) | Paints the concept picture at higher quality, more slowly. | Tongyi-MAI (Alibaba) | Apache-2.0 | no | no |
| [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Paints quick draft concept pictures and evens out the light in the colours. | Black Forest Labs | Apache-2.0 | no | no |
| [Anima turbo](https://huggingface.co/circlestone-labs/Anima) | Paints anime line-art concept pictures. | circlestone-labs | Non-commercial model, outputs usable commercially (The model is non-commercial; what it makes may be used commercially. Do not sell or host the model itself.) | no | no |
| [Chroma1-HD](https://huggingface.co/lodestones/Chroma1-HD) | Paints loose, painterly concept pictures. | lodestones | Apache-2.0 | no | no |
| [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Edits a picture and draws the side, back and other views of your concept (the turnaround). | Qwen team (Alibaba) | Apache-2.0 | no | no |
| [Marigold V2 albedo LoRA](https://huggingface.co/huawei-bayerlab/marigold-v2-0) | Takes the light out of a copy of the pictures, so the app can even out the pictures themselves. | Huawei Bayer Lab (Marigold V2) | Apache-2.0 (Apache-2.0. Trained on Hypersim (CC BY-SA 3.0); neither model page attaches a condition to the weights or to what they make (read 2026-12-01).) | no | no |
| [Qwen-Image-Edit-2511 multiple-angles LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) | Helps the side-view model turn the character to exact camera angles. | fal | Apache-2.0 | no | no |
| [Qwen-Image-Edit-2511 character turnaround sheet LoRA (tarn59)](https://huggingface.co/tarn59/character_turnaround_sheet_qwen_edit_2511) | Optional: draws all sides of a character in one picture so they match. | tarn59 | Apache-2.0 | no | no |
| [Qwen-Image-Edit-2511 camera-angle LoRA (berkerdooo)](https://huggingface.co/berkerdooo/qwen-image-edit-2511-camera-angle-lora) | Optional: turns the camera around a prop on white, with no shadows. | berkerdooo | Apache-2.0 | no | no |
| [Qwen-Image-Edit-2511 Lightning 4 steps](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) | Lets the side-view model finish each view in 4 passes instead of many. | lightx2v | Apache-2.0 | no | no |
| [Z-Image Turbo Fun ControlNet Union 2.1 (pose control)](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1) | Makes the first picture of a character follow a fixed standing pose, and of a snake or eel a flat S. | Alibaba PAI | Apache-2.0 | no | no |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | Cuts the subject out of its background. | Peng Zheng and co-authors (BiRefNet) | MIT | no | no |
| [4xRealWebPhoto v4 (DAT2)](https://openmodeldb.info/models/4x-RealWebPhoto-v4-dat2) | "Upscale it" on step 1 for photos and the Realistic look: makes a small picture bigger and sharper. | Philip Hofmann (Phhofm) | CC-BY-4.0 (CC BY 4.0 as listed on OpenModelDB (2026-11-10); the upstream release page was not checked. Credit the author.) | yes | no |
| [Real-ESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN) | "Upscale it" on step 1 for painted and drawn looks: makes a small picture bigger and sharper. | Xintao Wang (Real-ESRGAN) | BSD-3-Clause (BSD-3-Clause (the repository licence; OpenModelDB lists the weights the same, 2026-11-10).) | no | no |
| [4x-PBRify UpscalerV4 (wood upscaler)](https://github.com/Kim2091/Kim2091-Models/releases/tag/4x-PBRify_UpscalerV4) | Sharpens wood surface textures to 2048 after they are drawn at 1024. An optional extra. | Kim2091 | CC0-1.0 | no | no |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | Builds the 3D model with its colours from the pictures. The default 3D model. | Microsoft | MIT | no | no |
| [Pixal3D multi-view](https://github.com/TencentARC/Pixal3D) | Optional 3D model that builds the shape and colours from the front, left, back and right pictures together. | Tencent ARC | MIT (Offered only when its files are installed. It loads a DINOv3 image encoder file under Meta's own DINOv3 licence, and MoGe-2 (MIT) to estimate the camera angle.) | no | no |
| Pixal3D native single-view (pixal3d.cpp Q8_0) | Optional native 3D builder that builds the shape and colours from one picture, without ComfyUI. | not recorded | MIT (code, flow and decoder weights); its image encoder dinov3.gguf is under Meta's DINOv3 License | no | no |
| Pixal3D native multi-view (pixal3d.cpp Q8_0) | Optional native 3D builder that builds the shape and colours from the front and back, or all four side pictures, without ComfyUI. | not recorded | MIT (code, flow and decoder weights); its image encoder dinov3.gguf is under Meta's DINOv3 License | no | no |
| [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) | Optional second 3D model that builds the shape from several views. | Tencent | Tencent Hunyuan Community Licence (Tencent community licence, read in full on 2026-11-06: a licence request to Tencent is needed above 1 million monthly users of your products. What it makes may not be used or distributed in the European Union, the United Kingdom or South Korea, or used to improve other AI models (read 2026-11-28; see docs/USING-YOUR-ASSETS.md).) | no | no |
| [SkinToken](https://github.com/VAST-AI-Research/SkinTokens) | Rigs the 3D model: builds its skeleton and works out how the surface follows each bone. | VAST-AI-Research | MIT | no | no |
| [Direct3D-V3 1.1 refine transformer (Ultra Detail)](https://huggingface.co/wushuang98/Direct3D-V3-1.1) | Optional clean-up pass: makes a dense sculpt of the 3D model whose fine detail is baked into the normal map. | Direct3D-V3 authors (wushuang98 on Hugging Face); MLX-layout weights by dgrauet | MIT (Offered only when its files are installed. Refine stage only. Runs in the app's own ComfyUI node, ported from AssetFurnace (Apache-2.0). It reads pictures through Meta's DINOv3 encoder, under Meta's own DINOv3 licence.) | no | no |
| [DINOv3 ViT-H/16+ image encoder (Ultra Detail)](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) | Reads the front picture for the optional Ultra Detail sculpt pass. | Meta (DINOv3) | DINOv3 License (Meta) (DINOv3 License (Meta), gated on Hugging Face: each person accepts it there before getting the files.) | no | no |
| [DINOv3 ViT-L image encoder (TRELLIS.2)](https://github.com/facebookresearch/dinov3) | Reads the picture for the TRELLIS.2 3D builder. | Meta (DINOv3) | DINOv3 License (Meta) (DINOv3 License (Meta). The Comfy-Org copy says MIT for its own files; Meta's terms still apply. Read 2026-11-24.) | no | no |
| [DINOv3 ViT-L image encoder with NAF weights (Pixal3D)](https://github.com/TencentARC/Pixal3D) | Reads the four pictures for the Pixal3D 3D builder. | Meta (DINOv3); NAF weights from Tencent ARC | DINOv3 License (Meta); NAF code Apache-2.0 (DINOv3 License (Meta); NAF code Apache-2.0.) | no | no |
| [Gemma 3 12B text encoder (picture judge)](https://huggingface.co/Comfy-Org/ltx-2) | Optional: lets the app judge its own pictures. | Google | Gemma Terms of Use (Gemma Terms of Use. You accept them yourself; the app never accepts for you.) | no | no |
| [Qwen 3 0.6B base text encoder](https://huggingface.co/circlestone-labs/Anima) | Reads your words for the Anima concept painter. | Qwen team (Alibaba) | Non-commercial model, outputs usable commercially (Non-commercial model; what it makes may be used commercially. Do not sell or host the model file itself.) | no | no |

## Add-ons (LoRAs: small files that steer a model toward a look)

Each one is loaded on top of a model above.

| Name | What it does here | Author | Licence | Credit required | In your assets |
|---|---|---|---|---|---|
| [Lightning LoRA (fast turnaround)](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) | Lets the side-view model (Qwen-Image-Edit) finish each side view in 4 quick passes instead of 40. | lightx2v | Apache-2.0 | no | no |
| [Multiple-angles LoRA (camera angles)](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) | Teaches the side-view model (Qwen-Image-Edit) to turn the camera around your asset for the side and back views. | fal | Apache-2.0 | no | no |
| [Character turnaround sheet LoRA (all sides in one picture)](https://huggingface.co/tarn59/character_turnaround_sheet_qwen_edit_2511) | Draws all five sides of a character in one picture, so the clothes and details match from side to side. | tarn59 | Apache-2.0 | no | no |
| [Camera-angle LoRA (shadow-free prop views)](https://huggingface.co/berkerdooo/qwen-image-edit-2511-camera-angle-lora) | Turns the camera around a prop on a clean white background, with no shadows. | berkerdooo | Apache-2.0 | no | no |
| [Stylised 3D look](https://huggingface.co/artificialguybr/3DRenderStyle-REDMOND-ZIMAGE) | Makes the picture look like a rendered stylised 3D game character or prop. | artificialguybr | Apache-2.0 | no | no |
| [Hand-made clay finish](https://huggingface.co/artificialguybr/ClayAnimation-Redmond-ZIMAGE) | Makes clay pictures look more matte and hand-sculpted. | artificialguybr | Apache-2.0 | no | no |
| [Late-90s low-poly look](https://huggingface.co/artificialguybr/PS1Graphics-Redmond-ZimageTURBO) | Pushes the picture toward a late-1990s low-polygon game model with small blurry textures. | artificialguybr | Apache-2.0 | no | no |
| [Clean cel-shaded finish](https://civitai.com/models/2600268) | Gives pictures crisp two-tone cel shading and bold, readable shapes. | Not_Really_Human | Apache-2.0 | no | no |

## Ready-made data (moves, light pictures)

Files that come with the app. Moves can end up inside your characters.

| Name | What it does here | Author | Licence | Credit required | In your assets |
|---|---|---|---|---|---|
| [Universal Animation Library (Standard)](https://quaternius.com) | The ready-made moves (walk, run, idle and more) your rigged characters can use. | Quaternius | CC0 1.0 | no | yes |
| [Universal Animation Library 2 (Standard)](https://quaternius.com) | More ready-made moves for rigged characters. | Quaternius | CC0 1.0 | no | yes |
| [Mesh2Motion animal clips](https://github.com/Mesh2Motion/mesh2motion-app) | The ready-made walk, run, attack and other moves for four-legged creatures. | Mesh2Motion | CC0 1.0 | no | yes |
| Files copied into your Unity project (VgacSpringBones.cs, VgacHair.shader, VgacHairCutout.shader, VgacImport.cs) | The importer, the spring-bone script and the hair shaders the app puts in your Unity project so the character moves and looks right. | Runtime Forge LLC | MIT (not GPL, on purpose) (Keep the copyright notice at the top of each file. Copies already in a project before 2026-11-06 carry no notice; they are covered by the same MIT terms.) | yes | yes |
| [Light picture: Outdoors (kloofendal_48d_partly_cloudy)](https://polyhaven.com/a/kloofendal_48d_partly_cloudy) | The Outdoors lighting choice in the 3D viewer, the preview picture and the Unity showcase. | Greg Zaal (Poly Haven) | CC0 1.0 | no | no |
| [Light picture: Overcast (overcast_soil)](https://polyhaven.com/a/overcast_soil) | The Overcast lighting choice in the viewer and previews. | Sergej Majboroda (Poly Haven) | CC0 1.0 | no | no |
| [Light picture: Night (dikhololo_night)](https://polyhaven.com/a/dikhololo_night) | The Night lighting choice in the viewer and previews. | Greg Zaal (Poly Haven) | CC0 1.0 | no | no |
| [MediaPipe face landmarker (face_landmarker.task)](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | Finds the eyes and mouth on the picture so the face is painted onto the 3D head in the right place. Lives in the project's runtime/models folder, not in ComfyUI. | Google (MediaPipe) | Apache-2.0 | no | no |
| Hover demo picture (hover_demo.png) | A grey clay hover van the picture editor is shown so that it knows what closed sides and pads look like; made by this app's own tools. | Runtime Forge LLC | GPL-3.0-or-later (the app's own licence) (Drawn with FLUX.2 Klein, listed under models. The editor only reads it; its pixels never reach your picture.) | no | no |

## Hairstyles (the hair library)

The built-in styles are CC0 (public domain dedication). Hairstyles you added yourself are listed with the source and licence you gave. All of them are fitted onto characters you export.

| Name | What it does here | Author | Licence | Credit required | In your assets |
|---|---|---|---|---|---|
| [Hairstyle: Two buns](https://quaternius.com) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Quaternius | CC0-1.0 | no | yes |
| [Hairstyle: Buzz cut](https://quaternius.com) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Quaternius | CC0-1.0 | no | yes |
| [Hairstyle: Buzz cut, rounded hairline](https://quaternius.com) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Quaternius | CC0-1.0 | no | yes |
| [Hairstyle: Shoulder-length, layered](https://quaternius.com) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Quaternius | CC0-1.0 | no | yes |
| [Hairstyle: Short, side-parted with volume](https://quaternius.com) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Quaternius | CC0-1.0 | no | yes |
| [Hairstyle: Short and messy](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Cortu | CC0-1.0 | no | yes |
| [Hairstyle: Straight with a full fringe](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Cortu | CC0-1.0 | no | yes |
| [Hairstyle: Shaggy, shoulder-length](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Cortu | CC0-1.0 | no | yes |
| [Hairstyle: Curly, shoulder-length](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Cortu | CC0-1.0 | no | yes |
| [Hairstyle: Short and spiky](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | Faydaen | CC0-1.0 | no | yes |
| [Hairstyle: Chin-length bob, side parting](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MargaretToigo | CC0-1.0 | no | yes |
| [Hairstyle: Chin-length bob with a fringe](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MargaretToigo | CC0-1.0 | no | yes |
| [Hairstyle: Bob, curled under](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MargaretToigo | CC0-1.0 | no | yes |
| [Hairstyle: Bob, curled under, with a fringe](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MargaretToigo | CC0-1.0 | no | yes |
| [Hairstyle: Inverted bob, longer at the front](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MargaretToigo | CC0-1.0 | no | yes |
| [Hairstyle: Inverted bob with a fringe](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MargaretToigo | CC0-1.0 | no | yes |
| [Hairstyle: Afro](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MakeHuman team (Data Collection AB) | CC0-1.0 | no | yes |
| [Hairstyle: Bob with a side-swept fringe](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MakeHuman team (Data Collection AB) | CC0-1.0 | no | yes |
| [Hairstyle: Long, straight, waist-length](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MakeHuman team (Data Collection AB) | CC0-1.0 | no | yes |
| [Hairstyle: Mid ponytail, swept back](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MakeHuman team (Data Collection AB) | CC0-1.0 | no | yes |
| [Hairstyle: Short, textured](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MakeHuman team (Data Collection AB) | CC0-1.0 | no | yes |
| [Hairstyle: Short with a side-swept fringe](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MakeHuman team (Data Collection AB) | CC0-1.0 | no | yes |
| [Hairstyle: Single braid with a side fringe](http://www.makehumancommunity.org) | A hairstyle you can give a character. It is fitted to the head and exported with the character. | MakeHuman team (Data Collection AB) | CC0-1.0 | no | yes |
| Hairstyle: Long, straight, centre parting | A hairstyle you can give a character. It is fitted to the head and exported with the character. | VGAC | CC0-1.0 | no | yes |
| Hairstyle: High ponytail | A hairstyle you can give a character. It is fitted to the head and exported with the character. | VGAC | CC0-1.0 | no | yes |
| Hairstyle: Top bun | A hairstyle you can give a character. It is fitted to the head and exported with the character. | VGAC | CC0-1.0 | no | yes |

## Tools (outside programs the app calls)

None of these is included in the app.

| Name | What it does here | Author | Licence | Credit required | In your assets |
|---|---|---|---|---|---|
| [Blender](https://www.blender.org/about/license/) | Does the heavy 3D work: cleaning the mesh, fitting hair, building detail levels and collision shapes, and drawing preview renders. | Blender Foundation | GPL-3.0-or-later (a GPL tool; what you make with it is yours) (Called as a separate program; not included in this app.) | no | no |
| [Unity Editor](https://unity.com/legal) | Imports the finished asset in a sandbox project to prove it works, and makes the Unity showcase. | Unity Technologies | Unity Personal or Pro terms (Each person needs their own Unity install and plan; the app does not include Unity. Unity's plans page (checked 2026-11-06) says Personal is for hobbyists and small teams and Pro is required above 200,000 dollars in annual revenue or funding. Your game falls under Unity's terms for the plan you use.) | no | no |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | The engine that runs every AI model on your graphics card. The app sends it a recipe and gets the picture or 3D model back. Its built-in parts also supply the nodes used for the 3D steps and the picture check. | Comfy Org and contributors | GPL-3.0 (Called over its local web address; not included in this app.) | no | no |
| [ComfyUI-SkinToken](https://github.com/Rizzlord/ComfyUI-SkinToken) | The ComfyUI add-on (custom node pack) that lets ComfyUI run the SkinToken rigging model. | Rizzlord | not confirmed (The pack has no licence file and says to read the SkinTokens project's terms, which are MIT. Not confirmed as its own licence.) | no | no |
| vgac-nodes (VGACLoadTrimesh, VGACSaveTrimesh, VGACTrellisShapeDecode, VGACTrellisTextureDecode) | ComfyUI nodes written for this app. Two load and save 3D files. Two turn the 3D model's data into its shape and colours, in pieces when the whole would not fit the graphics card's memory. | This project | GPL-3.0-or-later (chosen) (Your own code, runs inside ComfyUI. Source: comfy-nodes/vgac-nodes/ in this repository (a copy lives in the ComfyUI install). Working in pieces follows an idea from Aero-Ex's ComfyUI-Trellis2-TiledDecode (stated MIT); none of its code is used.) | no | no |
| [Gemma 3 12B (instruction tuned)](https://ai.google.dev/gemma/terms) | The local vision model that looks at pictures and judges them for the review checks and hairstyle choice. Runs inside ComfyUI. | Google DeepMind | Gemma Terms of Use (Google's own terms, with a Prohibited Use Policy) (Google states it claims no rights in what you generate with it. The terms must be accepted by whoever downloads the model.) | no | no |

## Software libraries (code the app is built from)

Their licence notices must travel with the app if you pass it on.

| Name | What it does here | Author | Licence | Credit required | In your assets |
|---|---|---|---|---|---|
| [MediaPipe (Python package)](https://github.com/google-ai-edge/mediapipe) | Reads the eyes and mouth on a face picture, on the computer's processor, for placing the face on the 3D head. | Google | Apache-2.0 | no | no |
| [scikit-image (marching cubes case table)](https://github.com/scikit-image/scikit-image) | The lookup table the Ultra Detail pass uses to turn its sculpt into triangles, copied into the node pack. | the scikit-image team | BSD-3-Clause | no | no |
| [FastAPI](https://fastapi.tiangolo.com) | The web server framework behind the app's backend. | Sebastian Ramirez | MIT | no | no |
| [Uvicorn](https://www.uvicorn.org) | Runs the backend and serves it to the browser. | Encode | BSD-3-Clause | no | no |
| [SQLAlchemy](https://www.sqlalchemy.org) | Keeps your projects, assets and versions in the local database. | Mike Bayer and contributors | MIT | no | no |
| [Pydantic](https://docs.pydantic.dev) | Checks that the data the app handles has the right shape. | Samuel Colvin and contributors | MIT | no | no |
| [HTTPX](https://www.python-httpx.org) | Lets the backend talk to ComfyUI over its local address. | Encode | BSD-3-Clause | no | no |
| [websockets](https://websockets.readthedocs.io) | The live-updates channel between ComfyUI and the app. | Aymeric Augustin and contributors | BSD-3-Clause | no | no |
| [PyYAML](https://pyyaml.org) | Reads the app's recipe and settings files. | Kirill Simonov and contributors | MIT | no | no |
| [Pillow](https://python-pillow.org) | Opens, resizes and saves pictures. | Jeffrey A. Clark and contributors | MIT-CMU | no | no |
| [psutil](https://github.com/giampaolo/psutil) | Reads how much memory and processor the computer has free. | Giampaolo Rodola | BSD-3-Clause | no | no |
| [trimesh](https://trimesh.org) | Reads, checks and repairs 3D mesh files. | Michael Dawson-Haggerty | MIT | no | no |
| [NumPy](https://numpy.org) | The number-crunching behind mesh and picture measurements. | NumPy developers | BSD-3-Clause | no | no |
| [SciPy](https://scipy.org) | Solves the soft-body motion (belly, hair, tail wobble) baked into a character's moves. | SciPy developers | BSD-3-Clause | no | no |
| [image-to-3dlab (AssetFurnace)](https://github.com/Bingeljell/image-to-3dlab) | Code ported into the app: the soft motion solver, the native Pixal3D runner, the Ultra Detail node, the winding fix, cut-out polish, 3D print, Roblox and GLB compression exports, prop sheet splitting and the job guard (each file names its source). | Bingeljell and image-to-3dlab contributors | Apache-2.0 (its NOTICE asks for credit with a link to the repository) | yes | no |
| [CoACD](https://github.com/SarahWeiii/CoACD) | Builds the simple collision shapes (colliders) around a 3D model. | Xinyue Wei and co-authors | MIT | no | no |
| [pytest](https://pytest.org) | Runs the app's own automatic tests (development only). | pytest developers | MIT | no | no |
| [React](https://react.dev) | Draws every screen of the app. | Meta and contributors | MIT | no | no |
| [React DOM](https://react.dev) | Puts the React screens in the browser window. | Meta and contributors | MIT | no | no |
| [React Router](https://reactrouter.com) | Moves between pages (Projects, Gallery, Credits and so on). | Remix Software | MIT | no | no |
| [three.js](https://threejs.org) | Shows your 3D model in the viewer. | mrdoob and contributors | MIT | no | no |
| [Vite](https://vite.dev) | Builds and serves the app's screens (development and build only). | Evan You and contributors | MIT | no | no |
| [Vite React plugin (@vitejs/plugin-react)](https://github.com/vitejs/vite-plugin-react) | Lets Vite build the React screens. | Vite team | MIT | no | no |
| [oxlint](https://oxc.rs) | Checks the screen code for mistakes (development only). | Oxc project | MIT | no | no |
| [TypeScript](https://www.typescriptlang.org) | Type-checks the screen code (development only). | Microsoft | Apache-2.0 | no | no |
| [Electron](https://www.electronjs.org) | The desktop window the app opens in. | OpenJS Foundation and contributors | MIT | no | no |
| [electron-builder](https://www.electron.build) | Packs the desktop app into an installer. | Vladimir Krivosheev and contributors | MIT | no | no |

Generated by tools/make_credits.py from backend/vgac/data/credits.yaml, models.yaml, addons.yaml and the hair library catalogue. Do not edit by hand.
