# Third-party notices

Every package that ships with Video Game Asset Creator, with its licence, read from the installed Python packages in backend/.venv and from the lock files of frontend/ and desktop/. Names and licence identifiers only; each package carries its own full licence text (in its folder or on its project page). Keep this file with the app when you share it. This is information, not legal advice.

## Code ported from other projects

### image-to-3dlab (AssetFurnace)

Copyright 2026 Bingeljell and image-to-3dlab contributors. https://github.com/Bingeljell/image-to-3dlab. Licensed under the Apache License, Version 2.0 (full text and its NOTICE in backend/vgac/softbody/LICENSE and NOTICE). Its NOTICE asks anyone who builds on it and shares the result to keep the notice and credit image-to-3dlab with a link to the repository; that is this entry.

Ported and changed for VGAC, each file naming its source at the top: backend/vgac/softbody/, winding.py, surface_calm.py, gauges.py, glb_compress.py, print_export.py, roblox_export.py, leg_check.py, job_object.py, hero_face.py, propsheet.py, pixal3d_native.py, ultra_detail.py, blender/split_props.py, the cut-out functions fill_inner_holes and clean_edges in imaging.py, and the Ultra Detail node in comfy-nodes/vgac-nodes. Model weights are not part of this code: each keeps its own licence (backend/vgac/data/models.yaml).

## Python packages (backend)

| Package | Version | Licence |
|---|---|---|
| absl-py | 2.5.1 | Apache-2.0 |
| annotated-doc | 0.0.5 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| certifi | 2026.10.23 | MPL-2.0 |
| cffi | 2.1.1 | MIT-0 |
| click | 8.5.0 | BSD-3-Clause |
| coacd | 1.0.14 | MIT |
| colorama | 0.4.6 | BSD License |
| contourpy | 1.4.0 | BSD-3-Clause |
| cycler | 0.12.1 | BSD License |
| fastapi | 0.162.0 | MIT |
| flatbuffers | 25.12.19 | Apache 2.0 |
| fonttools | 4.68.0 | MIT |
| h11 | 0.16.0 | MIT |
| httpcore | 1.0.9 | BSD-3-Clause |
| httptools | 0.9.0 | MIT |
| httpx | 0.28.1 | BSD-3-Clause |
| idna | 3.20 | BSD-3-Clause |
| kiwisolver | 1.5.1 | BSD License |
| matplotlib | 3.11.2 | Python Software Foundation License |
| mediapipe | 1.2.3 | Apache 2.0 |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| opencv-contrib-python | 5.0.0.93 | Apache 2.0 |
| opentelemetry-api | 1.45.2 | Apache-2.0 |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause |
| pillow | 13.0.0 | MIT-CMU |
| psutil | 7.2.2 | BSD-3-Clause |
| pycparser | 3.12 | BSD-3-Clause |
| pydantic | 2.14.2 | MIT |
| pydantic_core | 2.50.2 | MIT |
| pyparsing | 3.3.3 | MIT |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| python-dotenv | 1.2.4 | BSD-3-Clause |
| PyYAML | 6.0.3 | MIT |
| scipy | 1.18.1 | BSD License |
| sounddevice | 0.5.6 | MIT |
| SQLAlchemy | 2.1.8 | MIT |
| starlette | 1.10.0 | BSD-3-Clause |
| trimesh | 5.2.0 | MIT License |
| typing-inspection | 0.4.4 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| tzdata | 2026.6 | Apache-2.0 |
| uvicorn | 0.54.0 | BSD-3-Clause |
| watchfiles | 1.3.0 | MIT |
| websockets | 17.4 | BSD-3-Clause |

## JavaScript packages in the frontend build

| Package | Version | Licence |
|---|---|---|
| @dimforge/rapier3d-compat | 0.12.0 | Apache-2.0 |
| @tweenjs/tween.js | 23.1.3 | MIT |
| cookie | 1.1.1 | MIT |
| fflate | 0.8.3 | MIT |
| meshoptimizer | 1.1.1 | MIT |
| react | 19.3.1 | MIT |
| react-dom | 19.3.1 | MIT |
| react-router | 7.18.5 | MIT |
| scheduler | 0.28.0 | MIT |
| set-cookie-parser | 2.7.3 | MIT |
| three | 0.187.0 | MIT |
| three-mesh-bvh | 0.9.18 | MIT (source: https://github.com/gkjohnson/three-mesh-bvh; the lock file states no licence) |

## Desktop launcher

The launcher packs Electron, which ships Chromium and Node.js; Electron's own licence files (LICENSE and LICENSES.chromium.html) travel inside every build it makes. Electron is MIT. Nothing else in desktop/ is shipped.

## Item finder environment (optional)

The suggested worn-item finder runs in its own Python environment, set up by setup\Setup-ItemFinder.ps1 from setup/finder-requirements.txt (pinned versions). It is installed only when you set up the finder.

| Package | Version | Licence |
|---|---|---|
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| colorama | 0.4.6 | BSD License |
| filelock | 4.2.4 | MIT |
| fsspec | 2026.9.0 | BSD-3-Clause |
| h11 | 0.16.0 | MIT |
| hf-xet | 1.8.0 | Apache-2.0 |
| httpcore2 | 2.16.2 | BSD-3-Clause |
| httpx2 | 2.16.2 | BSD-3-Clause |
| huggingface_hub | 2.4.0 | Apache-2.0 |
| idna | 3.20 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD License |
| markdown-it-py | 4.3.0 | MIT License |
| MarkupSafe | 3.0.3 | BSD-3-Clause |
| mdurl | 0.1.2 | MIT License |
| mpmath | 1.3.0 | BSD |
| networkx | 3.7 | BSD-3-Clause |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pillow | 13.0.0 | MIT-CMU |
| pydantic | 2.14.4 | MIT |
| pydantic_core | 2.50.5 | MIT |
| Pygments | 2.21.0 | BSD-2-Clause |
| PyYAML | 6.0.4 | MIT |
| regex | 2026.11.24 | Apache-2.0 AND CNRI-Python |
| rich | 15.0.0 | MIT |
| safetensors | 0.8.0 | Apache Software License |
| setuptools | 78.1.0 | MIT License |
| shellingham | 1.5.4 | ISC License |
| sympy | 1.14.0 | BSD |
| timm | 1.0.31 | Apache-2.0 |
| tokenizers | 0.23.3 | Apache Software License |
| torch | 2.15.0+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| torchvision | 0.29.2 | BSD |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| transformers | 5.24.1 | Apache 2.0 License |
| truststore | 0.10.5 | MIT |
| typer | 0.29.2 | MIT |
| typing-inspection | 0.4.5 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |

## Used to build or test, not shipped

Python (tests only)

| Package | Version | Licence |
|---|---|---|
| execnet | 2.1.2 | MIT |
| iniconfig | 2.3.1 | MIT |
| pluggy | 1.7.0 | MIT |
| Pygments | 2.21.0 | BSD-2-Clause |
| pytest | 9.2.0 | MIT |
| pytest-xdist | 3.8.0 | MIT |

Frontend build tools and type definitions

| Package | Version | Licence |
|---|---|---|
| @oxc-project/types | 0.156.0 | MIT |
| @oxlint/binding-android-arm-eabi | 1.91.0 | MIT |
| @oxlint/binding-android-arm64 | 1.91.0 | MIT |
| @oxlint/binding-darwin-arm64 | 1.91.0 | MIT |
| @oxlint/binding-darwin-x64 | 1.91.0 | MIT |
| @oxlint/binding-freebsd-x64 | 1.91.0 | MIT |
| @oxlint/binding-linux-arm-gnueabihf | 1.91.0 | MIT |
| @oxlint/binding-linux-arm-musleabihf | 1.91.0 | MIT |
| @oxlint/binding-linux-arm64-gnu | 1.91.0 | MIT |
| @oxlint/binding-linux-arm64-musl | 1.91.0 | MIT |
| @oxlint/binding-linux-ppc64-gnu | 1.91.0 | MIT |
| @oxlint/binding-linux-riscv64-gnu | 1.91.0 | MIT |
| @oxlint/binding-linux-riscv64-musl | 1.91.0 | MIT |
| @oxlint/binding-linux-s390x-gnu | 1.91.0 | MIT |
| @oxlint/binding-linux-x64-gnu | 1.91.0 | MIT |
| @oxlint/binding-linux-x64-musl | 1.91.0 | MIT |
| @oxlint/binding-openharmony-arm64 | 1.91.0 | MIT |
| @oxlint/binding-win32-arm64-msvc | 1.91.0 | MIT |
| @oxlint/binding-win32-ia32-msvc | 1.91.0 | MIT |
| @oxlint/binding-win32-x64-msvc | 1.91.0 | MIT |
| @rolldown/binding-android-arm-eabi | 1.2.16 | MIT |
| @rolldown/binding-android-arm64 | 1.2.16 | MIT |
| @rolldown/binding-darwin-arm64 | 1.2.16 | MIT |
| @rolldown/binding-darwin-x64 | 1.2.16 | MIT |
| @rolldown/binding-freebsd-x64 | 1.2.16 | MIT |
| @rolldown/binding-linux-arm-gnueabihf | 1.2.16 | MIT |
| @rolldown/binding-linux-arm64-gnu | 1.2.16 | MIT |
| @rolldown/binding-linux-arm64-musl | 1.2.16 | MIT |
| @rolldown/binding-linux-ppc64-gnu | 1.2.16 | MIT |
| @rolldown/binding-linux-s390x-gnu | 1.2.16 | MIT |
| @rolldown/binding-linux-x64-gnu | 1.2.16 | MIT |
| @rolldown/binding-linux-x64-musl | 1.2.16 | MIT |
| @rolldown/binding-openharmony-arm64 | 1.2.16 | MIT |
| @rolldown/binding-win32-arm64-msvc | 1.2.16 | MIT |
| @rolldown/binding-win32-x64-msvc | 1.2.16 | MIT |
| @rolldown/pluginutils | 1.0.1 | MIT |
| @types/node | 24.19.2 | MIT |
| @types/react | 19.3.0 | MIT |
| @types/react-dom | 19.3.0 | MIT |
| @types/stats.js | 0.17.4 | MIT |
| @types/three | 0.187.0 | MIT |
| @types/webxr | 0.5.24 | MIT |
| @typescript/typescript-aix-ppc64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-darwin-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-darwin-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-freebsd-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-freebsd-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-arm | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-loong64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-mips64el | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-ppc64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-riscv64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-s390x | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-netbsd-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-netbsd-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-openbsd-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-openbsd-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-sunos-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-win32-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-win32-x64 | 7.0.2 | Apache-2.0 |
| @vitejs/plugin-react | 6.2.1 | MIT |
| csstype | 3.2.3 | MIT |
| detect-libc | 2.1.2 | Apache-2.0 |
| fdir | 6.5.0 | MIT |
| fsevents | 2.3.3 | MIT |
| lightningcss | 1.33.0 | MPL-2.0 |
| lightningcss-android-arm64 | 1.33.0 | MPL-2.0 |
| lightningcss-darwin-arm64 | 1.33.0 | MPL-2.0 |
| lightningcss-darwin-x64 | 1.33.0 | MPL-2.0 |
| lightningcss-freebsd-x64 | 1.33.0 | MPL-2.0 |
| lightningcss-linux-arm-gnueabihf | 1.33.0 | MPL-2.0 |
| lightningcss-linux-arm64-gnu | 1.33.0 | MPL-2.0 |
| lightningcss-linux-arm64-musl | 1.33.0 | MPL-2.0 |
| lightningcss-linux-x64-gnu | 1.33.0 | MPL-2.0 |
| lightningcss-linux-x64-musl | 1.33.0 | MPL-2.0 |
| lightningcss-win32-arm64-msvc | 1.33.0 | MPL-2.0 |
| lightningcss-win32-x64-msvc | 1.33.0 | MPL-2.0 |
| nanoid | 3.3.20 | MIT |
| oxlint | 1.91.0 | MIT |
| picocolors | 1.1.1 | ISC |
| picomatch | 4.0.7 | MIT |
| postcss | 8.5.32 | MIT |
| rolldown | 1.2.16 | MIT |
| source-map-js | 1.2.2 | BSD-3-Clause |
| tinyglobby | 0.2.17 | MIT |
| typescript | 7.0.2 | Apache-2.0 |
| undici-types | 7.24.6 | MIT |
| vite | 8.3.5 | MIT |

Desktop build tools (electron-builder and what it pulls in): 283 packages, listed in desktop/package-lock.json.

## Downloaded AI models with their own terms

These model files are not part of the app. The app downloads them for you, and the terms below are the owner's. Where a row says on your acceptance, the download waits until you accept the terms yourself.

| Model | Owner | Licence | Source | How it arrives |
|---|---|---|---|---|
| DINOv3 ViT-L image encoder (TRELLIS.2) | Meta | DINOv3 License (Meta) | https://huggingface.co/Comfy-Org/TRELLIS.2 | On your acceptance (DINOv3 gate); licence text https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md |
| DINOv3 ViT-L image encoder with NAF weights (Pixal3D) | Meta | DINOv3 License (Meta); NAF code Apache-2.0 | https://github.com/TencentARC/Pixal3D | On your acceptance (DINOv3 gate); licence text https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md |
| Gemma 3 12B text encoder (picture judge) | Google | Gemma Terms of Use and Prohibited Use Policy | https://huggingface.co/Comfy-Org/ltx-2 | On your acceptance (Gemma gate); terms https://ai.google.dev/gemma/terms |
| Anima Turbo v1.1 | circlestone-labs | Non-commercial model; what it makes may be used commercially | https://huggingface.co/circlestone-labs/Anima | On your acceptance (Anima gate) |
| Qwen 3 0.6B text encoder (Anima) | Qwen team (Alibaba) | Non-commercial model; what it makes may be used commercially | https://huggingface.co/circlestone-labs/Anima | On your acceptance (Anima gate) |
| Hunyuan3D-2mv (optional 3D model) | Tencent | Tencent Hunyuan Community Licence | https://huggingface.co/tencent/Hunyuan3D-2mv | On your acceptance (Hunyuan gate); licence https://huggingface.co/tencent/Hunyuan3D-2mv/blob/main/LICENSE |
| 4xRealWebPhoto v4 (DAT2) upscaler | Philip Hofmann (Phhofm) | CC-BY-4.0 (attribution required) | https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2 | Downloaded by the app; credit the author |

Generated by tools/make_credits.py. Do not edit by hand.
