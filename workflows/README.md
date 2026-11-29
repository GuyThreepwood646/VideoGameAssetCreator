# workflows

ComfyUI API-format JSON graphs, one file per graph, as `POST /prompt` accepts them. They are written from the
graph builders in `backend/vgac/graphs/` with default parameters by

    cd backend
    .venv\Scripts\python -m vgac.workflows

and are reference copies: the backend builds graphs in code at run time (prompt, seed, input image name and
output prefix substituted), so edit the builder and regenerate rather than editing these files.
`backend/tests/test_graphs.py` checks that the files match the builders.

| File | Builder | Instance |
|---|---|---|
| `zimage_concept.json` | `graphs.concept.zimage_graph` | B |
| `zbase_concept.json`, `klein_concept.json`, `anima_concept.json`, `chroma_concept.json` | `graphs.concept.*` | B |
| `qwen_angles.json` | `graphs.qwen_edit.angle_graph` | B |
| `qwen_edit.json` | `graphs.qwen_edit.edit_graph` (angles LoRA removed) | B |
| `birefnet_cutout.json` | `graphs.birefnet.cutout_graph` | B |
| `trellis_convert.json` | `graphs.trellis.convert_graph` | A |
| `hy3d_mv.json` | `graphs.hy3d.hy3d_graph` | A |
| `skintoken_rig.json` | `graphs.skintoken.rig_graph` | B (A when B is off) |
| `material_surface.json` | `graphs.material.t2i_graph` | B |
| `judge_local.json` | `graphs.judge.judge_graph` | B |

Model file names use the Windows subfolders of this machine's ComfyUI model folders (for example
`Z-Image\z_image_turbo_int8_convrot.safetensors`).
