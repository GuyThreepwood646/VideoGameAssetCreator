"""The item finder's worker runs the SAM image encoder once per picture, not once per box, and writes the same results.

The finder's models are replaced by small fakes whose answers depend only on the picture's pixels and the box, so the
tests run the real worker code (glow, sign and hair) on made-up pictures without the model files. The digests in
EXPECTED_DIGESTS were taken from the worker before its picture cache was added, on the same pictures and fakes.
"""
import contextlib
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

from vgac import finder_worker

VIEW_SIZE = (64, 48)


def _fake_torch():
    """The worker imports torch for its no-grad blocks; the fakes need none of it."""
    torch = types.ModuleType("torch")
    torch.no_grad = contextlib.nullcontext
    return torch

# Made-up detections per picture: the phrase text the worker sends -> [(score, [x0, y0, x1, y1]), ...].
SCRIPTS = [
    {
        "neon sign.": [(0.9, [4, 4, 30, 14]), (0.5, [4, 4, 30, 14])],
        "lit window.": [(0.8, [36, 20, 44, 30]), (0.6, [48, 4, 58, 12])],
        "shop sign.": [(0.7, [6, 30, 40, 40])],
        "signboard.": [(0.6, [6, 30, 40, 40])],
        "glowing light.": [(0.7, [50, 30, 56, 36])],
        "lantern . lamp . candle . light bulb . fire.": [(0.5, [20, 2, 26, 8])],
        "shelf of bottles.": [(0.5, [2, 40, 20, 47])],
        "vending machine.": [],
        "hair.": [(0.8, [10, 2, 40, 30])],
    },
    {
        "neon sign.": [(0.8, [10, 10, 40, 20])],
        "lit window.": [(0.9, [2, 2, 12, 12]), (0.7, [16, 2, 26, 12]), (0.6, [30, 2, 40, 12])],
        "signboard.": [(0.4, [20, 30, 50, 44])],
        "glowing light.": [(0.9, [40, 4, 46, 10])],
        "lit screen . hologram . visor . thruster . laser.": [(0.6, [54, 30, 60, 40])],
        "vending machine.": [(0.5, [44, 26, 60, 46])],
    },
    {
        "lit window.": [(0.85, [8, 8, 20, 22])],
        "shop sign.": [(0.5, [30, 6, 58, 18])],
        "hair.": [(0.9, [6, 6, 30, 40])],
    },
]


def _picture(seed: int) -> Image.Image:
    """A made-up picture: grey noise with bright and coloured rectangles, so the brightness and warmth tests decide something."""
    rng = np.random.default_rng(seed)
    W, H = VIEW_SIZE
    img = (rng.random((H, W, 3)) * 0.35 + 0.2).astype(np.float32)
    for x0, y0, x1, y1, colour in ((4, 4, 30, 14, (1.0, 0.95, 0.9)), (36, 20, 44, 30, (1.0, 0.7, 0.2)),
                                   (10, 30, 34, 40, (0.9, 0.9, 0.95)), (2, 2, 12, 12, (0.95, 0.85, 0.3))):
        img[y0:y1, x0:x1] = colour
    return Image.fromarray((img * 255).astype(np.uint8))


class _Enc(dict):
    """A processor's output: a dict whose keys can also be read as attributes."""

    def __getattr__(self, name):
        return self[name]


class _Arr:
    """A tensor stand-in: numpy values with tolist() and numpy()."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def tolist(self):
        return self.a.tolist()

    def numpy(self):
        return self.a

    @property
    def ndim(self):
        return self.a.ndim

    def __getitem__(self, k):
        return _Arr(self.a[k])


class FakeGroundingProcessor:
    def __call__(self, images, text, return_tensors=None):
        return _Enc(input_ids=text)

    def post_process_grounded_object_detection(self, out, input_ids, threshold, text_threshold, target_sizes):
        rows = [(s, b) for s, b in out["script"] if s >= threshold]
        scores = np.array([s for s, _ in rows], float)
        boxes = np.array([b for _, b in rows], float).reshape(-1, 4)
        return [{"scores": _Arr(scores), "boxes": _Arr(boxes)}]


class FakeGroundingModel:
    def __init__(self):
        self.script = {}

    def __call__(self, input_ids=None, **kw):
        return {"script": self.script.get(input_ids, [])}


class FakeSamProcessor:
    def __call__(self, images=None, input_boxes=None, original_sizes=None, return_tensors=None):
        out = _Enc()
        if images is not None:
            out["pixel_values"] = (np.asarray(images, np.float32) / 255.0).transpose(2, 0, 1)
            out["original_sizes"] = [[images.size[1], images.size[0]]]
        else:
            out["original_sizes"] = original_sizes
        if input_boxes is not None:
            out["input_boxes"] = np.asarray(input_boxes, float)
        return out

    def post_process_masks(self, pred_masks, original_sizes):
        return [[_Arr(np.asarray(pred_masks)[0, 0] > 0)]]


class FakeSamModel:
    """A mask is the part of its box where the picture is bright. The encoder counts its calls."""

    def __init__(self):
        self.encoder_calls = 0

    def get_image_embeddings(self, pixel_values):
        self.encoder_calls += 1
        return [np.asarray(pixel_values, np.float32) * 2.0 + 1.0]

    def __call__(self, pixel_values=None, image_embeddings=None, input_boxes=None, original_sizes=None, multimask_output=True):
        emb = self.get_image_embeddings(pixel_values)[0] if pixel_values is not None else np.asarray(image_embeddings[0])
        _, H, W = emb.shape
        x0, y0, x1, y1 = np.asarray(input_boxes)[0, 0]
        ys, xs = np.mgrid[0:H, 0:W]
        inside = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        bright = emb.mean(0) > 1.6
        pred = (inside & bright).astype(np.float32) * 2.0 - 1.0
        return types.SimpleNamespace(pred_masks=pred.reshape(1, 1, 1, H, W))


def _run_all_modes(module, work: Path, sam: FakeSamModel, monkeypatch):
    """glow, sign and hair on each made-up picture, each in its own folder under `work`."""
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    grounding = FakeGroundingModel()
    models = finder_worker.Models(FakeGroundingProcessor(), grounding, FakeSamProcessor(), sam)
    monkeypatch.setattr(module, "load_models", lambda models_dir: models)
    for i, script in enumerate(SCRIPTS):
        grounding.script = script
        glow_dir = work / f"glow_{i}"
        glow_dir.mkdir()
        _picture(i).save(glow_dir / "view_0.png")
        module.run_glow(str(glow_dir), 1, "unused")
        sign_dir = work / f"sign_{i}"
        sign_dir.mkdir()
        _picture(i).save(sign_dir / "view_0.png")
        module.run_sign(str(sign_dir), 1, "unused", 0)
        hair_dir = work / f"hair_{i}"
        hair_dir.mkdir()
        _picture(i).save(hair_dir / "back_color.png")
        module.run_hair(str(hair_dir), "hair", "unused", ["back"])


def _digest_folder(folder: Path) -> dict:
    """One digest per result file: arrays by dtype, shape and bytes, json by its canonical text. Zip timestamps are left out."""
    out = {}
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix not in (".npy", ".npz", ".json"):
            continue
        h = hashlib.sha256()
        if p.suffix == ".json":
            h.update(json.dumps(json.loads(p.read_text(encoding="utf-8")), sort_keys=True).encode())
        elif p.suffix == ".npy":
            a = np.load(p)
            h.update(f"{a.dtype}{a.shape}".encode() + np.ascontiguousarray(a).tobytes())
        else:
            with np.load(p) as z:
                for k in sorted(z.files):
                    a = z[k]
                    h.update(f"{k}{a.dtype}{a.shape}".encode() + np.ascontiguousarray(a).tobytes())
        out[p.relative_to(folder).as_posix()] = h.hexdigest()
    return out


# Digests of the worker's result files before the picture cache (from _run_all_modes on SCRIPTS and the fakes above).
EXPECTED_DIGESTS = {
    "glow_0/glow_report.json": "b6c4b43bef72aead11ec0be0b71e97e7f1500c15795f8bff660887ed8787f3ad",
    "glow_0/view_0_gain.npy": "9cb449736ca13cd8103c7b78ef7f29e3f5862a4196d282bddf53f7e207d82a38",
    "glow_0/view_0_gain_named.npy": "9cb449736ca13cd8103c7b78ef7f29e3f5862a4196d282bddf53f7e207d82a38",
    "glow_0/view_0_light.npy": "a09560964670dd19f21b754b89dd8511a53a24cbc1167ec51033913a42f64f1e",
    "glow_0/view_0_parts.npz": "8e8c6ce36fb539d03706588fcda5cea48c7b592b344d0c9268b96f25a67bc1c2",
    "glow_1/glow_report.json": "121774733506f0b2d1ba3738dfcf5db89e5e68af058d04efd2db38e8ad6e64e5",
    "glow_1/view_0_gain.npy": "8ef48cc41a09a91bd367f2992f2321d79a5db0db9b278db947adb28e6b628f4b",
    "glow_1/view_0_gain_named.npy": "8ef48cc41a09a91bd367f2992f2321d79a5db0db9b278db947adb28e6b628f4b",
    "glow_1/view_0_light.npy": "a09560964670dd19f21b754b89dd8511a53a24cbc1167ec51033913a42f64f1e",
    "glow_1/view_0_parts.npz": "43b7c6a0cc68765332b0d77a7cd21b54945518192efad0b47a479bef4f292c20",
    "glow_2/glow_report.json": "60338d7621287af3e64ab74bf07073b05c47427bfcc276b72c510a5fe46c0ff6",
    "glow_2/view_0_gain.npy": "4044cc9a789f52b2470f413c822e7b8ae60495e7850edcb9dcea9930dcf9721e",
    "glow_2/view_0_gain_named.npy": "4044cc9a789f52b2470f413c822e7b8ae60495e7850edcb9dcea9930dcf9721e",
    "glow_2/view_0_light.npy": "a09560964670dd19f21b754b89dd8511a53a24cbc1167ec51033913a42f64f1e",
    "glow_2/view_0_parts.npz": "d5c5a9c5de913676a9656676057e54f58811c4afdc30512cd526a0291b42236f",
    "hair_0/back_mask.npy": "960469146ff3f5c37399824999982e4e4345d1e8697525a255e7734627c1202c",
    "hair_0/detection.json": "c38b3920ea630a5939c1cb3488cf40e5a77c7ebab061dacef17de6b852e94991",
    "hair_1/back_mask.npy": "34d637371ef5e9c21cc893c1b53c7c867dd7312049d90654ad0e605422ac9651",
    "hair_1/detection.json": "74614561a8152fcfd2ee7236c786556f7c8c3aea18d5384a74da18bdabf81f5c",
    "hair_2/back_mask.npy": "909293d051be47e3ac02f2a57300a9da7c49840142d97bd36dc2d711b66548a6",
    "hair_2/detection.json": "a761f0e693ed721f363e90aed6f43e3887809422945558d5b33709c0d3ba93ff",
    "sign_0/panel_report.json": "b0457e1a8ecbda79f155dbaaa1e73268cce8d6e03db35ca2f8c027e47b436b84",
    "sign_0/sign_report.json": "06148ed57228ddd58a7dbc461ce7895bfd2dcbd6175f43e5a737eb98d06c9d20",
    "sign_0/view_0_panels.npy": "ce8723839a6cd153062f49f1c9dc987af0289e5755dd6bbf8a785f10ebafed02",
    "sign_0/view_0_sign.npy": "f2cf2e1c4b9c502a9f84a090691f404706ec241374c2049355a380e6a8738b09",
    "sign_1/panel_report.json": "e4493b17a98f3057594eb0d65e5ad753c6031ddfda4ceddcb93a662c59c3df08",
    "sign_1/sign_report.json": "29d035700bbf42e813ade091e853e5b5471d7424074f1f4b7b487a1aff604417",
    "sign_1/view_0_panels.npy": "1626a165cd626e20465b48f3bd2a39832591a824b9c3af74b64995dff84115b5",
    "sign_1/view_0_sign.npy": "c6f70d437a9cb72c46dca522a33d1d836893e5cc49999de775dac250793d2a06",
    "sign_2/panel_report.json": "e467e4ad3758391c6dbb7edfe099dabd47f5d32c6dae594f8d225e132dca48ce",
    "sign_2/sign_report.json": "ef1138545746befc3ef85414fc504ed60898748dd90d142134c6638b4be55f34",
    "sign_2/view_0_panels.npy": "b9a432cb95bddc932b2ec5beab9176a97191a12ebf3384149ad1083eb5791477",
    "sign_2/view_0_sign.npy": "b3b62a42042b37eb3e368a0880987e45e2b5e776a8b9b1ff9277f46fd3a51d97",
}


def test_results_match_the_worker_before_the_picture_was_cached(tmp_path, monkeypatch):
    work = tmp_path / "results"
    work.mkdir()
    _run_all_modes(finder_worker, work, FakeSamModel(), monkeypatch)
    got = _digest_folder(work)
    assert len(got) >= 3 * len(SCRIPTS), "the worker wrote too few result files"
    assert got == EXPECTED_DIGESTS


def test_the_encoder_runs_once_for_a_picture_with_many_boxes(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    sam = FakeSamModel()
    glow_dir = tmp_path / "glow"
    glow_dir.mkdir()
    _picture(0).save(glow_dir / "view_0.png")
    grounding = FakeGroundingModel()
    grounding.script = SCRIPTS[0]
    models = finder_worker.Models(FakeGroundingProcessor(), grounding, FakeSamProcessor(), sam)
    monkeypatch.setattr(finder_worker, "load_models", lambda models_dir: models)
    finder_worker.run_glow(str(glow_dir), 1, "unused")
    assert sam.encoder_calls == 1


def test_release_drops_the_embeddings_and_the_next_box_encodes_again(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    sam = FakeSamModel()
    models = finder_worker.Models(FakeGroundingProcessor(), FakeGroundingModel(), FakeSamProcessor(), sam)
    pic = finder_worker.SamPicture(models, _picture(0))
    box = [4, 4, 30, 14]
    finder_worker.segment(models, pic, box)
    finder_worker.segment(models, pic, box)
    assert sam.encoder_calls == 1
    pic.release()
    assert pic._embeddings is None and pic._original_sizes is None
    finder_worker.segment(models, pic, box)
    assert sam.encoder_calls == 2
