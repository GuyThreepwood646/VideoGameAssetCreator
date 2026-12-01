"""The setup check must not hold up the rest of the app: what it reads is parsed once and kept until it changes, the slow
part runs off the event loop, and requests that come together share one check. Every ComfyUI here is the stub of
test_setup_check.py."""

from __future__ import annotations

import asyncio
import os
import shutil
import ssl
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from test_model_choices import BASE_NAME, PIN, world  # noqa: F401  (world is a fixture)
from test_setup_check import DEV_3080, NodeClient, all_model_files, by_id

from vgac import downloader, firstrun, hardware_setup, instances, main, model_choices, models_setup, preflight, reference
from vgac.comfy import ComfyClient

SHIPPED_LIST = downloader.project_dir() / "setup" / "downloads.json"


@pytest.fixture(autouse=True)
def _the_persons_own_files_stay_out(tmp_path, monkeypatch):
    """A person's choices and checksums are in the project's local folder: the tests read the shipped list from a folder of
    their own (`world` points at another), and start no nvidia-smi."""
    own = tmp_path / "own"
    (own / "setup").mkdir(parents=True)
    shutil.copyfile(SHIPPED_LIST, own / "setup" / "downloads.json")
    monkeypatch.setattr(downloader, "project_dir", lambda: own)
    monkeypatch.setattr(models_setup, "VERIFIED", {})
    monkeypatch.setattr(models_setup, "_loaded_from", [None])
    monkeypatch.setattr(hardware_setup, "no_card_note", lambda: "")


@pytest.fixture
def parses(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry for every YAML file parsed."""
    seen: list[int] = []
    real = yaml.safe_load

    def counted(stream):
        seen.append(1)
        return real(stream)

    monkeypatch.setattr(yaml, "safe_load", counted)
    return seen


def write(path: Path, text: str, at: int = 1000) -> None:
    """Write the file with the modified time `at`: the same one every time unless a test says otherwise."""
    path.write_text(text, encoding="utf-8")
    os.utime(path, (at, at))


# --- files are parsed once, until they change ----------------------------------------------------------------------------


def test_the_model_list_is_parsed_once_and_again_when_the_file_changes(tmp_path, monkeypatch, parses):
    monkeypatch.setattr(preflight, "DATA_DIR", tmp_path)
    f = tmp_path / "models.yaml"
    write(f, "models: {m: {file: a.safetensors}}\ncompanions: {c: {file: c.safetensors}}\n")
    first = preflight.load_models()
    assert first == {"c": {"file": "c.safetensors"}, "m": {"file": "a.safetensors"}}
    assert all(preflight.load_models() == first for _ in range(40)) and len(parses) == 1
    write(f, "models: {m: {file: b.safetensors}}\ncompanions: {c: {file: c.safetensors}}\n")  # the same size and time
    assert preflight.load_models()["m"] == {"file": "b.safetensors"} and len(parses) == 2
    write(f, "models: {m: {file: longer.safetensors}}\n")
    assert preflight.load_models() == {"m": {"file": "longer.safetensors"}} and len(parses) == 3
    write(f, "models: {m: {file: longer.safetensors}}\n", 2000)  # later, but it says the same
    assert preflight.load_models() == {"m": {"file": "longer.safetensors"}} and len(parses) == 3


def test_a_model_list_that_cannot_be_read_is_empty_and_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "DATA_DIR", tmp_path)
    f = tmp_path / "models.yaml"
    assert preflight.load_models() == {}
    write(f, "models: {m: {file: a.safetensors}}\n")
    assert set(preflight.load_models()) == {"m"}
    f.unlink()
    assert preflight.load_models() == {}  # not the kept one
    write(f, "models: [unclosed\n")
    assert preflight.load_models() == {}
    write(f, "models: {n: {file: a.safetensors}}\n")
    assert set(preflight.load_models()) == {"n"}


def test_two_model_lists_are_not_taken_for_each_other(tmp_path, monkeypatch):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        write(tmp_path / d / "models.yaml", f"models: {{{d}: {{file: x.safetensors}}}}\n")
    for d in ("a", "b", "a"):
        monkeypatch.setattr(preflight, "DATA_DIR", tmp_path / d)
        assert set(preflight.load_models()) == {d}


def test_an_extra_paths_file_is_parsed_once_and_again_when_it_changes(tmp_path, parses):
    f = tmp_path / "extra.yaml"
    assert models_setup.extra_folders(f) == {}
    write(f, "s:\n  base_path: 'X'\n  vae: 'one/'\n")
    want = {"vae": [Path("X") / "one"], "": [Path("X")]}
    assert all(models_setup.extra_folders(f) == want for _ in range(30)) and len(parses) == 1
    write(f, "s:\n  base_path: 'X'\n  vae: 'two/'\n")  # the same size and time
    assert models_setup.extra_folders(f)["vae"] == [Path("X") / "two"] and len(parses) == 2
    write(f, "s:\n  base_path: 'X'\n  vae: 'three/'\n")
    assert models_setup.extra_folders(f)["vae"] == [Path("X") / "three"] and len(parses) == 3
    write(f, "s:\n  base_path: 'X'\n  vae: 'three/'\n", 2000)  # later, but it says the same
    assert models_setup.extra_folders(f)["vae"] == [Path("X") / "three"] and len(parses) == 3
    other = tmp_path / "other.yaml"
    write(other, "s:\n  base_path: 'Y'\n  vae: 'three/'\n")
    for _ in range(3):  # each file has its own
        assert models_setup.extra_folders(other)["vae"] == [Path("Y") / "three"]
        assert models_setup.extra_folders(f)["vae"] == [Path("X") / "three"]
    assert len(parses) == 4
    f.unlink()
    assert models_setup.extra_folders(f) == {}


def test_looking_at_the_models_folders_never_changes_what_is_kept(world):  # noqa: F811
    _tmp, models, _folder = world
    f = models_setup.engine_extra_paths()[0]
    assert models_setup.extra_folders(f) is models_setup.extra_folders(f)
    before = {k: list(v) for k, v in models_setup.extra_folders(f).items()}
    for _ in range(3):
        roots = models_setup.read_roots(models)
        roots["bases"].append(Path("added"))
        for v in roots["typed"].values():
            v.append(Path("added"))
    assert models_setup.extra_folders(f) == before
    again = models_setup.read_roots(models)
    assert Path("added") not in again["bases"] and all(Path("added") not in v for v in again["typed"].values())


def test_the_names_for_a_draw_need_one_parse_of_the_model_list(parses):
    models_setup.current_alias_table()  # what every prompt asks first (comfy.ComfyClient._adapt_names)
    parses.clear()
    for _ in range(5):
        models_setup.current_alias_table()
    assert not parses


# --- the rows ------------------------------------------------------------------------------------------------------------


def test_a_row_says_the_same_with_the_folders_handed_in(world):  # noqa: F811
    """The app's own place, an earlier copy, the publisher's file under another name (found or chosen by the person), a
    different file the person said to use, and a name that is not in the list."""
    tmp, models, folder = world
    old = folder / "z_image_int8_convrot.safetensors"

    def same(name: str = BASE_NAME):
        alone, shared = models_setup.row_info(name), models_setup.row_info(name, models_setup.read_roots(models))
        assert alone == shared
        return alone

    assert same()["in_use"] == {"kind": "app"}
    old.write_bytes(PIN)
    assert same()["in_use"] == {"kind": "earlier", "path": str(old)}
    models_setup.VERIFIED[os.path.normcase(str(old))] = {"mtime": old.stat().st_mtime, "size": old.stat().st_size, "ok": True}
    assert same()["in_use"] == {"kind": "renamed", "path": str(old)}
    mine = folder / "mine.safetensors"
    mine.write_bytes(PIN)
    model_choices.choose(next(s for s in downloader.specs_for(models) if s.id == "model:zbase"), str(mine), models, models_setup.read_roots(models))
    models_setup.VERIFIED[os.path.normcase(str(mine))] = {"mtime": mine.stat().st_mtime, "size": mine.stat().st_size, "ok": True}
    assert same()["in_use"] == {"kind": "renamed", "path": str(mine)}
    models_setup.VERIFIED[os.path.normcase(str(mine))]["ok"] = False
    models_setup.accept_path(mine)
    assert same()["in_use"] == {"kind": "own", "path": str(mine)}
    assert same("not-in-the-list.safetensors") == {}


def test_one_look_at_the_model_folders_serves_every_row(settings, monkeypatch):
    looks: list[int] = []
    real = models_setup.read_roots
    monkeypatch.setattr(models_setup, "read_roots", lambda root: looks.append(1) or real(root))
    monkeypatch.setattr(downloader, "models_root", lambda: Path("no such folder"))
    items = asyncio.run(preflight.check_instance(settings, "b", NodeClient("http://127.0.0.1:10", DEV_3080, files=all_model_files()), set()))
    assert len([i for i in items if i.get("spec_id")]) > 5 and len(looks) == 1


def test_a_row_that_fails_leaves_the_other_rows_their_button(settings, monkeypatch):
    real = models_setup.row_info
    bad = str(preflight.load_models()["zturbo"]["file"])

    def row(name, roots=None):
        if name == bad:
            raise OSError("the drive went away")
        return real(name, roots)

    monkeypatch.setattr(models_setup, "row_info", row)
    ids = by_id(asyncio.run(preflight.check_instance(settings, "b", NodeClient("http://127.0.0.1:10", DEV_3080, files=all_model_files()), set())))
    assert "spec_id" not in ids["model.b.zturbo"] and ids["model.b.zturbo"]["state"] == "ok"
    assert ids["model.b.qwen_edit"]["spec_id"] == "model:qwen_edit"


def test_folders_that_cannot_be_read_leave_every_row_its_button(settings, monkeypatch):
    def broken(root):
        raise OSError("no such drive")

    monkeypatch.setattr(models_setup, "read_roots", broken)
    ids = by_id(asyncio.run(preflight.check_instance(settings, "b", NodeClient("http://127.0.0.1:10", DEV_3080, files=all_model_files()), set())))
    assert ids["model.b.zturbo"]["spec_id"] == "model:zturbo" and ids["model.b.zturbo"]["in_use"] == {"kind": "app"}


# --- off the event loop --------------------------------------------------------------------------------------------------


def test_the_rows_are_looked_up_off_the_event_loop(settings, monkeypatch):
    threads: set[int] = set()
    real_row, real_roots = models_setup.row_info, models_setup.read_roots
    monkeypatch.setattr(models_setup, "row_info", lambda *a: threads.add(threading.get_ident()) or real_row(*a))
    monkeypatch.setattr(models_setup, "read_roots", lambda root: threads.add(threading.get_ident()) or real_roots(root))
    asyncio.run(preflight.check_instance(settings, "b", NodeClient("http://127.0.0.1:10", DEV_3080, files=all_model_files()), set()))
    assert threads and threading.get_ident() not in threads


def test_missing_files_are_looked_up_once_and_off_the_event_loop(settings, monkeypatch):
    threads: list[int] = []
    real = models_setup.current_alias_table
    monkeypatch.setattr(models_setup, "current_alias_table", lambda: threads.append(threading.get_ident()) or real())
    items = asyncio.run(preflight.check_instance(settings, "b", NodeClient("http://127.0.0.1:10", DEV_3080, files=[]), set()))
    assert len([i for i in items if i["id"].startswith("model.b.") and i["state"] in ("fail", "warn")]) > 5
    assert len(threads) == 1 and threads[0] != threading.get_ident()


def test_a_choice_file_that_cannot_be_read_still_lets_the_missing_files_be_reported(settings, monkeypatch):
    def broken():
        raise RuntimeError("broken choice file")

    monkeypatch.setattr(models_setup, "current_alias_table", broken)
    rest = [f for f in all_model_files() if str(preflight.load_models()["zturbo"]["file"]) not in f]
    ids = by_id(asyncio.run(preflight.check_instance(settings, "b", NodeClient("http://127.0.0.1:10", DEV_3080, files=rest), set())))
    assert ids["model.b.zturbo"]["state"] == "fail" and ids["model.b.qwen_edit"]["state"] == "ok"


def test_one_failed_look_at_the_choices_costs_one_row_and_not_the_rest(settings, monkeypatch):
    """The next missing file asks again."""
    models = preflight.load_models()
    ids = [m for m, (_c, _i, stage, _r) in preflight.MODEL_LOADERS.items() if models.get(m, {}).get("file")
           and preflight.stage_instance(settings, stage, set()) == "b"]
    missing = {i: str(models[i]["file"]) for i in ids}
    loader = {i: preflight.MODEL_LOADERS[i][0] for i in ids}
    reads: list[int] = []

    def table():
        reads.append(1)
        if len(reads) == 1:
            raise OSError("the drive was asleep")
        return {f.casefold(): [(loader[i], "", "stand-in.safetensors", "")] for i, f in missing.items()}

    monkeypatch.setattr(models_setup, "current_alias_table", table)
    client = NodeClient("http://127.0.0.1:10", DEV_3080, files=["stand-in.safetensors"])
    rows = by_id(asyncio.run(preflight.check_instance(settings, "b", client, set())))
    states = [rows[f"model.b.{i}"]["state"] for i in ids]
    assert states[0] in ("fail", "warn") and set(states[1:]) == {"ok"} and len(reads) == 2


def test_the_loop_goes_on_while_a_slow_drive_is_looked_at(settings, monkeypatch):
    """The drive answers only once the loop has noticed that it was asked: a check that holds the loop up waits in vain."""
    asked, answer, answered = threading.Event(), threading.Event(), []
    real = models_setup.row_info

    def slow(*a):
        asked.set()
        answered.append(answer.wait(10 if not answered else 0))
        return real(*a)

    monkeypatch.setattr(models_setup, "row_info", slow)

    async def both():
        client = NodeClient("http://127.0.0.1:10", DEV_3080, files=all_model_files())
        check = asyncio.create_task(preflight.check_instance(settings, "b", client, set()))
        while not check.done():
            await asyncio.sleep(0.01)
            if asked.is_set():
                answer.set()
        return await check

    items = asyncio.run(both())
    assert answered and all(answered) and by_id(items)["model.b.zturbo"]["in_use"] == {"kind": "app"}


def fresh_setup_check(monkeypatch) -> None:
    """GET /api/setup with nothing kept, a stub Blender, and no network."""
    real = preflight.run_checks

    async def nothing(u):
        return None

    async def checks(*a, **k):
        return await real(*a, **{**k, "probe": nothing, "blender_runner": lambda p: "Blender 5.2.3"})

    monkeypatch.setattr(preflight, "run_checks", checks)
    monkeypatch.setattr(main, "_setup_cache", {"at": 0.0, "report": None})
    monkeypatch.setattr(main, "_setup_running", {})


@pytest.mark.parametrize("module, name", [
    (preflight, "check_unity"), (preflight, "check_clips"), (preflight, "check_hair_library"), (preflight, "check_face_landmarker"),
    (preflight, "check_skintoken_blender"), (preflight, "check_node_pack"), (preflight, "check_disks"),
    (reference, "look_addons"), (firstrun, "first_run"), (main.setup_settings, "restart_needed"), (hardware_setup, "no_card_note")])
def test_what_looks_at_files_or_drives_runs_off_the_event_loop(settings, monkeypatch, module, name):
    threads: list[int] = []
    real, files = getattr(module, name), all_model_files()
    monkeypatch.setattr(module, name, lambda *a, **k: threads.append(threading.get_ident()) or real(*a, **k))
    monkeypatch.setattr(main, "_health_client", lambda n, u: NodeClient(u, DEV_3080, files=files))
    fresh_setup_check(monkeypatch)
    run(main.setup_check())
    assert threads and threading.get_ident() not in threads


@pytest.mark.parametrize("up", [(), ("b",), ("a", "b")])
def test_the_first_run_state_tries_each_address_once_and_says_the_same(settings, up):
    settings.require_setup = True  # no engine is set up in this config, so the addresses are tried
    url = {n: i.url for n, i in settings.instances.items()}
    tried: list[str] = []

    def answers(u: str) -> bool:
        return u in {url[n] for n in up}

    got = firstrun.first_run(settings, [], port_open=lambda u: tried.append(u) or answers(u))
    assert sorted(tried) == sorted(url.values())
    for step in got["steps"]:
        alone = firstrun.blockers(settings, step["stage"], "", port_open=answers)
        assert step["message"] == firstrun.sentence(alone) and step["can_run"] == (not alone)
    tried.clear()  # only for the one look: the next one tries again
    firstrun.first_run(settings, [], port_open=lambda u: tried.append(u) or answers(u))
    assert sorted(tried) == sorted(url.values())


def test_addresses_that_do_not_answer_are_waited_for_off_the_event_loop(settings, monkeypatch):
    """Before ComfyUI is set up nothing answers, and each try waits: none of it may hold the app up."""
    settings.require_setup = True
    threads: list[int] = []
    monkeypatch.setattr(firstrun, "_port_open", lambda u: threads.append(threading.get_ident()) or False)
    monkeypatch.setattr(main, "_health_client", lambda name, u: NodeClient(u, None))
    fresh_setup_check(monkeypatch)
    report = run(main.setup_check())
    assert report["first_run"]["state"] == "not_set_up" and by_id(report["items"])["engine.a"]["state"] == "fail"
    assert len(threads) == 4 and threading.get_ident() not in threads  # two addresses, for the rows and for the first-run state


@pytest.mark.parametrize("url, certificates", [("http://127.0.0.1:8188", False), ("https://127.0.0.1:8188", True)])
def test_looking_for_an_engine_loads_certificates_only_for_an_https_address(monkeypatch, url, certificates):
    """Loading them holds the loop up, once for every port that is tried."""
    loads: list[int] = []
    real = ssl.create_default_context
    monkeypatch.setattr(ssl, "create_default_context", lambda *a, **k: loads.append(1) or real(*a, **k))
    asked: list[str] = []

    async def get(self, address, **kwargs):
        asked.append(str(address))
        return httpx.Response(200, json={"devices": [{"name": "cuda:0 card"}]}, request=httpx.Request("GET", address))

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    assert run(instances.probe_url(url)) == {"reachable": True, "devices": [{"name": "cuda:0 card"}]}
    assert asked == [url + "/system_stats"] and bool(loads) == certificates


@pytest.mark.parametrize("start, then", [("http", "http"), ("http", "https"), ("https", "http"), ("https", "https")])
def test_an_engines_client_loads_certificates_only_for_an_https_address(monkeypatch, start, then):
    """For its own address, for one it is pointed at later, and for the address a prompt was sent to before that. Nothing
    is asked of any of them."""
    loads: list[int] = []
    real = ssl.create_default_context
    monkeypatch.setattr(ssl, "create_default_context", lambda *a, **k: loads.append(1) or real(*a, **k))
    made: list[bool] = []
    urls: list[str] = []

    def new(of):
        loads.clear()
        http = of()
        made.append(bool(loads))
        assert http.timeout == httpx.Timeout(12.5)
        urls.append(str(http.base_url))

    async def go():
        c = ComfyClient(f"{start}://127.0.0.1:9", "a", timeout=12.5)
        new(c._client)
        new(c._client)  # kept: nothing is made again
        c.set_base_url(f"{then}://127.0.0.1:10")
        new(c._client)
        new(lambda: c._client_at(f"{start}://127.0.0.1:9"))
        assert c._client_at(f"{then}://127.0.0.1:10") is c._client()
        await c.aclose()

    run(go())
    assert made == [start == "https", False, then == "https", start == "https"]
    assert urls == [f"{start}://127.0.0.1:9"] * 2 + [f"{then}://127.0.0.1:10", f"{start}://127.0.0.1:9"]


def test_checksums_are_not_taken_as_read_before_they_all_are(tmp_path, monkeypatch):
    """Another thread that asks while the kept checksums are being read must not be told "unchecked": the person's own
    model would be left out of a draw."""
    import json

    monkeypatch.setattr(downloader, "project_dir", lambda: tmp_path)
    mine = tmp_path / "mine.safetensors"
    mine.write_bytes(PIN)
    st = mine.stat()
    models_setup.verified_file().parent.mkdir(parents=True)
    models_setup.verified_file().write_text(json.dumps({os.path.normcase(str(mine)): {"mtime": st.st_mtime, "size": st.st_size, "ok": True}}), encoding="utf-8")
    monkeypatch.setattr(models_setup, "VERIFIED", {})
    monkeypatch.setattr(models_setup, "_loaded_from", [None])
    real, seen = json.loads, []

    class Json:
        dumps = staticmethod(json.dumps)

        @staticmethod
        def loads(text):
            if not seen:
                seen.append("")  # the file is being read in this thread: ask from another one
                t = threading.Thread(target=lambda: seen.append(models_setup.check_state(mine, None)))
                t.start()
                t.join(10)
            return real(text)

    monkeypatch.setattr(models_setup, "json", Json)
    assert models_setup.check_state(mine, None) == "ok"
    assert seen == ["", "ok"]


@pytest.mark.parametrize("text", ["not json", "[" * 200_000], ids=["not json", "nested too deeply"])
def test_a_checksum_file_that_cannot_be_read_is_not_read_for_every_question(tmp_path, monkeypatch, text):
    monkeypatch.setattr(downloader, "project_dir", lambda: tmp_path)
    mine = tmp_path / "mine.safetensors"
    mine.write_bytes(PIN)
    models_setup.verified_file().parent.mkdir(parents=True)
    models_setup.verified_file().write_text(text, encoding="utf-8")
    reads: list[Path] = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: reads.append(self) or real(self, *a, **k))
    assert [models_setup.check_state(mine, None) for _ in range(5)] == ["unchecked"] * 5
    assert reads == [models_setup.verified_file()]


# --- requests that come together -----------------------------------------------------------------------------------------


@pytest.fixture
def checks(settings, monkeypatch):
    """The setup check with a stand-in for run_checks: each check waits until it is let go, and reports its own number."""

    class Checks:
        started = 0
        failing: set[int] = set()

        def __init__(self) -> None:
            self.go: list[asyncio.Event] = []
            self.off: list[set[str]] = []  # the cards each check was told are off
            self.queue = SimpleNamespace(disabled=set(), clients={}, supervisor=None)

        async def run(self, *args, **kwargs):
            self.started += 1
            n, gate = self.started, asyncio.Event()
            self.go.append(gate)
            self.off.append(kwargs["disabled"])
            await gate.wait()
            if n in self.failing:
                raise RuntimeError("the check broke")
            return [preflight.item("n", "tools", str(n), "ok", "", "", [])]

        async def until(self, n: int) -> None:
            for _ in range(2000):
                if self.started >= n:
                    return
                await asyncio.sleep(0.005)
            raise AssertionError(f"check {n} never started (started: {self.started})")

    c = Checks()
    monkeypatch.setattr(preflight, "run_checks", c.run)
    monkeypatch.setattr(firstrun, "first_run", lambda *a, **k: {})
    monkeypatch.setattr(main, "active_queue", lambda: c.queue)
    monkeypatch.setattr(main, "_setup_cache", {"at": 0.0, "report": None})
    monkeypatch.setattr(main, "_setup_running", {})
    return c


def number(report) -> int:
    return int(report["items"][0]["label"])


def run(coro):
    """asyncio.run with a time limit: a request that is never answered fails its test and does not hang the suite."""
    async def limited():
        return await asyncio.wait_for(coro, 20)

    return asyncio.run(limited())


async def ask(refresh: bool = False) -> asyncio.Task:
    """A request that has got as far as it can before anything else happens."""
    t = asyncio.create_task(main.setup_check(refresh))
    for _ in range(10):
        await asyncio.sleep(0)
    return t


async def kept() -> int:
    """The number of the kept report; fails when a request would have to start or wait for a check."""
    return number(await asyncio.wait_for(main.setup_check(), 5))


def changed() -> None:
    for fn in list(main.setup_settings.after_change):
        fn()


def test_requests_that_come_together_share_one_check(checks):
    async def go():
        asked = [await ask() for _ in range(4)]
        checks.go[0].set()
        return [number(r) for r in await asyncio.gather(*asked)]

    assert run(go()) == [1, 1, 1, 1] and checks.started == 1


def test_check_again_starts_its_own_check_at_once(checks):
    async def go():
        first = await ask()
        again = await ask(refresh=True)
        assert checks.started == 2  # it does not wait for the first, which may be stuck
        checks.go[1].set()
        assert number(await again) == 2
        checks.go[0].set()
        return number(await first)

    assert run(go()) == 1


def test_a_request_after_check_again_gets_the_newer_check(checks):
    async def go():
        await ask()
        again, third = await ask(refresh=True), await ask()
        checks.go[1].set()  # the first one is still stuck
        return number(await again), number(await third)

    assert run(go()) == (2, 2) and checks.started == 2


def test_nobody_joins_a_check_that_has_run_long(checks):
    """It may be waiting for an engine that hangs, for minutes."""
    async def go():
        await ask()
        main._setup_running["at"] -= main.SETUP_JOIN_SECONDS + 1
        second = await ask()
        assert checks.started == 2
        checks.go[1].set()
        return number(await second), await kept()

    assert run(go()) == (2, 2)


def test_a_request_after_a_card_was_turned_off_does_not_join_a_check_that_asks_it(checks):
    async def go():
        await ask()
        checks.queue.disabled.add("a")
        second = await ask()
        assert checks.started == 2
        third = await ask()  # the same cards as the second
        checks.go[1].set()
        return number(await second), number(await third)

    assert run(go()) == (2, 2) and checks.started == 2


def test_a_report_is_not_used_again_when_other_cards_are_off(checks):
    async def go():
        first = await ask()
        checks.queue.disabled.add("a")
        second = await ask()
        for gate, t in ((1, second), (0, first)):  # the newer check ends first: the older report is not used after it
            checks.go[gate].set()
            await t
        before = await kept()
        checks.queue.disabled.clear()
        third = await ask()
        checks.go[2].set()
        return before, number(await third), await kept()

    assert run(go()) == (2, 3, 3) and checks.off == [set(), {"a"}, set()]


def test_a_card_turned_off_just_after_a_request_is_not_taken_for_one_the_check_left_out(checks):
    """A check begins one turn of the loop after its request: its report holds for the cards as they were at the request."""
    async def go():
        first = asyncio.create_task(main.setup_check())
        await asyncio.sleep(0)
        assert checks.started == 0  # asked for, and not begun
        checks.queue.disabled.add("a")
        await checks.until(1)
        checks.go[0].set()
        assert number(await first) == 1
        second = await ask()
        checks.go[1].set()
        return number(await second)

    assert run(go()) == 2 and checks.off == [set(), {"a"}]


def test_without_a_queue_every_card_is_asked(checks, monkeypatch):
    monkeypatch.setattr(main, "active_queue", lambda: None)

    async def go():
        t = await ask()
        checks.go[0].set()
        return number(await t), await kept()

    assert run(go()) == (1, 1) and checks.off == [set()]


def test_a_request_after_a_settings_change_does_not_join_a_check_from_before_it(checks):
    async def go():
        first = await ask()
        changed()
        second = await ask()
        assert checks.started == 2
        checks.go[1].set()
        assert number(await second) == 2
        checks.go[0].set()
        assert number(await first) == 1
        return await kept()

    assert run(go()) == 2 and checks.started == 2


def test_a_report_a_settings_change_overtook_is_not_used_again(checks):
    async def go():
        first = await ask()
        changed()
        checks.go[0].set()
        assert number(await first) == 1
        second = await ask()
        checks.go[1].set()
        return number(await second), await kept()

    assert run(go()) == (2, 2) and checks.started == 2


def test_an_older_check_that_ends_last_does_not_replace_the_newer_report(checks):
    async def go():
        first = await ask()
        again = await ask(refresh=True)
        checks.go[1].set()
        await again
        checks.go[0].set()
        await first
        return await kept()

    assert run(go()) == 2 and checks.started == 2


def test_a_kept_report_is_served_while_another_check_runs(checks):
    async def go():
        first = await ask()
        checks.go[0].set()
        await first
        again = await ask(refresh=True)
        before = await kept()
        checks.go[1].set()
        return before, number(await again), await kept()

    assert run(go()) == (1, 2, 2) and checks.started == 2


def test_a_settings_change_drops_the_kept_report(checks):
    async def go():
        for n in (1, 2):
            t = await ask()
            checks.go[n - 1].set()
            assert number(await t) == n and await kept() == n
            changed()

    run(go())


def test_a_report_is_kept_for_a_minute_and_no_longer(checks):
    async def go():
        t = await ask()
        checks.go[0].set()
        await t
        assert await kept() == 1
        main._setup_cache["at"] -= main.SETUP_CACHE_SECONDS + 1
        t = await ask()
        checks.go[1].set()
        return number(await t)

    assert run(go()) == 2


def test_a_check_that_breaks_says_so_and_does_not_stop_the_next_one(checks):
    async def go():
        asked = [await ask(), await ask()]
        checks.failing = {1}
        checks.go[0].set()
        for t in asked:
            with pytest.raises(RuntimeError, match="the check broke"):
                await t
        t = await ask()
        checks.go[1].set()
        return number(await t)

    assert run(go()) == 2


def test_a_request_given_up_on_does_not_end_the_check_for_the_others(checks):
    async def go():
        first, second = await ask(), await ask()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        checks.go[0].set()
        return number(await second), await kept()

    assert run(go()) == (1, 1) and checks.started == 1


def test_a_check_of_another_event_loop_is_not_joined(checks):
    other = asyncio.new_event_loop()
    try:
        main._setup_running.update(task=other.create_future(), at=time.monotonic(), under=(None, frozenset()))

        async def go():
            t = await ask()
            checks.go[0].set()
            return number(await t)

        assert run(go()) == 1
    finally:
        other.close()
