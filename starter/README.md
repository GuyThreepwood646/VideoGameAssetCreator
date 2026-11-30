# VGAC starter (VGAC.exe)

The program you double-click after cloning. It does only what must exist before the app's own server can run, then
starts the app and opens it in its own window. Everything else (ComfyUI, Blender, Unity, models) is done inside the
app, on the System page, in the "Is everything ready?" box.

## What it does, in order

1. Reads `local/machine.json` and `local/state.json`. If nothing changed since the last start, it goes straight to step 5.
2. Shows what it is about to do, the room it needs and where, and the hosts it will contact, with Start, Not now and
   "Choose another folder" for the big files.
3. Gets `uv` (pinned version, SHA-256 checked) and makes the app's private Python 3.13 and `backend/.venv` with it.
   Nothing is added to Windows: no registry entries, no PATH change, no administrator rights.
4. Installs `backend/requirements.txt`; builds the screens (`npm ci`, `npm run build`) with the Node found on the PATH
   (20 or newer) or a pinned Node zip put in the data folder.
5. Starts the backend on 127.0.0.1:8765 (or uses the one already answering there), waits for `/api/health`, and opens
   the app. The starter then stays running as the app's host (see "Staying running").

Records: `runtime/logs/setup.log` (one line per action; "Open log" in the window), `local/installed.json` (what was
added), `local/state.json` (what the install was made from). The big files go to `local/data` in the project unless
a folder was chosen (`machine.json`, section `starter`, key `dataFolder`).

## Build

```
starter\build.cmd         builds ..\VGAC.exe with the C# compiler that ships with Windows (nothing to install)
starter\build.cmd test    builds and runs the tests (temporary folders, no network)
```

The source is C# 5 so that compiler can build it. A rebuild is not byte-identical to the committed file (the in-box
compiler has no deterministic mode), so `CHECKSUMS.txt` is for spotting a damaged copy, not for proving the build.
To trust the exe without trusting the checksum, rebuild it and use your own.

`VGAC.exe --plan out.json` writes what a start would do and changes nothing.

## The app's window and the bridge

The app opens in its own window (Microsoft WebView2; files and pins in `bin/`) when Microsoft's WebView2 runtime is
installed, and in the default browser when it is not (the window says so). Pages of other sites open in your browser,
never in this window. The page gets `window.vgacHost` only from the backend's own address, with `hello()`,
`pickFolder(title)` and `pickFile(title, "Name|pattern")`, each returning a path or null. The page sends the path to the
backend, which checks it. `VGAC.exe --window <url>` opens only the window on a page (for checks).

The window empties the web view's HTTP cache before its first load and before each reload it makes itself, because the
screens are rebuilt under new file names; what the page remembers (local storage) stays. A load that fails, or that draws
nothing, is tried again, at most three times in a row, with a line in the setup log.

## Staying running

After the app opens the starter stays in the tray (the V icon). It does what the Electron launcher in `desktop/` does:

- Status window: the four services (ComfyUI A, ComfyUI B, the backend, the screens) with a plain line each, checked every
  two seconds, and the buttons that fit (Restart, Start, Build again). Tray menu: open the app, the
  status window, restart the backend, open the logs or exports folder, open the settings file, Quit.
  Left click on the tray icon brings the app forward; the tray tooltip says how many services are up.
- Restart on the backend's request: the System page button (`POST /api/restart`) writes `local/restart-request.json`;
  the supervisor reads it on its two-second look, deletes it first, and restarts the backend itself, so the new backend
  is the starter's own. "Keep" stops the backend and what it started except the engines it named (the new backend takes
  them over; they are stopped with the app at Quit); "restart" stops the whole tree like the tray menu and the new backend
  starts the engines that were running. A request over a minute old, one already there at start and a repeated id are
  ignored. The backend is started with `VGAC_LAUNCHER_RESTART=1`, so one started by hand refuses the call.
- `VGAC.exe --start` goes through the Welcome page by itself, so a start with nobody at the screen brings the backend up.
  It does this only when the one thing pending is building the screens (which downloads nothing new). If anything else is
  pending (the package tool, the Python, the packages, Node) it stops at the Welcome page and waits for the Start button,
  because that button is also the person's yes to contacting those sites; the log says so.
- Closing without a person: `POST /api/quit` (body `{"force": false}`) uses the same request file as the restart, with
  `"kind": "quit"`, and the same rules (this computer only, one use per id, ignored after 60 seconds, refused with 409
  while steps run or wait unless `force`). The launcher logs the id, then closes as Quit does: it stops the backend, the
  engines the app started and itself. The backend is gone afterwards, so the caller confirms by the launcher process
  having exited, not by the API. A launcher built before this change reads a quit request as a restart, so rebuild the
  launcher in the same update as the backend. The whole unattended sequence is in `docs/ADVANCED.md`.
- Taskbar badge and notifications for the app's pages (`window.vgacDesktop`: `setWork`, `notify`, `startEngine`, the same
  three calls the Electron window gave). A notification is shown only while the app window is not in front.
- Keys: Ctrl+Q quits (asked first), Ctrl+Shift+S shows the status window, F11 makes the app window full screen and back;
  they work also while the page has focus. Each key that arrives, and each notification the page asks for (and whether it
  was handed to Windows or why not), is a line in `runtime/logs/setup.log`, so a missing popup can be told from one that
  Windows did not show.
- One copy per project folder: starting VGAC.exe a second time says nothing and brings the first window forward.
- Closing the app window means quit. Before the app has opened (or when it opened in the browser) closing the status
  window means quit; afterwards it hides to the tray.

What it starts and stops. It starts one thing itself: the backend. For the two ComfyUI engines it only asks the backend,
never runs a ComfyUI of its own: it asks for ComfyUI B when card B is on and that engine is down, and the Start button on
either ComfyUI row asks the backend to start that card's engine. The backend's output goes straight to `runtime/logs/backend.log`,
and it inherits only its log handles, nothing else this program has open.

- Quit asks first when it would stop something: "This stops the app's engine ... ComfyUI Desktop and anything else you
  started yourself is left running", and it says how many jobs are running or waiting and will be lost (Cancel is then the
  default button). With nothing of its own running it quits without a question. Quit during setup asks too and stops the
  setup program that is running; starting again carries on where it stopped.
- Quit stops the backend this starter started and the graphics engines that backend started (they are its children).
  It never stops a ComfyUI that someone else started, ComfyUI Desktop, or a backend it did not start.
- If the starter is killed or crashes, the backend and its engines keep running and keep writing their logs. The next start
  takes the backend over (so Quit stops it) only when the starter that wrote `local/starter-owned.json` has ended and the
  record still matches that exact process (id, start time, the app's own Python and the command line). Anything else is
  treated as someone else's and left alone. Every process is stopped through a handle that was checked against its start
  time, so a process id that Windows gave to another program is never stopped; a start time that is unknown means no stop.
- Restarting the backend asks first when work would be lost (jobs running or waiting) or when the backend was not started
  by this starter; Cancel is the default. It stops that one process only (not its engines) and starts a new one. Quit and
  restart cannot overlap: once Quit has begun no new backend is started.
- Starting VGAC.exe a second time waits up to three seconds for the first copy to confirm; if it does not (stuck, or run
  by another user) it says so.

## Maintenance (tray menu, "Maintenance..." on the status window)

- Check and repair: a read-only check of what VGAC installed (the app's Python and packages, the screens, uv and Node, the
  records), a plain line for each, and a Fix button that only ever changes what VGAC made. A rebuild puts the old part aside
  first and puts it back if the new one does not work. Linked tools are reported, never changed.
- Update: "Update VGAC now" runs `git pull --ff-only` on the checked-out branch (nothing is merged or overwritten). Installs
  are cloned from `release`. A copy on `master`, the development branch, is told so once, at a start somebody is at (not
  `--start` or `--exit-after`), with the commands to switch; nothing switches by itself. VGAC.exe is running, so git writes the
  committed copy beside it first, then VGAC.exe is swapped for that copy in one step and the running file becomes VGAC.old.exe (Windows allows that); restart VGAC afterwards. The old
  file is deleted at the next start only if it is the file VGAC recorded and it was the published one (a build you made
  yourself is kept). If the swap fails, nothing is changed. The swap is one step (File.Replace), so VGAC.exe is never missing: a stop
  during the update leaves either the old file or the new one under the name, and VGAC.old.exe is the working copy of the old one. The screens are built beside the live ones and swapped in with two
  renames, so the running app never sees a half-built folder. Updating asks first when jobs are running, like Quit. The new Python
  packages and screens that an update needs are not installed in the same click: you are shown the steps (they run pip and npm from the
  files just pulled) and say yes. A second update does not replace a VGAC.old.exe that is your own build.
  **If you update by hand in a terminal, close VGAC first, then pull.** A pull that stopped halfway is noticed at the next start
  ("A pull did not finish. Close VGAC, then pull again.").
  If VGAC.exe will not start after an update, delete it and rename VGAC.old.exe to VGAC.exe.
- The folder for the big files is VGAC's only when it carries one marker file (`.vgac-data.json`) whose random id is also in
  `local/machine.json` (`starter.dataFolderId`). VGAC claims a folder that is new or empty, before any setup step puts anything in it.
  Inside a claimed folder the fixed names (tools\uv, tools\node, python, uv-cache, npm-cache, downloads, webview2, comfyui, and their .old and
  .new leftovers) are VGAC's, and removed or moved whole; anything else in the folder is left for you and named in the summary. A
  missing or damaged marker, or another id, means "not ours": nothing is deleted or moved. There are no paths in the marker or the id, so
  moving the project folder, renaming the data folder (edit the setting) or changing a drive letter keeps it ours. An install made by
  an earlier version has no marker: Check and repair (or the screen setup shows when it needs the folder) offers "Use this folder for
  VGAC only" with the exact list, but only when every entry is a fixed name with the shape only VGAC's setup makes (uv's Python folder
  that VGAC's own Python environment uses, uv's cache with its tag, uv.exe and node.exe, only the setup's own downloads, only the
  window's EBWebView folder, ComfyUI with the backend's marker). Otherwise it offers another folder. A whole drive, your profile,
  Documents, Downloads, Public, Program Files, the project or a part of it are never accepted (checked by real path, at every start).
- Move the big files: copy, check, switch, restart, and nothing else. The target must be a real folder (no link anywhere in its path, whether
  or not it exists yet), empty, with room, and not inside the old place or the project. The fixed-name folders of a claimed data folder
  (ComfyUI without its Python) are copied and every file is compared by size and SHA-256. An interrupted copy is continued where it stopped
  (a file already copied is not copied again; the new folder's marker carries this move's id, so a copy of another move is never continued
  into). "Abandon" only forgets the journal: what was copied stays in the new folder, its path is said, and it is yours to delete. Move
  deletes nothing, ever. When the copy is checked, the settings, the ledger and VGAC's own ComfyUI (through the backend's installer:
  `check`, `retarget`, `rebuild-venv`) switch to the new place, and VGAC has to be restarted: until then the window offers only Restart.
  The old folder is left as it is and its path is shown: it is no longer used and can be deleted by hand. There is no undo, no cancel
  after the switch and no deleting of the old copy; to go back, move to another empty folder. `local/move.json` has two states, copying
  and switching. One rule, enforced in code (MoveGate) and mirrored by the window: while a move is unfinished, or has switched and VGAC has
  not been restarted, the app and its engines do not start and Remove, Repair, Update and setup refuse; Maintenance opens locked to the
  move (Continue, Abandon while copying, Finish anyway while switching, or Restart). Continue checks everything again whatever the state
  (it copies what differs, compares, and only then switches); an extra file in the new place is ours by its marker and is not a mismatch.
  "Finish anyway" ends a switch that ComfyUI's installer keeps refusing WITHOUT moving VGAC's own ComfyUI (it keeps running from the old
  folder, which must then be kept); the restart marker is written only after ComfyUI has been dealt with.
- Remove: a list of what VGAC added, with sizes, and nothing is deleted until you have seen every folder and its size. Items in the
  data folder are listed only when it is VGAC's (its marker matches); otherwise the list says why and nothing in it is removed. Ticked by
  default: the app's Python, tools and screens, and VGAC's own ComfyUI, which is removed by the backend's own installer (`python -m vgac.comfy_install remove`, which proves
  it is VGAC's by its marker AND the ledger and keeps `ComfyUI\models`): everything else in that folder goes, its output, input and user
  folders and custom nodes too, and the list says exactly what stays, as the installer reports it. The starter keeps no list of what is
  owned or kept there. VGAC's own ComfyUI is handled first because the command needs the app's Python. Not ticked: models and packs VGAC downloaded, node packs it put into a ComfyUI you linked, its settings, and your own
  work (the word REMOVE must be typed). Your own work is a library folder that carries VGAC's own marker (`.vgac-library.json`, whose id is also in
  `starter.libraryId`; made at start for a library that is new or empty, or by the "mark as VGAC's library" click in Check and repair for an
  existing one that holds a real vgac.sqlite and only things the app makes) AND holds only things the app makes (the database, projects,
  hair, moves and settings entries): without the marker, or with anything else in the folder, nothing in it is removed (names alone prove nothing). Exports are removed one export folder at a time, only those holding VGAC's manifest.json; the folder an export
  sits in (for example a Unity project's Assets) is never removed. Links are unlinked, never followed. Small amounts go to the Recycle Bin;
  more than 2 GB, a drive that is not a fixed local one, or a folder with a link inside is deleted for good, and the list says so per item.
  If the Recycle Bin cannot take an item it is NOT deleted: you are asked (the answer is No unless you click Yes) whether to delete exactly
  those items for good. The project folder, VGAC.exe and anything VGAC did not make are never touched.

Test switches: `VGAC.exe --exit-after <ms> --state-out <file>` quits by itself without asking (but not while an owned backend has jobs running) and writes what the status
window showed; `--keep-status` keeps the status window open next to the app.
