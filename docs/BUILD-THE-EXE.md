# Building VGAC.exe

**You do not need this page to use the app.** `VGAC.exe` is already in the project folder: double-click it (see
[Install](../README.md#install)). What it does is described in [starter/README.md](../starter/README.md).

## Build it yourself

The source is in `starter/`. It is built with the C# compiler that ships with Windows, so there is nothing to install.

1. Quit VGAC (right-click its tray icon, **Quit**). Windows cannot replace a program while it runs.
2. In PowerShell, from the project folder:

```powershell
starter\build.cmd
```

This writes `VGAC.exe` at the project root and prints its checksum. A rebuild is not byte-identical to the file that
came with the project, so `starter/CHECKSUMS.txt` will not match your build. An update keeps your own build as
`VGAC.old.exe` instead of deleting it.

To run the starter's tests (temporary folders, no network):

```powershell
starter\build.cmd test
```

## If something goes wrong

- The build cannot write `VGAC.exe`: it is still running. Quit it from the tray and build again.
- Windows warns you about the file: it is not signed. Choose **More info**, then **Run anyway**.

## The older Electron launcher (optional)

`desktop/` holds the launcher VGAC used before `VGAC.exe`. It is not needed, is not built on a fresh clone, and was not
checked against the current app while writing this page. It needs Node.js 22.12 or newer. From the `desktop` folder:

```powershell
npm install
```

```powershell
npm run start
```

`npm run dist` instead builds a portable exe in `desktop/dist/`, and `make-shortcut.ps1` puts a shortcut to it on the
desktop. Its settings are in `desktop/config.json`, with your PC's values under `desktop` in `local/machine.json`.
