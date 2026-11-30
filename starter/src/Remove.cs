// Removing what VGAC added. The plan is built from the install ledger and a few fixed, named folders, and nothing is listed
// unless it is proven VGAC's (the ledger, or a marker VGAC wrote, checked by content). Every item is checked again just before
// it is deleted, links are unlinked and never followed, the Recycle Bin is never silently replaced by permanent deletion, and
// the person's own work is a separate, typed confirmation limited to what is proven to be VGAC's library and exports.
// C# 5 (see Core.cs).
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace Vgac.Starter
{
    public class RemovalItem
    {
        public string Id;          // stable name of the item
        public string GroupId;
        public string Kind;        // app-folder | comfy-remove | ledger-file | ledger-pack | settings | work-library | work-export
        public string Path;
        public string What;
        public long Bytes;
        public bool IsFile;
        public string Tag;         // the kind of app folder, or the size the ledger recorded
        // A8: whether this item goes to the Recycle Bin, decided when the summary is shown. Null: never shown, so never removed.
        public bool? BinShown;
    }

    public class RemovalGroup
    {
        public string Id, Title, Sentence;
        public bool DefaultOn;
        public bool NeedsTypedWord;
        public List<RemovalItem> Items = new List<RemovalItem>();
        public long Bytes { get { long n = 0; foreach (RemovalItem i in Items) n += i.Bytes; return n; } }
    }

    public class RemovalPlan
    {
        public List<RemovalGroup> Groups = new List<RemovalGroup>();
        public List<string> NotRemoved = new List<string>();     // "path: why", shown to the person
        public List<string> Notes = new List<string>();
        public bool ComfyUnconfirmed;                            // VGAC's own ComfyUI is there but its installer did not confirm it (so none is planned)
        public RemovalGroup Get(string id) { foreach (RemovalGroup g in Groups) if (g.Id == id) return g; return null; }
    }

    public static class RemovalRules
    {
        public const long RecycleLimit = 2L * 1024 * 1024 * 1024;
        public const string TypedWord = "REMOVE";

        // Tests replace this to stand in for a network or removable drive.
        public static Func<string, bool> FixedDriveCheck = delegate(string path)
        {
            try { return new DriveInfo(System.IO.Path.GetPathRoot(System.IO.Path.GetFullPath(path))).DriveType == DriveType.Fixed; }
            catch (Exception) { return false; }
        };

        // The Recycle Bin only for a local fixed drive and a size it can keep; bigger is deleted for good, and said so.
        public static bool UseRecycleBin(long bytes, bool fixedDrive) { return fixedDrive && bytes <= RecycleLimit; }

        public static bool TypedWordOk(string typed) { return typed != null && typed.Trim() == TypedWord; }

        public static bool IsFixedDrive(string path) { return FixedDriveCheck(path); }

        // Whether this item goes to the Recycle Bin: judged on the item's own drive and the group's size, and never for a folder that has a
        // link inside (that is deleted link by link). The summary and the deleting both use this, so what is said is what happens.
        public static bool ItemUsesBin(RemovalGroup g, RemovalItem it)
        {
            if (it.Kind == "comfy-remove") return false;   // VGAC's own ComfyUI is removed by its own installer, for good
            if (!UseRecycleBin(g.Bytes, IsFixedDrive(it.Path))) return false;
            return !(Directory.Exists(it.Path) && SafeFs.ContainsLink(it.Path));
        }
    }

    public interface IRecycler
    {
        bool Send(string path);   // false when the Recycle Bin did not take it
    }

    public class WindowsRecycler : IRecycler
    {
        // SHFILEOPSTRUCT has different packing in 32 and 64 bit programs (the Windows header packs it to 1 byte only in 32 bit).
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct Op64
        {
            public IntPtr hwnd; public uint wFunc; public string pFrom; public string pTo; public ushort fFlags;
            [MarshalAs(UnmanagedType.Bool)] public bool fAnyOperationsAborted; public IntPtr hNameMappings; public string lpszProgressTitle;
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode, Pack = 1)]
        struct Op32
        {
            public IntPtr hwnd; public uint wFunc; public string pFrom; public string pTo; public ushort fFlags;
            [MarshalAs(UnmanagedType.Bool)] public bool fAnyOperationsAborted; public IntPtr hNameMappings; public string lpszProgressTitle;
        }

        [DllImport("shell32.dll", CharSet = CharSet.Unicode, EntryPoint = "SHFileOperationW")] static extern int Do64(ref Op64 op);
        [DllImport("shell32.dll", CharSet = CharSet.Unicode, EntryPoint = "SHFileOperationW")] static extern int Do32(ref Op32 op);

        // ALLOWUNDO | NOCONFIRMATION | SILENT | NOERRORUI | WANTNUKEWARNING (a warning instead of silent permanent deletion)
        const ushort Flags = 0x40 | 0x10 | 0x4 | 0x400 | 0x4000;

        public bool Send(string path)
        {
            try
            {
                string from = System.IO.Path.GetFullPath(path) + "\0\0";
                if (IntPtr.Size == 8)
                {
                    var op = new Op64(); op.wFunc = 3; op.pFrom = from; op.fFlags = Flags;
                    return Do64(ref op) == 0 && !op.fAnyOperationsAborted && !File.Exists(path) && !Directory.Exists(path);
                }
                else
                {
                    var op = new Op32(); op.wFunc = 3; op.pFrom = from; op.fFlags = Flags;
                    return Do32(ref op) == 0 && !op.fAnyOperationsAborted && !File.Exists(path) && !Directory.Exists(path);
                }
            }
            catch (Exception) { return false; }
        }
    }

    public static class RemovalPlanner
    {
        public static string LibraryFolder(Layout l, MachineFile m)
        {
            string v = m.GetString("backend", "library_path");
            return Absolute(l, string.IsNullOrEmpty(v) ? "library" : v);
        }

        public static string ExportFolder(Layout l, MachineFile m)
        {
            string v = m.GetString("backend", "export_path");
            return string.IsNullOrEmpty(v) ? System.IO.Path.Combine(System.IO.Path.GetDirectoryName(LibraryFolder(l, m)), "exports") : Absolute(l, v);
        }

        static string Absolute(Layout l, string p) { return System.IO.Path.GetFullPath(System.IO.Path.IsPathRooted(p) ? p : System.IO.Path.Combine(l.ProjectRoot, p)); }

        static Dictionary<string, object> Entry(object o) { return o as Dictionary<string, object>; }
        static string S(Dictionary<string, object> d, string k) { object v; return d != null && d.TryGetValue(k, out v) && v != null ? v.ToString() : ""; }
        static long N(Dictionary<string, object> d, string k) { object v; long n; return d != null && d.TryGetValue(k, out v) && v != null && long.TryParse(v.ToString(), out n) ? n : 0; }

        // ---- the person's own work: only what its own content proves is VGAC's ----------------------------------------------

        // null when `folder` is acceptable as a place VGAC's library or exports may be removed from.
        public static string WorkPlaceProblem(Layout l, string folder)
        {
            string p = Proof.DataFolderProblem(folder, l.ProjectRoot);
            if (p != null && !p.Contains("inside a part of the project")) return "it is " + (p.Contains("whole drive") ? "a whole drive" : (p.Contains("contains or is the project") ? "or holds the project folder" : "a shared place"));
            string f = SafeFs.Norm(folder), pr = SafeFs.Norm(l.ProjectRoot);
            if (f == pr || pr.StartsWith(f + "\\")) return "it is or holds the project folder";
            foreach (string part in new[] { ".git", "backend", "frontend", "desktop", "starter", "docs", "setup" })
                if (f == pr + "\\" + part || f.StartsWith(pr + "\\" + part + "\\")) return "it is inside a part of the project that is not data";
            if (SafeFs.IsLink(folder) || !SafeFs.PathHasNoLink(folder)) return "it is, or is reached through, a link";
            return null;
        }

        // What the app itself makes at the top of its library folder. Only these are ever removed from it; anything else in the folder is
        // the person's and stays, and the folder itself is never removed.
        public static readonly string[] LibraryNames = {
            "vgac.sqlite", "vgac.sqlite-wal", "vgac.sqlite-shm", "vgac.sqlite-journal", "projects", "hairlib", "my_hair", "my_moves", "my_moves.json",
            "moves_previews", "my_addons.json", "prefs.json", "engines.json", "hair-packs.json"
        };

        public static bool IsLibraryName(string name)
        {
            foreach (string n in LibraryNames) if (string.Equals(n, name, StringComparison.OrdinalIgnoreCase)) return true;
            return name.StartsWith("vgac_moves_", StringComparison.OrdinalIgnoreCase) || name.StartsWith("vgac_hair_", StringComparison.OrdinalIgnoreCase);   // the app's temporary folders
        }

        public static bool IsLibraryMarker(string name) { return string.Equals(name, LibraryFolders.MarkerName, StringComparison.OrdinalIgnoreCase); }

        // A library that carries this install's marker: a fit place, and a vgac.sqlite that is a real database when there is one.
        public static string LibraryOursProblem(Layout l, string folder)
        {
            string p = WorkPlaceProblem(l, folder);
            if (p != null) return p;
            string db = System.IO.Path.Combine(folder, "vgac.sqlite");
            return File.Exists(db) ? LibraryProblem(l, folder) : null;
        }

        // The library: a folder whose vgac.sqlite really is an SQLite database (its first bytes say so), in a place that is not shared.
        public static string LibraryProblem(Layout l, string folder)
        {
            if (!Directory.Exists(folder)) return null;
            string p = WorkPlaceProblem(l, folder);
            if (p != null) return p;
            string db = System.IO.Path.Combine(folder, "vgac.sqlite");
            if (!File.Exists(db) || SafeFs.IsLink(db)) return "it has no vgac.sqlite, so it is not shown to be a VGAC library";
            try
            {
                var head = new byte[16];
                using (var f = new FileStream(db, FileMode.Open, FileAccess.Read, FileShare.ReadWrite)) if (f.Read(head, 0, 16) < 16) return "its vgac.sqlite is not a database";
                if (Encoding.ASCII.GetString(head, 0, 15) != "SQLite format 3") return "its vgac.sqlite is not an SQLite database, so it is not shown to be a VGAC library";
            }
            catch (IOException) { return "its vgac.sqlite cannot be read"; }
            return null;
        }

        // An export: one folder holding VGAC's manifest.json (with the lineage, models and seeds VGAC writes).
        public static bool IsVgacExport(string dir)
        {
            try
            {
                string mf = System.IO.Path.Combine(dir, "manifest.json");
                if (!File.Exists(mf) || SafeFs.IsLink(mf) || new FileInfo(mf).Length > 50 * 1024 * 1024) return false;
                var d = Json.ParseObject(File.ReadAllText(mf, Encoding.UTF8));
                return d.ContainsKey("lineage") && d.ContainsKey("models") && d.ContainsKey("seeds");
            }
            catch (Exception) { return false; }
        }

        // ---- the fixed folders VGAC makes ------------------------------------------------------------------------------------

        // The folders VGAC makes inside the PROJECT (the app's Python environment, the screens' packages and build): shaped like what
        // they should be. Items in the data folder are VGAC's by the data folder's marker instead (see DataFolders).
        public static string AppFolderProblem(string kind, string path)
        {
            if (!Directory.Exists(path)) return null;
            if (SafeFs.IsLink(path)) return "it is a link, not a folder VGAC made";
            switch (kind)
            {
                case "venv": return File.Exists(System.IO.Path.Combine(path, "pyvenv.cfg")) ? null : "it does not look like a Python environment";
                case "node_modules": return File.Exists(System.IO.Path.Combine(path, ".package-lock.json")) || Directory.Exists(System.IO.Path.Combine(path, ".bin")) ? null : "it does not look like the screens' packages";
                case "dist": return File.Exists(System.IO.Path.Combine(path, "index.html")) ? null : "it does not hold the built screens";
                case "leftover": return null;
            }
            return "unknown kind";
        }

        static bool FindFile(string dir, string name, int depth)
        {
            try
            {
                if (File.Exists(System.IO.Path.Combine(dir, name))) return true;
                if (depth == 0) return false;
                foreach (string d in Directory.GetDirectories(dir)) if (!SafeFs.IsLink(d) && FindFile(d, name, depth - 1)) return true;
            }
            catch (Exception) { }
            return false;
        }

        [ThreadStatic] static HashSet<string> resuming;
        [ThreadStatic] static HashSet<string> replaced;

        static void AddApp(RemovalPlan plan, RemovalGroup g, string id, string kind, string path, string what)
        {
            if (!Directory.Exists(path) && !File.Exists(path)) return;
            // A folder whose removal was cut off is half empty and no longer looks like what it was, and its marker may be gone;
            // the journal remembers that this fixed path was proven when the removal began. Links are still refused.
            if (replaced != null && replaced.Contains(SafeFs.Norm(path)))
            {
                plan.NotRemoved.Add(path + ": a removal of it was cut off, and it is a different folder now, so VGAC does not treat it as its own any more");
                return;
            }
            bool wasBeingRemoved = resuming != null && resuming.Contains(SafeFs.Norm(path));
            string problem = wasBeingRemoved ? (SafeFs.IsLink(path) ? "it is a link, not a folder VGAC made" : null) : AppFolderProblem(kind, path);
            if (problem != null) { plan.NotRemoved.Add(path + ": " + problem); return; }
            var it = new RemovalItem(); it.Id = id; it.GroupId = g.Id; it.Kind = "app-folder"; it.Path = path; it.What = what;
            it.Bytes = SafeFs.Size(path, null);
            it.Tag = kind;
            g.Items.Add(it);
        }

        // A fixed-name folder inside the claimed data folder: whole, by its real place inside it, never through a link.
        static void AddData(RemovalPlan plan, RemovalGroup g, Layout l, string id, string rel, string what)
        {
            string path = System.IO.Path.Combine(l.DataFolder, rel);
            if (!Directory.Exists(path) && !File.Exists(path)) return;
            if (SafeFs.IsLink(path) || !SafeFs.PathHasNoLink(path)) { plan.NotRemoved.Add(path + ": it is, or is reached through, a link"); return; }
            if (!SafeFs.Inside(path, l.DataFolder)) { plan.NotRemoved.Add(path + ": it is not inside the folder for the big files"); return; }
            var it = new RemovalItem(); it.Id = id; it.GroupId = g.Id; it.Kind = "data-folder"; it.Path = path; it.What = what; it.Tag = rel;
            it.Bytes = SafeFs.Size(path, null);
            g.Items.Add(it);
        }

        public static RemovalPlan Build(Layout l, MachineFile machine, Ledger ledger, IComfyInstall comfy)
        {
            var plan = new RemovalPlan();
            string data = l.DataFolder;
            resuming = new HashSet<string>();
            foreach (string p in RemovalRunner.InProgress(l.ProjectRoot)) resuming.Add(SafeFs.Norm(p));
            replaced = new HashSet<string>();
            foreach (string p in RemovalRunner.Replaced(l.ProjectRoot)) replaced.Add(SafeFs.Norm(p));

            // 1. the app's Python, tools and screens
            var g1 = new RemovalGroup(); g1.Id = "tools"; g1.Title = "The app's Python, tools and screens"; g1.DefaultOn = true;
            g1.Sentence = "What VGAC set up so the app can run. VGAC.exe makes all of it again next time.";
            AddApp(plan, g1, "venv", "venv", l.Venv, "The app's Python environment");
            AddApp(plan, g1, "node_modules", "node_modules", System.IO.Path.Combine(l.FrontendDir, "node_modules"), "The screens' packages");
            AddApp(plan, g1, "dist", "dist", System.IO.Path.Combine(l.FrontendDir, "dist"), "The built screens");
            // the folder for the big files: VGAC's only when its marker matches this install's settings (necessary, not sufficient: each
            // item is also a real place inside it, never a link)
            DataStatus ds = DataFolders.Check(data, machine, l.ProjectRoot);
            // While a move of the big files is unfinished, which place is whole depends on its step: nothing in the folder for the big files
            // (nor VGAC's own ComfyUI) is offered until the move is finished or abandoned.
            bool moving = MoveRunner.Load(l.ProjectRoot, l.DataFolder) != null;
            if (moving) plan.Notes.Add("A move of the big files is not finished. Nothing in the folder for the big files, and not VGAC's own ComfyUI, is offered for removal until the move is finished or abandoned (Move the big files).");
            bool dataOurs = ds.State == DataState.Ours && !moving;
            if (dataOurs)
            {
                AddData(plan, g1, l, "uv", "tools\\uv", "The package tool (uv)");
                AddData(plan, g1, l, "node", "tools\\node", "Node.js (used to build the screens)");
                AddData(plan, g1, l, "python", "python", "The private Python");
                AddData(plan, g1, l, "uvcache", "uv-cache", "uv's download cache");
                AddData(plan, g1, l, "npmcache", "npm-cache", "npm's download cache");
                AddData(plan, g1, l, "downloads", "downloads", "Files being downloaded");
                AddData(plan, g1, l, "webview2", "webview2", "The app window's data");
                if (Directory.Exists(data))
                {
                    var left = new List<string>();
                    foreach (string e in Directory.GetFileSystemEntries(data))
                    {
                        string name = System.IO.Path.GetFileName(e);
                        if (!DataFolders.IsFixedName(name) && !string.Equals(name, DataFolders.MarkerName, StringComparison.OrdinalIgnoreCase)) left.Add(name);
                    }
                    if (left.Count > 0) plan.Notes.Add("Left for you in the folder for the big files (" + data + "), because they are not VGAC's: " + string.Join(", ", left.ToArray()) + ".");
                }
            }
            else if (Directory.Exists(data) && DataFolders.FixedNamesPresent(data))
                plan.NotRemoved.Add(data + ": " + ds.Why + " Nothing in it is removed. Use 'Use this folder for VGAC only' in Check and repair if it holds only VGAC's own folders.");
            foreach (string left in Repair.Leftovers(l, dataOurs))
            {
                if (!Directory.Exists(left) && !File.Exists(left)) continue;
                if (SafeFs.Inside(left, data) && dataOurs) AddData(plan, g1, l, "left:" + System.IO.Path.GetFileName(left), left.Substring(data.TrimEnd('\\').Length + 1), "A leftover of an interrupted job");
                else if (!SafeFs.Inside(left, data)) AddApp(plan, g1, "left:" + System.IO.Path.GetFileName(left), "leftover", left, "A leftover of an interrupted job");
            }
            plan.Groups.Add(g1);

            // 2. the app's own ComfyUI: removed by the backend's own installer (`comfy_install remove`), which proves it is VGAC's (marker AND
            // ledger) and decides what stays. The starter lists what the backend says and keeps no model of what is owned. It goes FIRST in
            // the run: the command needs the app's own Python, which the first group removes.
            var g2 = new RemovalGroup(); g2.Id = "comfy"; g2.Title = "VGAC's own ComfyUI"; g2.DefaultOn = true;
            g2.Sentence = "The ComfyUI VGAC installed for itself, removed by VGAC's own installer.";
            string croot = comfy.Root(data);
            if (moving && ComfyGuard.MarkerPresent(croot)) plan.ComfyUnconfirmed = true;     // its Python stays while a move is unfinished
            else if (ComfyGuard.MarkerPresent(croot))
            {
                ComfyState cs = comfy.State(data);
                if (cs.Problem != null) plan.ComfyUnconfirmed = true;
                if (cs.Problem != null) plan.Notes.Add("VGAC's own ComfyUI is not removed here: " + cs.Problem + " Nothing in " + croot + " was touched.");
                else if (SafeFs.IsLink(croot) || !SafeFs.PathHasNoLink(croot)) { plan.ComfyUnconfirmed = true; plan.NotRemoved.Add(croot + ": it is, or is reached through, a link"); }
                else if (OnlyKeptLeft(croot, cs.Keeps)) { }      // an earlier removal kept the models: nothing more to remove
                else
                {
                    long keptBytes = 0;
                    foreach (string k in cs.Keeps) if (Directory.Exists(k)) keptBytes += SafeFs.Size(k, null);
                    var it = new RemovalItem(); it.Id = "comfy:remove"; it.GroupId = "comfy"; it.Kind = "comfy-remove"; it.Path = croot;
                    it.What = "VGAC's own ComfyUI"; it.Bytes = Math.Max(0, SafeFs.Size(croot, null) - keptBytes); it.Tag = string.Join("|", cs.Keeps.ToArray());
                    g2.Items.Add(it);
                }
            }
            plan.Groups.Add(g2);

            // 3 and 4: models and packs VGAC downloaded, and node packs it put into a linked ComfyUI (ledger kind added)
            var g3 = new RemovalGroup(); g3.Id = "models"; g3.Title = "Models and packs VGAC downloaded"; g3.DefaultOn = false;
            g3.Sentence = "Files VGAC downloaded. Other programs may use them. Models you added yourself are never listed.";
            var g4 = new RemovalGroup(); g4.Id = "packs"; g4.Title = "Node packs VGAC put into a ComfyUI you linked"; g4.DefaultOn = false;
            g4.Sentence = "One folder per pack, inside that ComfyUI's custom_nodes. The Python packages they installed there are not removed.";
            foreach (object o in ledger.Items)
            {
                var d = Entry(o);
                if (d == null) continue;
                string kind = S(d, "kind"), path = S(d, "path");
                if (kind == "pip-note") { plan.Notes.Add("Python packages installed into a linked ComfyUI by " + S(d, "what") + " are not removed: " + S(d, "packages")); continue; }
                if (kind != "added" || path.Length == 0) continue;
                // B6: the ledger's path must be a plain absolute path, exactly as stored (no relative part, no other spelling of it)
                if (!System.IO.Path.IsPathRooted(path) || !string.Equals(Path.GetFullPath(path).TrimEnd('\\'), path.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                { plan.NotRemoved.Add(path + ": the record of it is not a plain full path, so it is left alone"); continue; }
                if (!File.Exists(path) && !Directory.Exists(path)) continue;
                if (SafeFs.Norm(path) == SafeFs.Norm(comfy.Root(data)) || IsKnownAppPath(l, path)) continue;   // handled above
                if (!SafeFs.PathHasNoLink(path)) { plan.NotRemoved.Add(path + ": it is, or is reached through, a link"); continue; }
                if (File.Exists(path))
                {
                    long have = new FileInfo(path).Length, want = N(d, "bytes");
                    if (want > 0 && want != have) { plan.NotRemoved.Add(path + ": it is not the file VGAC added any more (its size changed)"); continue; }
                    DateTime when;
                    if (DateTime.TryParse(S(d, "when"), null, System.Globalization.DateTimeStyles.AdjustToUniversal | System.Globalization.DateTimeStyles.AssumeUniversal, out when)
                        && File.GetLastWriteTimeUtc(path) > when.AddMinutes(5)) { plan.NotRemoved.Add(path + ": it was changed after VGAC added it"); continue; }
                    var it = new RemovalItem(); it.Id = "file:" + path; it.GroupId = "models"; it.Kind = "ledger-file"; it.Path = path; it.What = S(d, "what"); it.IsFile = true; it.Bytes = have;
                    it.Tag = want.ToString();
                    g3.Items.Add(it);
                }
                else if (System.IO.Path.GetFileName(System.IO.Path.GetDirectoryName(path)) == "custom_nodes")
                {
                    // A2: a node pack is removed only while it is the very folder VGAC recorded: the same file id, and no file in it
                    // changed after VGAC added it. A ledger entry without an id (an earlier version) is kept, never guessed at.
                    string fid = S(d, "file_id"), when0 = S(d, "when");
                    // B6: a node pack lives in the custom_nodes of a ComfyUI folder (its parent is named ComfyUI, or holds main.py)
                    string comfyDir = System.IO.Path.GetDirectoryName(System.IO.Path.GetDirectoryName(path));
                    if (comfyDir == null || !(string.Equals(System.IO.Path.GetFileName(comfyDir), "ComfyUI", StringComparison.OrdinalIgnoreCase) || File.Exists(System.IO.Path.Combine(comfyDir, "main.py"))))
                    { plan.NotRemoved.Add(path + ": it is not inside a ComfyUI folder's custom_nodes, so it is left alone"); continue; }
                    if (fid.Length == 0) { plan.NotRemoved.Add(path + ": VGAC did not record which folder it added, so it is kept"); continue; }
                    if (SafeFs.FileId(path) != fid) { plan.NotRemoved.Add(path + ": it is not the folder VGAC added any more (its id changed)"); continue; }
                    if (PackChangedSince(path, when0)) { plan.NotRemoved.Add(path + ": a file in it changed after VGAC added it"); continue; }
                    var it = new RemovalItem(); it.Id = "pack:" + path; it.GroupId = "packs"; it.Kind = "ledger-pack"; it.Path = path; it.What = S(d, "what"); it.Bytes = SafeFs.Size(path, null);
                    it.Tag = fid + "|" + when0;
                    g4.Items.Add(it);
                }
                else plan.NotRemoved.Add(path + ": VGAC added it, but it is not a file or a node pack, so it is left for you");
            }
            plan.Groups.Add(g3); plan.Groups.Add(g4);

            // 5. VGAC's settings and records (last)
            var g5 = new RemovalGroup(); g5.Id = "settings"; g5.Title = "VGAC's settings and records"; g5.DefaultOn = false;
            g5.Sentence = "This computer's settings file, what VGAC remembers about the install, and its logs.";
            string local = System.IO.Path.Combine(l.ProjectRoot, "local");
            foreach (string n in new[] { "machine.json", "machine.json.bak", "state.json", "starter-owned.json", "exe-aside.json", "update.json", "move.json", "remove.json", "installed.json" })
            {
                string p = System.IO.Path.Combine(local, n);
                if (!File.Exists(p) || SafeFs.IsLink(p)) continue;
                var it = new RemovalItem(); it.Id = "settings:" + n; it.GroupId = "settings"; it.Kind = "settings"; it.Path = p; it.What = n; it.IsFile = true; it.Bytes = new FileInfo(p).Length;
                g5.Items.Add(it);
            }
            string logs = System.IO.Path.Combine(l.ProjectRoot, "runtime", "logs");
            if (Directory.Exists(logs) && !SafeFs.IsLink(logs))
            {
                var it = new RemovalItem(); it.Id = "settings:logs"; it.GroupId = "settings"; it.Kind = "settings"; it.Path = logs; it.What = "Logs"; it.Bytes = SafeFs.Size(logs, null);
                g5.Items.Add(it);
            }
            plan.Groups.Add(g5);

            // 6. the person's own work: separate, behind a typed word, and only what its own content proves is VGAC's
            var g6 = new RemovalGroup(); g6.Id = "work"; g6.Title = "My projects and exported characters"; g6.DefaultOn = false; g6.NeedsTypedWord = true;
            g6.Sentence = "Your library (the folder with VGAC's database) and each export folder VGAC wrote (the ones with VGAC's manifest). The folder an export sits in is never removed.";
            string lib = LibraryFolder(l, machine);
            if (Directory.Exists(lib))
            {
                string why = LibraryFolders.Ours(lib, machine) ? LibraryOursProblem(l, lib) : (LibraryProblem(l, lib) ?? "VGAC cannot show that it made this folder (it has no VGAC library marker that matches this install), so nothing in it is removed. Delete what you want gone yourself");
                if (why != null) plan.NotRemoved.Add(lib + ": " + why);
                else
                {
                    // A library is touched only when it is dedicated: every entry at its top is something the app makes. If anything else is
                    // there (a person's own folders, even one called "projects"), nothing in it is removed.
                    var others = new List<string>();
                    foreach (string e in Directory.GetFileSystemEntries(lib)) if (!IsLibraryName(System.IO.Path.GetFileName(e)) && !IsLibraryMarker(System.IO.Path.GetFileName(e))) others.Add(System.IO.Path.GetFileName(e));
                    if (others.Count > 0)
                        plan.NotRemoved.Add(lib + ": it also holds things VGAC did not make (" + string.Join(", ", others.ToArray()) + "), so nothing in it is removed. Delete what you want gone yourself.");
                    else
                        foreach (string e in Directory.GetFileSystemEntries(lib))
                        {
                            string name = System.IO.Path.GetFileName(e);
                            if (IsLibraryMarker(name)) continue;      // the marker goes last, with the folder's tidy-up
                            if (SafeFs.IsLink(e)) { plan.NotRemoved.Add(e + ": it is a link"); continue; }
                            var it = new RemovalItem(); it.Id = "work:library:" + name; it.GroupId = "work"; it.Kind = "work-library"; it.Path = e; it.What = "Your library: " + name;
                            it.IsFile = File.Exists(e); it.Bytes = SafeFs.Size(e, null);
                            g6.Items.Add(it);
                        }
                }
            }
            string exp = ExportFolder(l, machine);
            if (Directory.Exists(exp))
            {
                string why = WorkPlaceProblem(l, exp);
                if (why != null) plan.NotRemoved.Add(exp + ": " + why);
                else
                {
                    int found = 0;
                    foreach (string child in Directory.GetDirectories(exp))
                    {
                        if (SafeFs.IsLink(child) || !IsVgacExport(child)) continue;
                        var it = new RemovalItem(); it.Id = "work:export:" + child; it.GroupId = "work"; it.Kind = "work-export"; it.Path = child; it.What = "An export: " + System.IO.Path.GetFileName(child); it.Bytes = SafeFs.Size(child, null);
                        g6.Items.Add(it); found++;
                    }
                    if (found > 0) plan.Notes.Add("Exports are removed one export folder at a time (only the ones holding VGAC's manifest); " + exp + " itself and anything else in it stay.");
                }
            }
            plan.Groups.Add(g6);
            plan.Groups.Remove(g2); plan.Groups.Insert(0, g2);    // see the note on group 2
            return plan;
        }

        // True when the install folder holds nothing but its marker and what the installer keeps (only a read of the folder).
        static bool OnlyKeptLeft(string root, List<string> keeps)
        {
            var kn = new List<string>(); foreach (string k in keeps) kn.Add(SafeFs.Norm(k));
            return OnlyKept(root, kn);
        }

        static bool OnlyKept(string dir, List<string> keeps)
        {
            foreach (string e in Directory.GetFileSystemEntries(dir))
            {
                string n = SafeFs.Norm(e);
                if (string.Equals(System.IO.Path.GetFileName(e), ComfyGuard.MarkerName, StringComparison.OrdinalIgnoreCase)) continue;
                if (keeps.Contains(n)) continue;
                if (keeps.Exists(delegate(string k) { return k.StartsWith(n + "\\"); }) && !SafeFs.IsLink(e) && OnlyKept(e, keeps)) continue;
                return false;
            }
            return true;
        }

        // Paths of the fixed app folders (so a ledger item for one of them is not listed twice).
        static bool IsKnownAppPath(Layout l, string path)
        {
            foreach (string p in new[] { l.Venv, l.PythonDir, System.IO.Path.GetDirectoryName(l.UvExe), l.NodeDir, l.UvCache, l.NpmCache, l.Downloads,
                System.IO.Path.Combine(l.DataFolder, "webview2"), System.IO.Path.Combine(l.FrontendDir, "node_modules"), System.IO.Path.Combine(l.FrontendDir, "dist") })
                if (SafeFs.Inside(path, p)) return true;
            return false;
        }

        // Checked again just before an item is deleted. null: still fine; else the plain reason it is skipped.
        // True when a file in the node pack (its __pycache__ aside: ComfyUI writes that itself) was changed after VGAC added it.
        public static bool PackChangedSince(string packDir, string whenUtc)
        {
            DateTime when;
            if (!DateTime.TryParse(whenUtc ?? "", null, System.Globalization.DateTimeStyles.AdjustToUniversal | System.Globalization.DateTimeStyles.AssumeUniversal, out when)) return true;
            try
            {
                foreach (string f in Directory.GetFiles(packDir, "*", SearchOption.AllDirectories))
                {
                    if (f.IndexOf(System.IO.Path.DirectorySeparatorChar + "__pycache__" + System.IO.Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) >= 0) continue;
                    if (File.GetLastWriteTimeUtc(f) > when.AddMinutes(5)) return true;
                }
                return false;
            }
            catch (Exception) { return true; }
        }

        public static string Revalidate(RemovalItem it, Layout l, IComfyInstall comfy, Ledger ledger, MachineFile machine)
        {
            if (!File.Exists(it.Path) && !Directory.Exists(it.Path)) return null;
            switch (it.Kind)
            {
                case "app-folder":
                    if (RemovalRunner.InProgress(l.ProjectRoot).Exists(delegate(string p) { return SafeFs.Norm(p) == SafeFs.Norm(it.Path); }))
                        return SafeFs.IsLink(it.Path) ? "it is a link, not a folder VGAC made" : null;
                    return AppFolderProblem(it.Tag, it.Path);
                case "data-folder":
                    // the marker must still match, and the item must still be a real place inside the data folder
                    if (DataFolders.Check(l.DataFolder, machine, l.ProjectRoot).State != DataState.Ours) return "the folder for the big files is not shown to be VGAC's";
                    if (SafeFs.IsLink(it.Path) || !SafeFs.PathHasNoLink(it.Path)) return "it is, or is reached through, a link";
                    return SafeFs.Inside(it.Path, l.DataFolder) ? null : "it is not inside the folder for the big files";
                case "comfy-remove":
                    if (SafeFs.Norm(it.Path) != SafeFs.Norm(comfy.Root(l.DataFolder)) || !SafeFs.Inside(it.Path, l.DataFolder)) return "it is not VGAC's own ComfyUI folder in the folder for the big files";
                    if (SafeFs.IsLink(it.Path) || !SafeFs.PathHasNoLink(it.Path)) return "it is, or is reached through, a link";
                    comfy.Forget();   // asked again now, not remembered
                    return comfy.State(l.DataFolder).Problem;
                case "ledger-file":
                    if (!File.Exists(it.Path)) return "it is not a file now";
                    if (!SafeFs.PathHasNoLink(it.Path)) return "it is, or is reached through, a link";
                    long want; long.TryParse(it.Tag ?? "0", out want);
                    return want > 0 && new FileInfo(it.Path).Length != want ? "it is not the file VGAC added any more" : null;
                case "ledger-pack":
                    if (!(SafeFs.PathHasNoLink(it.Path) && System.IO.Path.GetFileName(System.IO.Path.GetDirectoryName(it.Path)) == "custom_nodes")) return "it is not a node pack folder, or goes through a link";
                    string[] idWhen = (it.Tag ?? "").Split(new char[] { '|' }, 2);
                    if (idWhen.Length != 2 || idWhen[0].Length == 0 || SafeFs.FileId(it.Path) != idWhen[0]) return "it is not the folder VGAC added (its id changed)";
                    return PackChangedSince(it.Path, idWhen[1]) ? "a file in it changed after VGAC added it" : null;
                case "settings":
                    return SafeFs.Inside(it.Path, l.ProjectRoot) && !SafeFs.IsLink(it.Path) ? null : "it is not inside the project folder";
                case "work-library":
                    if (!IsLibraryName(System.IO.Path.GetFileName(it.Path))) return "it is not something the app makes in its library";
                    if (!LibraryFolders.Ours(System.IO.Path.GetDirectoryName(it.Path), machine)) return "the library folder is not shown to be VGAC's";
                    return LibraryOursProblem(l, System.IO.Path.GetDirectoryName(it.Path)) ?? (SafeFs.IsLink(it.Path) ? "it is a link" : null);
                case "work-export":
                    if (!IsVgacExport(it.Path)) return "it no longer holds VGAC's manifest";
                    return WorkPlaceProblem(l, System.IO.Path.GetDirectoryName(it.Path)) ?? (SafeFs.IsLink(it.Path) ? "it is a link" : null);
            }
            return "unknown item";
        }
    }

    // What the person is shown before anything is deleted.
    public static class RemovalSummary
    {
        public static string Size(long b)
        {
            if (b >= (1L << 30)) return (b / (double)(1L << 30)).ToString("0.0") + " GB";
            if (b >= (1L << 20)) return (b >> 20) + " MB";
            return Math.Max(1, b >> 10) + " KB";
        }

        public static string Text(RemovalPlan plan, ICollection<string> ticked, Layout l)
        {
            var sb = new StringBuilder();
            long total = 0;
            foreach (RemovalGroup g in plan.Groups)
            {
                if (!ticked.Contains(g.Id) || g.Items.Count == 0) continue;
                int bin = 0;
                foreach (RemovalItem it in g.Items) { it.BinShown = RemovalRules.ItemUsesBin(g, it); if (it.BinShown.Value) bin++; }
                string way = bin == g.Items.Count ? "goes to the Recycle Bin." : (bin == 0 ? "is deleted for good and cannot be restored." : "partly goes to the Recycle Bin and partly is deleted for good (marked below).");
                sb.AppendLine(g.Title + " (" + Size(g.Bytes) + "): " + way);
                var byFolder = new Dictionary<string, long>(); var counts = new Dictionary<string, int>();
                foreach (RemovalItem it in g.Items)
                {
                    total += it.Bytes;
                    string mark = bin != 0 && bin != g.Items.Count ? (it.BinShown == true ? "   [Recycle Bin]" : "   [deleted for good]") : "";
                    if (it.IsFile && g.Id == "models")
                    {
                        string dir = System.IO.Path.GetDirectoryName(it.Path);
                        long b; byFolder.TryGetValue(dir, out b); byFolder[dir] = b + it.Bytes;
                        int c; counts.TryGetValue(dir, out c); counts[dir] = c + 1;
                    }
                    else sb.AppendLine("   " + it.Path + "   " + Size(it.Bytes) + mark);
                    if (it.Kind == "comfy-remove")
                        sb.AppendLine("      VGAC's own files in this folder are deleted. Kept (not deleted, and listed here): " + (string.IsNullOrEmpty(it.Tag) ? "nothing" : it.Tag.Replace("|", ", ")) + ". Your output, input and user folders with files in them, and custom nodes VGAC did not add, are kept too.");
                }
                foreach (var kv in byFolder) sb.AppendLine("   " + kv.Key + ": " + counts[kv.Key] + " file(s), " + Size(kv.Value));
            }
            sb.AppendLine();
            sb.AppendLine("Total: " + Size(total) + " will be freed.");
            sb.AppendLine("Each folder named above is removed whole, with everything in it. Anything else in the folder for the big files is left for you.");
            sb.AppendLine("If the Recycle Bin cannot be used for an item, it is not deleted: you are asked whether to delete it for good.");
            sb.AppendLine("Links are unlinked, never followed: nothing outside the folders listed is touched.");
            sb.AppendLine("Not touched: the project folder, VGAC.exe, your own ComfyUI, Blender, Unity, models you added yourself, anything VGAC did not make.");
            if (plan.NotRemoved.Count > 0) { sb.AppendLine(); sb.AppendLine("Left alone because VGAC did not make it, cannot show that it did, or it changed:"); foreach (string n in plan.NotRemoved) sb.AppendLine("   " + n); }
            foreach (string n in plan.Notes) sb.AppendLine(n);
            return sb.ToString();
        }
    }

    public class RemovalResult
    {
        public List<string> Removed = new List<string>();
        public List<string> Skipped = new List<string>();       // "path: reason"
        public List<string> Locked = new List<string>();
        public List<string> Unlinked = new List<string>();
        public List<string> RecycleFailed = new List<string>(); // paths the Recycle Bin did not take; nothing was deleted for these
        public long Bytes;
        public bool Complete { get { return Skipped.Count == 0 && Locked.Count == 0 && RecycleFailed.Count == 0; } }
    }

    public static class RemovalRunner
    {
        public static string JournalPath(string root) { return System.IO.Path.Combine(root, "local", "remove.json"); }

        // Paths whose removal was started and not finished (so a half-deleted folder is still recognised next time).
        public static List<string> InProgress(string root)
        {
            var res = new List<string>();
            try
            {
                var d = Json.ParseObject(File.ReadAllText(JournalPath(root), Encoding.UTF8));
                object o;
                if (d.TryGetValue("inprogress", out o) && o is System.Collections.IEnumerable && !(o is string))
                    foreach (object x in (System.Collections.IEnumerable)o)
                    {
                        // "path|file id": the waiver for a half-deleted folder holds only for the very folder that was being removed;
                        // a folder made new since (somebody else's with the same name) has another file id and is not waived
                        string[] parts = Convert.ToString(x).Split('|');
                        if (parts.Length != 2) continue;
                        string now = SafeFs.FileId(parts[0]);
                        if (now.Length == 0 || now == parts[1]) res.Add(parts[0]);   // gone (nothing to waive) or still the very same folder
                    }
            }
            catch (Exception) { }
            return res;
        }

        // Paths whose removal was cut off and which are a different folder now (a new one was made with the same name): not VGAC's.
        public static List<string> Replaced(string root)
        {
            var res = new List<string>();
            try
            {
                var d = Json.ParseObject(File.ReadAllText(JournalPath(root), Encoding.UTF8));
                object o;
                if (d.TryGetValue("inprogress", out o) && o is System.Collections.IEnumerable && !(o is string))
                    foreach (object x in (System.Collections.IEnumerable)o)
                    {
                        string[] parts = Convert.ToString(x).Split('|');
                        if (parts.Length != 2) continue;
                        string now = SafeFs.FileId(parts[0]);
                        if (now.Length != 0 && now != parts[1]) res.Add(parts[0]);
                    }
            }
            catch (Exception) { }
            return res;
        }

        static void Mark(string root, string path, bool on)
        {
            try
            {
                var list = InProgress(root);
                string n = SafeFs.Norm(path);
                list.RemoveAll(delegate(string p) { return SafeFs.Norm(p) == n; });
                if (on) list.Add(path);
                var stored = new List<string>();
                foreach (string p in list)
                {
                    stored.Add(p + "|" + SafeFs.FileId(p));
                }
                string jp = JournalPath(root);
                Dictionary<string, object> d;
                try { d = Json.ParseObject(File.ReadAllText(jp, Encoding.UTF8)); } catch (Exception) { d = new Dictionary<string, object>(); }
                d["inprogress"] = stored;
                Directory.CreateDirectory(System.IO.Path.GetDirectoryName(jp));
                SafeFs.WriteAtomic(jp, Json.Write(d), null);
            }
            catch (Exception) { }
        }

        // Deletes the ticked groups, in order, settings last. Resumable: run it again after an interruption and the plan
        // (built from what is still on disk) holds only what remains. `work` needs `typed` to equal the word. An item meant
        // for the Recycle Bin that the bin does not take is NOT deleted unless `allowPermanent` is true.
        public static RemovalResult Run(RemovalPlan plan, ICollection<string> ticked, string typed, Layout l, MachineFile machine, Ledger ledger,
            IComfyInstall comfy, IRecycler recycler, SetupLog log, Action<string> say, ICollection<string> permanentFor)
        {
            var res = new RemovalResult();
            string gateWhy = MoveGate.Blocking(l.ProjectRoot);
            if (gateWhy != null) { res.Skipped.Add(gateWhy); log.Line("remove: refused: " + gateWhy); return res; }
            RemovalGroup work = plan.Get("work");
            if (ticked.Contains("work") && work != null && work.Items.Count > 0 && !RemovalRules.TypedWordOk(typed))
            {
                res.Skipped.Add("my projects and exported characters: the confirmation word was not typed");
                var t = new List<string>(ticked); t.Remove("work"); ticked = t;
            }
            WriteJournal(l.ProjectRoot, ticked);
            bool settingsTicked = false;
            var parentsTouched = new HashSet<string>();
            // VGAC's own ComfyUI is removed by a command that needs the app's Python: that Python stays while the ComfyUI is installed and is not
            // going in this run (nothing planned for it because its check failed, timed out or was refused), and when its removal failed.
            string keepPython = null;
            if (plan.ComfyUnconfirmed)
            {
                keepPython = "VGAC's own ComfyUI is installed but its installer did not confirm it (it could not be asked, or it refused), so it cannot be removed now, and it needs this Python";
            }
            // The private Python (uv's) is also the Python of ComfyUI's own environment: while that stays installed, the Python stays.
            string keepPythonDir = null;
            { RemovalGroup cg = plan.Get("comfy"); if (cg != null && cg.Items.Count > 0 && !ticked.Contains("comfy")) keepPythonDir = "VGAC's own ComfyUI is still installed (not ticked), and its Python environment uses this Python"; }
            foreach (RemovalGroup g in plan.Groups)
            {
                if (!ticked.Contains(g.Id) || g.Items.Count == 0) continue;
                if (g.Id == "settings") { settingsTicked = true; continue; }   // after everything else
                foreach (RemovalItem it in g.Items)
                {
                    try
                    {
                    if (it.BinShown == null) { res.Skipped.Add(it.Path + ": not shown in the summary, so not removed"); log.Line("remove: not shown, not removed: " + it.Path); continue; }   // A8: only what was shown
                    if (keepPythonDir != null && it.Kind == "data-folder" && it.Tag == "python")
                    {
                        string k2 = it.Path + ": kept, because " + keepPythonDir + " (still installed). Tick VGAC's own ComfyUI as well to remove it.";
                        res.Skipped.Add(k2); log.Line("remove: " + k2); continue;
                    }
                    if (keepPython != null && ((it.Kind == "app-folder" && it.Tag == "venv") || (it.Kind == "data-folder" && it.Tag == "python")))
                    {
                        string keep = it.Path + ": kept, because " + keepPython + ". Remove VGAC's own ComfyUI first (or together), then remove this again.";
                        res.Skipped.Add(keep); log.Line("remove: " + keep); continue;
                    }
                    if (say != null) say("Removing " + it.What + "...");
                    string why = RemovalPlanner.Revalidate(it, l, comfy, ledger, machine);
                    if (why != null) { res.Skipped.Add(it.Path + ": " + why); log.Line("remove: skipped " + it.Path + ": " + why); if (it.Kind == "comfy-remove") keepPython = "VGAC's own ComfyUI could not be removed, and its installer needs this Python"; continue; }
                    Mark(l.ProjectRoot, it.Path, true);
                    if (it.Kind == "comfy-remove")
                    {
                        string cwhy = comfy.Remove(it.Path);
                        if (cwhy != null) { res.Skipped.Add(it.Path + ": " + cwhy); log.Line("remove: VGAC's own ComfyUI was not removed: " + cwhy); Mark(l.ProjectRoot, it.Path, false); keepPython = "VGAC's own ComfyUI could not be removed, and its installer needs this Python"; continue; }
                        res.Removed.Add(it.Path); res.Bytes += it.Bytes; log.Line("remove: VGAC's own ComfyUI was removed by its installer (what it keeps stays: " + (string.IsNullOrEmpty(it.Tag) ? "nothing" : it.Tag) + ")");
                        Mark(l.ProjectRoot, it.Path, false);   // the ledger entry stays: the backend's own record of what it installed (it may be installed again)
                        continue;
                    }
                    RemoveOne(g, it, recycler, permanentFor, res, log);
                    SafeFs.Point("remove", "item:" + it.What);
                    if (!File.Exists(it.Path) && !Directory.Exists(it.Path)) { Mark(l.ProjectRoot, it.Path, false); ledger.RemoveUnder(it.Path); ledger.Save(); parentsTouched.Add(SafeFs.Norm(System.IO.Path.GetDirectoryName(it.Path))); }
                    }
                    catch (IOException e)
                    {
                        // B5: this item is said to be skipped; the rest of the list still runs (a failure of the disk or of a file)
                        res.Skipped.Add(it.Path + ": could not be removed (" + e.Message + ")"); log.Line("remove: skipped " + it.Path + " after an error: " + e.Message);
                    }
                }
                if (g.Id == "tools") TidyEmptyParents(l, ledger, log, parentsTouched);
            }
            if (settingsTicked)
            {
                RemovalGroup g = plan.Get("settings");
                string ledgerFile = ledger.Path;
                foreach (RemovalItem it in g.Items)
                {
                    if (string.Equals(it.Path, ledgerFile, StringComparison.OrdinalIgnoreCase) || it.What == "remove.json") continue;   // very last
                    if (it.BinShown == null) { res.Skipped.Add(it.Path + ": not shown in the summary, so not removed"); continue; }   // A8
                    string why = RemovalPlanner.Revalidate(it, l, comfy, ledger, machine);
                    if (why != null) { res.Skipped.Add(it.Path + ": " + why); continue; }
                    RemoveOne(g, it, recycler, permanentFor, res, log);
                }
                if (res.RecycleFailed.Count == 0)
                {
                    foreach (string last in new[] { ledgerFile, JournalPath(l.ProjectRoot) })
                        try { if (File.Exists(last)) File.Delete(last); } catch (Exception) { }
                    TryRemoveEmpty(System.IO.Path.Combine(l.ProjectRoot, "local"));
                    TryRemoveEmpty(System.IO.Path.Combine(l.ProjectRoot, "runtime"));
                }
                return res;
            }
            if (res.RecycleFailed.Count == 0) { try { File.Delete(JournalPath(l.ProjectRoot)); } catch (Exception) { } }
            return res;
        }

        static void RemoveOne(RemovalGroup g, RemovalItem it, IRecycler recycler, ICollection<string> permanentFor, RemovalResult res, SetupLog log)
        {
            if (!File.Exists(it.Path) && !Directory.Exists(it.Path)) return;
            // The answer the summary gave (A8). An item promised the bin that the bin no longer takes goes to RecycleFailed below, never
            // to DeleteTree, unless the person chose deletion for good for that item.
            bool wantBin = it.BinShown ?? RemovalRules.ItemUsesBin(g, it);
            if (wantBin)
            {
                if (recycler != null && recycler.Send(it.Path) && !File.Exists(it.Path) && !Directory.Exists(it.Path))
                {
                    res.Removed.Add(it.Path); res.Bytes += it.Bytes; log.Line("remove: " + it.Path + " removed through Windows (the Recycle Bin, or deleted for good if Windows asked and you agreed)");
                    return;
                }
                // The bin did not take it. Never fall back to permanent deletion silently: stop for this item and let the person choose.
                bool permitted = false;
                if (permanentFor != null) foreach (string pf in permanentFor) if (string.Equals(pf, it.Path, StringComparison.OrdinalIgnoreCase)) permitted = true;
                if (!permitted)
                {
                    res.RecycleFailed.Add(it.Path);
                    log.Line("remove: the Recycle Bin did not take " + it.Path + "; not deleted");
                    return;
                }
            }
            FsReport r = SafeFs.DeleteTree(it.Path);
            res.Bytes += r.Bytes;
            res.Unlinked.AddRange(r.Unlinked);
            foreach (string lk in r.Locked) { res.Locked.Add(lk); log.Line("remove: could not delete " + lk); }
            if (!File.Exists(it.Path) && !Directory.Exists(it.Path)) { res.Removed.Add(it.Path); log.Line("remove: deleted " + it.Path + (r.Unlinked.Count > 0 ? " (" + r.Unlinked.Count + " link(s) unlinked, not followed)" : "")); }
        }

        // The data folder's `tools` parent (only when this run just emptied something in it), and the data folder itself
        // when VGAC made it (the ledger says so) and nothing else is in it.
        static void TidyEmptyParents(Layout l, Ledger ledger, SetupLog log, HashSet<string> touched)
        {
            string tools = System.IO.Path.Combine(l.DataFolder, "tools");
            if (touched.Contains(SafeFs.Norm(tools))) TryRemoveEmpty(tools);
            // the folder VGAC made itself goes too, when nothing but its own marker is left in it
            if (ledger.Has(l.DataFolder, "folder") && !Proof.IsDangerousFolder(l.DataFolder) && Directory.Exists(l.DataFolder) && !SafeFs.IsLink(l.DataFolder))
            {
                bool onlyMarker = true;
                foreach (string e in Directory.GetFileSystemEntries(l.DataFolder)) if (!string.Equals(System.IO.Path.GetFileName(e), DataFolders.MarkerName, StringComparison.OrdinalIgnoreCase)) onlyMarker = false;
                if (onlyMarker)
                {
                    try { File.Delete(System.IO.Path.Combine(l.DataFolder, DataFolders.MarkerName)); } catch (Exception) { }
                    if (TryRemoveEmpty(l.DataFolder)) { ledger.RemoveUnder(l.DataFolder); ledger.Save(); log.Line("remove: the empty folder VGAC made for the big files was removed"); }
                }
            }
        }

        static bool TryRemoveEmpty(string dir)
        {
            try
            {
                if (!Directory.Exists(dir) || SafeFs.IsLink(dir) || Directory.GetFileSystemEntries(dir).Length > 0) return false;
                Directory.Delete(dir, false);
                return true;
            }
            catch (Exception) { return false; }
        }

        static void WriteJournal(string root, ICollection<string> ticked)
        {
            try
            {
                string p = JournalPath(root);
                Directory.CreateDirectory(System.IO.Path.GetDirectoryName(p));
                var d = new Dictionary<string, object>();
                d["state"] = "removing"; d["groups"] = new List<string>(ticked); d["when"] = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ");
                var keep = new List<string>();
                foreach (string ip in InProgress(root))
                {
                    keep.Add(ip + "|" + SafeFs.FileId(ip));
                }
                d["inprogress"] = keep;
                SafeFs.WriteAtomic(p, Json.Write(d), null);
            }
            catch (Exception) { }
        }
    }
}
