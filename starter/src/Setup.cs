// What the starter sets up before the backend can answer, and how it decides what is still needed.
// Pure decisions (Planner) are separate from effects (IHost), so the decisions are tested without a network.
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace Vgac.Starter
{
    // Pinned downloads. A file whose SHA-256 differs is set aside and never used.
    public static class Pins
    {
        public const string UvUrl = "https://github.com/astral-sh/uv/releases/download/0.13.8/uv-x86_64-pc-windows-msvc.zip";
        public const string UvSha256 = "529e78a9cec6cd7e3e014f7ecd8bda0c113969d4ed0f2efeedb85c30943325b8";
        public const string NodeUrl = "https://nodejs.org/dist/v22.23.5/node-v22.23.5-win-x64.zip";
        public const string NodeSha256 = "4a191082e9706866830379d577d2cc8a50c776fcd9436a8d061b063ed0d9a0e3";
        public const string PythonVersion = "3.13";
        // The oldest Node that builds the screens; the same figure as backend\vgac\data\minimum_versions.json.
        public const int MinNodeMajor = 22;
        public const int MinNodeMinor = 12;
        // Rough room the first run needs on the data folder's drive: Python and packages, Node, and the screens' packages.
        public const long NeedBytes = 3L * 1024 * 1024 * 1024;
        public const string Hosts = "github.com (the package tool), pypi.org and files.pythonhosted.org (the app's Python packages), nodejs.org and registry.npmjs.org (to build the screens)";
    }

    public class Layout
    {
        public string ProjectRoot;
        public string DataFolder;

        public Layout(string projectRoot, string dataFolder)
        {
            ProjectRoot = Path.GetFullPath(projectRoot);
            DataFolder = Path.GetFullPath(dataFolder);
        }

        public string UvExe { get { return Path.Combine(DataFolder, "tools", "uv", "uv.exe"); } }
        public string NodeDir { get { return Path.Combine(DataFolder, "tools", "node"); } }
        public string PythonDir { get { return Path.Combine(DataFolder, "python"); } }
        public string UvCache { get { return Path.Combine(DataFolder, "uv-cache"); } }
        public string NpmCache { get { return Path.Combine(DataFolder, "npm-cache"); } }
        public string Venv { get { return Path.Combine(ProjectRoot, "backend", ".venv"); } }
        public string VenvPython { get { return Path.Combine(Venv, "Scripts", "python.exe"); } }
        public string Requirements { get { return Path.Combine(ProjectRoot, "backend", "requirements.txt"); } }
        public string FrontendDir { get { return Path.Combine(ProjectRoot, "frontend"); } }
        public string Lock { get { return Path.Combine(FrontendDir, "package-lock.json"); } }
        public string DistIndex { get { return Path.Combine(FrontendDir, "dist", "index.html"); } }
        public string StatePath { get { return Path.Combine(ProjectRoot, "local", "state.json"); } }
        public string Downloads { get { return Path.Combine(DataFolder, "downloads"); } }

        public static string DefaultDataFolder(string projectRoot)
        {
            return Path.Combine(projectRoot, "local", "data");
        }

        // How a data folder is written to the settings: relative to the project when it lies inside it (so the settings follow a project
        // that is moved), else absolute.
        public static string Stored(string projectRoot, string folder)
        {
            string full = Path.GetFullPath(folder).TrimEnd('\\');
            string root = Path.GetFullPath(projectRoot).TrimEnd('\\');
            if (full.StartsWith(root + "\\", StringComparison.OrdinalIgnoreCase)) return full.Substring(root.Length + 1);
            return full;
        }

        // The one rule for %NAME% in a folder setting, the same in the backend (comfy_install.expand_percent): a folder that exists under
        // exactly this name is taken as it is; else %NAME% is the environment variable, except the families the backend's commands run
        // without (VGAC_, UV_, PIP_, PYTHON, VIRTUAL_ENV, CONDA_), which stay as written. Nothing else is expanded.
        public static string ExpandSetting(string text)
        {
            if (text.IndexOf('%') < 0 || Directory.Exists(text)) return text;
            return System.Text.RegularExpressions.Regex.Replace(text, "%([^%]+)%", delegate(System.Text.RegularExpressions.Match m)
            {
                string name = m.Groups[1].Value;
                string up = name.ToUpperInvariant();
                foreach (string pre in new[] { "VGAC_", "UV_", "PIP_", "PYTHON", "VIRTUAL_ENV", "CONDA_" }) if (up.StartsWith(pre)) return m.Value;
                string v = Environment.GetEnvironmentVariable(name);
                return v ?? m.Value;
            });
        }

        // The data folder: the person's choice in machine.json, else local/data in the project. Relative values are
        // read against the project folder.
        public static Layout From(string projectRoot, MachineFile machine)
        {
            string chosen = machine.GetString("starter", "dataFolder");
            if (!string.IsNullOrEmpty(chosen)) chosen = ExpandSetting(chosen);
            string data = string.IsNullOrEmpty(chosen) ? DefaultDataFolder(projectRoot)
                : (Path.IsPathRooted(chosen) ? chosen : Path.Combine(projectRoot, chosen));
            return new Layout(projectRoot, data);
        }
    }

    // What the folder looks like now (reads only).
    public class Probe
    {
        public bool UvPresent;
        public bool VenvPythonPresent;
        public bool DistPresent;
        public string NodeFound;       // path of a usable node.exe (Node 22.12 or newer), or null
        public string RequirementsHash;
        public string LockHash;
        public string SourceHash;
        public string StateProject;    // the project folder the last install was made in
        public string StateRequirements;
        public string StateLock;
        public string StateSource;
        public string StateData;       // the data folder the install was made with (null in older records)
        public string DataFolder;      // the data folder now
    }

    public static class Planner
    {
        // The steps still needed, in the order they run: uv, venv, packages, node, screens.
        public static List<string> Plan(Probe p, string projectRoot)
        {
            var steps = new List<string>();
            bool moved = (p.StateProject != null && !SamePath(p.StateProject, projectRoot))
                || (p.StateData != null && p.DataFolder != null && !SamePath(p.StateData, p.DataFolder));   // the venv points into both
            bool venv = !p.VenvPythonPresent || moved;
            bool packages = venv || p.StateRequirements != p.RequirementsHash;
            bool screens = !p.DistPresent || p.StateLock != p.LockHash || p.StateSource != p.SourceHash;
            if ((venv || packages) && !p.UvPresent) steps.Add("uv");
            if (venv) steps.Add("venv");
            if (packages) steps.Add("packages");
            if (screens && p.NodeFound == null) steps.Add("node");
            if (screens) steps.Add("screens");
            return steps;
        }

        public static bool SamePath(string a, string b)
        {
            return string.Equals(Path.GetFullPath(a).TrimEnd('\\'), Path.GetFullPath(b).TrimEnd('\\'), StringComparison.OrdinalIgnoreCase);
        }

        public static string Plain(string step)
        {
            switch (step)
            {
                case "uv": return "Get the small package tool (uv, about 20 MB)";
                case "venv": return "Make the app's private Python " + Pins.PythonVersion + " (about 100 MB, not added to Windows)";
                case "packages": return "Install the app's Python packages (about 1 GB)";
                case "node": return "Get Node.js to build the screens (about 35 MB, used only for the build)";
                case "screens": return "Build the screens (about a minute)";
            }
            return step;
        }
    }

    public static class ProbeReader
    {
        public static Probe Read(Layout l, IHost host)
        {
            var p = new Probe();
            p.DataFolder = l.DataFolder;
            p.UvPresent = File.Exists(l.UvExe);
            p.VenvPythonPresent = File.Exists(l.VenvPython);
            p.DistPresent = File.Exists(l.DistIndex);
            p.RequirementsHash = File.Exists(l.Requirements) ? Hashing.Sha256File(l.Requirements) : "";
            p.LockHash = File.Exists(l.Lock) ? Hashing.Sha256File(l.Lock) : "";
            p.SourceHash = SourceHash(l.FrontendDir);
            p.NodeFound = FindNode(l, host);
            if (File.Exists(l.StatePath))
            {
                try
                {
                    var d = Json.ParseObject(File.ReadAllText(l.StatePath, Encoding.UTF8));
                    p.StateProject = Str(d, "project");
                    p.StateRequirements = Str(d, "requirements");
                    p.StateLock = Str(d, "lock");
                    p.StateSource = Str(d, "source");
                    p.StateData = Str(d, "dataFolder");
                }
                catch (Exception) { /* unreadable state means "not installed yet": the steps run again */ }
            }
            return p;
        }

        static string Str(Dictionary<string, object> d, string k)
        {
            object v;
            return d.TryGetValue(k, out v) && v != null ? v.ToString() : null;
        }

        // Hash of the files the screens are built from (frontend/src, index.html, package.json, vite config).
        public static string SourceHash(string frontendDir)
        {
            var sb = new StringBuilder();
            var files = new List<string>();
            string src = Path.Combine(frontendDir, "src");
            if (Directory.Exists(src)) files.AddRange(Directory.GetFiles(src, "*", SearchOption.AllDirectories));
            string pub = Path.Combine(frontendDir, "public");
            if (Directory.Exists(pub)) files.AddRange(Directory.GetFiles(pub, "*", SearchOption.AllDirectories));
            foreach (string n in new[] { "index.html", "package.json", "vite.config.ts", "tsconfig.json", "tsconfig.app.json" })
            {
                string f = Path.Combine(frontendDir, n);
                if (File.Exists(f)) files.Add(f);
            }
            files.Sort(StringComparer.OrdinalIgnoreCase);
            foreach (string f in files)
                sb.Append(f.Substring(frontendDir.Length)).Append('=').Append(Hashing.Sha256File(f)).Append('\n');
            return Hashing.Sha256Text(sb.ToString());
        }

        // The private Node first (a person's own Node is not relied on to stay), then any Node 22.12 or newer on the PATH.
        // An older one is passed over, so setup fetches the pinned Node instead.
        public static string FindNode(Layout l, IHost host)
        {
            string mine = Path.Combine(l.NodeDir, "node.exe");
            if (File.Exists(mine)) return mine;
            string path = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string dir in path.Split(';'))
            {
                if (dir.Length == 0) continue;
                string exe;
                try { exe = Path.Combine(dir.Trim('"'), "node.exe"); } catch (ArgumentException) { continue; }
                if (!File.Exists(exe)) continue;
                if (NodeNewEnough(host.Capture(exe, "--version"))) return exe;
            }
            return null;
        }

        // "v22.23.5" -> true. Anything that does not read as major.minor.patch is not used.
        public static bool NodeNewEnough(string text)
        {
            if (text == null) return false;
            text = text.Trim();
            if (text.StartsWith("v")) text = text.Substring(1);
            string[] parts = text.Split('.');
            int major, minor;
            if (parts.Length < 2 || !int.TryParse(parts[0], out major) || !int.TryParse(parts[1], out minor)) return false;
            return major > Pins.MinNodeMajor || (major == Pins.MinNodeMajor && minor >= Pins.MinNodeMinor);
        }
    }

    // The effects. The real one is RealHost; tests use a fake.
    public interface IHost
    {
        void Download(string url, string dest, string sha256, Action<long, long> progress);
        void Unzip(string zip, string destDir);
        int Run(string exe, string args, string cwd, Dictionary<string, string> env, string logFile);
        string Capture(string exe, string args);
        long FreeBytes(string folder);
    }

    public class Progress
    {
        public Action<string> Say = delegate { };            // what is happening now
        public Action<double> Fraction = delegate { };       // 0..1 for the whole run
        public Func<bool> Cancelled = delegate { return false; };
    }

    public class SetupRunner
    {
        readonly Layout l;
        readonly IHost host;
        readonly MachineFile machine;
        readonly Ledger ledger;
        readonly SetupLog log;

        public SetupRunner(Layout layout, IHost host, MachineFile machine, Ledger ledger, SetupLog log)
        {
            this.l = layout; this.host = host; this.machine = machine; this.ledger = ledger; this.log = log;
        }

        Dictionary<string, string> UvEnv()
        {
            var env = new Dictionary<string, string>();
            env["UV_PYTHON_INSTALL_DIR"] = l.PythonDir;      // the private Python lives in the data folder
            env["UV_CACHE_DIR"] = l.UvCache;
            env["UV_PYTHON_PREFERENCE"] = "only-managed";     // never pick up a Python the person installed
            env["UV_PYTHON_INSTALL_REGISTRY"] = "0";          // nothing written to the Windows registry
            env["UV_NO_PROGRESS"] = "1";
            return env;
        }

        string StepLog(string name) { return Path.Combine(l.ProjectRoot, "runtime", "logs", "setup-" + name + ".log"); }

        public void Run(List<string> steps, Progress prog) { Run(steps, prog, true); }

        // `stamp` false: the run is a repair of one part, so it must not claim that everything else is up to date.
        public void Run(List<string> steps, Progress prog, bool stamp)
        {
            if (steps.Count == 0) { return; }
            if (!File.Exists(l.Requirements) || !Directory.Exists(l.FrontendDir))
                throw new StarterError("This folder does not look like the VGAC project (backend\\requirements.txt or frontend is missing).",
                    "Clone the project again, or put VGAC.exe back in the project folder.");
            // The folder for the big files is VGAC's only when it carries VGAC's marker for this install. It is checked at every setup,
            // not only when it was chosen: a setting from an earlier version, or one edited by hand, can name a drive root or a shared
            // place, or a folder full of somebody's files. A new or empty folder is claimed here, BEFORE any step puts anything in it,
            // so an interrupted setup can always be continued. Anything else stops here (NotClaimedError) and nothing is changed.
            string gateWhy = MoveGate.Blocking(l.ProjectRoot);
            if (gateWhy != null) throw new StarterError(gateWhy, "Nothing was changed.");
            // a folder the person chose (not the default inside the project) must not lie under a link either
            if (!Planner.SamePath(l.DataFolder, Layout.DefaultDataFolder(l.ProjectRoot)) && MoveRules.LinkInPath(l.DataFolder))
                throw new StarterError("The folder for the big files (" + l.DataFolder + ") is, or lies under, a link, so VGAC will not set up in it.", "Choose a real folder (Choose another folder).");
            bool existed = Directory.Exists(l.DataFolder);
            DataFolders.Claim(l.DataFolder, machine, l.ProjectRoot);
            if (!existed) ledger.Add("The folder for the big files", l.DataFolder, "folder", 0);   // removed later only if nothing but the marker is left
            long free = host.FreeBytes(l.DataFolder);
            if (free >= 0 && free < Pins.NeedBytes)
                throw new StarterError("Setup needs about " + (Pins.NeedBytes >> 30) + " GB; the drive of " + l.DataFolder + " has " + (free >> 20) + " MB free.",
                    "Choose another folder for the big files (on a drive with more room), or free some space, then start again.");
            log.Line("setup start: " + string.Join(",", steps.ToArray()) + "; data folder " + l.DataFolder);
            for (int i = 0; i < steps.Count; i++)
            {
                if (prog.Cancelled()) throw new StarterError("Setup was stopped. Nothing is broken; starting VGAC again continues where it stopped.");
                prog.Say(Planner.Plain(steps[i]) + "...");
                prog.Fraction((double)i / steps.Count);
                log.Line("step " + steps[i] + " begins");
                RunStep(steps[i], prog);
                log.Line("step " + steps[i] + " done");
            }
            prog.Fraction(1.0);
            if (stamp) WriteStamps(); else ledger.Save();
        }

        // A half-unpacked or put-aside folder of this program's, by its fixed name, inside the claimed folder for the big files.
        void ClearStaging(string folder)
        {
            if (!Directory.Exists(folder)) return;
            if (SafeFs.IsLink(folder)) throw new StarterError("The folder " + folder + " is a link, so VGAC will not use or clear it.", "Remove it yourself, then try again.");
            SafeFs.DeleteTree(folder);
        }

        void RunStep(string step, Progress prog)
        {
            switch (step)
            {
                case "uv": FetchZip("uv", Pins.UvUrl, Pins.UvSha256, Path.GetDirectoryName(l.UvExe), l.UvExe, prog); break;
                case "node": FetchNode(prog); break;
                case "venv":
                    // A venv made in another folder holds that folder's path; make it again here.
                    // The old one is put aside, not deleted, until the new one exists; if making it fails the old one comes back.
                    string venvOld = l.Venv + "-old";
                    if (Directory.Exists(venvOld)) SafeFs.DeleteTree(venvOld);
                    bool hadVenv = Directory.Exists(l.Venv);
                    if (hadVenv) SafeFs.MoveDir(l.Venv, venvOld);
                    try
                    {
                        MakeVenv();
                        if (!File.Exists(l.VenvPython)) throw new StarterError("The app's new Python did not come out right.", "Try again.");
                    }
                    catch (Exception)
                    {
                        if (hadVenv) { if (Directory.Exists(l.Venv)) SafeFs.DeleteTree(l.Venv); SafeFs.MoveDir(venvOld, l.Venv); }
                        throw;
                    }
                    if (hadVenv) SafeFs.DeleteTree(venvOld);
                    ledger.Add("The app's Python environment", l.Venv, "added", 0);
                    break;
                case "packages":
                    Exec(l.UvExe, "pip install --python \"" + l.VenvPython + "\" -r \"" + l.Requirements + "\"", l.ProjectRoot, UvEnv(), "packages",
                        "Could not install the app's Python packages", "Check that this computer is online (pypi.org), then try again. The log has the package that failed.");
                    break;
                case "screens":
                    string node = ProbeReader.FindNode(l, host);
                    if (node == null) throw new StarterError("Node.js is not available to build the screens.", "Try again; if it keeps failing, install Node.js 22.12 or newer from nodejs.org.");
                    var env = new Dictionary<string, string>();
                    env["PATH"] = Path.GetDirectoryName(node) + ";" + Environment.GetEnvironmentVariable("PATH");
                    env["npm_config_cache"] = l.NpmCache;        // npm's cache stays with the other big files, not in the user profile
                    Exec("cmd.exe", "/d /c npm ci --no-audit --no-fund", l.FrontendDir, env, "screens-install",
                        "Could not fetch the screens' packages", "Check that this computer is online (registry.npmjs.org), then try again.");
                    // Built beside the current screens and swapped in with two renames, so a running app never sees a half-built folder.
                    if (Directory.Exists(Path.Combine(l.FrontendDir, DistSwap.NewName))) SafeFs.DeleteTree(Path.Combine(l.FrontendDir, DistSwap.NewName));
                    Exec("cmd.exe", "/d /c npm run build -- --outDir " + DistSwap.NewName + " --emptyOutDir", l.FrontendDir, env, "screens-build",
                        "Could not build the screens", "Open the log to see the error; the app itself still works from its last build, if there is one.");
                    string swapProblem = DistSwap.Swap(l.FrontendDir);
                    if (swapProblem != null) throw new StarterError(swapProblem, "Try again; the app still works from its last build, if there is one.");
                    break;
                default: throw new StarterError("Unknown setup step: " + step);
            }
        }

        // uv links the Python it fetched under a second, shorter name. A drive that cannot hold such a link (a network or mapped folder,
        // for one) fails there, after the download; uv has no setting that skips the link (its copy mode only covers packages).
        void MakeVenv()
        {
            string logFile = StepLog("venv");
            long before = File.Exists(logFile) ? new FileInfo(logFile).Length : 0;
            try
            {
                Exec(l.UvExe, "venv \"" + l.Venv + "\" --python " + Pins.PythonVersion, l.ProjectRoot, UvEnv(), "venv",
                    "Could not make the app's Python", "Check that this computer is online (github.com and the Python download host), then try again.");
            }
            catch (StarterError)
            {
                if (!LinkRefused(TextFrom(logFile, before))) throw;
                throw new StarterError("Could not make the app's Python: the drive of " + l.DataFolder + " does not allow the folder links the package tool needs.",
                    "Choose another folder for the big files, on a local drive formatted NTFS (not a network, mapped or shared folder). If the project folder is on such a drive too, move the whole folder to a local one, then start again.");
            }
        }

        public static bool LinkRefused(string output)
        {
            return output.Contains("minor version link") || output.Contains("Python executable link");
        }

        static string TextFrom(string file, long offset)
        {
            try
            {
                using (var f = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                {
                    f.Seek(Math.Min(offset, f.Length), SeekOrigin.Begin);
                    using (var r = new StreamReader(f, Encoding.UTF8)) return r.ReadToEnd();
                }
            }
            catch (IOException) { return ""; }
        }

        void Exec(string exe, string args, string cwd, Dictionary<string, string> env, string logName, string failure, string fix)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(StepLog(logName)));
            log.Line("run " + exe + " " + args);
            int code = host.Run(exe, args, cwd, env, StepLog(logName));
            if (code != 0)
            {
                log.Line("exit " + code + " (see " + StepLog(logName) + ")");
                throw new StarterError(failure + " (exit code " + code + ").", fix);
            }
        }

        // Download, check against the pin, unpack into a temporary folder, then swap into place.
        void FetchZip(string what, string url, string sha, string targetDir, string mustExist, Progress prog)
        {
            Directory.CreateDirectory(l.Downloads);
            string zip = Path.Combine(l.Downloads, Path.GetFileName(new Uri(url).LocalPath));
            log.Line("download " + url + " -> " + zip);
            host.Download(url, zip, sha, delegate(long got, long total) { prog.Say(Planner.Plain(what == "uv" ? "uv" : "node") + " (" + (got >> 20) + " of " + (total >> 20) + " MB)..."); });
            string tmp = targetDir + ".new";
            ClearStaging(tmp);
            host.Unzip(zip, tmp);
            // uv's zip holds the files at its top level.
            SwapFolder(tmp, targetDir, mustExist, "The downloaded " + what + " did not hold the file it should (" + Path.GetFileName(mustExist) + ").");
            File.Delete(zip);
        }

        // The new folder replaces the old one by renames: the old one is put aside, the new one moved in and checked, and
        // only then is the old one deleted. If the new one is not right the old one gets its name back.
        void SwapFolder(string fresh, string target, string mustExist, string whenWrong)
        {
            string aside = target + ".old";
            ClearStaging(aside);
            Directory.CreateDirectory(Path.GetDirectoryName(target));
            bool had = Directory.Exists(target);
            if (had) SafeFs.MoveDir(target, aside);
            try
            {
                SafeFs.Point("swapfolder", target);
                SafeFs.MoveDir(fresh, target);
                if (!File.Exists(mustExist)) throw new StarterError(whenWrong, "Try again.");
            }
            catch (Exception)
            {
                if (had)
                {
                    if (Directory.Exists(target)) SafeFs.DeleteTree(target);
                    SafeFs.MoveDir(aside, target);
                }
                throw;
            }
            if (Directory.Exists(aside)) SafeFs.DeleteTree(aside);
        }

        void FetchNode(Progress prog)
        {
            Directory.CreateDirectory(l.Downloads);
            string zip = Path.Combine(l.Downloads, Path.GetFileName(new Uri(Pins.NodeUrl).LocalPath));
            log.Line("download " + Pins.NodeUrl + " -> " + zip);
            host.Download(Pins.NodeUrl, zip, Pins.NodeSha256, delegate(long got, long total) { prog.Say(Planner.Plain("node") + " (" + (got >> 20) + " of " + (total >> 20) + " MB)..."); });
            string tmp = l.NodeDir + ".new";
            ClearStaging(tmp);
            host.Unzip(zip, tmp);
            // Node's zip holds one folder (node-v22...-win-x64): its contents become the node folder.
            string inner = tmp;
            string[] subs = Directory.GetDirectories(tmp);
            if (subs.Length == 1 && !File.Exists(Path.Combine(tmp, "node.exe"))) inner = subs[0];
            SwapFolder(inner, l.NodeDir, Path.Combine(l.NodeDir, "node.exe"), "The downloaded Node.js did not hold node.exe.");
            if (inner != tmp && Directory.Exists(tmp)) Directory.Delete(tmp, true);
            File.Delete(zip);
        }

        // What a later start compares against (B7 of the plan): when nothing changed, setup is skipped.
        void WriteStamps()
        {
            var p = ProbeReader.Read(l, host);
            var d = new Dictionary<string, object>();
            d["project"] = l.ProjectRoot;
            d["requirements"] = p.RequirementsHash;
            d["lock"] = p.LockHash;
            d["source"] = p.SourceHash;
            d["dataFolder"] = l.DataFolder;
            Directory.CreateDirectory(Path.GetDirectoryName(l.StatePath));
            SafeFs.WriteAtomic(l.StatePath, Json.Write(d), null);
            // Only a folder the person chose is recorded; the default stays implicit so the project can be moved.
            if (!Planner.SamePath(l.DataFolder, Layout.DefaultDataFolder(l.ProjectRoot)) && machine.GetString("starter", "dataFolder") == null)
            {
                machine.Set("starter", "dataFolder", l.DataFolder);
                machine.Save();
            }
            ledger.Save();
        }
    }
}
