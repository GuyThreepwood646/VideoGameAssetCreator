// The Project page's Unity panel: which Unity project finished assets are imported into, and where they land in it.
import { useState, type FormEvent } from 'react'
import { api, type Project, type UnitySettings } from '../api'
import { hostPick } from '../desktop'
import { Info } from './Info'

const UNITY_DEFAULTS: UnitySettings = { folder: 'VGAC', by_type: false, by_folder: false, preview_scene: true, import_format: 'fbx' }

// The folder an asset lands in, as the person will see it in Unity's Project window.
function landingPath(s: UnitySettings): string {
  const folder = s.folder.trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '').replace(/^assets(\/|$)/i, '') || UNITY_DEFAULTS.folder
  return `Assets/${folder}/${s.by_folder ? '<your folder>/' : ''}${s.by_type ? '<asset type>/' : ''}<asset name>`
}

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))

export function UnityProjectPanel({ project, notice, onSaved }: { project: Project; notice?: string; onSaved: () => void }) {
  const linked = project.unity_project_path ?? ''
  const saved = project.unity_settings ?? UNITY_DEFAULTS
  const [path, setPath] = useState('')
  const [changing, setChanging] = useState(false)
  const [settings, setSettings] = useState<UnitySettings>(saved)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [done, setDone] = useState('')
  const host = hostPick()
  const dirty =
    settings.folder !== saved.folder ||
    settings.by_type !== saved.by_type ||
    settings.by_folder !== saved.by_folder ||
    settings.preview_scene !== saved.preview_scene ||
    (settings.import_format ?? 'fbx') !== (saved.import_format ?? 'fbx')

  const save = async (body: Parameters<typeof api.updateProject>[1], said: string) => {
    setBusy(true)
    setError('')
    setDone('')
    try {
      const p = await api.updateProject(project.id, body)
      setSettings(p.unity_settings ?? UNITY_DEFAULTS)
      setChanging(false)
      setPath('')
      setDone(said)
      onSaved()
    } catch (e) {
      setError(messageOf(e))
    } finally {
      setBusy(false)
    }
  }
  const associate = (folder: string) => {
    if (folder.trim()) void save({ unity_project_path: folder.trim() }, 'Associated. Each Hand off from now on is also imported into it.')
  }
  const choose = async () => {
    const picked = await host?.pickFolder('Choose your Unity project folder (the one that holds Assets)')
    if (!picked) return
    setPath(picked)
    associate(picked)
  }

  return (
    <section className="card unity-panel" aria-label="Unity project">
      <h2 className="card-title">
        Unity project
        <Info term="term.unity_link" />
      </h2>
      {notice && !linked && <p className="bad-text small" role="status">{notice}</p>}
      {linked && !changing ? (
        <>
          <p className="small unity-linked">
            Associated with <span className="mono">{linked}</span>. Each Hand off is also imported into it. For an asset finished earlier, use Export to Unity in its card menu.
          </p>
          <div className="row-gap">
            <button type="button" className="small-btn" disabled={busy} onClick={() => setChanging(true)}>
              Change folder
            </button>
            <button type="button" className="small-btn" disabled={busy} onClick={() => void save({ unity_project_path: '' }, 'Removed. Nothing in the Unity project was deleted.')}>
              Remove association
            </button>
          </div>
        </>
      ) : (
        <form
          onSubmit={(e: FormEvent) => {
            e.preventDefault()
            associate(path)
          }}
        >
          <p className="muted small">Finished assets are then imported into your Unity project automatically.</p>
          <label className="field">
            <span className="field-label">Unity project folder</span>
            <input type="text" value={path} onChange={(e) => setPath(e.target.value)} placeholder="The full path of the folder that holds Assets and ProjectSettings" />
          </label>
          <div className="row-gap">
            <button type="submit" className="primary small-btn" disabled={busy || !path.trim()}>
              Associate with Unity project
            </button>
            {host && (
              <button type="button" className="small-btn" disabled={busy} onClick={() => void choose()}>
                Choose folder...
              </button>
            )}
            {changing && (
              <button type="button" className="small-btn" disabled={busy} onClick={() => setChanging(false)}>
                Cancel
              </button>
            )}
          </div>
        </form>
      )}
      <form
        className="unity-settings"
        onSubmit={(e: FormEvent) => {
          e.preventDefault()
          void save({ unity_settings: settings }, 'Saved. The next import uses these settings.')
        }}
      >
        <h3 className="field-label">Where assets land</h3>
        <label className="field">
          <span className="field-label">Folder under Assets</span>
          <input type="text" value={settings.folder} onChange={(e) => setSettings({ ...settings, folder: e.target.value })} placeholder={UNITY_DEFAULTS.folder} />
        </label>
        <label className="small tile-toggle unity-check">
          <input type="checkbox" checked={settings.by_folder} onChange={(e) => setSettings({ ...settings, by_folder: e.target.checked })} /> A subfolder for each of this project's folders (an asset in no folder goes straight into the folder above)
        </label>
        <label className="small tile-toggle unity-check">
          <input type="checkbox" checked={settings.by_type} onChange={(e) => setSettings({ ...settings, by_type: e.target.checked })} /> A subfolder for each asset type (Characters, Creatures, Props, Vehicles, Environment)
        </label>
        <label className="small tile-toggle unity-check">
          <input type="checkbox" checked={settings.preview_scene} onChange={(e) => setSettings({ ...settings, preview_scene: e.target.checked })} /> Add the preview scene (a lit scene in Assets/VGAC/_Showcase with the last asset)
        </label>
        <label className="field">
          <span className="field-label">Import format</span>
          <select
            value={settings.import_format ?? 'fbx'}
            onChange={(e) => setSettings({ ...settings, import_format: e.target.value as 'fbx' | 'glb_gltfast' })}
          >
            <option value="fbx">FBX (default: Unity Humanoid, URP prefab, colliders, LODs)</option>
            <option value="glb_gltfast">GLB for glTFast (copies the GLB only: no prefab, colliders, LODs or scripts; needs the glTFast package)</option>
          </select>
        </label>
        <p className="muted small unity-path">
          An asset lands in <span className="mono">{landingPath(settings)}</span>. Assets already imported stay where they are.
        </p>
        <div className="row-gap">
          <button type="submit" className="primary small-btn" disabled={busy || !dirty}>
            Save settings
          </button>
          <button type="button" className="small-btn" disabled={busy} onClick={() => setSettings(UNITY_DEFAULTS)}>
            Use the defaults
          </button>
        </div>
      </form>
      {error && <div className="feedback-error small" role="alert">{error}</div>}
      {done && <div className="muted small" role="status">{done}</div>}
    </section>
  )
}
