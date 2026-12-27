// The app on your phone over NordVPN Meshnet (backend phone.py, docs/PHONE.md). Pick this PC's Meshnet address, type
// the phone's, save, run the firewall command once as administrator, then turn it on. The app keeps running on the PC;
// the phone's browser opens the same page. On the phone itself this panel only shows the state.
import { useEffect, useState } from 'react'
import { api, type PhoneState } from '../api'
import { ErrorText } from './ui'

export default function PhonePanel() {
  const [data, setData] = useState<PhoneState | null>(null)
  const [address, setAddress] = useState('')
  const [phoneIp, setPhoneIp] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const take = (d: PhoneState) => {
    setData(d)
    setAddress(d.address ?? d.found[0]?.address ?? '')
    setPhoneIp(d.phone_ip ?? '')
  }
  useEffect(() => {
    api.phone().then(take, setError)
  }, [])

  const save = async (on: boolean) => {
    setBusy(true)
    setError(null)
    try {
      take(await api.savePhone({ on, address: address.trim() || null, phone_ip: phoneIp.trim() || null }))
    } catch (e) {
      setError(e)
    } finally {
      setBusy(false)
    }
  }

  if (!data) return <ErrorText error={error} />
  const changed = (address.trim() || null) !== data.address || (phoneIp.trim() || null) !== data.phone_ip
  const status = !data.on
    ? 'Off.'
    : data.listening
      ? `On. Open ${data.url} on your phone, with Meshnet on.`
      : data.error || 'Starting...'

  if (data.from_phone)
    return <div className="small" role="status">You are on your phone now. Change these settings on the PC.</div>

  return (
    <div className="phone-panel">
      <div className="muted small">
        Use the app from your phone's browser while it keeps running on this PC. Both devices need NordVPN with Meshnet on. Only the
        phone address below can open it. The address starts with http; Meshnet encrypts the traffic.
      </div>
      <label className="field-label small" htmlFor="phone-pc-address">This PC's Meshnet address</label>
      {data.found.length > 0 ? (
        <select id="phone-pc-address" value={address} onChange={(e) => setAddress(e.target.value)}>
          {data.address && !data.found.some((f) => f.address === data.address) && <option value={data.address}>{data.address} (not on this PC now)</option>}
          {data.found.map((f) => (
            <option key={f.address} value={f.address}>
              {f.address} ({f.adapter})
            </option>
          ))}
        </select>
      ) : (
        <>
          <input id="phone-pc-address" value={address} placeholder="100.64.0.10" onChange={(e) => setAddress(e.target.value)} />
          <div className="warn small">No Meshnet address found on this PC. Turn on Meshnet in NordVPN, then open this panel again.</div>
        </>
      )}
      <label className="field-label small" htmlFor="phone-ip">Your phone's Meshnet address</label>
      <input id="phone-ip" value={phoneIp} placeholder="100.64.0.20" onChange={(e) => setPhoneIp(e.target.value)} />
      <div className="row-gap">
        <button type="button" disabled={busy || !changed} onClick={() => void save(data.on)}>
          Save
        </button>
        <button type="button" className="primary" disabled={busy || !address.trim() || !phoneIp.trim()} onClick={() => void save(!data.on)}>
          {busy ? 'Working...' : data.on ? 'Turn off' : 'Turn on'}
        </button>
      </div>
      <div className={data.on && !data.listening ? 'warn small' : 'small'} role="status">
        {status}
      </div>
      {data.firewall_command && (
        <div className="small">
          Once, before the first use: open PowerShell as administrator and run this, so Windows lets only your phone in.
          <pre className="mono small phone-command">{data.firewall_command}</pre>
          If an address changes, first remove the old rule with <span className="mono">{data.remove_command}</span>, then run the new one.
        </div>
      )}
      <ErrorText error={error} />
    </div>
  )
}
