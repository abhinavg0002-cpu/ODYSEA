import { useEffect, useMemo, useRef, useState } from 'react'
import { MapContainer, TileLayer, LayersControl, Polyline, Circle, CircleMarker, Marker, Tooltip, useMap, useMapEvents } from 'react-leaflet'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import './App.css'

const API = 'http://127.0.0.1:8000'
const LEGS = [
  { id: 'leg1', short: 'I', name: 'Cape Town → Bharati' },
  { id: 'leg2', short: 'II', name: 'Bharati → Maitri' },
  { id: 'leg3', short: 'III', name: 'Maitri → Cape Town' },
]
// Labels describe what each option is ranked on, not a promise that it is "safe".
// The real differences are shown on each card (see delta()).
const MODES = {
  safest: { label: 'Lowest ice exposure', color: '#22d3ee', icon: '🛡️' },
  fastest: { label: 'Shortest time', color: '#fb923c', icon: '⚡' },
  fuel_efficient: { label: 'Lowest fuel', color: '#4ade80', icon: '⛽' },
  balanced: { label: 'Balanced', color: '#c084fc', icon: '⚖️' },
}
const ROLES = {
  planner: { label: 'Voyage Planner', icon: '🧭', mode: 'advanced', blurb: 'Compare routes, trade-offs and export the plan.' },
  master: { label: 'Ship Master / Navigator', icon: '⚓', mode: 'simple', blurb: 'One clear screen: route, hazards, alerts. Works offline.' },
  scientist: { label: 'Scientist / Analyst', icon: '🔬', mode: 'advanced', blurb: 'Data provenance, ice fields and model details.' },
  viewer: { label: 'Viewer / Evaluator', icon: '👁️', mode: 'simple', blurb: 'Guided read-only overview of the whole voyage.' },
}
const TAG = { danger: 'Danger', warn: 'Check', info: 'Note', ok: 'OK' }

// ---------- helpers ----------
const rad = (d) => (d * Math.PI) / 180
function nm(a, b) {
  const dLat = rad(b[0] - a[0]), dLon = rad(b[1] - a[1])
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(rad(a[0])) * Math.cos(rad(b[0])) * Math.sin(dLon / 2) ** 2
  return 2 * 3440.065 * Math.asin(Math.sqrt(h))
}
const pct = (v) => (v == null ? '–' : `${Math.round(v > 1 ? v : v * 100)}%`)
const distOf = (m) => m?.total_distance_nm ?? m?.distance_nm ?? 0
const signed = (x, d = 0) => `${x >= 0 ? '+' : ''}${x.toFixed(d)}`
// first clause of a long message, for the collapsed alert line
const brief = (t) => { const s = t.split(/[.;]\s/)[0]; return s.length > 80 ? `${s.slice(0, 77)}…` : s }
const sha = async (s) => {
  try {
    const b = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s))
    return [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, '0')).join('')
  } catch { return btoa(s) }
}
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d } catch { return d } },
  set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)) } catch { /* private mode */ } },
}
function useCountUp(value, ms = 700) {
  const [v, setV] = useState(0)
  useEffect(() => {
    let raf, t0
    const from = 0
    const tick = (t) => {
      t0 ??= t
      const k = Math.min(1, (t - t0) / ms)
      setV(from + (value - from) * (1 - Math.pow(1 - k, 3)))
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [value, ms])
  return v
}
const Num = ({ v, dec = 0, suffix = '' }) => {
  const x = useCountUp(Number(v) || 0)
  return <>{x.toLocaleString(undefined, { maximumFractionDigits: dec, minimumFractionDigits: dec })}{suffix}</>
}
function download(name, text, type) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type }))
  a.download = name
  a.click()
  URL.revokeObjectURL(a.href)
}

// ---------- login ----------
function Login({ onLogin }) {
  const [tab, setTab] = useState('login')
  const [role, setRole] = useState('planner')
  const [f, setF] = useState({ name: '', email: '', pw: '' })
  const [err, setErr] = useState('')
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value })

  async function submit(e) {
    e.preventDefault()
    setErr('')
    const users = store.get('odysea_users', [])
    const hash = await sha(f.pw)
    if (tab === 'register') {
      if (!f.name || !f.email || f.pw.length < 6) return setErr('Enter name, email and a password of 6+ characters.')
      if (users.some((u) => u.email === f.email)) return setErr('That email is already registered.')
      const u = { name: f.name, email: f.email, hash, role }
      store.set('odysea_users', [...users, u])
      return onLogin({ name: u.name, email: u.email, role })
    }
    const u = users.find((x) => x.email === f.email && x.hash === hash)
    if (!u) return setErr('Wrong email or password (or not registered yet).')
    onLogin({ name: u.name, email: u.email, role: u.role })
  }

  return (
    <div className="login">
      <div className="aurora" />
      {[...Array(14)].map((_, i) => <span key={i} className="floe" style={{ left: `${(i * 37) % 100}%`, animationDelay: `${i * -2.3}s`, width: 30 + ((i * 17) % 50), height: 14 + ((i * 11) % 24) }} />)}
      <div className="login-card">
        <div className="brand"><span className="logo">❄</span><div><h1>OdySea</h1><p>Antarctic ice · iceberg · route decision support</p></div></div>
        <div className="tabs">
          <button className={tab === 'login' ? 'on' : ''} onClick={() => setTab('login')}>Sign in</button>
          <button className={tab === 'register' ? 'on' : ''} onClick={() => setTab('register')}>Register</button>
        </div>
        <form onSubmit={submit}>
          {tab === 'register' && (
            <>
              <input placeholder="Full name" value={f.name} onChange={set('name')} />
              <div className="roles">
                {Object.entries(ROLES).map(([k, r]) => (
                  <button type="button" key={k} className={`role ${role === k ? 'on' : ''}`} onClick={() => setRole(k)}>
                    <span>{r.icon}</span><b>{r.label}</b><small>{r.blurb}</small>
                  </button>
                ))}
              </div>
            </>
          )}
          <input type="email" placeholder="Email" value={f.email} onChange={set('email')} />
          <input type="password" placeholder="Password" value={f.pw} onChange={set('pw')} />
          {err && <div className="err">{err}</div>}
          <button className="primary" type="submit">{tab === 'login' ? 'Sign in' : 'Create account'}</button>
        </form>
        <p className="fine">Demo login stored in this browser only. It is not real security.</p>
      </div>
    </div>
  )
}

// ---------- map pieces ----------
function Fit({ points }) {
  const map = useMap()
  // Leaflet sizes itself once at creation; re-measure whenever the grid cell changes size
  useEffect(() => {
    const ro = new ResizeObserver(() => map.invalidateSize())
    ro.observe(map.getContainer())
    return () => ro.disconnect()
  }, [map])
  useEffect(() => {
    if (points.length > 1) {
      map.invalidateSize()
      map.flyToBounds(L.latLngBounds(points), { padding: [60, 60], duration: 1.1 })
    }
  }, [points, map])
  return null
}
function Clicker({ on }) {
  useMapEvents({ click: (e) => on(e.latlng) })
  return null
}
const pulse = (c) => L.divIcon({ className: 'pin', html: `<span style="--c:${c}"></span>`, iconSize: [18, 18] })
const shipIcon = L.divIcon({ className: 'ship', html: '<div>🚢</div>', iconSize: [34, 34] })
const bergIcon = L.divIcon({ className: 'berg', html: '<svg viewBox="0 0 24 24"><path d="M3 20 9 6l4 7 3-4 5 11z" fill="#e0f2fe" stroke="#38bdf8" stroke-width="1.5"/></svg>', iconSize: [22, 22] })
const arrow = (deg, gale) => L.divIcon({ className: 'warrow', html: `<div style="transform:rotate(${deg}deg);color:${gale ? '#ef4444' : '#7dd3fc'}">➤</div>`, iconSize: [16, 16] })

// ---------- main ----------
export default function App() {
  const [user, setUser] = useState(() => store.get('odysea_session', null))
  if (!user) return <Login onLogin={(u) => { store.set('odysea_session', u); setUser(u) }} />
  return <Dashboard user={user} onLogout={() => { store.set('odysea_session', null); setUser(null) }} />
}

function Dashboard({ user, onLogout }) {
  const role = ROLES[user.role] ?? ROLES.planner
  const [plans, setPlans] = useState(null)
  const [error, setError] = useState('')
  const [view, setView] = useState('full') // full | leg1 | leg2 | leg3
  const [choice, setChoice] = useState({ leg1: 'safest', leg2: 'safest', leg3: 'safest' })
  const [advanced, setAdvanced] = useState(role.mode === 'advanced')
  const [layers, setLayers] = useState({ ice: true, icebergs: true, wind: true, gale: true, line60: true })
  const [bergs, setBergs] = useState(null)
  const [wind, setWind] = useState(null)
  const [offline, setOffline] = useState(null)
  const [prog, setProg] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  // what-if / replan
  const [placing, setPlacing] = useState(null) // 'berg' | 'storm'
  const [hazards, setHazards] = useState([])
  const [replan, setReplan] = useState(null)
  const [replanning, setReplanning] = useState(false)
  const [replanErr, setReplanErr] = useState('')
  const [mode, setMode] = useState('replay') // replay | live
  const [liveRes, setLiveRes] = useState(null)
  const [liveBusy, setLiveBusy] = useState(false)
  const [liveErr, setLiveErr] = useState('')
  const [liveStatus, setLiveStatus] = useState(null)
  const [iceSrc, setIceSrc] = useState('xgboost')
  const [rh, setRh] = useState(null) // replay with real date-matched hazards
  const [rhBusy, setRhBusy] = useState(false)
  const [rhErr, setRhErr] = useState('')
  const [val, setVal] = useState(null) // validation against the real voyage
  const [valErr, setValErr] = useState('')
  // hazard data only counts if its date is close to the voyage window being shown
  const bergOk = bergs?.gap_days == null || bergs.gap_days <= 14
  const windOk = wind?.gap_days == null || wind.gap_days <= 3

  // data
  useEffect(() => {
    fetch(`${API}/voyage/plan-all`).then((r) => r.json()).then((p) => {
      setPlans(p)
      const bad = Object.entries(p).filter(([, v]) => v.error)
      if (bad.length) setError(`Some legs failed: ${bad.map(([k, v]) => `${k}: ${v.error}`).join('; ')}`)
    }).catch(() => setError('Backend not reachable. Start it: uvicorn src.api.main:app (from the project root).'))
    fetch(`${API}/offline-status`).then((r) => r.json()).then(setOffline).catch(() => {})
  }, [])

  const legList = view === 'full' ? LEGS : LEGS.filter((l) => l.id === view)
  const routesOf = (id) => {
    const r = plans?.[id]?.routes ?? {}
    return Object.entries(r).filter(([, v]) => v?.metrics?.display !== false && v?.waypoints?.length)
  }
  const keyOf = (id) => (routesOf(id).some(([k]) => k === choice[id]) ? choice[id] : routesOf(id)[0]?.[0])
  const selected = (id) => plans?.[id]?.routes?.[keyOf(id)]
  // A leg with one corridor must not wear a "Lowest ice exposure" style label.
  const modeOf = (id, k, m) => (routesOf(id).length === 1
    ? { label: m?.display_name ?? 'Feasible corridor', color: MODES[k]?.color ?? '#94a3b8', icon: '🧭' }
    : (MODES[k] ?? { label: m?.display_name ?? k, color: '#94a3b8', icon: '•' }))

  // path the ship will follow in the current view
  const path = useMemo(() => {
    const pts = []
    legList.forEach((l) => selected(l.id)?.waypoints?.forEach((w) => pts.push([w.lat, w.lon])))
    return pts
  }, [plans, choice, view]) // eslint-disable-line
  const totals = useMemo(() => {
    let d = 0, h = 0, f = 0, mx = 0
    legList.forEach((l) => {
      const m = selected(l.id)?.metrics
      if (!m) return
      d += distOf(m); h += m.total_time_hours ?? 0; f += m.total_fuel_tonnes ?? 0
      mx = Math.max(mx, m.max_ice_on_route > 1 ? m.max_ice_on_route / 100 : m.max_ice_on_route ?? 0)
    })
    return { d, h, f, mx }
  }, [plans, choice, view]) // eslint-disable-line

  const cum = useMemo(() => {
    const c = [0]
    for (let i = 1; i < path.length; i++) c.push(c[i - 1] + nm(path[i - 1], path[i]))
    return c
  }, [path])
  const shipPos = useMemo(() => {
    if (path.length < 2) return null
    const target = prog * cum[cum.length - 1]
    let i = cum.findIndex((x) => x >= target)
    if (i <= 0) return path[0]
    const k = (target - cum[i - 1]) / (cum[i] - cum[i - 1] || 1)
    return [path[i - 1][0] + (path[i][0] - path[i - 1][0]) * k, path[i - 1][1] + (path[i][1] - path[i - 1][1]) * k]
  }, [prog, path, cum])

  useEffect(() => { setProg(0); setPlaying(false) }, [view, choice])
  const raf = useRef()
  useEffect(() => {
    if (!playing) return
    let last
    const tick = (t) => {
      last ??= t
      const dt = (t - last) / 1000; last = t
      setProg((p) => { const n = p + (dt * speed) / 40; if (n >= 1) { setPlaying(false); return 1 } return n })
      raf.current = requestAnimationFrame(tick)
    }
    raf.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf.current)
  }, [playing, speed])

  // alerts from real hazard layers near the selected path (proximity check only, not part of routing yet)
  const alerts = useMemo(() => {
    const out = []
    legList.forEach((l) => (plans?.[l.id]?.warnings ?? []).forEach((w) => out.push({ lvl: 'info', t: `Leg ${l.short}: ${typeof w === 'string' ? w : w.message ?? JSON.stringify(w)}` })))
    if (totals.mx >= 0.6) out.unshift({ lvl: 'danger', t: `Route enters ice up to ${pct(totals.mx)} concentration. Ice-class capability must be confirmed.` })
    const near = (a, b, deg) => Math.abs(a[0] - b[0]) < deg && Math.abs(a[1] - b[1]) < deg * 1.8
    const nb = (bergOk ? bergs?.icebergs ?? [] : []).filter((b) => path.some((p, i) => i % 3 === 0 && near(p, [b.lat, b.lon], 1.5)))
    if (nb.length) out.unshift({ lvl: 'danger', t: `${nb.length} tracked iceberg(s) within ~90 nm of the route (${bergs.source}).` })
    const ng = (windOk ? wind?.points ?? [] : []).filter((w) => w.gale && path.some((p, i) => i % 3 === 0 && near(p, [w.lat, w.lon], 3)))
    if (ng.length) out.unshift({ lvl: 'warn', t: `Gale-force wind (≥17.2 m/s) cells near the route (${wind.kind}, ${wind.valid_time}).` })
    if (bergs?.source && !bergOk) out.push({ lvl: 'info', t: `Iceberg file ${bergs.file_date} is ${bergs.gap_days} days from this voyage window, so iceberg alerts are off. Download matching NIC files.` })
    if (wind?.source && !windOk) out.push({ lvl: 'info', t: `Wind data (${wind.kind}, ${wind.valid_time ?? 'date unknown'}) is ${wind.gap_days} days from this voyage window, so gale alerts are off. Download matching ERA5 wind.` })
    if (!out.length) out.push({ lvl: 'ok', t: 'No hazard alerts for the selected route.' })
    return out
  }, [plans, totals, bergs, wind, bergOk, windOk, path, view]) // eslint-disable-line

  function why(id, key) {
    const rs = routesOf(id)
    const m = plans?.[id]?.routes?.[key]?.metrics
    if (!m) return ''
    if (rs.length === 1) return 'Only one feasible corridor exists on this leg for the data used, so no alternatives are shown. (Honest result, not a bug.)'
    const spread = (f) => { const v = rs.map(([, r]) => f(r.metrics)); return (Math.max(...v) - Math.min(...v)) / (Math.min(...v) || 1) * 100 }
    return `The options differ by only ${spread(distOf).toFixed(1)}% in distance and ${spread((x) => x.total_fuel_tonnes ?? 0).toFixed(1)}% in fuel. Pick by the trade-off line on each card.`
  }

  // trade-off of one option against the shortest-distance option on the same leg
  function delta(id, key) {
    const rs = routesOf(id)
    if (rs.length < 2) return ''
    const base = rs.reduce((a, b) => (distOf(b[1].metrics) < distOf(a[1].metrics) ? b : a))
    if (base[0] === key) return 'Shortest distance on this leg'
    const m = plans[id].routes[key].metrics, b = base[1].metrics
    const ice = pct(m.max_ice_on_route) === pct(b.max_ice_on_route) ? 'same max ice' : `max ice ${pct(m.max_ice_on_route)} vs ${pct(b.max_ice_on_route)}`
    return `vs shortest: ${signed(distOf(m) - distOf(b))} nm · ${signed((m.total_fuel_tonnes ?? 0) - (b.total_fuel_tonnes ?? 0))} t fuel · ${ice}`
  }

  function exportPlan(kind) {
    const rows = legList.map((l) => ({ leg: l.name, mode: keyOf(l.id), m: selected(l.id)?.metrics, wp: selected(l.id)?.waypoints ?? [] }))
    if (kind === 'geojson') {
      download('odysea_route.geojson', JSON.stringify({
        type: 'FeatureCollection',
        features: rows.map((r) => ({ type: 'Feature', properties: { leg: r.leg, mode: r.mode, ...r.m }, geometry: { type: 'LineString', coordinates: r.wp.map((w) => [w.lon, w.lat]) } })),
      }), 'application/geo+json')
    } else {
      const lines = ['leg,mode,seq,lat,lon', ...rows.flatMap((r) => r.wp.map((w, i) => `"${r.leg}",${r.mode},${i},${w.lat},${w.lon}`))]
      download('odysea_waypoints.csv', lines.join('\n'), 'text/csv')
    }
  }

  const [ice, setIce] = useState({})
  useEffect(() => {
    if (!plans) return
    let live = true
    setIce({})
    legList.forEach((l) => fetch(`${API}/ice/concentration?leg_id=${l.id}`).then((r) => r.json())
      .then((d) => live && d.c && setIce((p) => ({ ...p, [l.id]: d }))).catch(() => {}))
    return () => { live = false }
  }, [plans, view]) // eslint-disable-line
  // the leg the ship is on: ice, wind and icebergs follow it, so each leg shows its own season
  const activeLeg = useMemo(() => {
    if (path.length < 2) return legList[0].id
    const i = Math.max(0, cum.findIndex((x) => x >= prog * cum[cum.length - 1]))
    let n = 0
    for (const l of legList) { n += selected(l.id)?.waypoints?.length ?? 0; if (i < n) return l.id }
    return legList[legList.length - 1].id
  }, [prog, path, cum, plans, choice, view]) // eslint-disable-line
  const hz = plans?.[activeLeg]?.historical_replay
  const hazardDate = hz?.window_start && hz?.window_end
    ? new Date((Date.parse(hz.window_start.slice(0, 10)) + Date.parse(hz.window_end.slice(0, 10))) / 2).toISOString().slice(0, 10)
    : ''
  useEffect(() => {
    if (!plans) return
    let live = true  // a slow reply for an earlier date must not overwrite the current one
    const q = hazardDate ? `date=${hazardDate}` : ''
    fetch(`${API}/hazards/icebergs?${q}`).then((r) => r.json()).then((d) => live && setBergs(d)).catch(() => live && setBergs({ icebergs: [] }))
    fetch(`${API}/hazards/wind?step_deg=4&${q}`).then((r) => r.json()).then((d) => live && setWind(d)).catch(() => live && setWind({ points: [] }))
    return () => { live = false }
  }, [plans, hazardDate])
  useEffect(() => { setReplan(null); setReplanErr('') }, [view, choice, hazards])
  async function runReplan() {
    if (view === 'full' || !hazards.length) return
    const pos = shipPos ?? path[0]
    setReplanning(true); setReplanErr('')
    try {
      const res = await fetch(`${API}/voyage/replan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          leg_id: view, ship_lat: pos[0], ship_lon: pos[1],
          icebergs: hazards.filter((h) => h.type === 'berg').map((h) => ({ lat: h.lat, lon: h.lon })),
          storms: hazards.filter((h) => h.type === 'storm').map((h) => ({ lat: h.lat, lon: h.lon, radius_nm: 120, wind_ms: 24 })),
        }),
      })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail ?? 'Replan failed')
      setReplan(j)
    } catch (e) { setReplanErr(String(e.message ?? e)) } finally { setReplanning(false) }
  }

  useEffect(() => {
    if (mode !== 'live') return
    let alive = true
    fetch(`${API}/live/status`).then((r) => r.json()).then((d) => alive && setLiveStatus(d)).catch(() => alive && setLiveStatus({ error: 'Live endpoints not found. Install live.py and restart the API.' }))
    return () => { alive = false }
  }, [mode])
  useEffect(() => { setLiveRes(null); setLiveErr(''); setRh(null); setRhErr(''); setVal(null); setValErr('') }, [view])
  async function runReplayHazards() {
    if (view === 'full') return
    setRhBusy(true); setRhErr('')
    try {
      const res = await fetch(`${API}/voyage/plan-replay-hazards?leg_id=${view}`)
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail ?? 'Failed')
      setRh(j)
    } catch (e) { setRhErr(String(e.message ?? e)) } finally { setRhBusy(false) }
  }
  async function runValidate() {
    if (view === 'full') return
    setValErr('')
    try {
      const res = await fetch(`${API}/validate/track?leg_id=${view}`)
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail ?? 'Failed')
      setVal(j)
    } catch (e) { setValErr(String(e.message ?? e)) }
  }
  async function runLive() {
    if (view === 'full') return
    setLiveBusy(true); setLiveErr('')
    try {
      const res = await fetch(`${API}/live/plan`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ leg_id: view, ice_source: iceSrc }) })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail ?? 'Live planning failed')
      setLiveRes(j)
    } catch (e) { setLiveErr(String(e.message ?? e)) } finally { setLiveBusy(false) }
  }

  const ready = !!plans
  const km = Math.round(prog * (cum[cum.length - 1] || 0))
  const day = (prog * totals.h) / 24
  const viewLabel = view === 'full' ? 'Full voyage' : `Leg ${legList[0].short}`
  // full voyage is a round trip: first and last point are the same port
  const loop = path.length > 1 && nm(path[0], path[path.length - 1]) < 15

  return (
    <div className="app">
      <header>
        <div className="brand sm"><span className="logo">❄</span><b>OdySea</b><em>decision support only · the Master retains authority</em></div>
        <div className="head-r">
          {offline && <span className={`chip ${offline.offline_ready ? 'ok' : 'warn'}`}>{offline.offline_ready ? '● Offline plans ready' : '● Plans not cached'}</span>}
          <button className="chip btn" onClick={() => setAdvanced(!advanced)}>{advanced ? 'Advanced' : 'Simple'} view</button>
          <span className="chip user">{role.icon} {user.name} · {role.label}</span>
          <button className="chip btn" onClick={onLogout}>Sign out</button>
        </div>
      </header>

      <aside className="left">
        <div className="legtabs" style={{ marginBottom: 10 }}>
          <button className={mode === 'replay' ? 'on' : ''} onClick={() => setMode('replay')}><b>⏪</b><span>Replay 2023/24</span></button>
          <button className={mode === 'live' ? 'on' : ''} onClick={() => setMode('live')}><b>●</b><span>Live (beta)</span></button>
        </div>
        <h3>Voyage</h3>
        <div className="legtabs">
          {[{ id: 'full', short: '★', name: 'Full voyage' }, ...LEGS].map((l) => (
            <button key={l.id} className={view === l.id ? 'on' : ''} onClick={() => setView(l.id)}><b>{l.short}</b><span>{l.name}</span></button>
          ))}
        </div>

        {error && <div className="alert danger">{error}</div>}
        {!ready && !error && [1, 2, 3].map((i) => <div key={i} className="skeleton" />)}

        {ready && legList.map((l) => (
          <section key={l.id} className="legblock">
            <h4>Leg {l.short} <small>{l.name}</small></h4>
            {routesOf(l.id).map(([k, r], i) => {
              const m = r.metrics, M = modeOf(l.id, k, m)
              const on = keyOf(l.id) === k
              return (
                <button key={k} className={`rcard ${on ? 'on' : ''}`} style={{ '--c': M.color, animationDelay: `${i * 70}ms` }} onClick={() => setChoice({ ...choice, [l.id]: k })}>
                  <div className="rtop"><span>{M.icon} {M.label}</span>{on && <em>✓ Selected</em>}</div>
                  <div className="grid">
                    <div><b><Num v={distOf(m)} /></b><small>nm</small></div>
                    <div><b><Num v={(m.total_time_hours ?? 0) / 24} dec={1} /></b><small>days</small></div>
                    <div><b><Num v={m.total_fuel_tonnes} /></b><small>t fuel</small></div>
                    <div><b>{pct(m.max_ice_on_route)}</b><small>max ice</small></div>
                  </div>
                  {delta(l.id, k) && <p className="delta">{delta(l.id, k)}</p>}
                  {advanced && <p className="basis">{m.selection_basis ?? ''}</p>}
                </button>
              )
            })}
            <p className="why">{why(l.id, keyOf(l.id))}</p>
            {advanced && plans[l.id]?.season && <p className="meta">Season: {String(plans[l.id].season)} · data: {String(plans[l.id].data_date ?? 'n/a')}</p>}
          </section>
        ))}
      </aside>

      <main className="mapwrap">
        <MapContainer center={[-55, 45]} zoom={3} minZoom={2} worldCopyJump preferCanvas className="map" zoomControl={false}>
          <LayersControl position="topright">
            <LayersControl.BaseLayer checked name="Satellite"><TileLayer url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}" attribution="Esri" /></LayersControl.BaseLayer>
            <LayersControl.BaseLayer name="Ocean dark"><TileLayer url="https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}" attribution="Esri" /></LayersControl.BaseLayer>
            <LayersControl.BaseLayer name="Street"><TileLayer url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" attribution="OSM" /></LayersControl.BaseLayer>
          </LayersControl>
          <Fit points={path} />
          {layers.line60 && <Polyline positions={[[-60, -180], [-60, 180]]} pathOptions={{ color: '#93c5fd', weight: 1, dashArray: '6 8', opacity: 0.7 }}><Tooltip sticky>60°S – Southern Ocean boundary</Tooltip></Polyline>}

          {mode === 'replay' && layers.ice && [ice[activeLeg]].filter(Boolean).map((d) => d.c.map((c, i) => (
            <Circle key={`${d.leg_id}${i}`} center={[d.lat[i], d.lon[i]]} radius={d.cell_km * 500} interactive={false}
              pathOptions={{ stroke: false, fillOpacity: 0.55, fillColor: c >= 80 ? '#4c1d95' : c >= 50 ? '#2563eb' : c >= 30 ? '#60a5fa' : '#bfdbfe' }} />
          )))}
          {mode === 'replay' && layers.wind && windOk && (wind?.points ?? []).map((w, i) => <Marker key={i} position={[w.lat, w.lon]} icon={arrow(w.to_deg, w.gale)} interactive={false} />)}
          {mode === 'replay' && layers.gale && windOk && (wind?.points ?? []).filter((w) => w.gale).map((w, i) => <CircleMarker key={i} center={[w.lat, w.lon]} radius={22} pathOptions={{ color: '#ef4444', fillColor: '#ef4444', fillOpacity: 0.22, weight: 1, className: 'storm' }}><Tooltip>Gale zone · {w.speed} m/s</Tooltip></CircleMarker>)}
          {mode === 'replay' && layers.icebergs && bergOk && (bergs?.icebergs ?? []).map((b, i) => <Marker key={i} position={[b.lat, b.lon]} icon={bergIcon}><Tooltip>Iceberg {b.id}{b.size ? ` · ${b.size}` : ''}</Tooltip></Marker>)}

          {mode === 'replay' && legList.flatMap((l) => routesOf(l.id).map(([k, r]) => {
            const on = keyOf(l.id) === k, M = modeOf(l.id, k, r.metrics)
            return <Polyline key={`${l.id}${k}`} positions={r.waypoints.map((w) => [w.lat, w.lon])}
              eventHandlers={{ click: () => setChoice({ ...choice, [l.id]: k }) }}
              pathOptions={{ color: M.color, weight: on ? 6 : 3, opacity: on ? 1 : 0.4, className: on ? 'route-on' : 'route-off' }}><Tooltip sticky>{M.label} · click to select</Tooltip></Polyline>
          }))}

          {placing && <Clicker on={(ll) => { setHazards((h) => [...h, { type: placing, lat: ll.lat, lon: ll.lng }]); setPlacing(null) }} />}
          {mode === 'replay' && hazards.map((h, i) => (h.type === 'berg'
            ? <Marker key={`h${i}`} position={[h.lat, h.lon]} icon={bergIcon}><Tooltip permanent direction="top">Scenario iceberg</Tooltip></Marker>
            : <Circle key={`h${i}`} center={[h.lat, h.lon]} radius={120 * 1852} pathOptions={{ color: '#ef4444', fillOpacity: 0.2, weight: 2, className: 'storm' }}><Tooltip permanent direction="center">Scenario gale (24 m/s)</Tooltip></Circle>))}
          {mode === 'replay' && replan && <Polyline positions={replan.original.waypoints.map((w) => [w.lat, w.lon])} pathOptions={{ color: '#94a3b8', weight: 3, dashArray: '4 8' }}><Tooltip sticky>Old route</Tooltip></Polyline>}
          {mode === 'replay' && replan && <Polyline positions={replan.replanned.waypoints.map((w) => [w.lat, w.lon])} pathOptions={{ color: '#fde047', weight: 6, className: 'route-on' }}><Tooltip sticky>Replanned route</Tooltip></Polyline>}

          {mode === 'replay' && rh && <>
            {rh.map.storms.map((s, i) => <Circle key={`rs${i}`} center={[s.lat, s.lon]} radius={s.radius_nm * 1852} pathOptions={{ color: '#ef4444', fillOpacity: 0.18, weight: 1, className: 'storm' }}><Tooltip>ERA5 gale cell · {s.wind_ms} m/s</Tooltip></Circle>)}
            {rh.map.icebergs_now.map((b, i) => <Marker key={`rb${i}`} position={[b.lat, b.lon]} icon={bergIcon}><Tooltip>Iceberg {b.id} (NIC, voyage date)</Tooltip></Marker>)}
            {rh.map.icebergs_next_day.map((b, i) => <CircleMarker key={`rp${i}`} center={[b.lat, b.lon]} radius={5} pathOptions={{ color: '#f59e0b', fillColor: '#f59e0b', fillOpacity: 0.9 }}><Tooltip>Predicted +1 day</Tooltip></CircleMarker>)}
            <Polyline positions={rh.original.waypoints.map((w) => [w.lat, w.lon])} pathOptions={{ color: '#94a3b8', weight: 3, dashArray: '4 8' }}><Tooltip sticky>Plan ignoring hazards</Tooltip></Polyline>
            <Polyline positions={rh.replanned.waypoints.map((w) => [w.lat, w.lon])} pathOptions={{ color: '#fde047', weight: 6, className: 'route-on' }}><Tooltip sticky>Plan with real wind + icebergs</Tooltip></Polyline>
          </>}
          {mode === 'live' && liveRes && <>
            {liveRes.map.ice_cells.c.map((c, i) => (
              <Circle key={`li${i}`} center={[liveRes.map.ice_cells.lat[i], liveRes.map.ice_cells.lon[i]]} radius={25000} interactive={false}
                pathOptions={{ stroke: false, fillOpacity: 0.55, fillColor: c >= 0.8 ? '#4c1d95' : c >= 0.5 ? '#2563eb' : c >= 0.3 ? '#60a5fa' : '#bfdbfe' }} />
            ))}
            {liveRes.map.storms.map((s, i) => <Circle key={`ls${i}`} center={[s.lat, s.lon]} radius={s.radius_nm * 1852} pathOptions={{ color: '#ef4444', fillOpacity: 0.18, weight: 1, className: 'storm' }}><Tooltip>Gale cell · {s.wind_ms} m/s</Tooltip></Circle>)}
            {liveRes.map.icebergs_now.map((b, i) => <Marker key={`lb${i}`} position={[b.lat, b.lon]} icon={bergIcon}><Tooltip>Iceberg {b.id} (latest NIC position)</Tooltip></Marker>)}
            {liveRes.map.icebergs_next_day.map((b, i) => <CircleMarker key={`lp${i}`} center={[b.lat, b.lon]} radius={5} pathOptions={{ color: '#f59e0b', fillColor: '#f59e0b', fillOpacity: 0.9 }}><Tooltip>Iceberg {b.id} · predicted +1 day (wind drift {b.moved_km} km)</Tooltip></CircleMarker>)}
            <Polyline positions={liveRes.routes.today_ice_no_hazards.waypoints.map((w) => [w.lat, w.lon])} pathOptions={{ color: '#94a3b8', weight: 3, dashArray: '4 8' }}><Tooltip sticky>Today's ice, no hazards</Tooltip></Polyline>
            <Polyline positions={liveRes.routes.live_planned.waypoints.map((w) => [w.lat, w.lon])} pathOptions={{ color: '#fde047', weight: 6, className: 'route-on' }}><Tooltip sticky>Live plan: forecast ice + icebergs + gales</Tooltip></Polyline>
          </>}

          {path[0] && <Marker position={path[0]} icon={pulse(loop ? '#f59e0b' : '#22c55e')}><Tooltip permanent direction="top">{loop ? 'Start / End' : 'Start'}</Tooltip></Marker>}
          {path.length > 1 && !loop && <Marker position={path[path.length - 1]} icon={pulse('#ef4444')}><Tooltip permanent direction="top">End</Tooltip></Marker>}
          {shipPos && prog > 0 && <Marker position={shipPos} icon={shipIcon} />}
        </MapContainer>

        <div className="layerbar">
          {[['ice', '❄ Sea ice'], ['icebergs', '🧊 Icebergs'], ['wind', '💨 Wind'], ['gale', '🌀 Gale zones'], ['line60', '60°S']].map(([k, t]) => (
            <button key={k} className={layers[k] ? 'on' : ''} onClick={() => setLayers({ ...layers, [k]: !layers[k] })}>{t}</button>
          ))}
        </div>
        <div className="legend">
          {Object.entries(MODES).map(([k, m]) => <span key={k}><i style={{ background: m.color }} />{m.label}</span>)}
        </div>

        <div className="legend" style={{ bottom: 128, fontSize: 11 }}>
          {[ice[activeLeg]].filter(Boolean).map((d) => <span key={d.leg_id}>❄ {d.leg_id.replace('leg', 'Leg ')} (follows the ship): NSIDC ice {d.window_start?.slice(0, 10)} → {d.window_end?.slice(0, 10)} ({d.aggregation})</span>)}
          <span>🧊 {bergs?.file_date ?? 'no data'}{bergs?.gap_days != null ? ` (${bergs.gap_days} d from voyage${bergOk ? '' : ', hidden'})` : ''}</span>
          <span>💨 {wind?.kind ?? 'no data'} {wind?.valid_time ?? ''}{wind?.gap_days != null && !windOk ? ` (${wind.gap_days} d off, hidden)` : ''}</span>
        </div>

        <div className="timeline">
          <button className="play" onClick={() => { if (prog >= 1) setProg(0); setPlaying(!playing) }}>{playing ? '❚❚' : '▶'}</button>
          <input type="range" min="0" max="1" step="0.001" value={prog} onChange={(e) => { setPlaying(false); setProg(+e.target.value) }} />
          <div className="readout"><b>{viewLabel} · Day {day.toFixed(1)}</b> / {(totals.h / 24).toFixed(1)} <span>· {km.toLocaleString()} nm · ~{(prog * totals.f).toFixed(0)} t fuel (linear estimate)</span></div>
          <select value={speed} onChange={(e) => setSpeed(+e.target.value)}>{[1, 2, 4].map((s) => <option key={s} value={s}>{s}×</option>)}</select>
        </div>
      </main>

      <aside className="right">
        {mode === 'live' && (
          <>
            <h3>Live mode · {viewLabel}</h3>
            <p className="meta">Latest satellite ice, next-day ice forecast (XGBoost), latest iceberg positions with 1-day drift, and ECMWF gale zones. Not the 2023/24 replay. Prototype, not for navigation.</p>
            {liveStatus?.error && <div className="alert danger">{liveStatus.error}</div>}
            {liveStatus && !liveStatus.error && (
              <ul className="prov">
                <li><b>Ice</b> {liveStatus.ice ? `${liveStatus.ice.date} (${liveStatus.ice.age_days} d old)` : 'none, run refresh_live.py'}</li>
                <li><b>Icebergs</b> {liveStatus.icebergs?.file_date ?? 'none'}{liveStatus.icebergs?.age_days != null ? ` (${liveStatus.icebergs.age_days} d old)` : ''}</li>
                <li><b>Wind</b> {liveStatus.wind?.valid_time ?? 'none'}</li>
              </ul>
            )}
            <label className="meta" style={{ display: 'block', margin: '6px 0' }}>Ice forecast:{' '}
              <select value={iceSrc} onChange={(e) => setIceSrc(e.target.value)}>
                <option value="xgboost">XGBoost (our model)</option>
                <option value="model">Copernicus model forecast</option>
              </select>
            </label>
            {view === 'full'
              ? <p className="meta">Pick a single leg (I, II or III) on the left.</p>
              : <button className="chip btn" style={{ width: '100%', padding: 9, margin: '8px 0' }} disabled={liveBusy} onClick={runLive}>{liveBusy ? 'Planning with live data… (can take a minute)' : 'Plan with live data'}</button>}
            {liveErr && <div className="alert danger">{liveErr}</div>}
            {liveRes && (
              <>
                {[['today_ice_no_hazards', "Today's ice, no hazards"], ['forecast_ice_no_hazards', 'Forecast ice, no hazards'], ['live_planned', 'Live plan (all inputs)']].map(([k, label]) => {
                  const m = liveRes.routes[k].metrics
                  return <div key={k} className={`alert ${k === 'live_planned' ? 'ok' : 'info'}`}><span className="tag">{label}</span> {m.total_distance_nm} nm · {(m.total_time_hours / 24).toFixed(1)} d · {m.total_fuel_tonnes} t · peak ice {pct(m.max_ice_on_route)}</div>
                })}
                <div className="alert info"><span className="tag">Hazards</span> closest iceberg {liveRes.routes.live_planned.exposure.closest_iceberg_nm ?? '–'} nm · {liveRes.routes.live_planned.exposure.gale_distance_nm} nm inside gale</div>
                <h3>Data used</h3>
                <ul className="prov">
                  <li><b>Ice</b> {liveRes.data.ice.source}, {liveRes.data.ice.date}</li>
                  <li><b>Forecast</b> {liveRes.data.forecast.applied ? `${liveRes.data.forecast.source ?? 'XGBoost'}, next day, mean change ${(liveRes.data.forecast.mean_abs_change * 100).toFixed(2)} points${liveRes.data.forecast.model_check ? `, Copernicus model differs from XGBoost by ${(liveRes.data.forecast.model_check.mean_abs_diff_vs_xgboost * 100).toFixed(2)} points` : ''}` : 'not applied'}</li>
                  <li><b>Icebergs</b> {liveRes.data.icebergs.count} from {liveRes.data.icebergs.file_date}, {liveRes.data.icebergs.drift}</li>
                  <li><b>Wind</b> {liveRes.data.wind ? `${liveRes.data.wind.source}, ${liveRes.data.wind.valid_time}, ${liveRes.data.wind.storm_cells} gale cells` : 'none'}</li>
                </ul>
                {liveRes.warnings.map((w, i) => <div key={i} className="alert danger"><span className="tag">Warning</span> {w}</div>)}
                {liveRes.notes.map((n, i) => <div key={i} className="alert info"><span className="tag">Note</span> {n}</div>)}
                {liveRes.data.forecast.caveat && <p className="meta">{liveRes.data.forecast.caveat}</p>}
                <p className="meta">{liveRes.assumptions}</p>
              </>
            )}
          </>
        )}
        {mode === 'replay' && (<>
        <h3>Plan summary · {viewLabel}</h3>
        <div className="totals">
          <div><b><Num v={totals.d} /></b><small>nm total</small></div>
          <div><b><Num v={totals.h / 24} dec={1} /></b><small>days at sea</small></div>
          <div><b><Num v={totals.f} /></b><small>t fuel (est.)</small></div>
          <div><b>{pct(totals.mx)}</b><small>peak ice</small></div>
        </div>
        <div className="export">
          <button onClick={() => exportPlan('geojson')}>⬇ GeoJSON</button>
          <button onClick={() => exportPlan('csv')}>⬇ Waypoints CSV</button>
        </div>

        <h3>Alerts</h3>
        <div className="alerts">
          {alerts.map((a, i) => {
            const short = brief(a.t)
            const style = { animationDelay: `${i * 80}ms` }
            // short messages need no expand
            if (short === a.t) return <div key={i} className={`alert ${a.lvl}`} style={style}><span className="tag">{TAG[a.lvl]}</span> {a.t}</div>
            return (
              <details key={i} className={`alert ${a.lvl}`} style={style}>
                <summary><span className="tag">{TAG[a.lvl]}</span>{short}</summary>
                <p className="full">{a.t}</p>
              </details>
            )
          })}
        </div>

        <h3>Replay with real wind + icebergs</h3>
        {view === 'full'
          ? <p className="meta">Pick a single leg to plan with the wind and iceberg files for its voyage dates.</p>
          : <button className="chip btn" style={{ width: '100%', padding: 9, marginBottom: 8 }} disabled={rhBusy} onClick={runReplayHazards}>{rhBusy ? 'Planning… (can take a minute)' : 'Plan with date-matched hazards'}</button>}
        {rhErr && <div className="alert danger">{rhErr}</div>}
        {rh && (
          <>
            <div className="alert danger"><span className="tag">Ignoring hazards</span> closest iceberg {rh.original.exposure.closest_iceberg_nm ?? '–'} nm · {rh.original.exposure.gale_distance_nm} nm inside gale</div>
            <div className="alert ok"><span className="tag">With hazards</span> closest iceberg {rh.replanned.exposure.closest_iceberg_nm ?? '–'} nm · {rh.replanned.exposure.gale_distance_nm} nm inside gale · {signed(rh.delta.total_distance_nm, 1)} nm, {signed(rh.delta.total_time_hours, 1)} h</div>
            <ul className="prov">
              <li><b>Date used</b> {rh.data.hazard_date} (middle of the voyage window)</li>
              <li><b>Icebergs</b> {rh.data.icebergs.count_used} from {rh.data.icebergs.file_date ?? 'no file'} ({rh.data.icebergs.gap_days ?? '–'} d gap)</li>
              <li><b>Wind</b> {rh.data.wind.kind ?? 'none'}{rh.data.wind.valid_time ? `, ${rh.data.wind.valid_time}` : ''}, {rh.data.wind.gale_cells_used} gale cells</li>
              <li><b>Drift</b> {rh.data.iceberg_drift.note}</li>
            </ul>
            {rh.warnings.map((w, i) => <div key={i} className="alert danger"><span className="tag">Missing</span> {w}</div>)}
            {rh.notes.map((n, i) => <div key={i} className="alert info"><span className="tag">Note</span> {n}</div>)}
          </>
        )}

        <h3>Check against the real voyage</h3>
        {view === 'full'
          ? <p className="meta">Pick a single leg to compare with the real voyage.</p>
          : <button className="chip btn" style={{ width: '100%', padding: 9, marginBottom: 8 }} onClick={runValidate}>Compare with the real ship</button>}
        {valErr && <div className="alert danger">{valErr}</div>}
        {val && (
          <>
            {val.timing && (
              <>
                <div className="alert info"><span className="tag">To 60°S</span> real {(val.timing.real_hours_to_60S / 24).toFixed(1)} d · our model {val.timing.our_hours_to_60S_at_open_water_speed != null ? (val.timing.our_hours_to_60S_at_open_water_speed / 24).toFixed(1) : '–'} d ({val.timing.our_distance_to_60S_nm ?? '–'} nm at open-water speed)</div>
                <div className="alert info"><span className="tag">Whole leg</span> real {(val.timing.real_hours_to_arrival / 24).toFixed(1)} d · our model {val.timing.our_total_hours != null ? (val.timing.our_total_hours / 24).toFixed(1) : '–'} d</div>
              </>
            )}
            {val.real_fixes === 0
              ? <div className="alert info"><span className="tag">Position</span> no real ship positions loaded. Add them to data/validation/{view}_actual_fixes.csv</div>
              : Object.entries(val.routes).map(([k, r]) => r.position && (
                <div key={k} className="alert info"><span className="tag">{k}</span> {r.our_distance_nm} nm · position error mean {r.position.mean_error_nm} nm, max {r.position.max_error_nm} nm · within 100 nm: {r.position.within_100_nm_pct}% (from {r.position.fixes_used} real position{r.position.fixes_used === 1 ? '' : 's'})</div>
              ))}
            <p className="meta">{val.real_fixes} real position(s) loaded. {val.timing?.assumption}</p>
          </>
        )}

        <h3>What-if · Replan</h3>
        <div className="export">
          <button onClick={() => setPlacing('berg')}>＋ Iceberg</button>
          <button onClick={() => setPlacing('storm')}>＋ Gale zone</button>
        </div>
        {placing && <p className="meta">Click the map to place the {placing === 'berg' ? 'iceberg' : 'gale zone'}.</p>}
        {hazards.length > 0 && <p className="meta">{hazards.length} scenario hazard(s) · <button className="chip btn" onClick={() => setHazards([])}>Clear</button></p>}
        {view === 'full'
          ? <p className="meta">Pick a single leg (I, II or III) to replan. Drag the timeline to set where the ship is.</p>
          : <button className="chip btn" style={{ width: '100%', padding: 9, marginBottom: 8 }} disabled={!hazards.length || replanning} onClick={runReplan}>{replanning ? 'Replanning…' : 'Replan from ship position'}</button>}
        {replanErr && <div className="alert danger">{replanErr}</div>}
        {replan && (
          <div className="alerts">
            <div className="alert ok"><span className="tag">New route</span> {signed(replan.delta.total_distance_nm, 1)} nm · {signed(replan.delta.total_time_hours, 1)} h · {signed(replan.delta.total_fuel_tonnes, 1)} t fuel</div>
            <div className="alert danger"><span className="tag">Old route</span> closest iceberg {replan.original.exposure.closest_iceberg_nm ?? '–'} nm · {replan.original.exposure.gale_distance_nm} nm inside gale</div>
            <div className="alert ok"><span className="tag">New route</span> closest iceberg {replan.replanned.exposure.closest_iceberg_nm ?? '–'} nm · {replan.replanned.exposure.gale_distance_nm} nm inside gale</div>
            {replan.notes.map((n, i) => <div key={i} className="alert info"><span className="tag">Note</span> {n}</div>)}
            <p className="meta">{replan.assumptions}</p>
          </div>
        )}

        {advanced && (
          <>
            <h3>Data provenance</h3>
            <ul className="prov">
              <li><b>Sea ice (legs)</b> NSIDC-0051 historical; live view uses Copernicus</li>
              <li><b>Icebergs</b> {bergs?.source ?? 'no file'} (US NIC, weekly)</li>
              <li><b>Wind</b> {wind?.source ?? 'no file'} ({wind?.kind ?? 'ECMWF'})</li>
              <li><b>Fuel</b> assumed SFOC/engine model, not a measured vessel log</li>
              <li><b>Ice resistance</b> Lindqvist-inspired approximation</li>
              <li><b>Anchorages</b> Bharati point is a historical proxy: verify current anchorage</li>
              <li><b>Routing</b> planned routes use sea ice only. Icebergs and gales are used by What-if replanning, as scenario inputs</li>
            </ul>
            {offline && <><h3>Offline data</h3><ul className="prov">{offline.datasets.map((d) => <li key={d.set}><b>{d.set}</b> {d.files} files{d.newest_age_h != null ? `, newest ${d.newest_age_h} h old` : ''}</li>)}</ul></>}
          </>
        )}
        </>)}
        <p className="fine">Map tiles need internet. Plans, ice, icebergs and wind layers work from local files.</p>
      </aside>
    </div>
  )
}