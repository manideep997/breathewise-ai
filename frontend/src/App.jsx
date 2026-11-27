import { useCallback, useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

// ─── Quick prompts ─────────────────────────────────────────────────────────
const QUICK_PROMPTS = [
  { label: '🏃 Can I jog today?',         text: 'Is it safe to go jogging outside right now?' },
  { label: '📍 My exact location?',        text: 'What is my exact location?' },
  { label: '🏠 Improve indoor air?',       text: 'How can I improve the air quality inside my home?' },
  { label: '🌿 What does PM2.5 mean?',     text: 'What is PM2.5 and how does it affect my health?' },
];

const GREETING_MSG = {
  role: 'assistant',
  content:
    "Hi! I'm **BreatheWise** — your personal air quality and sustainable living assistant.\n\n" +
    "I can help you with:\n" +
    "- 🏃 Is it safe to exercise outside right now?\n" +
    "- 📍 What's the air quality at my exact location?\n" +
    "- 🏠 How to improve air quality indoors?\n" +
    "- 🌿 Understanding pollutants & health impacts\n" +
    "- 🚴 Sustainable, low-emission daily choices\n\n" +
    "**Send a message** and I'll request your location for real-time local data.",
};

// ─── AQI helpers ───────────────────────────────────────────────────────────
function aqiMeta(aqi) {
  if (aqi == null) return { label: '—', color: '#6b7280', bg: '#1f2937', emoji: '—' };
  if (aqi <= 50)  return { label: 'Good',                           color: '#22c55e', bg: '#052e16', emoji: '🟢' };
  if (aqi <= 100) return { label: 'Moderate',                       color: '#eab308', bg: '#1c1917', emoji: '🟡' };
  if (aqi <= 150) return { label: 'Sensitive',                      color: '#f97316', bg: '#1c0a00', emoji: '🟠' };
  if (aqi <= 200) return { label: 'Unhealthy',                      color: '#ef4444', bg: '#1c0000', emoji: '🔴' };
  if (aqi <= 300) return { label: 'Very Unhealthy',                 color: '#a855f7', bg: '#1a0030', emoji: '🟣' };
  return           { label: 'Hazardous',                             color: '#be123c', bg: '#1a0010', emoji: '⚫' };
}

// ─── Geolocation ───────────────────────────────────────────────────────────
function getBrowserLocation() {
  return new Promise((resolve, reject) => {
    if (!navigator.geolocation) {
      reject(new Error('Geolocation not supported by this browser.'));
      return;
    }
    navigator.geolocation.getCurrentPosition(
      p => resolve({ latitude: p.coords.latitude, longitude: p.coords.longitude, city: null }),
      e => reject(new Error(
        e.code === 1
          ? 'Location denied. Click the 🔒 lock in your address bar → Allow Location → reload. Or enter a city below.'
          : `Location error: ${e.message}`
      )),
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 }
    );
  });
}

// ─── Markdown config ───────────────────────────────────────────────────────
const MD = {
  p: ({ children }) => <p style={{ margin: '4px 0', lineHeight: 1.7 }}>{children}</p>,
  strong: ({ children }) => <strong style={{ color: '#e2f8ee', fontWeight: 700 }}>{children}</strong>,
  h2: ({ children }) => <h2 style={{ fontSize: '14px', fontWeight: 700, color: '#6ee7b7', margin: '14px 0 6px', fontFamily: 'system-ui' }}>{children}</h2>,
  h3: ({ children }) => <h3 style={{ fontSize: '12px', fontWeight: 700, color: '#a7f3d0', margin: '10px 0 4px', fontFamily: 'system-ui' }}>{children}</h3>,
  ul: ({ children }) => <ul style={{ paddingLeft: '18px', margin: '6px 0' }}>{children}</ul>,
  ol: ({ children }) => <ol style={{ paddingLeft: '18px', margin: '6px 0' }}>{children}</ol>,
  li: ({ children }) => <li style={{ marginBottom: '4px', color: '#d1fae5' }}>{children}</li>,
  blockquote: ({ children }) => (
    <blockquote style={{
      borderLeft: '3px solid #065f46', background: 'rgba(6,78,59,.35)',
      padding: '8px 12px', margin: '10px 0', borderRadius: '6px',
      color: '#6ee7b7', fontSize: '11px', lineHeight: 1.6,
    }}>{children}</blockquote>
  ),
  table: ({ children }) => (
    <div style={{ overflowX: 'auto', margin: '10px 0' }}>
      <table style={{ borderCollapse: 'collapse', width: '100%', fontSize: '11px' }}>{children}</table>
    </div>
  ),
  th: ({ children }) => (
    <th style={{ border: '1px solid #064e3b', padding: '6px 10px', background: '#022c22', color: '#6ee7b7', textAlign: 'left', fontWeight: 600 }}>{children}</th>
  ),
  td: ({ children }) => (
    <td style={{ border: '1px solid #064e3b', padding: '6px 10px', color: '#d1fae5' }}>{children}</td>
  ),
  hr: () => <hr style={{ border: 'none', borderTop: '1px solid #064e3b', margin: '12px 0' }} />,
  a: ({ href, children }) => <a href={href} target="_blank" rel="noopener noreferrer" style={{ color: '#34d399', textDecoration: 'underline' }}>{children}</a>,
  code: ({ children }) => <code style={{ background: '#022c22', padding: '1px 6px', borderRadius: '4px', color: '#6ee7b7', fontSize: '11px', fontFamily: 'monospace' }}>{children}</code>,
};

// ═══════════════════════════════════════════════════════════════════════════
export default function App() {
  const [messages,     setMessages]     = useState([GREETING_MSG]);
  const [input,        setInput]        = useState('');
  const [busy,         setBusy]         = useState(false);
  const [error,        setError]        = useState('');
  const [locStatus,    setLocStatus]    = useState('idle');
  const [location,     setLocation]     = useState(null);
  const [showCity,     setShowCity]     = useState(false);
  const [manualCity,   setManualCity]   = useState('');
  const [air,          setAir]          = useState(null);
  const [listening,    setListening]    = useState(false);
  const [voiceOn,      setVoiceOn]      = useState(false);
  const [sideOpen,     setSideOpen]     = useState(false);

  const inputRef       = useRef('');
  const endRef         = useRef(null);
  const recRef         = useRef(null);
  const cidRef         = useRef('bw-' + Math.random().toString(36).slice(2));
  const askedLocRef    = useRef(false);

  useEffect(() => { inputRef.current = input; }, [input]);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, busy]);
  useEffect(() => {
    fetch('/api/health').catch(() => console.warn('[BreatheWise] backend not running'));
  }, []);

  const speak = useCallback(text => {
    if (!window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const plain = text.replace(/[#*`>|_~\[\]()]/g, '').replace(/\n+/g, '. ');
    const u = new SpeechSynthesisUtterance(plain);
    u.rate = 0.95;
    window.speechSynthesis.speak(u);
  }, []);

  const getLocation = useCallback(async () => {
    setLocStatus('requesting');
    setError('');
    try {
      const loc = await getBrowserLocation();
      setLocation(loc);
      setLocStatus('granted');
      return loc;
    } catch (err) {
      setLocStatus('denied');
      setError(err.message);
      setShowCity(true);
      return null;
    }
  }, []);

  const send = useCallback(async override => {
    const msg = (override !== undefined ? String(override) : inputRef.current).trim();
    if (!msg || busy) return;

    setError('');
    setMessages(prev => [...prev, { role: 'user', content: msg }]);
    setInput('');
    setBusy(true);

    let loc = location;
    if (!loc && !askedLocRef.current) {
      askedLocRef.current = true;
      loc = await getLocation();
    }

    try {
      const res  = await fetch('/api/agent/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: msg, location: loc,
          conversation_id: cidRef.current, language: 'English',
        }),
      });

      // Safe JSON parse — handles empty / HTML error bodies
      let data;
      const text = await res.text();
      try {
        data = JSON.parse(text);
      } catch {
        throw new Error(
          res.status === 0 || !res.status
            ? 'Could not reach the server. Make sure the backend is running (see README).'
            : `Server error ${res.status}. Backend may have crashed — restart uvicorn.`
        );
      }

      if (!res.ok) throw new Error(data?.detail || `Server returned ${res.status}.`);

      setAir(data.air_quality || null);
      setMessages(prev => [...prev, {
        role: 'assistant', content: data.answer, provider: data.provider,
      }]);
      if (voiceOn) speak(data.answer);
    } catch (err) {
      const isNetwork = err.message.includes('fetch') || err.message.includes('NetworkError') || err.message.includes('Failed to fetch');
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: isNetwork
          ? '⚠️ **Cannot reach the server.**\n\nMake sure the backend is running:\n```\ncd backend\n.venv\\Scripts\\uvicorn app.main:app --port 8000\n```'
          : '⚠️ ' + (err.message || 'Something went wrong. Please try again.'),
        provider: 'error',
      }]);
    }
    setBusy(false);
  }, [busy, location, getLocation, voiceOn, speak]);

  const toggleMic = useCallback(() => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { setError('Speech recognition requires Chrome or Edge.'); return; }
    if (listening) { recRef.current?.stop(); setListening(false); return; }
    const r = new SR();
    r.lang = 'en-IN'; r.interimResults = true; r.continuous = false;
    r.onstart  = () => { setListening(true); setError(''); };
    r.onresult = e => {
      let t = '';
      for (let i = e.resultIndex; i < e.results.length; i++) t += e.results[i][0].transcript;
      setInput(t);
      if (e.results[e.results.length - 1].isFinal) { setListening(false); send(t); }
    };
    r.onerror  = e => { setListening(false); setError('Mic error: ' + e.error); };
    r.onend    = ()  => setListening(false);
    recRef.current = r; r.start();
  }, [listening, send]);

  const handleCitySubmit = useCallback(async () => {
    const city = manualCity.trim();
    if (!city) return;
    try {
      const res  = await fetch(
        `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1&language=en&format=json`
      );
      const data = await res.json();
      if (!data.results?.length) throw new Error('City not found — try a larger nearby city.');
      const p   = data.results[0];
      const loc = { latitude: p.latitude, longitude: p.longitude, city: p.name };
      setLocation(loc); setLocStatus('manual'); setShowCity(false); setManualCity('');
      askedLocRef.current = true;
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: `📍 Location set to **${p.name}${p.country ? ', ' + p.country : ''}**. Ask your question to get local air data.`,
      }]);
    } catch (err) { setError(err.message); }
  }, [manualCity]);

  const newChat = useCallback(() => {
    setMessages([GREETING_MSG]); setAir(null); setError(''); setInput('');
    cidRef.current = 'bw-' + Math.random().toString(36).slice(2);
    window.speechSynthesis?.cancel();
  }, []);

  // ── Derived ───────────────────────────────────────────────────────────────
  const aqi     = air?.pm25_us_aqi_estimate ?? null;
  const aqiM    = aqiMeta(aqi);
  const overall = air?.overall_aqi_estimate ?? aqi;
  const oaqiM   = aqiMeta(overall);

  const placeName =
    air?.place?.suburb
      ? `${air.place.suburb}, ${air.place.city || ''}`
      : air?.place?.city || location?.city || null;

  const locLabel =
    locStatus === 'requesting' ? 'Locating…' :
    locStatus === 'denied'     ? 'Blocked' :
    placeName                  ? placeName :
    location                   ? 'GPS active' : 'Set location';

  // ── Render ────────────────────────────────────────────────────────────────
  return (
    <div className="app">

      {/* ── Mobile header ──────────────────────────────────────────────── */}
      <header className="topbar">
        <button className="hamburger" onClick={() => setSideOpen(o => !o)}>
          <span /><span /><span />
        </button>
        <div className="topbrand">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/></svg>
          <span>BreatheWise</span>
        </div>
        <div className="topright">
          {aqi != null && (
            <span className="aqi-pill" style={{ color: oaqiM.color, borderColor: oaqiM.color + '44', background: oaqiM.bg }}>
              {oaqiM.emoji} {overall}
            </span>
          )}
        </div>
      </header>

      {/* ── Sidebar ────────────────────────────────────────────────────── */}
      <aside className={`sidebar ${sideOpen ? 'open' : ''}`}>
        <div className="sb-logo">
          <div className="sb-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/></svg>
          </div>
          <div>
            <div className="sb-name">BreatheWise</div>
            <div className="sb-sub">Environmental AI</div>
          </div>
        </div>

        {/* AQI card in sidebar */}
        {overall != null && (
          <div className="sb-aqi-card" style={{ borderColor: oaqiM.color + '55', background: oaqiM.bg }}>
            <div className="sb-aqi-num" style={{ color: oaqiM.color }}>{overall}</div>
            <div className="sb-aqi-label" style={{ color: oaqiM.color }}>{oaqiM.label}</div>
            <div className="sb-aqi-loc">
              <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>
              {placeName || 'Your area'}
            </div>
            {air?.timestamp && <div className="sb-aqi-ts">Updated {air.timestamp.replace('T', ' ')}</div>}
          </div>
        )}

        {/* Pollutant mini list */}
        {air && (
          <div className="sb-polls">
            <div className="sb-polls-title">Pollutants</div>
            {air.pm2_5 != null && (
              <div className="sb-poll-row">
                <span className="sb-poll-name">PM2.5</span>
                <span className="sb-poll-val">{air.pm2_5} µg/m³</span>
                <span className="sb-poll-emoji">{air.pm25_emoji}</span>
              </div>
            )}
            {air.pm10 != null && (
              <div className="sb-poll-row">
                <span className="sb-poll-name">PM10</span>
                <span className="sb-poll-val">{air.pm10} µg/m³</span>
                <span className="sb-poll-emoji">{air.pm10_emoji}</span>
              </div>
            )}
            {air.nitrogen_dioxide != null && (
              <div className="sb-poll-row">
                <span className="sb-poll-name">NO₂</span>
                <span className="sb-poll-val">{air.nitrogen_dioxide} µg/m³</span>
                <span className="sb-poll-emoji">{air.no2_emoji}</span>
              </div>
            )}
            {air.ozone != null && (
              <div className="sb-poll-row">
                <span className="sb-poll-name">O₃</span>
                <span className="sb-poll-val">{air.ozone} µg/m³</span>
                <span className="sb-poll-emoji">{air.o3_emoji}</span>
              </div>
            )}
          </div>
        )}

        <div className="sb-sep" />

        {/* Location controls */}
        <button className="sb-btn" onClick={() => { setShowCity(true); setSideOpen(false); }}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>
          {locStatus === 'granted' || locStatus === 'manual' ? locLabel : 'Set location'}
        </button>
        {locStatus === 'idle' && (
          <button className="sb-btn accent" onClick={() => { getLocation(); setSideOpen(false); }}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>
            Use GPS location
          </button>
        )}

        {locStatus === 'denied' && (
          <div className="sb-denied">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
            Location blocked. Click 🔒 in address bar → Allow Location → reload.
          </div>
        )}

        <div className="sb-spacer" />
        <div className="sb-footer">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
          Your data stays local. No account required.
        </div>
      </aside>

      {/* Sidebar overlay for mobile */}
      {sideOpen && <div className="sb-overlay" onClick={() => setSideOpen(false)} />}

      {/* ── Main area ──────────────────────────────────────────────────── */}
      <main className="main">

        {/* Desktop brand strip */}
        <div className="brand-strip">
          <div className="bs-left">
            <div className="bs-icon">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/></svg>
            </div>
            <span className="bs-name">BreatheWise <em>AI</em></span>
            <span className="bs-badge">Environmental Intelligence</span>
          </div>
          <div className="bs-right">
            {aqi != null && (
              <div className="bs-aqi" style={{ color: oaqiM.color }}>
                <span className="bs-aqi-ring" style={{ background: `conic-gradient(${oaqiM.color} ${Math.min(overall/300*100,100)}%, #1a2e25 0)` }}>
                  <span className="bs-aqi-inner">{overall}</span>
                </span>
                <div>
                  <div className="bs-aqi-cat" style={{ color: oaqiM.color }}>{oaqiM.label}</div>
                  <div className="bs-aqi-loc">{placeName || 'Your area'}</div>
                </div>
              </div>
            )}
            <button className="icon-btn" title="New chat" onClick={newChat}>
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/></svg>
              New chat
            </button>
            <button
              className={'icon-btn' + (locStatus === 'denied' ? ' warn' : '')}
              onClick={() => setShowCity(true)}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>
              {locLabel}
            </button>
          </div>
        </div>

        {/* Chat window */}
        <div className="chat-window">

          {/* Quick prompts — shown until user sends first message */}
          {messages.length <= 1 && (
            <div className="quick-grid">
              {QUICK_PROMPTS.map(q => (
                <button key={q.text} className="quick-card" onClick={() => send(q.text)}>
                  <span className="qc-label">{q.label}</span>
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
                </button>
              ))}
            </div>
          )}

          {/* Messages */}
          <div className="messages">
            {messages.map((m, i) => (
              <div key={i} className={`msg-row ${m.role}`}>
                {m.role === 'assistant' && (
                  <div className="avatar">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/></svg>
                  </div>
                )}
                <div className="msg-body">
                  <div className={`bubble ${m.role}`}>
                    {m.role === 'assistant' ? (
                      <ReactMarkdown remarkPlugins={[remarkGfm]} components={MD}>
                        {m.content}
                      </ReactMarkdown>
                    ) : (
                      <span>{m.content}</span>
                    )}
                  </div>
                  {m.role === 'assistant' && m.provider && m.provider !== 'error' && (
                    <div className="msg-meta">
                      <span className="msg-provider">
                        {m.provider === 'gemini'   ? '✦ Gemini AI' :
                         m.provider === 'fallback' ? '📊 Data summary' :
                                                     '✦ AI'}
                      </span>
                      <button className="meta-btn" onClick={() => speak(m.content)} title="Read aloud">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>
                      </button>
                    </div>
                  )}
                </div>
                {m.role === 'user' && <div className="avatar user-av">U</div>}
              </div>
            ))}

            {busy && (
              <div className="msg-row assistant">
                <div className="avatar">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/></svg>
                </div>
                <div className="bubble assistant thinking">
                  <span className="dot" /><span className="dot" /><span className="dot" />
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>

          {/* Error banner */}
          {error && (
            <div className="err-bar">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
              <span>{error}</span>
              <button onClick={() => setError('')}>✕</button>
            </div>
          )}

          {/* City modal */}
          {showCity && (
            <div className="modal-backdrop" onClick={() => setShowCity(false)}>
              <div className="modal" onClick={e => e.stopPropagation()}>
                <div className="modal-head">
                  <span>📍 Set location</span>
                  <button onClick={() => setShowCity(false)}>✕</button>
                </div>
                <p className="modal-desc">Enter a city name or allow GPS access.</p>
                <div className="modal-input">
                  <input
                    value={manualCity}
                    onChange={e => setManualCity(e.target.value)}
                    onKeyDown={e => e.key === 'Enter' && handleCitySubmit()}
                    placeholder="e.g. Thiruvananthapuram"
                    autoFocus
                  />
                  <button onClick={handleCitySubmit}>Use city</button>
                </div>
                {locStatus !== 'denied' && (
                  <button className="modal-gps" onClick={() => { setShowCity(false); getLocation(); }}>
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>
                    Use GPS location instead
                  </button>
                )}
                {locStatus === 'denied' && (
                  <p className="modal-denied">Location blocked — click 🔒 in address bar → Allow → reload.</p>
                )}
              </div>
            </div>
          )}

          {/* Input bar */}
          <div className="input-bar">
            <div className="input-wrap">
              <textarea
                rows={1}
                value={input}
                onChange={e => { setInput(e.target.value); e.target.style.height='auto'; e.target.style.height=Math.min(e.target.scrollHeight,120)+'px'; }}
                onKeyDown={e => { if (e.key==='Enter' && !e.shiftKey) { e.preventDefault(); send(); } }}
                placeholder="Ask about air quality, jogging, indoor air, or sustainability…"
                disabled={busy}
                className="chat-input"
              />
              <div className="input-actions">
                <button
                  className={'act-btn' + (listening ? ' recording' : '')}
                  onClick={toggleMic}
                  title={listening ? 'Stop' : 'Speak'}
                >
                  {listening
                    ? <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><line x1="1" y1="1" x2="23" y2="23"/><path d="M9 9v3a3 3 0 0 0 5.12 2.12M15 9.34V4a3 3 0 0 0-5.94-.6"/><path d="M17 16.95A7 7 0 0 1 5 12v-2m14 0v2a7 7 0 0 1-.11 1.23"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/></svg>
                    : <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/></svg>
                  }
                </button>
                <button
                  className={'act-btn send' + ((!input.trim() || busy) ? ' disabled' : '')}
                  disabled={!input.trim() || busy}
                  onClick={() => send()}
                  title="Send"
                >
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="m22 2-7 20-4-9-9-4Z"/><path d="M22 2 11 13"/></svg>
                </button>
              </div>
            </div>
            <div className="input-foot">
              <span>Enter to send · Shift+Enter for new line</span>
              <button className={'voice-tog' + (voiceOn ? ' on' : '')} onClick={() => setVoiceOn(v => !v)}>
                <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>
                {voiceOn ? 'Voice on' : 'Voice off'}
              </button>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
