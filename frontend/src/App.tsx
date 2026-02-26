import { useState, useRef, useCallback } from 'react'

const API = '/api'

type Scoring = {
  quality: number
  speed: number
  overall: number
  word_count: number
  response_time: number
}

type LLMResult = {
  model_name: string
  response_text: string
  response_time: number
  error: string | null
  scoring: Scoring | null
}

type StreamState = {
  query: string
  retrievalTime: number | null
  chunkCount: number | null
  responses: Record<string, LLMResult>
  ranking: Record<string, number>
  scores: Record<string, Scoring>
  ttsAudio: Record<string, string>
  totalTime: number | null
  done: boolean
}

const MODELS = ['gemini', 'kimi', 'deepseek'] as const
const LABELS: Record<string, string> = { gemini: 'Gemini', kimi: 'Kimi', deepseek: 'DeepSeek' }
const BADGE_COLORS: Record<string, string> = {
  gemini: 'bg-blue-100 text-blue-700 border-blue-200',
  kimi: 'bg-purple-100 text-purple-700 border-purple-200',
  deepseek: 'bg-emerald-100 text-emerald-700 border-emerald-200',
}
const HEADER_COLORS: Record<string, string> = {
  gemini: 'from-blue-500/10 to-blue-500/5',
  kimi: 'from-purple-500/10 to-purple-500/5',
  deepseek: 'from-emerald-500/10 to-emerald-500/5',
}
const BAR_COLORS: Record<string, string> = {
  gemini: 'bg-blue-500',
  kimi: 'bg-purple-500',
  deepseek: 'bg-emerald-500',
}

const SAMPLE_QUESTIONS = [
  'What are the tuition fees for Year 7?',
  'What curriculum does the school follow?',
  'Does the school offer IB programme?',
  'What sports facilities are available?',
  'How do I apply for admission?',
  'What extracurricular activities are offered?',
]

function RankBadge({ rank, dark }: { rank: number; dark?: boolean }) {
  const cls = rank === 1
    ? 'bg-amber-500/20 text-amber-400 border-amber-500/50'
    : dark ? 'bg-slate-600 text-slate-300 border-slate-500' : 'bg-slate-100 text-slate-500 border-slate-200'
  const label = rank === 1 ? '🏆 #1' : `#${rank}`
  return <span className={`text-xs font-semibold px-2 py-0.5 rounded-full border ${cls}`}>{label}</span>
}

function TimeComparison({ responses, dark }: { responses: Record<string, LLMResult>; dark: boolean }) {
  const entries = MODELS
    .map((m) => ({ model: m, time: responses[m]?.response_time }))
    .filter((e) => e.time != null && !responses[e.model]?.error)
  if (entries.length === 0) return null
  const maxTime = Math.max(...entries.map((e) => e.time!), 0.01)
  const cardCls = dark ? 'bg-slate-800/80 border-slate-600' : 'bg-white/80 border-slate-200/80'
  const titleCls = dark ? 'text-slate-200' : 'text-slate-700'
  const labelCls = dark ? 'text-slate-300' : 'text-slate-600'
  const timeCls = dark ? 'text-slate-400' : 'text-slate-500'
  const barBg = dark ? 'bg-slate-700' : 'bg-slate-100'
  return (
    <div className={`backdrop-blur rounded-2xl shadow border p-5 ${cardCls}`}>
      <h3 className={`text-sm font-semibold mb-3 ${titleCls}`}>Response Time</h3>
      <div className="space-y-2">
        {entries.sort((a, b) => a.time! - b.time!).map(({ model, time }) => (
          <div key={model} className="flex items-center gap-3">
            <span className={`w-20 text-xs font-medium ${labelCls}`}>{LABELS[model]}</span>
            <div className={`flex-1 h-3 ${barBg} rounded-full overflow-hidden`}>
              <div
                className={`h-full rounded-full transition-all duration-700 ${BAR_COLORS[model]}`}
                style={{ width: `${(time! / maxTime) * 100}%` }}
              />
            </div>
            <span className={`text-xs w-12 text-right ${timeCls}`}>{time!.toFixed(2)}s</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function QualityRanking({ scores, ranking, dark }: { scores: Record<string, Scoring>; ranking: Record<string, number>; dark: boolean }) {
  const entries = MODELS
    .map((m) => ({ model: m, s: scores[m], rank: ranking[m] }))
    .filter((e) => e.s && e.rank)
  if (entries.length === 0) return null
  const sorted = [...entries].sort((a, b) => (b.s?.overall ?? 0) - (a.s?.overall ?? 0))
  const cardCls = dark ? 'bg-slate-800/80 border-slate-600' : 'bg-white/80 border-slate-200/80'
  const titleCls = dark ? 'text-slate-200' : 'text-slate-700'
  const textCls = dark ? 'text-slate-300' : 'text-slate-600'
  const barBg = dark ? 'bg-slate-700' : 'bg-slate-100'
  return (
    <div className={`backdrop-blur rounded-2xl shadow border p-5 ${cardCls}`}>
      <h3 className={`text-sm font-semibold mb-1 ${titleCls}`}>Quality & Ranking</h3>
      <p className={`text-xs mb-3 ${textCls} opacity-80`}>
        Quality: substance, specificity, completeness. Speed: response time. Overall = 60% quality + 40% speed.
      </p>
      <div className="space-y-2">
        {sorted.map(({ model, s, rank }) => (
          <div key={model} className="flex items-center gap-3">
            <span className={`text-xs font-semibold w-6 ${textCls}`}>#{rank}</span>
            <span className={`w-20 text-xs font-medium ${textCls}`}>{LABELS[model]}</span>
            <div className={`flex-1 h-2 ${barBg} rounded-full overflow-hidden`}>
              <div
                className={`h-full rounded-full transition-all duration-500 ${BAR_COLORS[model]}`}
                style={{ width: `${s?.overall ?? 0}%` }}
              />
            </div>
            <span className={`text-xs w-10 text-right ${textCls}`}>{s?.overall ?? 0}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

export default function App() {
  const [dark, setDark] = useState(false)
  const [query, setQuery] = useState('')
  const [stream, setStream] = useState<StreamState | null>(null)
  const [loading, setLoading] = useState(false)
  const [listening, setListening] = useState(false)
  const [statusMsg, setStatusMsg] = useState('')
  const recognitionRef = useRef<SpeechRecognition | null>(null)
  const transcriptRef = useRef('')

  const submitQuery = useCallback(async (q: string) => {
    if (!q.trim()) return
    setLoading(true)
    const state: StreamState = {
      query: q.trim(),
      retrievalTime: null,
      chunkCount: null,
      responses: {},
      ranking: {},
      scores: {},
      ttsAudio: {},
      totalTime: null,
      done: false,
    }
    setStream({ ...state })
    try {
      const res = await fetch(`${API}/query/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q.trim() }),
      })
      if (!res.ok) throw new Error(await res.text())
      const reader = res.body!.getReader()
      const decoder = new TextDecoder()
      let buf = ''
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buf += decoder.decode(value, { stream: true })
        const lines = buf.split('\n')
        buf = lines.pop() || ''
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          const ev = JSON.parse(line.slice(6))
          if (ev.type === 'retrieval') {
            state.retrievalTime = ev.retrieval_time
            state.chunkCount = ev.chunks
          } else if (ev.type === 'llm_response') {
            state.responses[ev.model] = ev.response
          } else if (ev.type === 'tts_ready') {
            state.ttsAudio[ev.model] = ev.audio_base64
          } else if (ev.type === 'done') {
            state.totalTime = ev.total_time
            state.ranking = ev.ranking
            state.scores = ev.scores || {}
            state.done = true
          }
          setStream({ ...state })
        }
      }
    } catch (e) {
      setStatusMsg('Error: ' + (e instanceof Error ? e.message : String(e)))
    } finally {
      setLoading(false)
    }
  }, [])

  const handleAsk = () => { if (query.trim()) submitQuery(query) }

  const toggleVoice = () => {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!SR) { setStatusMsg('Voice not supported (use Chrome or Edge).'); return }
    if (listening) { recognitionRef.current?.stop(); setListening(false); setStatusMsg(''); return }
    setQuery('')
    transcriptRef.current = ''
    setStatusMsg('Listening...')
    const rec = new SR()
    rec.continuous = true
    rec.interimResults = true
    rec.lang = 'en-US'
    rec.onresult = (e: SpeechRecognitionEvent) => {
      let interim = ''
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const t = e.results[i][0].transcript
        if (e.results[i].isFinal) transcriptRef.current += t; else interim += t
      }
      setQuery(transcriptRef.current + interim)
    }
    rec.onend = () => { setListening(false); setStatusMsg('') }
    rec.onerror = () => { setListening(false); setStatusMsg('') }
    recognitionRef.current = rec
    rec.start()
    setListening(true)
  }

  const playTTS = useCallback(async (text: string, model?: string) => {
    const cached = stream?.ttsAudio && model && stream.ttsAudio[model]
    if (cached) {
      new Audio(`data:audio/mp3;base64,${cached}`).play()
      return
    }
    try {
      const res = await fetch(`${API}/tts`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) })
      if (!res.ok) throw new Error(await res.text())
      const { audio_base64 } = await res.json()
      new Audio(`data:audio/mp3;base64,${audio_base64}`).play()
    } catch (e) { setStatusMsg('TTS error: ' + (e instanceof Error ? e.message : String(e))) }
  }, [stream])

  return (
    <div className={`min-h-screen transition-colors ${dark ? 'bg-slate-900' : 'bg-gradient-to-br from-slate-50 via-amber-50/20 to-slate-100'}`}>
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8 sm:py-12">
        <div className="flex justify-end mb-2">
          <button
            onClick={() => setDark((d) => !d)}
            className={`text-sm px-3 py-1.5 rounded-lg transition-colors ${dark ? 'bg-slate-700 text-slate-200 hover:bg-slate-600' : 'bg-slate-200 text-slate-700 hover:bg-slate-300'}`}
            aria-label="Toggle dark mode"
          >
            {dark ? '☀️ Light' : '🌙 Dark'}
          </button>
        </div>
        <header className="text-center mb-10">
          <h1 className={`text-3xl sm:text-4xl font-bold tracking-tight ${dark ? 'text-slate-100' : 'text-slate-800'}`}>
            RAG Voice Agent
          </h1>
          <p className={`mt-2 max-w-lg mx-auto ${dark ? 'text-slate-400' : 'text-slate-500'}`}>
            Ask anything — get answers from 3 LLMs side-by-side with quality ranking.
          </p>
        </header>

        {/* Input */}
        <div className={`backdrop-blur rounded-2xl shadow-lg border p-5 mb-8 ${dark ? 'bg-slate-800/80 border-slate-600' : 'bg-white/80 border-slate-200/80'}`}>
          <div className="flex gap-3">
            <textarea
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleAsk() } }}
              placeholder="Type or speak your question..."
              rows={2}
              className={`flex-1 px-4 py-3 rounded-xl border focus:ring-2 focus:ring-amber-400/60 focus:border-amber-400 outline-none resize-none ${dark ? 'bg-slate-700 border-slate-600 text-slate-100 placeholder:text-slate-400' : 'border-slate-200 text-slate-800 placeholder:text-slate-400'}`}
            />
            <div className="flex flex-col gap-2">
              <button onClick={toggleVoice} className={`px-4 py-2.5 rounded-xl font-medium text-sm transition-all ${listening ? 'bg-red-500 text-white shadow-lg animate-pulse' : dark ? 'bg-slate-600 hover:bg-slate-500 text-slate-200' : 'bg-slate-100 hover:bg-slate-200 text-slate-700'}`}>
                {listening ? '⏹ Stop' : '🎤 Speak'}
              </button>
              <button onClick={handleAsk} disabled={loading || !query.trim()} className="px-4 py-2.5 rounded-xl bg-amber-500 hover:bg-amber-600 disabled:opacity-40 disabled:cursor-not-allowed text-white font-medium shadow-md text-sm transition-all">
                Ask
              </button>
            </div>
          </div>
          {statusMsg && <p className={`mt-2 text-sm ${dark ? 'text-slate-400' : 'text-slate-500'}`}>{statusMsg}</p>}
          <div className="mt-3 flex flex-wrap gap-1.5">
            {SAMPLE_QUESTIONS.map((q) => (
              <button key={q} onClick={() => { setQuery(q); submitQuery(q) }} className={`text-xs px-2.5 py-1 rounded-full transition-colors ${dark ? 'bg-slate-600 hover:bg-slate-500 text-slate-200' : 'bg-slate-100 hover:bg-slate-200 text-slate-600'}`}>
                {q}
              </button>
            ))}
          </div>
        </div>

        {/* Loading dots */}
        {loading && !stream?.responses && (
          <div className="flex justify-center gap-1.5 py-12">
            {[0, 150, 300].map((d) => <div key={d} className="w-2 h-2 rounded-full bg-amber-500 animate-bounce" style={{ animationDelay: `${d}ms` }} />)}
          </div>
        )}

        {/* Results */}
        {stream && Object.keys(stream.responses).length > 0 && (
          <div className="space-y-6">
            <p className={`text-sm ${dark ? 'text-slate-300' : 'text-slate-600'}`}><span className="font-medium">Q:</span> {stream.query}</p>

            {/* 3-column cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
              {MODELS.map((model) => {
                const r = stream.responses[model]
                const rank = stream.ranking[model]
                const hasAudio = !!stream.ttsAudio[model]
                const isLoading = !r && loading
                const cardCls = dark ? 'bg-slate-800 border-slate-600' : 'bg-white border-slate-200/80'
                const headerBorder = dark ? 'border-slate-700' : 'border-slate-100'
                const bodyText = dark ? 'text-slate-200' : 'text-slate-700'
                const footerBorder = dark ? 'border-slate-700' : 'border-slate-100'
                const footerText = dark ? 'text-slate-400' : 'text-slate-400'
                const listenBtnCls = dark ? 'bg-slate-600 hover:bg-slate-500 text-slate-200 disabled:opacity-40 disabled:cursor-not-allowed' : 'bg-slate-100 hover:bg-slate-200 text-slate-600 disabled:opacity-40 disabled:cursor-not-allowed'
                return (
                  <div key={model} className={`rounded-2xl shadow-lg border overflow-hidden flex flex-col ${cardCls}`}>
                    <div className={`px-4 py-3 bg-gradient-to-r ${HEADER_COLORS[model]} border-b ${headerBorder} flex items-center justify-between`}>
                      <span className={`text-xs font-semibold px-2 py-0.5 rounded-full border ${BADGE_COLORS[model]}`}>{LABELS[model]}</span>
                      {rank && <RankBadge rank={rank} dark={dark} />}
                    </div>
                    <div className="p-4 flex-1 flex flex-col">
                      {isLoading ? (
                        <div className="flex gap-1 items-center py-8 justify-center">
                          {[0, 150, 300].map((d) => <div key={d} className="w-1.5 h-1.5 rounded-full bg-slate-400 animate-bounce" style={{ animationDelay: `${d}ms` }} />)}
                        </div>
                      ) : !r ? (
                        <p className="text-slate-400 text-sm py-8 text-center">Not configured</p>
                      ) : r.error ? (
                        <p className="text-red-500 text-sm">{r.error}</p>
                      ) : (
                        <>
                          <p className={`${bodyText} text-sm whitespace-pre-wrap leading-relaxed flex-1`}>{r.response_text}</p>
                          <div className={`flex items-center justify-between mt-3 pt-3 border-t ${footerBorder}`}>
                            <span className={`text-xs ${footerText}`}>⏱ {r.response_time.toFixed(2)}s</span>
                            <button
                              onClick={() => hasAudio && playTTS(r.response_text, model)}
                              disabled={!hasAudio}
                              className={`px-3 py-1 rounded-lg text-xs transition-colors ${listenBtnCls}`}
                            >
                              {hasAudio ? '🔊 Listen' : '⏳ Preparing…'}
                            </button>
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>

            {/* Time comparison */}
            <TimeComparison responses={stream.responses} dark={dark} />

            {/* Quality & Ranking */}
            {stream.done && Object.keys(stream.scores).length > 0 && (
              <QualityRanking scores={stream.scores} ranking={stream.ranking} dark={dark} />
            )}

            {/* Stats */}
            {stream.done && (
              <div className={`flex flex-wrap items-center gap-4 text-xs ${dark ? 'text-slate-500' : 'text-slate-500'}`}>
                {stream.retrievalTime != null && <span>Retrieval: {stream.retrievalTime.toFixed(2)}s ({stream.chunkCount} chunks)</span>}
                {stream.totalTime != null && <span>Total: {stream.totalTime.toFixed(2)}s</span>}
              </div>
            )}
          </div>
        )}

        <footer className={`mt-16 text-center text-xs ${dark ? 'text-slate-500' : 'text-slate-400'}`}>
          RAG Voice Agent &mdash; Multi-model comparison with quality ranking
        </footer>
      </div>
    </div>
  )
}
