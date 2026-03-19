import React, { useMemo, useState } from "react"
import "../styles.css"

type ResolvedField = { input: string; resolved: string; id: number; method: string }
type TripleView = { h: string; r: string; t: string; time: number }
type CandidateItem = { option: string; id: number; name: string; score: number; source: string }
type OptionProb = { option: string; id: number; name: string; prob: number }

type CompleteResponse = {
  query: any
  resolved: { head: ResolvedField; relation: ResolvedField; timestamp: ResolvedField }
  history_times: number[]
  knowledge: Record<string, TripleView[]>
  candidates: CandidateItem[]
  prompt_preview: string
  option_probs: OptionProb[]
  raw_generation?: string | null
  predicted: {
    predicted_option: string
    predicted_id: number
    predicted_name: string
    completed_quadruple: { head: number; relation: number; tail: number; timestamp: number }
  }
}

function CodeBox({ children }: { children: React.ReactNode }) {
  return <pre className="codebox">{children}</pre>
}

export default function Complete() {
  const [headText, setHeadText] = useState("")
  const [relText, setRelText] = useState("")
  const [timeText, setTimeText] = useState("")

  const [k, setK] = useState(9)
  const [histLen, setHistLen] = useState(3)

  const [loading, setLoading] = useState(false)
  const [resp, setResp] = useState<CompleteResponse | null>(null)
  const [err, setErr] = useState<string | null>(null)

  const backendUrl = useMemo(() => "http://127.0.0.1:8000", [])

  const disabledHint = useMemo(() => {
    if (!headText.trim()) return "请输入头实体"
    if (!relText.trim()) return "请输入关系"
    if (!timeText.trim()) return "请输入时间"
    return null
  }, [headText, relText, timeText])

  async function callComplete(payload: any) {
    setLoading(true)
    setErr(null)
    setResp(null)
    try {
      const r = await fetch(`${backendUrl}/api/complete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
      const j = await r.json().catch(() => ({}))
      if (!r.ok) throw new Error(j?.detail || "Request failed")
      setResp(j as CompleteResponse)
    } catch (e: any) {
      setErr(e?.message || String(e))
    } finally {
      setLoading(false)
    }
  }

  async function onRun() {
    const payload = {
      task: "tail",
      head_text: headText.trim(),
      relation_text: relText.trim(),
      timestamp_text: timeText.trim(),
      k,
      hist_len: histLen,
    }
    await callComplete(payload)
  }

  // async function onDemo() {
  //   // ⚠️ demo 里不要出现 "train" 之类字符串给后端 int(...)
  //   // 你可以把示例替换成 IR 数据集中确实存在的实体/关系/时间
  //   const payload = {
  //     task: "tail",
  //     head_text: "Mitch McConnell",
  //     relation_text: "Opposition",
  //     timestamp_text: "1977",
  //     k: 9,
  //     hist_len: 3,
  //   }
  //   await callComplete(payload)
  // }

  return (
    <div className="page">
      <div className="header">
        <div>
          <div className="kicker">TKG COMPLETION</div>
          <h1>时序四元组补全</h1>
          <div className="sub">
            输入 <b>头实体 + 关系 + 时间</b>（支持中文）。系统会展示：映射结果、历史切片、用到的知识、候选尾实体、LLM 选项概率与最终补全结果。
          </div>
        </div>
      </div>

      <div className="grid">
        <div className="card inputCard">
          <div className="cardTitle">
            <span>输入</span>
            {/* <span className="muted">调用 /api/complete</span> */}
          </div>

          <div className="stack">
            <div>
              <div className="muted" style={{ marginBottom: 6 }}>头实体</div>
              <input className="textarea" style={{ height: 44 }} value={headText} onChange={(e) => setHeadText(e.target.value)} placeholder="例如：米奇·麦康奈尔 / Mitch McConnell" />
            </div>
            <div>
              <div className="muted" style={{ marginBottom: 6 }}>关系</div>
              <input className="textarea" style={{ height: 44 }} value={relText} onChange={(e) => setRelText(e.target.value)} placeholder="例如：反对 / Opposition" />
            </div>
            <div>
              <div className="muted" style={{ marginBottom: 6 }}>时间</div>
              <input className="textarea" style={{ height: 44 }} value={timeText} onChange={(e) => setTimeText(e.target.value)} placeholder="例如：2023-01-19 / 1977" />
            </div>

            <div className="actions">
              {/* <button className="btn" onClick={onDemo} disabled={loading}>
                {loading ? <span className="btnInner"><span className="spinner" /> demo 请求…</span> : "发送一条 demo 请求"}
              </button> */}

              <button className="btn" onClick={onRun} disabled={loading || !!disabledHint}>
                {loading ? <span className="btnInner"><span className="spinner" /> 补全中…</span> : (disabledHint ? disabledHint : "开始补全尾实体")}
              </button>
            </div>

            <div className="muted" style={{ marginTop: 4 }}>
              参数：k=<b>{k}</b>，hist_len=<b>{histLen}</b>
            </div>

            <div className="kv">
              <div className="kvItem">
                <div className="kvKey">候选数 k</div>
                <input className="textarea" style={{ height: 44 }} type="number" value={k} onChange={(e) => setK(Number(e.target.value || 9))} />
              </div>
              <div className="kvItem">
                <div className="kvKey">历史长度 hist_len</div>
                <input className="textarea" style={{ height: 44 }} type="number" value={histLen} onChange={(e) => setHistLen(Number(e.target.value || 3))} />
              </div>
            </div>
          </div>
        </div>

        <div className="card resultCard">
          <div className="cardTitle">
            <span>返回（调试）</span>
            <span className="muted">中间过程 + 最终结果</span>
          </div>

          {!resp && !err && <div className="empty">请填写输入并开始补全。</div>}

          {err && (
            <div className="alert">
              <div className="alertTitle">发生错误</div>
              <CodeBox>{err}</CodeBox>
            </div>
          )}

          {resp && (
            <div className="stack">
              {/* <div className="kv">
                <div className="kvItem">
                  <div className="kvKey">映射结果</div>
                  <div className="kvVal">
                    <div>Head: {resp.resolved.head.input} → <b>{resp.resolved.head.resolved}</b> (id={resp.resolved.head.id}, {resp.resolved.head.method})</div>
                    <div>Rel: {resp.resolved.relation.input} → <b>{resp.resolved.relation.resolved}</b> (id={resp.resolved.relation.id}, {resp.resolved.relation.method})</div>
                    <div>Time: {resp.resolved.timestamp.input} → <b>{resp.resolved.timestamp.resolved}</b> ({resp.resolved.timestamp.method})</div>
                  </div>
                </div>
              </div> */}

              <div className="kvItem">
                <div className="kvKey">相关历史切片</div>
                <div className="kvVal">{resp.history_times.length ? resp.history_times.join(", ") : "无"}</div>
              </div>

              <div className="kvItem">
                <div className="kvKey">用到的知识</div>
                {Object.keys(resp.knowledge).length === 0 ? (
                  <div className="muted">无</div>
                ) : (
                  <div className="stack">
                    {Object.entries(resp.knowledge).map(([t, triples]) => (
                      <div key={t}>
                        <div className="muted">t={t}</div>
                        {triples.length === 0 ? (
                          <div className="muted"></div>
                        ) : (
                          <ul className="list">
                            {triples.map((x, i) => (
                              <li key={i} className="mono">
                                ({x.h}, {x.r}, {x.t}, {x.time})
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="kvItem">
                <div className="kvKey">候选尾实体</div>
                <div className="tableWrap">
                  <table className="table">
                    <thead>
                      <tr><th>Opt</th><th>ID</th><th>Name</th><th>Score</th></tr>
                    </thead>
                    <tbody>
                      {resp.candidates.map((c, i) => (
                        <tr key={i}>
                          <td>{c.option}</td>
                          <td>{c.id}</td>
                          <td>{c.name}</td>
                          <td>{c.score.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="kvItem">
                <div className="kvKey">LLM 选项概率（下一 token=字母）</div>
                <div className="tableWrap">
                  <table className="table">
                    <thead><tr><th>Opt</th><th>Name</th><th>Prob</th></tr></thead>
                    <tbody>
                      {resp.option_probs
                        .slice()
                        .sort((a, b) => b.prob - a.prob)
                        .map((p, i) => (
                          <tr key={i}>
                            <td>{p.option}</td>
                            <td>{p.name}</td>
                            <td>{p.prob.toFixed(6)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="kvItem">
                <div className="kvKey">最终补全结果</div>
                <div className="kvVal">
                  预测：<b>{resp.predicted.predicted_option}</b> → <b>{resp.predicted.predicted_name}</b> (id={resp.predicted.predicted_id})
                  <div className="muted" style={{ marginTop: 6 }}>
                    quadruple: ({resp.predicted.completed_quadruple.head}, {resp.predicted.completed_quadruple.relation}, {resp.predicted.completed_quadruple.tail}, {resp.predicted.completed_quadruple.timestamp})
                  </div>
                </div>
              </div>

              <div className="kvItem">
                <div className="kvKey">Prompt 预览</div>
                <CodeBox>{resp.prompt_preview}</CodeBox>
              </div>

              {resp.raw_generation ? (
                <div className="kvItem">
                  <div className="kvKey">Raw generation</div>
                  <CodeBox>{resp.raw_generation}</CodeBox>
                </div>
              ) : null}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
