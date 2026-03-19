import React, { useMemo, useState } from 'react'

type RelationRetrievalItem = { relation: string; rationale?: string | null }
type RelationDecision = { relation: string; confidence: number; short_reason?: string | null }
type Triplet = { h: string; r: string; t: string; supported: boolean; evidence?: string | null }
type Quadruple = { h: string; r: string; t: string; time_text: string; time_normalized?: string | null; evidence?: string | null }

type EntityPair = { h_id: number; t_id: number; h_name: string; t_name: string }
type PairIntermediate = {
  pair: EntityPair
  evidence_snippet: string
  relation_summary: string
  retrieved_relations: RelationRetrievalItem[]
  chosen_relation: RelationDecision
  judged_triplet: Triplet
  time_anchor?: Quadruple | null
}

type ExtractResponse = {
  time_attachable: boolean
  message: string
  intermediates: PairIntermediate[]
  quadruples: Quadruple[]
}

export default function Extract() {
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [resp, setResp] = useState<ExtractResponse | null>(null)
  const [err, setErr] = useState<string | null>(null)

  const timeAttachedIntermediates = useMemo(() => {
    if (!resp) return []
    return resp.intermediates.filter((x) => x.time_anchor)
  }, [resp])

  async function run() {
    setErr(null)
    setLoading(true)
    setResp(null)
    try {
      const r = await fetch('http://127.0.0.1:8000/api/extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      })
      const j = await r.json()
      if (!r.ok) throw new Error(j?.detail || 'Request failed')
      setResp(j)
    } catch (e: any) {
      setErr(e?.message || String(e))
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <div className="hero">
        <h2 style={{ margin: 0 }}>四元组抽取</h2>
        <p style={{ marginTop: 8, color: 'var(--muted)', lineHeight: 1.7 }}>
          仅输入文章。中间过程只展示“已成功挂载时间”的实体对。
        </p>

        <label>文章</label>
        <textarea value={text} onChange={(e) => setText(e.target.value)} placeholder="粘贴一篇文章..." />

        <div className="btnrow">
          <button className="btn primary" onClick={run} disabled={loading || !text.trim()}>
            {loading ? '运行中…' : '开始抽取'}
          </button>
        </div>

        {err && <div style={{ marginTop: 12, color: '#fca5a5' }}>{err}</div>}
      </div>

      {resp && (
        <>
          <div className="sectionTitle">运行结果</div>
          <div className="kv">
            <div>time_attachable</div><div>{String(resp.time_attachable)}</div>
            <div>message</div><div>{resp.message}</div>
            <div>已挂载时间的实体对数</div><div>{timeAttachedIntermediates.length}</div>
            <div>输出四元组数</div><div>{resp.quadruples.length}</div>
          </div>

          <div className="sectionTitle">中间过程（仅展示已挂载时间）</div>
          {timeAttachedIntermediates.map((it, idx) => (
            <div className="card" key={idx}>
              <h3 style={{ marginTop: 0 }}>
                Pair: {it.pair.h_name} → {it.pair.t_name}
              </h3>
              <div className="kv">
                <div>Evidence Snippet</div><div>{it.evidence_snippet}</div>
                <div>Relation Summary</div><div>{it.relation_summary}</div>
                <div>Chosen Relation</div><div>{it.chosen_relation.relation} (conf {it.chosen_relation.confidence})</div>
                <div>Triplet Supported</div><div>{String(it.judged_triplet.supported)}</div>
                <div>Time Anchor</div>
                <div>
                  {it.time_anchor?.time_text} ({it.time_anchor?.time_normalized || '—'})
                </div>
              </div>

              <div className="sectionTitle">Retrieved Relations</div>
              <table className="table">
                <thead>
                  <tr><th>relation</th><th>rationale</th></tr>
                </thead>
                <tbody>
                  {it.retrieved_relations.map((r, i) => (
                    <tr key={i}>
                      <td>{r.relation}</td>
                      <td>{r.rationale || '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}

          <div className="sectionTitle">最终四元组</div>
          <table className="table">
            <thead>
              <tr>
                <th>h</th><th>r</th><th>t</th><th>time_text</th><th>time_norm</th>
              </tr>
            </thead>
            <tbody>
              {resp.quadruples.map((q, i) => (
                <tr key={i}>
                  <td>{q.h}</td>
                  <td>{q.r}</td>
                  <td>{q.t}</td>
                  <td>{q.time_text}</td>
                  <td>{q.time_normalized || '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </>
  )
}
