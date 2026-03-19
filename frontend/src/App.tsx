/**
 * =============================================================================
 * TIMEKG 综合知识工作台 (V5.2.0-ULTRA)
 * =============================================================================
 * 功能描述：
 * 1. 知识抽取页面：输入文章 -> 获取带时间挂载的四元组及完整中间过程。
 * 2. 知识补全页面：Head/Tail/Rel 多任务补全，深度展示时序逻辑链。
 * 3. 稳健渲染架构：全量使用 Optional Chaining 防止白屏崩溃。
 * =============================================================================
 */

import React, { useState, useMemo, useCallback } from 'react'
import './styles.css'

/** ---------------------------
 * 1. 通用类型与组件
 * --------------------------*/

const Badge = ({ children, tone }: any) => <span className={`badge ${tone || 'info'}`}>{children}</span>;

const SectionTitle = ({ num, title }: { num: string; title: string }) => (
  <div className="sectionTitle" style={{ display: 'flex', alignItems: 'center', gap: '12px', marginTop: '24px' }}>
    <div style={{ background: '#78a0ff', color: '#000', borderRadius: '50%', width: '26px', height: '26px', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '13px', fontWeight: 900 }}>{num}</div>
    <span style={{ fontSize: '18px', fontWeight: 600 }}>{title}</span>
  </div>
);

/** ---------------------------
 * 2. 知识抽取页面 (找回代码)
 * --------------------------*/

function ExtractPage() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [resp, setResp] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  const runExtract = async () => {
    setLoading(true); setErr(null); setResp(null);
    try {
      const r = await fetch('http://localhost:8000/api/extract', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      });
      const json = await r.json();
      if (!r.ok) throw new Error(json.detail || '抽取请求失败');
      setResp(json);
    } catch (e: any) {
      setErr(e.message);
    } finally { setLoading(false); }
  };

  const intermediates = useMemo(() => resp?.intermediates?.filter((x: any) => x.time_anchor) || [], [resp]);

  return (
    <div className="animate-fade-in">
      <div className="card" style={{ marginBottom: '20px' }}>
        <h3 style={{ marginTop: 0 }}>文章输入</h3>
        <textarea className="textarea" rows={12} value={text} onChange={e => setText(e.target.value)} placeholder="粘贴文章内容，系统将提取实体对并尝试挂载时间..." />
        <button className="btn primary" onClick={runExtract} disabled={loading || !text.trim()} style={{ marginTop: '16px', width: '100%' }}>
          {loading ? '正在分析语义并挂载时间锚点...' : '开始时序知识抽取'}
        </button>
        {err && <div className="alert" style={{ marginTop: '12px' }}>{err}</div>}
      </div>

      {resp && (
        <div className="stack">
          <SectionTitle num="01" title="抽取概览 (Summary)" />
          <div className="grid" style={{ gridTemplateColumns: 'repeat(4, 1fr)', gap: '10px' }}>
            <div className="kvItem"><div className="kvKey">时间敏感性</div><Badge tone={resp.time_attachable ? 'ok' : 'warn'}>{String(resp.time_attachable)}</Badge></div>
            <div className="kvItem"><div className="kvKey">识别实体数</div><b>{resp.entities?.length || 0}</b></div>
            <div className="kvItem"><div className="kvKey">成功挂载对</div><b>{intermediates.length}</b></div>
            <div className="kvItem"><div className="kvKey">最终四元组</div><b>{resp.quadruples?.length || 0}</b></div>
          </div>

          <SectionTitle num="02" title="中间推理过程 (Intermediates)" />
          {intermediates.map((it: any, idx: number) => (
            <div key={idx} className="card" style={{ background: 'rgba(255,255,255,0.02)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #333', paddingBottom: '10px', marginBottom: '10px' }}>
                <b>{it.pair?.h_name} <span className="muted">→</span> {it.pair?.t_name}</b>
                <Badge tone="ok">Time Found: {it.time_anchor?.time_text}</Badge>
              </div>
              <div className="kv"><div className="kvKey">证据片段:</div><div className="codebox" style={{fontSize: '12px'}}>{it.evidence_snippet}</div></div>
              <div className="kv" style={{marginTop: '10px'}}><div className="kvKey">判定关系:</div><b>{it.chosen_relation?.relation}</b> <span className="muted">(Confidence: {it.chosen_relation?.confidence?.toFixed(2)})</span></div>
            </div>
          ))}

          <SectionTitle num="03" title="最终四元组集合 (Final Output)" />
          <div className="tableWrap">
            <table className="table">
              <thead><tr><th>Head</th><th>Relation</th><th>Tail</th><th>Raw Time</th><th>Normalized</th></tr></thead>
              <tbody>
                {(resp.quadruples || []).map((q: any, i: number) => (
                  <tr key={i}><td>{q.h}</td><td><Badge>{q.r}</Badge></td><td>{q.t}</td><td className="mono">{q.time_text}</td><td className="muted">{q.time_normalized}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

/** ---------------------------
 * 3. 知识补全页面
 * --------------------------*/

function CompletePage() {
  const [task, setTask] = useState<'tail' | 'head' | 'relation'>('tail');
  const [headVal, setHeadVal] = useState('');
  const [relVal, setRelVal] = useState('');
  const [tailVal, setTailVal] = useState('');
  const [timeVal, setTimeVal] = useState('');
  
  const [loading, setLoading] = useState(false);
  const [resp, setResp] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const handleComplete = async () => {
    setLoading(true); setResp(null); setError(null);
    try {
      const r = await fetch('http://localhost:8000/api/complete', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ task, head_text: headVal, relation_text: relVal, tail_text: tailVal, timestamp_text: timeVal, k: 9 })
      });
      const json = await r.json();
      if (json.ok) setResp(json.data);
      else setError(json.error);
    } catch (e: any) { setError(e.message); }
    finally { setLoading(false); }
  };

  return (
    <div className="animate-fade-in">
      <div className="card">
        <div className="segmented" style={{ marginBottom: '20px' }}>
          {(['tail', 'head', 'relation'] as const).map(t => (
            <button key={t} className={task === t ? 'segBtn active' : 'segBtn'} onClick={() => { setTask(t); setResp(null); }}>
              补全{t === 'tail' ? '尾实体' : t === 'head' ? '头实体' : '关系'}
            </button>
          ))}
        </div>

        <div className="formGrid" style={{ gridTemplateColumns: 'repeat(4, 1fr)', gap: '15px' }}>
          {task !== 'head' && <div className="formItem"><label className="formLabel">头实体</label><input className="input" value={headVal} onChange={e => setHeadVal(e.target.value)} placeholder="输入名称..." /></div>}
          {task !== 'relation' && <div className="formItem"><label className="formLabel">关系</label><input className="input" value={relVal} onChange={e => setRelVal(e.target.value)} placeholder="输入关系..." /></div>}
          {task !== 'tail' && <div className="formItem"><label className="formLabel">尾实体</label><input className="input" value={tailVal} onChange={e => setTailVal(e.target.value)} placeholder="输入名称..." /></div>}
          <div className="formItem"><label className="formLabel">发生时间</label><input className="input" value={timeVal} onChange={e => setTimeVal(e.target.value)} placeholder="如 2018..." /></div>
        </div>

        <button className="btn primary" onClick={handleComplete} disabled={loading} style={{ width: '100%', marginTop: '20px', height: '50px', fontSize: '17px' }}>
          {loading ? '正在同步时序权重并调用分布式推理引擎...' : '执行神经补全'}
        </button>
        {error && <div className="alert" style={{marginTop: '15px'}}>{error}</div>}
      </div>

      {resp && (
        <div className="stack" style={{ marginTop: '30px' }}>
          {/* 安全渲染，防止白屏 */}
          <SectionTitle num="01" title="输入语义对齐 (Resolution)" />
          <div className="grid" style={{ gridTemplateColumns: 'repeat(4, 1fr)', gap: '10px' }}>
            {Object.entries(resp.resolved || {}).map(([k, v]: any) => (
              v?.internal_id !== -1 && (
                <div key={k} className="kvItem">
                  <div className="kvKey">{k.toUpperCase()}</div>
                  <b>{v?.resolved_name}</b>
                  <div className="muted" style={{fontSize: '11px'}}>ID: {v?.internal_id} ({v?.strategy})</div>
                </div>
              )
            ))}
          </div>

          <SectionTitle num="02" title="历史子图检索 (Knowledge Context)" />
          <div className="grid" style={{ gridTemplateColumns: '1fr 1fr 1fr', gap: '15px' }}>
            {Object.entries(resp.knowledge || {}).map(([time, triples]: any) => (
              <div key={time} className="card" style={{ background: 'rgba(255,255,255,0.02)' }}>
                <div className="muted" style={{ marginBottom: '8px', borderBottom: '1px solid #444' }}>Time Node: {time}</div>
                {(triples || []).map((t: any, i: number) => (
                  <div key={i} style={{ fontSize: '13px', padding: '4px 0' }}>{t.h} —[{t.r}]→ {t.t}</div>
                ))}
              </div>
            ))}
          </div>

          <SectionTitle num="03" title="LLM 链式推理分析 (Inference Log)" />
          <div className="card" style={{ border: '1px solid #78a0ff55' }}>
            <div className="codebox" style={{ fontSize: '15px', lineHeight: 1.7, background: 'transparent', border: 'none' }}>
              {resp.reasoning_md}
            </div>
            <div style={{ marginTop: '15px', paddingTop: '10px', borderTop: '1px solid #333' }}>
              最终预测：<Badge tone="ok">{resp.prediction?.name}</Badge> <span className="muted" style={{marginLeft: '10px'}}>置信度: {(resp.prediction?.confidence * 100).toFixed(2)}%</span>
            </div>
          </div>

          <SectionTitle num="04" title="全量候选概率热力图" />
          <div className="tableWrap">
            <table className="table">
              <thead><tr><th>选项目</th><th>名称</th><th>ID</th><th style={{ width: '260px' }}>神经网络置信概率</th></tr></thead>
              <tbody>
                {(resp.candidates || []).map((c: any) => (
                  <tr key={c.option}>
                    <td className="mono">{c.option}</td><td><b>{c.name}</b></td><td className="muted">{c.id}</td>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                        <span style={{ width: '60px' }}>{(c.prob * 100).toFixed(2)}%</span>
                        <div style={{ flex: 1, height: '7px', background: '#111', borderRadius: '4px', overflow: 'hidden' }}>
                          <div style={{ height: '100%', background: '#78a0ff', width: `${c.prob * 100}%`, boxShadow: '0 0 10px #78a0ff88' }} />
                        </div>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

/** ---------------------------
 * 4. 根应用入口
 * --------------------------*/

export default function App() {
  const [page, setPage] = useState<'extract' | 'complete'>('complete');

  return (
    <div className="appRoot">
      <div className="page" style={{ paddingBottom: 0 }}>
        <div className="topbar" style={{ marginBottom: '20px' }}>
          <div className="brand"><div style={{width:10,height:10,background:'#78a0ff',borderRadius:'50%'}}/> <span>TimeKG Brain</span></div>
          <div className="navlinks">
            <button className={`navlink ${page === 'extract' ? 'active' : ''}`} onClick={() => setPage('extract')}>四元组抽取</button>
            <button className={`navlink ${page === 'complete' ? 'active' : ''}`} onClick={() => setPage('complete')}>四元组补全</button>
          </div>
        </div>
      </div>

      <div className="page">
        {page === 'extract' ? <ExtractPage /> : <CompletePage />}
      </div>
      
      <div style={{textAlign:'center', marginTop:'50px', opacity:0.2, fontSize:'12px'}} className="mono">
        &lt; SYSTEM_SECURE_REASONING_MODE_V5.2 / READY &gt;
      </div>
    </div>
  );
}