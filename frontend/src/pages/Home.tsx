import React from 'react'
import { useNavigate } from 'react-router-dom'

export default function Home() {
  const nav = useNavigate()
  return (
    <>
      <div className="hero">
        <h1 style={{ margin: 0, fontSize: 28, letterSpacing: 0.2 }}>Temporal Knowledge Graph Playground</h1>
        <p style={{ marginTop: 8, color: 'var(--muted)', lineHeight: 1.7 }}>
          统一入口：文章抽取（带时间挂载的四元组） + 时序四元组补全（可补头/关系/尾），并尽可能展示中间过程。
        </p>
        <div className="btnrow">
          <button className="btn primary" onClick={() => nav('/extract')}>去做「四元组抽取」</button>
          <button className="btn" onClick={() => nav('/complete')}>去做「四元组补全」</button>
        </div>
      </div>

      <div className="grid">
        <div className="card">
          <h3>四元组抽取</h3>
          <p>输入文章 → 实体识别 → 实体对选择 → 关系摘要/检索 → 三元组判断 → 时间挂载 → 输出四元组。</p>
          <div className="btnrow">
            <button className="btn" onClick={() => nav('/extract')}>打开抽取页面</button>
          </div>
        </div>

        <div className="card">
          <h3>时序四元组补全</h3>
          <p>输入一个不完整的 (h, r, t, t)，选择补全头/关系/尾。展示候选集、相关知识、prompt 预览、选项概率等。</p>
          <div className="btnrow">
            <button className="btn" onClick={() => nav('/complete')}>打开补全页面</button>
          </div>
        </div>
      </div>
    </>
  )
}
