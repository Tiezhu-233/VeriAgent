(() => {
  const cases = window.veriAgentCases || [];
  const labels = { archive: "正文可核实", missing: "无证据", timeout: "检索超时", six: "补搜反证", photo: "旧图新用" };
  const steps = { search_attempts: "检索", fetch_attempts: "读取正文", model: "模型回放", replan: "补查缺口", vision: "本地图库比对" };
  const notes = {
    archive: "开馆日期见正文，引用可以回查。",
    missing: "两次候选均为 True。缺少可引用的正文，保留未核实状态。",
    timeout: "工具未返回可用响应，本次任务失败。",
    six: "第二轮读到第六条反证，模型重新判读后引用了它。",
    photo: "同图在 2023 年已公开。实际拍摄日期和洪灾是否发生仍待查证。"
  };
  const byId = id => document.getElementById(id);
  const buttons = byId("case-buttons");
  const draw = row => {
    for (const b of buttons.children) b.setAttribute("aria-pressed", String(b.dataset.key === row.id));
    byId("case-text").textContent = row.claim;
    byId("case-picture").hidden = row.id !== "photo";
    byId("case-summary").textContent = notes[row.id];
    byId("case-status").textContent = row.verdict || "任务失败";
    byId("case-reason").textContent = row.reason;
    const list = byId("case-steps");
    list.replaceChildren();
    for (const step of row.steps) {
      const li = document.createElement("li");
      const duration = document.createElement("span");
      duration.textContent = step.ms.toFixed(2) + " ms";
      li.append(steps[step.event] || step.event, duration);
      list.append(li);
    }
    const panel = byId("case-citations");
    panel.replaceChildren();
    for (const citation of row.citations) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      const quote = document.createElement("p");
      summary.textContent = "原文 · " + citation.evidence_id;
      quote.textContent = citation.quote + "  [" + citation.start + ", " + citation.end + ")";
      details.append(summary, quote);
      panel.append(details);
    }
  };
  for (const row of cases) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.key = row.id;
    b.textContent = labels[row.id];
    b.addEventListener("click", () => draw(row));
    buttons.append(b);
  }
  if (cases.length) draw(cases[0]);
})();
