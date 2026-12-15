(() => {
  "use strict";
  const $ = s => document.querySelector(s);
  const {root,lang} = $(".bar").dataset;
  const text = (en, zh) => lang === "zh" ? zh : en;
  const store = (k, v) => { try { localStorage.setItem("rigo-" + k, v); } catch {} };
  const menu = $("#menu"), nav = $("#sections"), modal = $("#search-dialog");
  const input = $("#query"), hits = $("#matches");
  store("language",lang);
  function toggleNav(open) {
    nav.classList.toggle("open",open);
    menu.setAttribute("aria-expanded",String(open));
  }
  menu.onclick = () => toggleNav(!nav.classList.contains("open"));
  document.addEventListener("click", e => {
    if (!nav.contains(e.target) && !menu.contains(e.target)) toggleNav(false);
  });
  const here = nav.querySelector("[aria-current]");
  if (here && here.getBoundingClientRect().bottom > innerHeight - 40) {
    nav.scrollTop = here.offsetTop - innerHeight / 2;
  }
  const mermaidEl = $(".mermaid");
  const source = mermaidEl?.textContent;
  async function diagram() {
    if (!source) return;
    const dark = document.documentElement.dataset.theme === "dark";
    window.mermaid.initialize({startOnLoad:false, securityLevel:"strict",
      theme:"base", flowchart:{htmlLabels:false,curve:"basis"},
      themeVariables:{fontFamily:"sans-serif",fontSize:"15px",primaryColor:dark?"#163934":"#def4ec",
        primaryBorderColor:"#369b8b",primaryTextColor:dark?"#e1f6f0":"#153a35",lineColor:"#609697"}});
    const graph = await window.mermaid.render("rigoFlow",source);
    mermaidEl.innerHTML = graph.svg;
  }
  $("#theme").onclick = () => {
    const d = document.documentElement.dataset;
    d.theme = d.theme === "dark" ? "light" : "dark";
    store("theme",d.theme);
    diagram();
  };
  diagram();
  function search(){
    const query = input.value.toLowerCase().trim();
    const result = [];
    hits.replaceChildren();
    if (query) {
      const tokens = query.split(/\s+/);
      for (const [file,title,body] of window.rigoSearch) {
        const titleKey = title.toLowerCase(), source = body.toLowerCase();
        if (!tokens.every(t=>source.includes(t))) continue;
        const score = (titleKey===query?500:0)+(titleKey.includes(query)?200:0)+tokens.filter(t=>titleKey.includes(t)).length*10;
        const start = Math.max(0, source.indexOf(tokens[0])-25);
        result.push({file,title,score,excerpt:(start?"…":"")+body.slice(start,start+145)});
      }
      result.sort((a,b)=>b.score-a.score);
    }
    if (!result.length) {
      const p = document.createElement("p");
      p.textContent = query ? text("No pages found. Try a tool name.","没有匹配页面。试试工具名。") : text("Search offline in English. Try “project_target” or “harness”.","离线搜索中文文档。试试“工具”或“回执”。");
      hits.append(p);
    }
    for (const row of result.slice(0,18)) {
      const a = document.createElement("a"), sample = document.createElement("small");
      a.href = root + row.file; a.textContent = row.title; sample.textContent = row.excerpt;
      a.append(sample); hits.append(a);
    }
  }
  $("#open-search").onclick = () => {
    modal.showModal(); search(); input.focus(); input.select();
  };
  input.oninput = search;
  input.onkeydown = e => {
    if (e.key==="Enter") { e.preventDefault(); hits.querySelector("a")?.click(); }
    if (e.key==="ArrowDown") { e.preventDefault(); hits.querySelector("a")?.focus(); }
  };
  document.addEventListener("keydown",e => {
    if (e.key==="Escape") toggleNav(false);
    if ((e.key==="/" || (e.key==="k" && (e.metaKey||e.ctrlKey))) && !e.target.closest("textarea,select,input")) {
      e.preventDefault(); $("#open-search").click();
    }
  });
  document.querySelectorAll("article table").forEach(table=>{
    const wrap = document.createElement("div");
    wrap.className = "table-scroll"; table.replaceWith(wrap); wrap.append(table);
  });
  function copy(code) {
    const btn = document.createElement("button");
    btn.className="copy"; btn.textContent=text("Copy","复制");
    btn.onclick=async()=>{
      try {
        await navigator.clipboard.writeText(code.textContent);
        btn.textContent=text("Copied","已复制");
      } catch {
        const range = document.createRange(); range.selectNodeContents(code);
        const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
        btn.textContent=text("Ctrl/Cmd+C","按 Ctrl/Cmd+C");
      }
      setTimeout(()=>btn.textContent=text("Copy","复制"),1800);
    };
    code.before(btn);
  }
  document.querySelectorAll("pre>code").forEach(copy);
  window.rigoUI={text,copy};
})();
