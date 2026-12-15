/* Local-only labs. Generated schemas and imported JSON are always rendered as text. */
(() => {
  "use strict";
  const {text:t,copy} = window.rigoUI;
  const lab = document.querySelector("[data-lab]");
  if (!lab) return;
  const el = (tag, parent, text="", cls="") => {
    const node=document.createElement(tag); node.textContent=text; node.className=cls;
    parent.append(node); return node;
  };
  const box = (cls, parent=lab) => el("div",parent,"",cls);
  const tag = label => el("span",lab,label,"eyebrow");
  const button = (parent, label, action) => {
    const b=el("button",parent,label); b.type="button"; b.onclick=action; return b;
  };
  const select = (parent, label, options, id) => {
    const node=el("select",el("label",parent,label)); node.id=id;
    for (const row of options) {
      const [key,txt] = Array.isArray(row) ? row : [row,row];
      el("option",node,txt).value=key;
    }
    return node;
  };
  const slider = (parent,label,id,min,max,value) => {
    const wrap=el("label",parent,label+" "), out=el("output",wrap,value);
    const input=el("input",wrap);
    Object.assign(input,{id,type:"range",min,max,value});
    input.addEventListener("input",()=>out.value=input.value);
    return input;
  };
  const rows = (parent, fields) => {
    const list=el("dl",parent);
    for(const [name, value] of fields) {
      el("dt",list,name); el("dd",list,value);
    }
  };
  function code(parent,value) {
    const c=el("code", el("pre",parent), JSON.stringify(value,null,2)); copy(c);
  }
  function notice(target, text, caution=false) {
    target.className="report"+(caution?" caution":"");
    target.setAttribute("role","status"); target.textContent=text;
  }
  function download(parent, label, name, getValue) {
    button(parent,label,()=>{
      const file = new Blob([JSON.stringify(getValue(),null,2)+"\n"],{type:"application/json"});
      const url = URL.createObjectURL(file);
      const a = el("a",parent); a.href=url; a.download=name; a.click(); a.remove();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
    });
  }
  function architecture() {
    tag(t("01   /   Select a component","01   /   选择组件"));
    const graph=box("graph"), detail=box("box");
    const entries=[
      ["Host","alpha_agent","Rigo · Episode",t("RunConfig, case and limits","运行配置、案例和预算"),t("Verified turns and a sealed bundle","验证后的回合与封存记录"),t("Selected adapter, tool bindings and environment","适配器、工具绑定与环境"),"first-episode"],
      ["Harness","agentic-on-liberopro","describe · run_episode",t("Public observation, tools and history","公开观测、工具与历史回执"),t("One decision at a time and method evidence","逐次决策及方法证据"),"EpisodePort · ToolPort · ModelPort","harness"],
      ["Model","alpha_agent","ModelPort.complete",t("Messages, optional RGB and tool schemas","消息、可选 RGB 和工具规范"),t("Text, tool calls and token usage","文本、工具调用与用量"),"api_models · codex_cli / vllm / commercial_api","models"],
      ["Tools","alpha_agent","ToolPort.resolve",t("Exposed tool name and arguments","对外工具名和参数"),t("Canonical call for a verified session","交由会话验证的标准调用"),t("Registry, capability profile and providers","注册表、能力配置和提供方"),"tools"],
      ["Policy","alpha_policy","describe · open · infer · close",t("Observation, stream IDs and control step","观测、流标识和控制步"),"ActionChunk · GraspCandidates · TargetPose",t("Optional learned provider, pinned metadata","可选学习策略提供方与固定的元数据"),"policy"],
      ["Environment","alpha_gym","describe · preflight · make",t("Task, reset parameters and bounded native action","任务、复位参数和受限原生动作"),t("Observation and native transition","新观测和原生状态转移"),t("Simulator worker or a station in observation mode","仿真 Worker 或只读工位"),"environments"]
    ];
    const draw=i=>{
      const [name,repo,api,input,output,needs,link]=entries[i];
      [...graph.children].forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));
      detail.replaceChildren(); el("h3",detail,name);
      rows(detail,[[t("Repository","仓库"),repo],[t("Interface","接口"),api],[t("Input","输入"),input],[t("Output","输出"),output],[t("Depends on","依赖"),needs]]);
      el("a",detail,t("Open guide →","阅读相关指南 →")).href=link+".html";
    };
    entries.forEach(([name],i)=>{
      const b=button(graph,name,()=>draw(i)); if(i===0||i>=4)b.className="wide";
      el("small",b,["Rigo","run_episode","complete","resolve","infer","step"][i]);
    });
    detail.setAttribute("aria-live","polite"); draw(1);
  }
  function configure() {
    tag(t("02   /   Simulation configuration","02   /   仿真配置"));
    const grid=box("cols");
    const protocol=select(grid,t("Workflow","工作流"),[["v1",t("v1 · Deployment","v1 · 部署")],["v2",t("v2 · Simulation evaluation","v2 · 仿真评测")]],"workflow");
    const h=select(grid,"Harness",["agentic_libero","cap","capx","aspire","rax"],"harness");
    const m=select(grid,t("Model profile","模型配置"),["commercial-vlm","qwen3.5-4b","text-only"],"model");
    const tools=select(grid,t("Tool profile","工具配置"),["matched-arm","learned","matched-arm + plan_motion"],"tools");
    const env=select(grid,t("Environment","环境"),["playground.franka","benchmark.libero","real.yam"],"env");
    const v2h=select(grid,t("Evaluation harness","评测方法"),["agentic_libero","capx","cap","aspire","rax","rax-online","rpent","sym-ex"],"eval-method");
    const v2env=select(grid,t("Evaluation environment","评测环境"),["playground.franka","libero-pro","robocasa"],"eval-env");
    const v2limit=select(grid,t("Scoring groups","计分组"),[["auto",t("Method default","按方法默认值")],["single","[0]"],["pair","[0, 2]"]],"eval-groups");
    const status=box("report"), result=box("code-area"), actions=box("row"); let config;
    download(actions,t("Save JSON","下载 JSON"),"agent.json",()=>config);
    button(actions,t("Reset","重置"),()=>{for (const s of grid.querySelectorAll("select"))s.selectedIndex=0; update();});
    function update() {
      const evaluation=protocol.value==="v2";
      for(const control of [h,tools,env])control.parentNode.hidden=evaluation;
      for(const control of [v2h,v2env,v2limit])control.parentNode.hidden=!evaluation;
      if(evaluation) {
        const harness=v2h.value, environment=v2env.value, native=environment==="playground.franka";
        const live=["agentic_libero","capx"].includes(harness);
        const paired=v2limit.value==="pair" || (v2limit.value==="auto" && live);
        config={contract:"rigo.harness/v2",backend:native?"native":"studio",harness,environment,
          task:native?"block_transfer":environment==="libero-pro"?"libero_object_swap:0":"CoffeeServeMug:0",
          model:m.value, tools:native?"matched-arm":"local",revision_limits:paired?[0,2]:[0],
          max_calls:64,max_controls:1000,max_wall_s:900,
          ...(native?{case_ids:["relay-10000-right_to_left-nominal"]}:{studio_url:"http://127.0.0.1:8766",seeds:[1]})};
        const missing=["aspire","rax"].includes(harness);
        const unavailable=harness==="sym-ex" || (m.value==="text-only"&&live);
        let hint=t("Use Rigo.evaluation.evaluate with your registered model profile.","通过 Rigo.evaluation.evaluate 运行。请先注册所选模型配置。");
        if(missing) hint=t("Supply a prepared result from separate debugging seeds. Set the preparation case selection separately.","需传入独立调试集的 prepared 结果。准备阶段请另选案例。");
        if(paired&&!live) hint+=" "+t("Two runs measure repeatability only.","双组只检验重复性。");
        if(unavailable) hint=harness==="sym-ex"?t("Select an approved Sym-Ex bundle directly in Studio.","请在 Studio 中直接选择已批准的 Sym-Ex 产物。"):t("Choose a multimodal tool-capable model.","请选择支持工具调用的多模态模型。");
        notice(status,hint,missing||unavailable); result.replaceChildren(); code(result,config);
        actions.firstChild.disabled=unavailable;
        return;
      }
      const franka=env.value==="playground.franka", learned=tools.value==="learned";
      const policy={profile:"learned",sets:["learned"],include:["vla_act"],providers:{vla:{kind:"hive_pi"}}};
      const motion={profile:"motion",sets:[],include:["focus_view","project_target","ee_move","gripper_set","plan_motion"]};
      const sim={env_id:env.value,env_task:franka?"block_transfer":"libero_spatial/0",
        source_root:"${alphagym_root}",runtime_python:"${alphagym_python}",source_commit:"${alphagym_source_commit}",
        env_options:franka?{control_mode:"cartesian"}:{source_root:"${libero_root}",config_root:"${libero_config_root}"}};
      const errors=[];
      config={config_version:1,backend:"alphagym",simulator:sim,harness:{kind:h.value},
        model:{profile:m.value},tools:learned?policy:tools.value==="matched-arm"?"matched-arm":motion,
        runtime:{max_calls:64,max_controls:1600,max_controls_per_call:learned?5:400,max_wall_s:900},recording:"turns"};
      if(env.value==="real.yam") {
        config={backend:"real.yam",mode:"observe"};
        errors.push(t("The station requires separate verified pins. No run configuration is available.","工位需要单独核对设备绑定。这里不生成执行配置。"));
      } else {
        if (learned && franka) errors.push(t("This HIVE adapter expects Classic LIBERO.","此 HIVE 适配器要求 Classic LIBERO。"));
        if (!learned && !franka) errors.push(t("The Franka motion tools are unqualified for this LIBERO recipe.","这里的 Franka 工具尚未通过该 LIBERO 配方验证。"));
        if (tools.value.includes("+")) errors.push(t("plan_motion requires a verified planner. Check the matrix blocker.","plan_motion 需要验证过的规划器。请检查矩阵中的阻塞原因。"));
        if (m.value==="text-only" && ["agentic_libero","capx","rax"].includes(h.value)) errors.push(t("This method needs vision or structured calls.","该方法需要视觉或结构化工具调用。"));
        if (!franka) errors.push(t("Complete simulator.hive_pi with pinned metadata and provider settings in scripts/rigo_pi05_smoke.py.","根据 scripts/rigo_pi05_smoke.py 补全 simulator.hive_pi 的元数据和提供方配置。"));
      }
      notice(status,errors.join(" ")||t("Static checks passed. Verify the model, provider and worker before running.","静态检查通过。运行前请核对模型、提供方和仿真 Worker。"),!!errors.length);
      result.replaceChildren(); code(result,config);
      actions.firstChild.disabled=!!errors.length;
    }
    grid.onchange=update; update();
  }
  function catalog() {
    tag(t("03   /   Tool registry","03   /   工具注册表"));
    const tools=window.rigoTools;
    const grid=box("cols"), all=t("All","全部");
    const group=select(grid,t("Capability","能力类别"),[["",all],...new Set(tools.map(x=>x.group))],"group");
    const env=select(grid,t("Environment example","环境示例"),[["",all],"playground.franka","benchmark.libero","mobile-household","t08-planner"],"environment");
    const search=el("input",el("label",lab,t("Find a tool","查找工具"))); search.type="search"; search.placeholder="project_target";
    const info=el("small",lab), list=box("row list"), detail=box("box");
    const examples={
      "playground.franka":["focus_view","project_target","ee_move","gripper_set"],
      "benchmark.libero":["vla_act","native_step"],
      "mobile-household":["focus_view","segment","project_target","navigate","place_at","actuate","grasp"],
      "t08-planner":["plan_task","plan_motion","grasp","place"]
    };
    const show=tool=>{
      detail.replaceChildren(); for (const b of list.children) b.setAttribute("aria-pressed",String(b.textContent===tool.name));
      el("h3",detail,tool.name); el("p",detail,t(tool.description,tool.description_zh || tool.description));
      const label = x => !x || (Array.isArray(x)&&!x.length) ? "—" : typeof x==="string" ? x : JSON.stringify(x);
      rows(detail,[[t("Capability","能力"),tool.group],[t("Provider","提供方"),label(tool.provider)],[t("Effect","影响"),tool.effect],
        [t("Units / frame","单位与坐标系"),label(tool.units)+" / "+label(tool.frame)],[t("Postconditions","后置条件"),label(tool.postconditions)],
        [t("Receipt","回执"),"status · observation_id · execution.controls · verification.verdict · claims"]]);
      el("h3",detail,t("Input schema","输入规范")); code(detail,tool.parameters);
      el("a",detail,t("Full tool reference →","完整工具参考 →")).href="reference/tools/"+encodeURIComponent(tool.name)+".html";
    };
    function refresh(){
      const filtered=tools.filter(tool=>(!group.value||tool.group===group.value)&&
        (!env.value||examples[env.value].includes(tool.name))&&
        [tool.name,tool.description,tool.description_zh].join(" ").toLowerCase().includes(search.value.trim().toLowerCase()));
      info.textContent=filtered.length+" / "+tools.length; list.replaceChildren(); detail.replaceChildren();
      for (const tool of filtered) button(list,tool.name,()=>show(tool));
      if (filtered.length) show(filtered[0]); else el("p",detail,t("No match. Broaden the environment or capability filter.","没有匹配的工具。请放宽环境或能力筛选条件。"));
    }
    grid.onchange=refresh; search.oninput=refresh; refresh();
  }
  function episode() {
    tag(t("04   /   Local teaching trace","04   /   本地教学轨迹"));
    const sample={format:"teaching-example",turns:[
      {observation:"obs-01",tool:"focus_view",args:{camera:"base_0_rgb"},status:"ok",verification:"met",calls_left:3,controls_left:20,score:null},
      {observation:"obs-02",tool:"project_target",args:{camera:"base_0_rgb",pixel:[144,100]},status:"ok",verification:"met",calls_left:2,controls_left:20,score:null},
      {observation:"obs-03",tool:"gripper_set",args:{arm:"right",width_m:0.02},status:"ok",verification:"inconclusive",calls_left:1,controls_left:15,score:null},
      {observation:"obs-04",tool:"finish",args:{},status:"completed",verification:"inconclusive",calls_left:1,controls_left:15,score:0}
    ]};
    const mode=select(lab,t("Evidence","证据类型"),[["turns",t("v1 · Teaching trace","v1 · 教学轨迹")],["experiment",t("v2 · Experiment","v2 · 实验记录")]],"evidence-format");
    let turns=sample.turns,index=0;
    const actions=box("row");
    const previous=button(actions,t("← Previous","← 上一步"),()=>draw(index-1));
    const current=el("span",actions);
    const next=button(actions,t("Next →","下一步 →"),()=>draw(index+1));
    const track=el("input",lab); track.type="range"; track.min="1"; track.setAttribute("aria-label",t("Turn","回合")); track.oninput=()=>draw(+track.value-1);
    const view=box("box"), message=box("report");
    const file=el("input",el("label",lab,t("Choose a redacted example (JSON, ≤ 256 KiB)","选择脱敏示例（JSON，最多 256 KiB）")));
    file.type="file";file.accept=".json,application/json";
    const experiment=box("experiment");
    const example={
      contract:"rigo.harness/v2",id:"teaching-example",comparison:"revision_budget",paired_count:1,
      episodes:[0,2].map(limit=>({
        id:"case-"+limit,seed:1,revision_limit:limit,revisions:limit?1:0,task_success:!!limit,
        termination_reason:"trial_terminal",experience_digest:"shared-initial",
        trials:[{id:"first",controls:6,tools:[{request_id:"t1",name:"pick",status:"failed",verification:"violated"}],
          programs:[{mode:"continue",source:"pick(target)",digest:"A"}]},
          ...(limit?[{id:"second",controls:8,tools:[{request_id:"t2",name:"pick",status:"failed",verification:"violated"},
          {request_id:"t3",name:"pick",status:"ok",verification:"met"}],
          programs:[{mode:"restart",number:1,diff:"-pick(target)\n+pick(relocalized)",digest:"B"}]}]:[])],
        recoveries:limit?[{trial_id:"second",cause:"t2",goal:"pick",requests:["t3"],status:"recovered",program_digest:"B"}]:[]
      })),
      branches:{"0":[{status:"initial",digest:"shared-initial"}],"2":[{status:"initial",digest:"shared-initial"},
        {status:"updated",episode_id:"case-2",diff:{"working-notes.md":"+ Recheck object location"}}]}
    };
    let report=example;
    function renderExperiment(){
      experiment.replaceChildren();
      const choices=box("cols",experiment);
      const choose=select(choices,"Episode",report.episodes.map((ep,i)=>[i,(i+1)+" · "+(ep.seed??"—")+" · "+(report.comparison==="repeatability"?"Repeat":"Debug@"+ep.revision_limit)]),"exp-episode");
      const trial=select(choices,"Trial",[],"exp-trial");
      const body=box("box",experiment);
      function detail(title,contents) {
        const item=el("details",body);
        el("summary",item,title); code(item,contents);
      }
      function drawTrial(){
        const ep=report.episodes[+choose.value], row=ep.trials[+trial.value];
        body.replaceChildren();
        el("h3",body,ep.id+" / "+(row?.id??"—"));
        rows(body,[[t("Task success","任务成功"),String(ep.task_success??"N/A")],[t("Stop reason","终止原因"),ep.termination_reason??"—"],
          [t("Revisions","实际改写"),ep.revisions??"N/A"],[t("Trial controls","试次控制步"),row?.controls??"—"],
          [t("Incoming experience","输入经验"),ep.experience_digest??"—"]]);
        detail(t("Program versions & diffs","程序版本与差异"),row?.programs??[]);
        detail(t("Tool evidence","工具证据"),row?.tools??[]);
        detail(t("Recovery causes & effects","恢复原因与效果"),ep.recoveries?.filter(r=>r.trial_id===row?.id)??null);
        detail(t("Private branch · updates","私有分支与更新"),report.branches?.[ep.revision_limit]?.map(v=>({episode:v.episode_id,digest:v.digest,diff:v.diff}))??[]);
        detail(t("Costs & pairing","费用与配对"),{groups:report.summary,billing:report.billing,matched:report.paired_count});
        notice(message,report===example?t("Illustrative data. Switch to trial 2 in the second episode to see the recovery.","教学数据。选择第二个 Episode 的第二个 Trial 查看恢复证据。"):t("Local file · displayed without executing programs.","本地文件 · 仅显示证据，不执行程序。"));
      }
      function pick(){
        trial.replaceChildren();
        report.episodes[+choose.value].trials.forEach((row,i)=>{el("option",trial,(i+1)+" · "+row.id).value=i;});
        drawTrial();
      }
      choose.onchange=pick; trial.onchange=drawTrial; pick();
    }
    function switchEvidence(){
      const v2=mode.value==="experiment";
      for(const item of [actions,track,view])item.hidden=v2;
      experiment.hidden=!v2;
      file.parentNode.firstChild.textContent=v2?t("Redacted report.json · up to 8 MiB","脱敏 report.json · 上限 8 MiB"):t("Teaching trace · up to 256 KiB","教学轨迹 · 上限 256 KiB");
      file.value="";
      if(v2)renderExperiment();else draw(0);
    }
    mode.onchange=switchEvidence;
    const footer=box("row");
    download(footer,t("Download sample","下载示例"),"teaching-example.json",()=>mode.value==="experiment"?example:sample);
    button(footer,t("Restore sample","恢复示例"),()=>{turns=sample.turns; report=example; switchEvidence();});
    function draw(i) {
      index=i; const step=turns[index];
      previous.disabled=i===0; next.disabled=i===turns.length-1; current.textContent=(i+1)+" / "+turns.length;
      track.max=String(turns.length); track.value=String(i+1);
      view.replaceChildren();
      el("h3",view,step.observation+"  →  "+step.tool);
      rows(view,[[t("Receipt","回执"),step.status],[t("Verification","验证"),step.verification],
        [t("Calls left","剩余调用"),step.calls_left],[t("Controls left","剩余控制步"),step.controls_left],
        [t("Native score","任务分数"),step.score===null?t("Not scored yet","尚未评分"):step.score]]);
      code(view,step.args);
      notice(message,t("Illustrative values only. A verified tool effect does not settle task success.","仅显示教学数据。工具效果通过验证后，还需独立判定任务结果。"));
    }
    file.onchange=async()=>{
      const item=file.files[0]; if(!item)return;
      try {
        if(mode.value==="experiment") {
          if(item.size>8*1024*1024) throw Error();
          const data=JSON.parse(await item.text());
          const list=items=>Array.isArray(items)&&items.every(item=>item&&typeof item==="object"&&!Array.isArray(item));
          if(data.contract!=="rigo.harness/v2" || !list(data.episodes)||!data.episodes.length||data.episodes.length>1000||
            !data.episodes.every(ep=>typeof ep.id==="string"&&Number.isInteger(ep.revision_limit)&&list(ep.trials)&&
            ep.trials.every(tr=>typeof tr.id==="string")&&list(ep.recoveries??[])&&list(data.branches?.[ep.revision_limit]??[])))throw Error();
          report=data;renderExperiment();return;
        }
        if(item.size>256*1024) throw Error();
        const json=JSON.parse(await item.text());
        const shape=Object.keys(sample.turns[0]).sort().join();
        const valid=s=>s&&Object.keys(s).sort().join()===shape&&["observation","tool","status","verification"].every(k=>typeof s[k]==="string"&&s[k].length<=160)
          &&["calls_left","controls_left"].every(k=>Number.isSafeInteger(s[k])&&s[k]>=0)
          && (s.score===null||Number.isFinite(s.score)) && s.args&&typeof s.args==="object"&&!Array.isArray(s.args)&&JSON.stringify(s.args).length<=8192;
        if(json.format!=="teaching-example"||!Array.isArray(json.turns)||!json.turns.length||json.turns.length>100||!json.turns.every(valid))throw Error();
        turns=json.turns; draw(0);
      } catch {
        notice(message,t("Cannot open this file. Compare it with the downloaded example. The previous trace is unchanged.","文件无法打开。请与下载的示例核对格式。保留上一次轨迹。"),true);
      }
    };
    switchEvidence();
  }
  function policy() {
    tag(t("05   /   LIBERO · 20 Hz","05   /   LIBERO · 20 Hz"));
    const grid=box("cols");
    const predict=slider(grid,t("Predict","预测步数"),"predict",1,24,10);
    const execute=slider(grid,t("Execute up to","执行前缀上限"),"execute",1,12,5);
    const representation=select(grid,t("Representation","动作表示"),["libero.normalized_delta7/v1","relative TCP × 2","absolute pose"],"representation");
    const risk=slider(grid,t("Example OOD risk (%)","示例分布外风险 (%)"),"risk",0,100,12);
    const readout=box("box"), status=box("report");
    function update() {
      const h=+predict.value,k=+execute.value;
      const errors=[];
      if(k>h)errors.push(t("The prefix exceeds the prediction.","前缀长于预测。"));
      if(h!==10||k>5)errors.push(t("The LIBERO wire expects 10 predicted steps and at most 5 executed.","LIBERO 协议要求预测 10 步，执行最多 5 步。"));
      if(representation.selectedIndex!==0)errors.push(t("Incompatible action contract. Select the correct executor.","动作契约不匹配。请先选择对应的执行器。"));
      if(+risk.value>=50)errors.push(t("OOD gate closed. Gather new evidence.","分布外风险超过示例阈值。请获取新证据。"));
      const active=errors.length?0:k;
      readout.replaceChildren(); el("div",readout,(active*50)+" ms","metric");
      const ticks=box("row ticks",readout); ticks.setAttribute("aria-hidden","true");
      for(let i=0;i<h;i++) el("i",ticks,"",i<active?"tick executed":"tick");
      el("small",readout,t("Prefix / predicted","可执行前缀 / 预测")+"  "+active+" / "+h+"     ·     "+t("Discard","丢弃")+" "+(h-active));
      notice(status,errors.join(" ")||t("Reobserve after the prefix. Shorten it if a budget or a stop condition intervenes.","执行前缀后重新观测。预算或停止条件触发时提前截断。"),!!errors.length);
    }
    grid.oninput=update;grid.onchange=update;update();
  }
  ({architecture,configure,tools:catalog,episode,policy})[lab.dataset.lab]();
})();
