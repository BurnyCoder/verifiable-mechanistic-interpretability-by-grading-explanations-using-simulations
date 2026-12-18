// The published scores already include the registered failure rule. Never recompute tests in this view.
function showPaired(panel) {
  const el = id => document.getElementById(id);
  const plot = el("paired-plot"), selector = el("paired-target"), slider = el("pair-number");
  const signed = n => (n > 0 ? "+" : "") + n.toFixed(4);
  const svg = (tag,attrs,parent=plot) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    parent.append(node);
    return node;
  };
  el("paired-result").hidden = false;
  function draw() {
    const t = selector.value, r = panel[t], main = t === "T0";
    const w = Math.max(240,plot.clientWidth), h = Math.min(325,150+w*.17);
    const metric = el("paired-metric").value, kl = metric==="kl";
    const x = n => 36 + (n-1)*(w-50)/39;
    const y = score => 14+(kl ? (1-Math.log10(score))/8 : 1-score)*(h-46);
    const show = n => kl ? n.toExponential(3) : n.toFixed(4);
    const difference = p => kl ? (p.clock.kl-p.pizza.kl).toExponential(3) : signed(p.delta);
    const selected = Number(slider.value), pair = r.pairs[selected-1];
    el("paired-axis").textContent = kl ? "KL in nats · log scale" : "Hidden-state similarity (HS)";
    el("paired-role").textContent = kl ? "Descriptive comparison" : main ? "Primary test" : "Secondary test · Holm correction";
    el("paired-estimate").textContent = kl ?
      "Mean target-to-replacement KL was "+show(r.arms.clock.metrics.kl_out.mean)+" for Clock and "+
      show(r.arms.pizza.metrics.kl_out.mean)+" for Pizza, including failed builds. Lower values mean closer probabilities." :
      "Clock minus Pizza, mean HS difference " + signed(r.delta) +
      " (95% paired bootstrap CI " + r.ci.map(signed).join(" to ") + "). " +
      (main ? "One-sided" : "Holm-adjusted") + " p = " + r.adjusted_p.toFixed(5) +
      ". Registered prediction " + (r.verdict === "nonpositive" ? "contradicted by the direction of the estimate" : r.verdict) + ".";
    el("pair-gate").textContent = "Builds on the expected side of the distance-irrelevance threshold (q = 0.4) included " +
      r.arms.clock.expected_side + "/40 Clock and " + r.arms.pizza.expected_side +
      "/40 Pizza builds. The diagnostic requirement " + (r.manipulation_passed ? "passed" : "failed") +
      ". This threshold alone cannot identify a circuit.";
    plot.replaceChildren();
    plot.setAttribute("viewBox","0 0 "+w+" "+h);
    for (const n of (kl ? [1e-7,1e-5,1e-3,.1,10] : [0,.25,.5,.75,1])) {
      svg("line",{x1:30,x2:w-6,y1:y(n),y2:y(n),stroke:"var(--border)"});
      svg("text",{x:0,y:y(n)+4}).textContent = kl && n<.1 ? n.toExponential(0) : n;
    }
    for (const n of [1,10,20,30,40]) svg("text",{x:x(n),y:h-9,"text-anchor":"middle"}).textContent=n;
    for (const p of r.pairs) {
      const col = x(p.number), a = y(p.clock[metric]), b = y(p.pizza[metric]);
      const group = svg("g",{class:"pair-mark"});
      const pick = () => {
        if (Number(slider.value) !== p.number) {slider.value = p.number; draw();}
      };
      group.addEventListener("click",pick);
      const side = (w-50)/39;
      svg("rect",{x:col-side/2,width:side,y:5,height:h-30,
        fill:p.number===selected ? "var(--text-primary)" : "transparent",opacity:.14},group);
      svg("line",{x1:col,x2:col,y1:a,y2:b,stroke:"var(--text-secondary)",opacity:.75},group);
      const size = Math.min(4,side*.35);
      svg("rect",{x:col-size,y:b-size,width:size*2,height:size*2,fill:"var(--ctrl)"},group);
      svg("circle",{cx:col,cy:a,r:size*.82,fill:"var(--true)"},group);
      svg("title",{},group).textContent = "Cycle "+p.number+" · difference "+difference(p);
    }
    el("pair-label").textContent = selected;
    const score = row => show(row[metric])+(row.failed ? " (failure)" : "");
    el("pair-detail").textContent = "Clock "+score(pair.clock)+" · Pizza "+score(pair.pizza)+
      " · Clock minus Pizza "+difference(pair)+". ";
    for (const row of [pair.clock,pair.pizza]) {
      const link = document.createElement("a");
      link.href = "https://github.com/BurnyCoder/verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations/blob/main/results/paired/scores/"+row.id+".json";
      link.textContent = row.id;
      el("pair-detail").append(link," ");
    }
  }
  selector.addEventListener("change",draw);
  el("paired-metric").addEventListener("change",draw);
  slider.addEventListener("input",draw);
  window.addEventListener("resize",draw);
  draw();
}

async function pairedStudy() {
  const snapshot = await fetch("paired.json",{cache:"no-cache"}).then(response => response.json());
  document.getElementById("paired-status").textContent = snapshot.progress;
  const links = snapshot.overview.replace(/\[([^\]]+)\]\((https:\/\/github.com\/[^)]+)\)/g, '<a href="$2">$1</a>');
  document.getElementById("reassessment").innerHTML = md(links);
  const table = document.getElementById("comparators");
  if (snapshot.results) showPaired(snapshot.results);
  const header = table.createTHead().insertRow();
  for (const name of ["Target", "Formula", "Chars", "Tokens", "HS", "KL", "q"]) {
    const th = document.createElement("th");
    th.textContent = name;
    header.append(th);
  }
  const body = table.createTBody();
  for (const c of snapshot.controls) {
    const tr = body.insertRow();
    for (const key of ["target", "arm", "chars", "tokens", "hs", "kl", "q"]) {
      const td = tr.insertCell();
      td.textContent = ["hs","kl","q"].includes(key) ? fmt(c[key]) : c[key];
      if (key === "hs" || key === "q") {
        const bar = document.createElement("span");
        bar.className = "meter";
        const mark = document.createElement("span");
        mark.style.background = c.arm === "clock" ? "var(--true)" : "var(--ctrl)";
        mark.style.width = 100*c[key]+"%";
        bar.append(mark);
        td.prepend(bar);
      }
    }
  }
}
pairedStudy().catch(() => {document.getElementById("paired-status").textContent =
  "The snapshot could not be displayed. Open the source data below."});
