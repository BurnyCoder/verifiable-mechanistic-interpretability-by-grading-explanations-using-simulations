// Display a frozen progress snapshot. No tests are performed in the explorer.
async function pairedStudy() {
  const snapshot = await fetch("paired.json").then(response => response.json());
  document.getElementById("paired-status").textContent = snapshot.progress;
  const links = snapshot.overview.replace(/\[([^\]]+)\]\((https:\/\/github.com\/[^)]+)\)/g, '<a href="$2">$1</a>');
  document.getElementById("reassessment").innerHTML = md(links);
  const table = document.getElementById("comparators");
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
