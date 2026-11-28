const $ = (id) => document.getElementById(id);
let current = null; // File chosen by the user or loaded from a sample
let lastSummary = "";
let lastCodes = [];
let heatmapUrl = null;
let originalUrl = null;

function setFile(file) {
  current = file;
  $("go").disabled = !file;
  $("error").textContent = "";
  if (!file) return;
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("drop-empty").hidden = true;
}

const drop = $("drop");
drop.addEventListener("click", () => $("file").click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
$("file").addEventListener("change", (e) => setFile(e.target.files[0]));
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

document.querySelectorAll(".samples button").forEach((b) =>
  b.addEventListener("click", async () => {
    const blob = await (await fetch(b.dataset.src)).blob();
    setFile(new File([blob], "sample.jpg", { type: blob.type }));
  })
);

function show(view) {
  $("upload-view").hidden = view !== "upload";
  $("result-view").hidden = view !== "result";
  window.scrollTo(0, 0);
}

function render(d) {
  const top = d.predictions[0];
  originalUrl = $("preview").src;
  heatmapUrl = d.heatmap || null;
  $("result-img").src = originalUrl;
  $("cam-row").hidden = !heatmapUrl;
  $("cam-toggle").textContent = "Show where the model looked";
  $("cam-toggle").setAttribute("aria-pressed", "false");
  $("cam-note").hidden = true;
  $("pred").textContent = d.info ? d.info.title : top.name;
  $("conf").textContent = Math.round(top.probability * 100) + "%";
  $("risk").textContent = { low: "Not flagged", elevated: "Review advised", high: "See a doctor" }[d.risk] || d.risk;
  $("risk").className = "risk " + (d.risk === "low" ? "elevated" : d.risk);  // never styled as "all clear" green
  $("explanation").textContent = d.explanation;
  $("about-title").textContent = "About " + (d.info ? d.info.title : top.name).toLowerCase().replace(/^./, (c) => c.toUpperCase());
  $("about-text").textContent = d.info ? d.info.summary : "";
  $("bars").replaceChildren(...d.predictions.slice(0, 3).map((p) => {
    const pct = (p.probability * 100).toFixed(1);
    const row = document.createElement("div");
    const head = document.createElement("div");
    head.className = "bar-row";
    const a = document.createElement("span"); a.textContent = p.name;
    const b = document.createElement("span"); b.textContent = pct + "%";
    head.append(a, b);
    const bar = document.createElement("div"); bar.className = "bar";
    const fill = document.createElement("span"); fill.style.width = pct + "%";
    bar.append(fill); row.append(head, bar);
    return row;
  }));
  lastCodes = d.predictions.slice(0, 3).map((p) => p.code);
  lastSummary = `Skin lesion screening (research prototype): closest match ${top.name} ` +
    `(${Math.round(top.probability * 100)}% confidence), flag: ${$("risk").textContent}. Not a diagnosis; not reassurance.`;
}

// Progress: the upload is measured (0-40%); the server work cannot be measured from here, so the bar
// then runs as an indeterminate stripe with the step that is running, and fills when the answer lands.
function setRun(state, pct, label) {
  const run = $("run"), track = $("run-track"), bar = $("run-bar");
  if (!run) return;
  run.hidden = state === "off";
  run.classList.toggle("is-busy", state === "busy");
  if (pct == null) track.removeAttribute("aria-valuenow");
  else { track.setAttribute("aria-valuenow", String(Math.round(pct))); bar.style.width = pct + "%"; }
  if (label) $("run-label").textContent = label;
}

function postImage(body) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/predict");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) setRun("on", (e.loaded / e.total) * 40, "Sending the photo");
    };
    xhr.upload.onload = () => {
      setRun("busy", null, "Checking the photo is in scope");
      // the scope gate is quick; the three models take nearly all the time (0.1 s on a GPU, ~7 s on 2 CPU
      // threads), and the flag rule takes microseconds, so the last label stays until the answer lands
      xhr._t1 = setTimeout(() => setRun("busy", null, "Three models looking eight ways"), 500);
      xhr._t2 = setTimeout(() => setRun("busy", null, "Three models looking eight ways. On the free server this takes about 10 seconds"), 4000);
    };
    xhr.onload = () => {
      clearTimeout(xhr._t1); clearTimeout(xhr._t2);
      const d = xhr.response || {};
      if (xhr.status >= 200 && xhr.status < 300) resolve(d);
      else reject(new Error(d.error || "Request failed"));
    };
    xhr.onerror = () => { clearTimeout(xhr._t1); clearTimeout(xhr._t2); reject(new Error("The server could not be reached. Check your connection and try again.")); };
    xhr.send(body);
  });
}

// Static site: the models run in this browser (static/browser/screen.js). The download is measured (0-70%);
// the model step is not measurable, so the bar runs as the indeterminate stripe with its stage.
function runLocal(file) {
  const mb = (n) => Math.round(n / 1e6);
  return window.LocalScreen.predict(file, (stage, frac, total) => {
    if (stage === "download") setRun("on", frac * 70, `Downloading the models, once: ${mb(frac * total)} of ${mb(total)} MB`);
    else if (stage === "scope") setRun("busy", null, "Checking the photo is in scope");
    else if (stage === "models") setRun("busy", null, frac === "gpu" ? "Three models looking eight ways, on your GPU" : "Three models looking eight ways, in your browser");
  });
}

$("go").addEventListener("click", async () => {
  if (!current) return;
  $("go").disabled = true; $("go").textContent = "Checking the photo...";
  $("error").textContent = "";
  setRun("on", 0, window.LocalScreen ? "Preparing" : "Sending the photo");
  const body = new FormData();
  body.append("image", current);
  try {
    const d = window.LocalScreen ? await runLocal(current) : await postImage(body);
    setRun("on", 100, "Done");
    render(d);
    show("result");
  } catch (err) {
    $("error").textContent = err.message;
  }
  setRun("off");
  $("go").disabled = false; $("go").textContent = "Check this photo";
});

$("back").addEventListener("click", () => show("upload"));
$("share").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(lastSummary); $("share").textContent = "Summary copied"; }
  catch { window.prompt("Copy your results summary:", lastSummary); }
  setTimeout(() => ($("share").textContent = "Copy a summary"), 1800);
});

const askForm = $("ask-form");
if (askForm) {
  askForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = $("ask-a");
    out.textContent = "Thinking...";
    try {
      const r = await fetch("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: $("ask-q").value, codes: lastCodes }),
      });
      const d = await r.json();
      out.textContent = r.ok ? d.answer : d.error || "Request failed";
    } catch { out.textContent = "Could not reach the server."; }
  });
}

$("cam-toggle").addEventListener("click", () => {
  const on = $("cam-toggle").getAttribute("aria-pressed") !== "true";
  $("result-img").src = on ? heatmapUrl : originalUrl;
  $("cam-toggle").setAttribute("aria-pressed", String(on));
  $("cam-toggle").textContent = on ? "Show original image" : "Show where the model looked";
  $("cam-note").hidden = !on;
});
