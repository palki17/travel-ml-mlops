// Backend: uvicorn api.main:app --reload (project root se)
const API_URL = (location.hostname === "localhost" || location.protocol === "file:")
  ? "http://localhost:8000"
  : "https://travel-ml-mlops.onrender.com";

const CITIES = ["Aracaju (SE)","Brasilia (DF)","Campo Grande (MS)","Florianopolis (SC)","Natal (RN)","Recife (PE)","Rio de Janeiro (RJ)","Salvador (BH)","Sao Paulo (SP)"];
const copy = {
  flight: ["Know the fare before you book.", "Pick a route, class and agency. Our model estimates the ticket price."],
  gender: ["Predict gender from travel history.", "Enter a user's travel profile to see what the classifier returns."],
  hotel:  ["Get hotel picks for a user.", "Enter a user code to get hotels based on similar travelers."]
};
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

// cities dropdown
["from_city", "to"].forEach((id, i) => {
  $("#" + id).innerHTML = CITIES.map(c => `<option>${c}</option>`).join("");
  $("#" + id).selectedIndex = i;
});

// tabs
document.querySelectorAll(".tab").forEach(btn => btn.addEventListener("click", () => {
  const t = btn.dataset.tab;
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".pane").forEach(p => p.classList.toggle("active", p.id === t));
  $("#title").textContent = copy[t][0];
  $("#sub").textContent = copy[t][1];
}));

const endpoints = { flight: "/predict-price", gender: "/predict-gender", hotel: "/recommend-hotel" };
const fmt = n => Number(n).toLocaleString("en-IN", { maximumFractionDigits: 2 });

const render = {
  flight: (r, d) => `<div class="ticket">
      <div class="main"><small>${esc(d.flightType)} · ${esc(d.agency)}</small>
        <div class="route">${esc(d.from_city.slice(0,3).toUpperCase())}<span class="line"></span>✈<span class="line"></span>${esc(d.to.slice(0,3).toUpperCase())}</div>
        <small>${esc(d.from_city)} to ${esc(d.to)}</small></div>
      <div class="price"><small style="color:#fff">Estimated fare</small><b>${fmt(r.predicted_price)}</b></div></div>`,
  gender: r => `<div class="glass big"><small>Predicted gender</small><b>${esc(r.predicted_gender)}</b>
      <div class="bars">${Object.entries(r.probabilities || {}).map(([k, v]) =>
        `<div class="bar"><span>${esc(k)}</span><span><i style="width:${Math.round(v*100)}%"></i></span><span>${Math.round(v*100)}%</span></div>`).join("")}</div></div>
      ${r.note ? `<p class="note"><b>Note:</b> ${esc(r.note)}</p>` : ""}`,
  hotel: r => `<span class="tag">${r.method === "collaborative_filtering" ? "Personalised for this user" : "Popular picks (user not found)"}</span>` +
      r.recommended_hotels.map((h, i) => `<div class="glass hotel"><div><h3>${esc(h)}</h3><small>Pick ${i + 1}</small></div></div>`).join("")
};

document.querySelectorAll("form").forEach(form => form.addEventListener("submit", async e => {
  e.preventDefault();
  const kind = form.dataset.pane, out = $("#out-" + kind), btn = form.querySelector(".cta");
  const data = {};
  new FormData(form).forEach((v, k) => data[k] = form.elements[k].type === "number" ? Number(v) : v);

  if (kind === "flight" && data.from_city === data.to) {
    out.innerHTML = `<p class="error">From and To are the same city. Choose two different cities.</p>`;
    return;
  }
  btn.disabled = true; const label = btn.textContent; btn.textContent = "Working…";
  try {
    const res = await fetch(API_URL + endpoints[kind], {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data)
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      const detail = Array.isArray(body.detail) ? body.detail.map(x => x.loc.slice(1).join(".") + ": " + x.msg).join("; ") : "";
      throw new Error("API returned " + res.status + (detail ? " (" + detail + ")" : ""));
    }
    out.innerHTML = render[kind](await res.json(), data);
  } catch (err) {
    out.innerHTML = `<p class="error">Request failed. Make sure the API is running at ${esc(API_URL)}. ${esc(err.message)}</p>`;
  } finally { btn.disabled = false; btn.textContent = label; }
}));
