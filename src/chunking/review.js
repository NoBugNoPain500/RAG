const D = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const byId = new Map(D.chunks.map(c => [c.chunk_id, c]));
const depth = c => c.parent_id ? 1 + depth(byId.get(c.parent_id)) : 0;
const LEVEL = {dieu: "Điều", khoan: "Khoản", diem: "Điểm", tiet: "Tiết", section: "Mục riêng",
  intro: "Mở đầu", tail: "Phần cuối", part: "Đoạn"};

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

// Mỗi dòng gốc thuộc chunk lá chứa nó; câu dẫn và header thuộc chunk cha.
const owner = [];
for (const leaf of [false, true])
  for (const c of D.chunks) if (c.is_leaf === leaf)
    for (let n = c.source.start_line; n <= c.source.end_line; n++) owner[n] = c;

const lines = [], cards = new Map(), stripe = new Map();
D.source.forEach((text, i) => {
  const n = i + 1, c = owner[n], row = el("div", "line");
  row.append(el("i", "", n), el("span", "", text));
  if (n < D.bodyStart) row.classList.add("meta");
  if (n >= D.bodyStart && /^#{1,6}\s/.test(text)) row.classList.add("head");
  if (c) {
    if (c.is_leaf) {
      if (!stripe.has(c.chunk_id)) stripe.set(c.chunk_id, stripe.size % 2 ? "b" : "a");
      row.classList.add(stripe.get(c.chunk_id));
    }
    row.dataset.id = c.chunk_id;
    row.onclick = () => { if (!String(getSelection())) select(c.chunk_id, "source"); };
  }
  lines[n] = row;
  $("source").append(row);
});

function fold(label, text) {
  const d = el("details");
  d.append(el("summary", "", label), el("pre", "", text));
  d.onclick = e => e.stopPropagation();
  return d;
}

for (const c of D.chunks) {
  const card = el("article", "card" + (c.is_leaf ? "" : " parent")), s = c.source;
  card.style.marginLeft = depth(c) * 18 + "px";
  card.append(el("div", "id", c.chunk_id), el("div", "", c.citation),
    el("div", "info", [LEVEL[c.level], c.is_leaf ? "chunk lá" : `chunk cha, ${c.child_ids.length} con`,
      `${c.word_count} từ`, `dòng ${s.start_line}–${s.end_line}`].join(" · ")));
  const nav = el("div", "nav");
  for (const [label, id] of [["Trước", c.prev_id], ["Sau", c.next_id], ["Chunk cha", c.parent_id],
    ["Con đầu tiên", c.child_ids[0]]]) {
    const b = el("button", "", label);
    b.disabled = !id;
    b.title = id || "Không có";
    b.onclick = e => { e.stopPropagation(); select(id); };
    nav.append(b);
  }
  card.append(nav, el("pre", "", c.text));
  if (c.is_leaf) card.append(fold("Nội dung đem embedding (embed_text)", c.embed_text));
  card.append(fold("Toàn bộ JSON", JSON.stringify({...c, file_metadata: D.metadata}, null, 2)));
  card.onclick = () => { if (!String(getSelection())) select(c.chunk_id, "chunks"); };
  cards.set(c.chunk_id, card);
  $("chunks").append(card);
}

function scrollTo(pane, target) {
  pane.scrollTop += target.getBoundingClientRect().top - pane.getBoundingClientRect().top - 60;
}

function select(id, from) {
  document.querySelectorAll(".on").forEach(e => e.classList.remove("on"));
  const c = byId.get(id), card = cards.get(id);
  if (!c) return;
  if (card.hidden) { $("q").value = ""; $("show").value = "all"; filter(); }
  card.classList.add("on");
  for (let n = c.source.start_line; n <= c.source.end_line; n++) lines[n].classList.add("on");
  if (from !== "chunks") scrollTo($("chunks"), card);
  if (from !== "source") scrollTo($("source"), lines[c.source.start_line]);
  history.replaceState(null, "", "#" + id);
}

const TEST = {
  all: () => true, leaf: c => c.is_leaf, parent: c => !c.is_leaf,
  short: c => c.is_leaf && c.word_count < 20,
  long: c => c.is_leaf && c.word_count > D.maxWords * 0.8,
};
function filter() {
  const q = $("q").value.trim().toLowerCase(), test = TEST[$("show").value];
  let shown = 0;
  for (const c of D.chunks) {
    const hit = test(c) && (c.chunk_id + " " + c.citation + " " + c.text).toLowerCase().includes(q);
    cards.get(c.chunk_id).hidden = !hit;
    shown += hit;
  }
  $("count").textContent = `${shown}/${D.chunks.length} chunk`;
}
$("q").oninput = $("show").onchange = filter;

const leaves = D.chunks.filter(c => c.is_leaf).length, failed = D.checks.filter(c => !c.ok).length;
$("stats").textContent = `${D.chunks.length} chunk, gồm ${leaves} lá và ${D.chunks.length - leaves} cha`;
const summary = $("quality").querySelector("summary"), box = $("quality").querySelector("div");
summary.append(el("span", failed ? "bad" : "good", failed
  ? `${failed}/${D.checks.length} kiểm tra không đạt` : `Đạt ${D.checks.length}/${D.checks.length} kiểm tra tự động`),
  ` · ${D.warnings.length} cảnh báo`);
$("quality").open = failed > 0;
const list = el("ul");
for (const c of D.checks) {
  const li = el("li");
  li.append(el("span", c.ok ? "good" : "bad", c.ok ? "Đạt: " : "Không đạt: "), c.name);
  if (!c.ok) li.append(el("pre", "", c.problems.join("\n")));
  list.append(li);
}
for (const w of D.warnings) {
  const li = el("li"), b = el("button", "", `Dòng ${w.line}`);
  b.onclick = () => {
    const c = owner[w.line];
    if (c) select(c.chunk_id); else scrollTo($("source"), lines[w.line]);
  };
  li.append("Cảnh báo ", b, " " + w.message);
  list.append(li);
}
box.append(list);
filter();
if (location.hash) select(decodeURIComponent(location.hash.slice(1)));
