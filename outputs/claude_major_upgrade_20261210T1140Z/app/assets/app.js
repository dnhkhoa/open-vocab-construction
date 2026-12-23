"use strict";

const byId = (id) => document.getElementById(id);
const input = byId("photo");
const stage = byId("stage");
const preview = byId("preview");
const status = byId("status");
const profile = byId("profile");
const masks = byId("masks");
const analyze = byId("analyze");
const maxBytes = 12 * 1024 * 1024;
const labelsVi = {
  person: "Người", hardhat: "Mũ bảo hộ", vest: "Áo phản quang", mask: "Khẩu trang",
  gloves: "Găng tay", boots: "Giày bảo hộ", goggles: "Kính bảo hộ", safety_cone: "Cọc tiêu",
  machinery: "Máy công trình", vehicle: "Phương tiện", no_hardhat: "Thiếu mũ",
  no_vest: "Thiếu áo phản quang", no_mask: "Thiếu khẩu trang"
};
let file = null;
let originalURL = null;
let resultURL = null;
let report = null;
let busy = false;

function say(text, error = false) {
  status.textContent = text;
  status.classList.toggle("error", error);
}

function show(which) {
  const result = which === "result" && resultURL;
  preview.src = result || originalURL;
  preview.alt = result ? "Ảnh dự đoán có khung phát hiện" : "Ảnh tải lên";
  byId("original-tab").setAttribute("aria-pressed", String(!result));
  byId("result-tab").setAttribute("aria-pressed", String(Boolean(result)));
}

function clearResult() {
  if (resultURL) URL.revokeObjectURL(resultURL);
  resultURL = null;
  report = null;
  byId("output").hidden = true;
  byId("result-tab").disabled = true;
  if (originalURL) show("original");
}

function mediaType(photo) {
  if (photo.type === "image/jpeg" || photo.type === "image/png") return photo.type;
  if (!photo.type && /\.jpe?g$/i.test(photo.name)) return "image/jpeg";
  if (!photo.type && /\.png$/i.test(photo.name)) return "image/png";
  return "";
}

function choose(photo) {
  if (busy || !photo) return;
  if (!mediaType(photo)) {
    say("Hãy chọn một ảnh JPG hoặc PNG.", true);
    return;
  }
  if (!photo.size || photo.size > maxBytes) {
    say("Ảnh phải có ít nhất một byte và dung lượng tối đa 12 MB.", true);
    return;
  }
  if (originalURL) URL.revokeObjectURL(originalURL);
  file = photo;
  originalURL = URL.createObjectURL(photo);
  clearResult();
  byId("drop-copy").hidden = true;
  byId("change-file").hidden = false;
  byId("filename").textContent = photo.name;
  byId("filename").title = photo.name;
  preview.hidden = false;
  byId("original-tab").disabled = false;
  analyze.disabled = false;
  show("original");
  say("");
}

input.addEventListener("change", () => choose(input.files[0]));
for (const event of ["dragenter", "dragover"]) {
  stage.addEventListener(event, (e) => {
    e.preventDefault();
    if (!busy) stage.classList.add("drag");
  });
}
for (const event of ["dragleave", "drop"]) {
  stage.addEventListener(event, (e) => {
    e.preventDefault();
    stage.classList.remove("drag");
  });
}
stage.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length > 1) {
    say("Hãy thả một ảnh cho mỗi lượt phân tích.", true);
    return;
  }
  choose(e.dataTransfer.files[0]);
});
byId("original-tab").addEventListener("click", () => show("original"));
byId("result-tab").addEventListener("click", () => show("result"));
for (const control of [profile, masks]) {
  control.addEventListener("change", () => {
    if (report) {
      clearResult();
      say("Thiết lập đã đổi. Chọn Phân tích ảnh để chạy lại.");
    }
  });
}

function populate(prediction, t) {
  byId("detection-count").textContent = prediction.detections.length;
  byId("mask-count").textContent = prediction.masks.length;
  const reviewCount = prediction.review_candidate_ids.length;
  byId("review-count").textContent = reviewCount;
  byId("review-note").hidden = !reviewCount;
  const maskNote = byId("mask-note");
  const skipped = prediction.mask_eligible_count - prediction.masks.length;
  maskNote.hidden = !(prediction.mask_limit && skipped > 0);
  maskNote.textContent = "Đã giới hạn ở " + prediction.mask_limit + " mask điểm cao. Còn " + skipped + " box đủ điều kiện.";
  const container = byId("labels");
  container.replaceChildren();
  const groups = new Map();
  for (const row of prediction.detections) {
    groups.set(row.label, (groups.get(row.label) || 0) + 1);
  }
  for (const [label, count] of groups) {
    const item = document.createElement("span");
    item.textContent = (labelsVi[label] || label) + " · " + count;
    if (label.startsWith("no_")) item.classList.add("review");
    container.append(item);
  }
  if (groups.size === 0) {
    const empty = document.createElement("p");
    empty.textContent = "Không có box nào đạt ngưỡng hiển thị.";
    container.append(empty);
  }
  const persons = byId("persons");
  persons.replaceChildren();
  const states = prediction.person_ppe_states || null;
  persons.hidden = !states;
  if (states) {
    const vi = {has_ppe: "có", missing_candidate: "nghi thiếu, cần xác nhận", insufficient_evidence: "chưa đủ bằng chứng"};
    const head = document.createElement("p");
    head.textContent = "Trạng thái PPE theo người (" + states.length + " người):";
    persons.append(head);
    states.forEach((p, i) => {
      const item = document.createElement("span");
      const pr = (s) => s.priority === "high" ? " (ưu tiên)" : "";
      item.textContent = "Người " + (i + 1) + " · mũ: " + vi[p.hardhat.state] + pr(p.hardhat) + " · áo: " + vi[p.vest.state] + pr(p.vest);
      item.title = "mũ: " + p.hardhat.reason + " | áo: " + p.vest.reason;
      if (p.hardhat.state === "missing_candidate" || p.vest.state === "missing_candidate") item.classList.add("review");
      persons.append(item);
    });
  }
  const timings = byId("timings");
  timings.replaceChildren();
  const entries = [
    ["Đọc ảnh", t.decode_ms], ["Chuẩn bị model", t.setup_ms],
    ["Detection", t.detector_ms], ["Trạng thái theo người", t.person_state_ms || 0], ["SAM 2", t.segmenter_ms],
    ["Vẽ kết quả", t.render_ms], ["Xử lý trên server", t.server_work_ms],
    ["Từ tải lên đến nhận kết quả", t.browser_ms]
  ];
  for (const [name, ms] of entries) {
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = Math.round(ms).toLocaleString("vi-VN") + " ms";
    timings.append(dt, dd);
  }
}

function setBusy(value) {
  busy = value;
  for (const control of [analyze, input, profile, masks]) control.disabled = value;
  analyze.textContent = value ? "Đang xử lý…" : "Phân tích ảnh";
}

byId("analyze-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!file || busy) return;
  clearResult();
  setBusy(true);
  say("Ảnh đang được phân tích trên server. Lượt đầu có thể mất thêm thời gian nạp model.");
  try {
    const query = new URLSearchParams({profile: profile.value, masks: masks.checked ? "1" : "0"});
    const start = performance.now();
    const response = await fetch("/api/analyze?" + query, {
      method: "POST", headers: {"Content-Type": mediaType(file)}, body: file
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Không hoàn tất phân tích ảnh.");
    data.timing.browser_ms = performance.now() - start;
    const bytes = Uint8Array.from(atob(data.preview_jpeg_base64), (character) => character.charCodeAt(0));
    resultURL = URL.createObjectURL(new Blob([bytes], {type: "image/jpeg"}));
    report = {prediction: data.prediction, timing: data.timing};
    populate(data.prediction, data.timing);
    byId("result-tab").disabled = false;
    byId("output").hidden = false;
    show("result");
    say("Phân tích hoàn tất.");
  } catch (error) {
    clearResult();
    say(error.message || "Kết nối bị gián đoạn. Hãy thử lại.", true);
  } finally {
    setBusy(false);
  }
});

function download(url, extension) {
  const anchor = document.createElement("a");
  const base = file.name.replace(/\.[^.]+$/, "").slice(0, 140);
  anchor.href = url;
  anchor.download = base + "-ppe." + extension;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
}

byId("download-image").addEventListener("click", () => {
  if (resultURL) download(resultURL, "jpg");
});
byId("download-json").addEventListener("click", () => {
  if (!report) return;
  const blob = new Blob([JSON.stringify(report, null, 2)], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  download(url, "json");
  window.setTimeout(() => URL.revokeObjectURL(url), 2000);
});
