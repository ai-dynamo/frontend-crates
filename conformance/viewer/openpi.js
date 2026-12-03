// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
"use strict";
const report = JSON.parse(document.getElementById("report").textContent);
const labels = { unexpected: "Unexpected difference", known: "Known difference", match: "Match" };
const statusStyles = { match: "status-pass", known: "status-documented", unexpected: "status-diverge" };
const outcomes = { infer: "Accept", reset: "Reset", ignored: "Ignore",
  invalid_payload: "Invalid request payload", internal_error: "Internal inference error" };
const source = document.getElementById("source");
const counts = document.getElementById("counts");
const search = document.getElementById("search");
const family = document.getElementById("family");
const differences = document.getElementById("differences");
const range = document.getElementById("range");
const previous = document.getElementById("previous");
const next = document.getElementById("next");
const pagePicker = document.getElementById("page");
const cases = document.getElementById("cases");
const pageSize = 1000;
const params = new URLSearchParams(location.search);
const caseIds = new Set(report.cases.map(item => item.id));
const expanded = new Set(params.getAll("open").filter(id => caseIds.has(id)));
const requestedPage = Number(params.get("page"));
let page = Number.isSafeInteger(requestedPage) && requestedPage > 0 ? requestedPage : 1;
const requestedStatus = params.get("status");
let status = Object.hasOwn(labels, requestedStatus) ? requestedStatus : "";
function element(tag, content) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  return node;
}
function statusSwatch(status) {
  const swatch = element("span");
  swatch.className = "legend-swatch " + statusStyles[status];
  swatch.setAttribute("aria-hidden", "true");
  return swatch;
}
function describeResult(result) {
  return outcomes[result.verdict] ?? result.verdict;
}
function detail(label, value) {
  const node = element("section");
  node.append(element("strong", label), element("pre", typeof value === "string" ? value : JSON.stringify(value, null, 2)));
  return node;
}
function caseDetails(item) {
  const content = element("div");
  content.className = "case-details";
  const grid = element("div");
  grid.className = "details-grid";
  grid.append(detail("vLLM-Omni", item.vllm_omni), detail("Rust", item.rust));
  content.append(grid);
  if (item.note) content.append(detail("Input description", item.note));
  content.append(detail(item.frame === null ? "MessagePack frame recipe" : "MessagePack frame (hex)", item.frame ?? item.frame_spec));
  if (item.reason) content.append(detail("Reason", item.reason));
  if (item.live !== null) content.append(detail("Live server result", item.live));
  return content;
}
function caseRows(item) {
  const row = element("tr");
  const name = element("th");
  name.scope = "row";
  const disclosure = element("button", item.id);
  disclosure.type = "button";
  disclosure.className = "case-toggle";
  const detailsRow = element("tr");
  detailsRow.id = "case-" + item.id;
  detailsRow.hidden = true;
  disclosure.setAttribute("aria-controls", detailsRow.id);
  const details = element("td");
  details.colSpan = 4;
  detailsRow.append(details);
  function setExpanded(open) {
    if (open && !details.firstChild) details.append(caseDetails(item));
    detailsRow.hidden = !open;
    disclosure.setAttribute("aria-expanded", String(open));
  }
  setExpanded(expanded.has(item.id));
  disclosure.addEventListener("click", () => {
    if (expanded.has(item.id)) expanded.delete(item.id);
    else expanded.add(item.id);
    setExpanded(expanded.has(item.id));
    persist();
  });
  name.append(disclosure);
  const comparison = element("td");
  const label = element("span", labels[item.status]);
  label.className = "openpi-status";
  label.prepend(statusSwatch(item.status));
  comparison.append(label);
  comparison.dataset.status = item.status;
  row.append(name, comparison, element("td", describeResult(item.vllm_omni)), element("td", describeResult(item.rust)));
  return [row, detailsRow];
}
function persist() {
  const url = new URL(location.href);
  for (const [name, value] of [
    ["search", search.value.trim()],
    ["family", family.value],
    ["status", status],
    ["differences", differences.checked ? "1" : ""],
    ["page", page > 1 ? String(page) : ""],
  ]) {
    if (value) url.searchParams.set(name, value);
    else url.searchParams.delete(name);
  }
  url.searchParams.delete("open");
  for (const id of [...expanded].sort()) url.searchParams.append("open", id);
  if (url.href !== location.href) history.replaceState(null, "", url);
}
function render() {
  const needle = search.value.trim().toLowerCase();
  const visible = report.cases.filter(item =>
    (!status || item.status === status) &&
    (!differences.checked || item.status !== "match") &&
    (!family.value || item.id.split("/")[0] === family.value) &&
    (!needle || (item.id + " " + (item.note ?? "")).toLowerCase().includes(needle)));
  const pageCount = Math.max(1, Math.ceil(visible.length / pageSize));
  page = Math.min(page, pageCount);
  const start = (page - 1) * pageSize;
  const end = Math.min(start + pageSize, visible.length);
  cases.replaceChildren(...visible.slice(start, end).flatMap(caseRows));
  range.textContent = visible.length ? `${(start + 1).toLocaleString()}–${end.toLocaleString()} of ${visible.length.toLocaleString()} cases` : "No matching cases";
  previous.disabled = page === 1;
  next.disabled = page === pageCount;
  if (pagePicker.options.length !== pageCount) {
    const options = Array.from({ length: pageCount }, (_, index) => {
      const number = index + 1;
      const option = element("option", `${number} of ${pageCount}`);
      option.value = number;
      return option;
    });
    pagePicker.replaceChildren(...options);
  }
  pagePicker.value = page;
  pagePicker.disabled = pageCount === 1;
  for (const button of counts.children) {
    button.setAttribute("aria-pressed", String(button.dataset.filter === status));
  }
  persist();
}
function resetPage() { page = 1; render(); }
document.getElementById("failure").hidden = report.passed;
const { producer } = report.header;
source.textContent = `vLLM-Omni ${producer.version} · ${report.cases.length.toLocaleString()} request cases · Rust checkout ${report.revision}`;
for (const key of ["", "match", "known", "unexpected"]) {
  const count = key ? report.cases.filter(item => item.status === key).length : report.cases.length;
  const button = element("button", `${{ "": "All cases", match: "Matches", known: "Known differences", unexpected: "Unexpected differences" }[key]} ${count.toLocaleString()}`);
  if (key) button.prepend(statusSwatch(key));
  button.type = "button";
  button.dataset.filter = key;
  button.addEventListener("click", () => {
    status = key;
    differences.checked = false;
    resetPage();
  });
  counts.append(button);
}
for (const name of [...new Set(report.cases.map(item => item.id.split("/")[0]))].sort()) {
  const option = element("option", name);
  option.value = name;
  family.append(option);
}
const priority = ["unexpected", "known", "match"];
report.cases.sort((a, b) => priority.indexOf(a.status) - priority.indexOf(b.status) || a.id.localeCompare(b.id));
search.value = params.get("search") ?? "";
family.value = params.get("family") ?? "";
if (family.selectedIndex === -1) family.value = "";
differences.checked = params.get("differences") === "1";
if (differences.checked) status = "";
search.addEventListener("input", resetPage);
family.addEventListener("change", resetPage);
differences.addEventListener("change", () => { status = ""; resetPage(); });
previous.addEventListener("click", () => { page--; render(); });
next.addEventListener("click", () => { page++; render(); });
pagePicker.addEventListener("change", () => { page = Number(pagePicker.value); render(); });
document.getElementById("reset").addEventListener("click", () => {
  status = "";
  search.value = "";
  family.value = "";
  differences.checked = false;
  expanded.clear();
  resetPage();
});
render();
