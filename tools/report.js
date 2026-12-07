"use strict";

const $ = id => document.getElementById(id);
const datasets = JSON.parse($("datasets").textContent);
const modeButtons = [...document.querySelectorAll("[data-mode]")];
const NS = "http://www.w3.org/2000/svg";
const accent = "#3426bd";
const bankColors = [
  "#c9eef3", "#ccd9f7", "#bbe4f2", "#d8d3f7", "#b4e3e7", "#b7cbf1", "#abb8ed", "#c9bced",
];
const threadColors = [
  "#b8d6fc", "#c0e8d8", "#f4dfae", "#f3c8cc", "#cdd2f7", "#bfe5ea", "#f2dcbd", "#d9c9ef",
];
const state = {
  mode: datasets.some(data => !data.tile) ? "mapping" : "tv",
  dataset: 0, comparison: null, color: "Bank", banks: 8, zoom: 100,
  k: 0, p: 0, selection: null, offset: null,
  windows: { source: [0, 0], target: [0, 0] },
};
const indexed = new WeakMap();
const clamp = (value, lo, hi) => Math.max(lo, Math.min(value, hi));
const positiveMod = (x, n) => ((x % n) + n) % n;
const numberKey = address => JSON.stringify(address);

function svg(tag, attributes = {}, value) {
  const element = document.createElementNS(NS, tag);
  for (const [key, data] of Object.entries(attributes)) element.setAttribute(key, data);
  if (value !== undefined) element.textContent = value;
  return element;
}

function node(tag, value) {
  const element = document.createElement(tag);
  if (value !== undefined) element.textContent = value;
  return element;
}

function label(address) {
  if (Array.isArray(address)) return "(" + address.join(", ") + ")";
  return String(address);
}

function mapping(data) {
  let lookup = indexed.get(data);
  if (lookup) return lookup;
  const sources = new Map();
  let min = Infinity, max = -Infinity;
  let pairLow = [Infinity, Infinity], pairHigh = [-Infinity, -Infinity];
  let shape = "linear";
  for (const [index, [address]] of data.cells.entries()) {
    const key = numberKey(address);
    let group = sources.get(key);
    if (!group) {
      group = { address, indices: [] };
      sources.set(key, group);
    }
    group.indices.push(index);
    if (typeof address === "number") {
      min = Math.min(min, address);
      max = Math.max(max, address);
    } else if (Array.isArray(address)) {
      if (shape !== "list") shape = "pair";
      pairLow = [Math.min(pairLow[0], address[0]), Math.min(pairLow[1], address[1])];
      pairHigh = [Math.max(pairHigh[0], address[0]), Math.max(pairHigh[1], address[1])];
    } else {
      shape = "list";
    }
  }
  if (shape === "pair" && Number.isFinite(min)) shape = "list";
  lookup = { min, max, pairLow, pairHigh, shape, sources };
  indexed.set(data, lookup);
  return lookup;
}

function sourceIndex(data, row, col) {
  if (data.rank === 1) return col;
  const [m, n, k] = data.extents;
  return row + m * (col + n * (state.k + k * state.p));
}

function coordinates(data, index) {
  const dims = data.extents.slice(0, data.rank);
  return dims.map(extent => {
    const value = index % extent;
    index = Math.floor(index / extent);
    return value;
  });
}

function gridPoint(data, index) {
  const coords = coordinates(data, index);
  return data.rank === 1 ? [0, coords[0]] : coords.slice(0, 2);
}

function sameShape(a, b) {
  return a.rank === b.rank && a.extents.every((extent, i) => extent === b.extents[i]);
}

function optionList(select, choices, selected) {
  select.replaceChildren(...choices.map(([value, text]) => new Option(text, value)));
  if (selected !== null) select.value = String(selected);
  select.disabled = !choices.length;
}

function available() {
  return datasets.flatMap((data, index) =>
    Boolean(data.tile) === (state.mode === "tv") ? [[index, data.name]] : []);
}

function resetSelection() {
  state.k = 0;
  state.p = 0;
  state.followTarget = false;
  state.selection = null;
  state.offset = null;
  state.windows = { source: [0, 0], target: [0, 0] };
}

function gridSpace(model, side) {
  const viewport = $(side + "-grid");
  const desktop = window.matchMedia("(min-width: 1041px)").matches;
  const left = model.axes ? 50 : desktop ? 44 : 4;
  const style = getComputedStyle(viewport);
  const usable = viewport.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - left - 4;
  const base = clamp(Math.floor(usable / Math.max(1, Math.min(model.size[1], 8))), 34, 104);
  const cellWidth = clamp(Math.floor(base * state.zoom / 100), 22, 200);
  return { usable, cellWidth, left, top: desktop ? 90 : model.axes ? 58 : 4 };
}

function gridWindow(model, side, { cellWidth, usable }) {
  const [rows, cols] = model.size;
  const visibleRows = Math.max(1, Math.floor(500 / cellWidth));
  const visibleCols = Math.max(1, Math.floor(usable / cellWidth));
  const anchor = state.windows[side];
  const row = Math.floor(clamp(anchor[0], 0, Math.max(0, rows - 1)) / visibleRows) * visibleRows;
  const col = Math.floor(clamp(anchor[1], 0, Math.max(0, cols - 1)) / visibleCols) * visibleCols;
  return {
    row, col, visibleRows, visibleCols,
    rows: Math.min(visibleRows, rows - row), cols: Math.min(visibleCols, cols - col),
  };
}

function pattern(side) {
  const defs = svg("defs");
  const hatch = svg("pattern", { id: "holes-" + side, patternUnits: "userSpaceOnUse", width: 8, height: 8 });
  hatch.append(svg("rect", { width: 8, height: 8, fill: "#fff" }));
  hatch.append(svg("path", { d: "M-2 2l4-4M0 8l8-8m-2 10 4-4", stroke: "#dfe5ef", "stroke-width": 1 }));
  defs.append(hatch);
  return defs;
}

function axisText(x, y, value, size, anchor = "middle") {
  return svg("text", { x, y, "text-anchor": anchor, "dominant-baseline": "middle", "font-size": size }, value);
}

function boundLine(x1, y1, x2, y2) {
  return svg("line", { x1, y1, x2, y2, stroke: "#676e87", "stroke-width": 2, "pointer-events": "none" });
}

function drawCell(row, col, x, y, width, cell, side) {
  const group = svg("g", {
    role: "gridcell", tabindex: -1, "aria-label": cell.aria,
    "aria-selected": !!cell.selected, "data-row": row, "data-col": col,
    "data-address": cell.address === undefined ? "" : label(cell.address),
  });
  const fill = cell.hole ? "url(#holes-" + side + ")" : cell.fill || "#fff";
  group.append(svg("rect", {
    x, y, width, height: width, fill, class: "cell-bg",
    stroke: "#929bb2", "stroke-width": 1,
  }));
  const text = cell.text || "";
  const size = Math.max(8, Math.min(37, Math.floor(width * .42),
    Math.floor((width - 5) / Math.max(1, text.length) * 1.45)));
  if (text) group.append(axisText(x + width / 2, y + width * (cell.secondary ? .40 : .53), text, size));
  if (cell.secondary) {
    const secondary = String(cell.secondary);
    const small = Math.max(8, Math.min(14, Math.floor(width / Math.max(2, secondary.length) * 1.4)));
    group.append(axisText(x + width / 2, y + width * .73, secondary, small));
  }
  if (cell.alias || cell.different || cell.selected) {
    group.append(svg("rect", {
      x: x + 2, y: y + 2, width: width - 4, height: width - 4, fill: "none",
      stroke: cell.selected ? accent : "#995e2e",
      "stroke-width": cell.selected ? 3 : 1.6,
      "stroke-dasharray": cell.selected || cell.different ? "none" : "4 3",
      "pointer-events": "none",
    }));
  }
  return group;
}

function paging(side, win, model) {
  const area = $(side + "-pages");
  const [rows, cols] = model.size;
  area.replaceChildren();
  function button(text, axis, value, disabled) {
    const control = node("button", text);
    control.disabled = disabled;
    control.addEventListener("click", () => {
      state.windows[side][axis] = value;
      render();
      // The controls stay keyboard accessible when a page is redrawn.
      [...area.children].find(candidate => candidate.textContent === text && !candidate.disabled)?.focus();
    });
    area.append(control);
  }
  if (rows > win.visibleRows) {
    button("Previous rows", 0, win.row - win.visibleRows, win.row === 0);
    button("Next rows", 0, win.row + win.visibleRows, win.row + win.rows === rows);
  }
  if (cols > win.visibleCols) {
    button("Previous columns", 1, win.col - win.visibleCols, win.col === 0);
    button("Next columns", 1, win.col + win.visibleCols, win.col + win.cols === cols);
  }
}

function paint(side, model) {
  const viewport = $(side + "-grid");
  const [rows, cols] = model.size;
  if (!rows || !cols) {
    viewport.replaceChildren(node("p", model.empty || "Empty coordinate domain"));
    $(side + "-pages").replaceChildren();
    return;
  }

  const geometry = gridSpace(model, side);
  const { cellWidth, left, top } = geometry;
  const win = gridWindow(model, side, geometry);
  const axes = model.axes;
  const origins = model.origins || [0, 0];
  const width = left + win.cols * cellWidth + 3;
  const height = top + win.rows * cellWidth + 3;
  const canvas = svg("svg", {
    xmlns: NS, role: "grid", "aria-labelledby": side + "-title", "aria-multiselectable": "true",
    "font-family": "monospace",
    fill: "#171a32", width, height, viewBox: [0, 0, width, height].join(" "),
  });
  canvas.append(pattern(side));
  if (axes) {
    const axisSize = clamp(Math.floor(cellWidth * .24), 13, 24);
    canvas.append(axisText(left + win.cols * cellWidth / 2, top * .24, axes[1], axisSize));
    canvas.append(axisText(10, top + win.rows * cellWidth / 2, axes[0], axisSize));
    for (let col = 0; col < win.cols; col++) {
      canvas.append(axisText(left + (col + .5) * cellWidth, top * .69, origins[1] + win.col + col, axisSize));
    }
    for (let row = 0; row < win.rows; row++) {
      canvas.append(axisText(44, top + (row + .5) * cellWidth, origins[0] + win.row + row, axisSize, "end"));
    }
  }

  const cells = new Map();
  for (let row = 0; row < win.rows; row++) {
    for (let col = 0; col < win.cols; col++) {
      const r = win.row + row, c = win.col + col;
      const cell = model.cell(r, c);
      const g = drawCell(r, c, left + col * cellWidth, top + row * cellWidth, cellWidth, cell, side);
      const key = r + "/" + c;
      cells.set(key, g);
      canvas.append(g);
    }
  }
  const groups = model.groups || [1, 1];
  for (let row = 1; row < win.rows; row++) {
    if (groups[0] > 1 && (win.row + row) % groups[0] === 0) {
      const y = top + row * cellWidth;
      canvas.append(boundLine(left, y, width - 3, y));
    }
  }
  for (let col = 1; col < win.cols; col++) {
    if (groups[1] > 1 && (win.col + col) % groups[1] === 0) {
      const x = left + col * cellWidth;
      canvas.append(boundLine(x, top, x, height - 3));
    }
  }
  const tabbable = canvas.querySelector('[aria-selected="true"]') || cells.values().next().value;
  tabbable.setAttribute("tabindex", 0);

  function activate(row, col) {
    model.select(row, col);
    render();
    focusCell(side, row, col);
  }
  canvas.addEventListener("click", event => {
    const target = event.target.closest('[role="gridcell"]');
    if (target) activate(Number(target.dataset.row), Number(target.dataset.col));
  });
  canvas.addEventListener("keydown", event => {
    const target = event.target.closest('[role="gridcell"]');
    if (!target) return;
    const row = Number(target.dataset.row), col = Number(target.dataset.col);
    const delta = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[event.key];
    if (delta) {
      event.preventDefault();
      const next = cells.get((row + delta[0]) + "/" + (col + delta[1]));
      if (next) {
        canvas.querySelector('[tabindex="0"]')?.setAttribute("tabindex", -1);
        next.setAttribute("tabindex", 0);
        next.focus();
      }
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      activate(row, col);
    }
  });

  viewport.replaceChildren(canvas);
  if (side === "source") {
    const workspace = document.querySelector(".workspace");
    const center = canvas.getBoundingClientRect().top - workspace.getBoundingClientRect().top
      + top + win.rows * cellWidth / 2;
    workspace.style.setProperty("--grid-center", center + "px");
  }
  paging(side, win, model);
}

function focusCell(side, row, col) {
  const viewport = $(side + "-grid");
  const target = viewport.querySelector('[data-row="' + row + '"][data-col="' + col + '"]');
  if (target) {
    viewport.querySelector('[tabindex="0"]')?.setAttribute("tabindex", -1);
    target.setAttribute("tabindex", 0);
    target.focus({ preventScroll: true });
  }
}

function bank(address) {
  return typeof address === "number" ? positiveMod(address, state.banks) : null;
}

function bankColor(group) {
  if (group === null) return "#fff";
  if (state.banks === 8) return bankColors[group];
  const hue = Math.round(group * 360 / state.banks);
  return "hsl(" + hue + " 66% 84%)";
}

function threadColor(thread, value) {
  const id = { Thread: thread, Value: value, Warp: Math.floor(thread / 32) }[state.color];
  return threadColors[positiveMod(id, threadColors.length)];
}

function cellColor(data, index) {
  const [address] = data.cells[index];
  if (data.tile) return threadColor(...coordinates(data, index));
  return state.color === "Bank" ? bankColor(bank(address)) : "#fff";
}

function selectLabel(data, index) {
  const coord = label(coordinates(data, index));
  const [address, value] = data.cells[index];
  return coord + " → " + label(address) + (value === undefined ? "" : ", element " + value);
}

function setSource(data, index) {
  const [address] = data.cells[index];
  const coords = coordinates(data, index);
  state.k = coords[2] || 0;
  state.p = coords[3] || 0;
  state.selection = { index, address, thread: data.tile ? coords[0] : null };
  state.windows.source = gridPoint(data, index);
  state.followTarget = true;
}

function onTile(data, address, indices) {
  const inSlice = indices.find(i => {
    const coord = coordinates(data, i);
    return (coord[2] || 0) === state.k && (coord[3] || 0) === state.p;
  });
  const index = inSlice ?? indices[0] ?? null;
  if (index !== null) setSource(data, index);
  state.selection = { index, address, thread: null };
}

function isSourceSelected(data, index) {
  if (!state.selection) return false;
  if (state.mode === "compare") return state.selection.index === index;
  if (data.tile && state.selection.thread !== null) {
    return coordinates(data, index)[0] === state.selection.thread;
  }
  return numberKey(data.cells[index][0]) === numberKey(state.selection.address);
}

function logicalGrid(data, other, anchorData = data) {
  const [m, n] = data.extents;
  const look = mapping(data);
  return {
    size: data.rank === 1 ? [m ? 1 : 0, m] : data.cells.length ? [m, n] : [0, n],
    axes: data.tile ? ["T", "V"] : ["m", "n"],
    groups: data.rank === 1 ? [1, data.groups[0]] : data.groups,
    cell(row, col) {
      const index = sourceIndex(data, row, col);
      const [address, value] = data.cells[index];
      const aliases = look.sources.get(numberKey(address)).indices.length;
      const changed = other && numberKey(address) !== numberKey(other.cells[index][0]);
      return {
        address, aria: selectLabel(data, index), text: value ?? label(address),
        secondary: value === undefined ? undefined : label(address),
        fill: cellColor(data, index), alias: aliases > 1, different: changed,
        selected: isSourceSelected(data, index),
      };
    },
    select(row, col) {
      setSource(anchorData, sourceIndex(anchorData, row, col));
    },
  };
}

function targetCell(data, address) {
  const group = mapping(data).sources.get(numberKey(address));
  const indices = group?.indices || [];
  const selected = state.selection;
  const thread = selected?.thread;
  const first = indices[0];
  const selectedOwner = data.tile && thread !== null && thread !== undefined
    ? indices.find(index => coordinates(data, index)[0] === thread)
    : undefined;
  const related = data.tile && thread !== null && thread !== undefined
    ? selectedOwner !== undefined
    : selected && numberKey(selected.address) === numberKey(address);
  const owner = selectedOwner ?? first;
  const tv = data.tile && owner !== undefined ? coordinates(data, owner) : null;
  const shown = address !== undefined;
  return {
    address, aria: shown ? label(address) + ", " + indices.length + " sources" : "Outside offset range",
    text: tv ? "T" + tv[0] : shown && !data.tile ? label(address) : "",
    secondary: tv ? "V" + tv[1] : undefined,
    hole: !indices.length, alias: indices.length > 1, selected: Boolean(related),
    fill: owner === undefined ? undefined : cellColor(data, owner),
  };
}

function selectTarget(data, address) {
  if (address === undefined) return;
  const indices = mapping(data).sources.get(numberKey(address))?.indices || [];
  onTile(data, address, indices);
  state.followTarget = false;
}

function coordinateTarget(data, low, high) {
  const size = [high[0] - low[0] + 1, high[1] - low[1] + 1];
  const point = (row, col) => [row + low[0], col + low[1]];
  if (state.followTarget && Array.isArray(state.selection?.address)) {
    const [row, col] = state.selection.address;
    state.windows.target = [row - low[0], col - low[1]];
  }
  return {
    size, axes: ["m", "n"], origins: low,
    cell: (row, col) => targetCell(data, point(row, col)),
    select: (row, col) => selectTarget(data, point(row, col)),
  };
}

function linearTarget(data, lookup) {
  const { min, max } = lookup;
  const cols = clamp(data.extents[data.rank === 1 ? 0 : 1], 1, 16);
  const pageSize = cols * 16;
  const pageStart = address => min + Math.floor((clamp(address, min, max) - min) / pageSize) * pageSize;
  if (state.followTarget && typeof state.selection?.address === "number") {
    const selected = state.selection.address;
    state.offset = pageStart(selected);
    const local = selected - state.offset;
    state.windows.target = [Math.floor(local / cols), local % cols];
  }
  const start = state.offset ?? min;
  const length = Math.min(pageSize, max - start + 1);
  const offset = (row, col) => row * cols + col < length ? start + row * cols + col : undefined;
  return {
    size: [Math.ceil(length / cols), Math.min(cols, length)],
    cell: (row, col) => targetCell(data, offset(row, col)),
    select: (row, col) => selectTarget(data, offset(row, col)),
    addressPages: max - min + 1 > pageSize ? { start, min, max, cols, pageSize, pageStart } : null,
  };
}

function targetGrid(data) {
  if (data.tile) return coordinateTarget(data, [0, 0], [data.tile[0] - 1, data.tile[1] - 1]);
  const lookup = mapping(data);
  if (!lookup.sources.size) return { size: [0, 0], empty: "No mapped offsets" };
  if (lookup.shape === "linear") return linearTarget(data, lookup);
  if (lookup.shape === "pair") return coordinateTarget(data, lookup.pairLow, lookup.pairHigh);

  const groups = Array.from(lookup.sources.values());
  const cols = Math.min(groups.length, 4);
  const address = (row, col) => groups[row * cols + col]?.address;
  if (state.followTarget && state.selection) {
    const position = groups.findIndex(group => numberKey(group.address) === numberKey(state.selection.address));
    if (position >= 0) state.windows.target = [Math.floor(position / cols), position % cols];
  }
  return {
    size: [Math.ceil(groups.length / cols), cols],
    cell: (row, col) => targetCell(data, address(row, col)),
    select: (row, col) => selectTarget(data, address(row, col)),
  };
}

function offsetPaging(model) {
  if (!model.addressPages) return;
  const { min, max, start, cols, pageSize, pageStart } = model.addressPages;
  const controls = $("target-pages");
  function jump(address, focus) {
    const value = clamp(address, min, max);
    const page = pageStart(value);
    state.offset = page;
    state.windows.target = [Math.floor((value - page) / cols), (value - page) % cols];
    render();
    $(focus)?.focus();
  }
  function button(id, text, value, disabled) {
    const control = node("button", text);
    control.id = id;
    control.disabled = disabled;
    control.addEventListener("click", () => jump(value, id));
    controls.append(control);
  }
  button("prev-offsets", "Previous offsets", start - pageSize, start <= min);
  button("next-offsets", "Next offsets", start + pageSize, start + pageSize > max);
  const input = node("input");
  input.type = "number";
  input.value = start;
  input.min = min;
  input.max = max;
  input.id = "offset-jump";
  input.setAttribute("aria-label", "Jump to offset");
  input.addEventListener("change", () => {
    if (Number.isInteger(input.valueAsNumber)) jump(input.valueAsNumber, input.id);
  });
  controls.append(input);
}

function selectedRows(data, other) {
  const { selection } = state;
  if (!selection) return [];
  const index = selection.index;
  const coords = index === null ? null : coordinates(data, index);
  if (state.mode === "compare" && other && index !== null) {
    const left = data.cells[index][0], right = other.cells[index][0];
    const difference = typeof left === "number" && typeof right === "number"
      ? right - left : numberKey(left) === numberKey(right) ? "Equal" : "Different";
    return [["Coordinate", label(coords)], [data.name, label(left)], [other.name, label(right)], ["Difference", difference]];
  }
  const lookup = mapping(data);
  const group = lookup.sources.get(numberKey(selection.address));
  if (data.tile) {
    const rows = [["Tile coordinate", label(selection.address)]];
    if (coords) rows.push(["Thread", coords[0]], ["Value", coords[1]]);
    rows.push(["Sources", group?.indices.length || 0]);
    return rows;
  }
  const rows = [["Coordinate", coords ? label(coords) : "Unmapped"]];
  rows.push([lookup.shape === "linear" ? "Offset" : "Destination", label(selection.address)]);
  if (bank(selection.address) !== null) rows.push(["Bank", bank(selection.address)]);
  rows.push(["Aliases", Math.max(0, (group?.indices.length || 0) - 1)]);
  if (index !== null && data.cells[index][1] !== undefined) rows.push(["Value", data.cells[index][1]]);
  return rows;
}

function inspector(data, other) {
  const panel = $("selection");
  panel.replaceChildren();
  const rows = selectedRows(data, other);
  if (!rows.length) {
    panel.append(node("p", "Select a cell to inspect its mapping."));
    return;
  }
  const details = node("dl");
  for (const [name, value] of rows) {
    const row = node("div");
    row.append(node("dt", name), node("dd", value));
    details.append(row);
  }
  panel.append(details);
  if (state.mode === "compare") return;
  const indices = mapping(data).sources.get(numberKey(state.selection.address))?.indices || [];
  if (indices.length < 2) return;
  const list = node("ol");
  list.className = "members";
  list.setAttribute("aria-label", "Sources of the selected destination");
  panel.append(list);
  let cursor = 0;
  function appendSources() {
    for (const index of indices.slice(cursor, cursor + 64)) {
      const row = node("li");
      const choose = node("button", label(coordinates(data, index)));
      choose.addEventListener("click", () => {
        setSource(data, index);
        render();
        focusCell("source", ...gridPoint(data, index));
      });
      row.append(choose);
      list.append(row);
    }
    cursor += 64;
    if (cursor >= indices.length) more.remove();
  }
  const more = node("button", "Show more sources");
  more.addEventListener("click", appendSources);
  panel.append(more);
  appendSources();
}

function legend(data) {
  const footer = $("legend");
  footer.replaceChildren();
  const markers = (text, swatch, className) => {
    const item = node("span");
    const chip = node("i");
    chip.className = "swatch" + (className ? " " + className : "");
    if (swatch) chip.style.backgroundColor = swatch;
    item.append(chip, document.createTextNode(text));
    footer.append(item);
  };
  const colors = data.tile ? threadColors : state.color === "Bank" && mapping(data).shape === "linear"
    ? Array.from({ length: state.banks }, (_, i) => bankColor(i)) : [];
  if (colors.length) {
    const heading = data.tile ? state.color + " mod 8" : "Bank (offset mod " + state.banks + ")";
    footer.append(node("strong", heading));
    colors.forEach((color, index) => markers(index, color));
  }
  if (state.mode === "compare") {
    markers("Different mapping", null, "alias");
  } else {
    markers("Unmapped", null, "hole");
    markers("Multiple sources", null, "alias");
  }
}

function render() {
  const data = datasets[state.dataset];
  if (!data) {
    $("export").disabled = true;
    $("profile").textContent = "This report does not contain any datasets.";
    return;
  }
  const compare = state.mode === "compare" ? datasets[state.comparison] : null;
  const split = data.layout.indexOf(":");
  const compareStride = compare ? " → " + compare.layout.slice(compare.layout.indexOf(":") + 1) : "";
  $("profile").textContent = "Shape " + data.layout.slice(0, split)
    + "    Stride " + data.layout.slice(split + 1) + compareStride;
  for (const key of ["k", "p"]) $(key).value = state[key];
  $("zoom-reset").textContent = state.zoom + "%";
  $("zoom-in").disabled = state.zoom >= 200;
  $("zoom-out").disabled = state.zoom <= 50;
  const lookup = mapping(data);
  $("bank-control").hidden = Boolean(data.tile) || state.color !== "Bank" || lookup.shape !== "linear";
  $("source-title").textContent = state.mode === "compare" ? data.name : data.tile ? "Threads and values" : "Logical coordinates";
  $("target-title").textContent = state.mode === "compare" ? compare?.name || "Comparison"
    : data.tile ? "Tile coordinates" : lookup.shape === "linear" ? "Physical offsets" : "Mapped coordinates";

  if (compare && state.followTarget) state.windows.target = [...state.windows.source];
  const destination = state.mode === "compare"
    ? compare ? logicalGrid(compare, data, data) : { size: [0, 0], empty: "No other dataset has this logical shape." }
    : targetGrid(data);
  state.followTarget = false;
  paint("source", logicalGrid(data, compare));
  paint("target", destination);
  offsetPaging(destination);
  inspector(data, compare);
  legend(data);
  $("export").disabled = !document.querySelector(".viewport > svg");
}

function selectDataset(pick) {
  state.dataset = Number(pick);
  resetSelection();
  const data = datasets[state.dataset];
  if (!data) return;
  const comparisons = datasets.flatMap((other, index) =>
    !other.tile && index !== state.dataset && sameShape(data, other) ? [[index, other.name]] : []);
  state.comparison = comparisons[0]?.[0] ?? null;
  optionList($("comparison"), comparisons, state.comparison);
  for (const [key, axis] of [["k", 2], ["p", 3]]) {
    $("slice-" + key).hidden = data.rank < axis + 1;
    $(key).max = Math.max(0, data.extents[axis] - 1);
    $(key).disabled = !data.cells.length;
  }
  if (data.cells.length) setSource(data, 0);
  render();
}

function setMode(mode) {
  state.mode = mode;
  for (const button of modeButtons) button.setAttribute("aria-pressed", button.dataset.mode === mode);
  const choices = available();
  const index = choices.find(([id]) => id === state.dataset)?.[0] ?? choices[0]?.[0];
  optionList($("dataset"), choices, index ?? null);
  const colors = mode === "tv" ? ["Thread", "Value", "Warp"] : ["Bank", "White"];
  if (!colors.includes(state.color)) state.color = colors[0];
  optionList($("color"), colors.map(color => [color, color]), state.color);
  $("compare-control").hidden = mode !== "compare";
  selectDataset(index);
}

function exportSvg() {
  const parts = ["source", "target"].flatMap(side => {
    const grid = $(side + "-grid").querySelector("svg");
    return grid ? [[grid.cloneNode(true), $(side + "-title").textContent]] : [];
  });
  if (!parts.length) return;
  const gap = 24;
  const labelHeight = 34;
  const width = parts.reduce((sum, [grid]) => sum + Number(grid.getAttribute("width")) + gap, gap);
  const height = Math.max(...parts.map(([grid]) => Number(grid.getAttribute("height")))) + 72;
  const root = svg("svg", { xmlns: NS, width, height, viewBox: [0, 0, width, height].join(" ") });
  root.append(svg("rect", { width, height, fill: "#fff" }));
  let x = gap;
  for (const [grid, title] of parts) {
    root.append(svg("text", { x, y: 28, "font-family": "sans-serif", "font-size": 17, fill: "#171a32" }, title));
    grid.setAttribute("x", x);
    grid.setAttribute("y", labelHeight);
    for (const cell of grid.querySelectorAll("[tabindex]")) cell.removeAttribute("tabindex");
    root.append(grid);
    x += Number(grid.getAttribute("width")) + gap;
  }
  const source = new XMLSerializer().serializeToString(root);
  const url = URL.createObjectURL(new Blob([source], { type: "image/svg+xml" }));
  const link = node("a");
  link.href = url;
  link.download = "cute-layout.svg";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$("dataset").addEventListener("change", event => selectDataset(event.target.value));
$("comparison").addEventListener("change", event => {
  state.comparison = Number(event.target.value);
  state.followTarget = true;
  render();
});
$("color").addEventListener("change", event => {
  state.color = event.target.value;
  render();
});
$("banks").addEventListener("change", event => {
  state.banks = Number(event.target.value);
  render();
});
for (const key of ["k", "p"]) {
  $(key).addEventListener("change", event => {
    const input = event.target;
    state[key] = clamp(Math.trunc(input.valueAsNumber) || 0, 0, Number(input.max));
    state.selection = null;
    render();
  });
}
for (const [id, delta] of [["zoom-out", -25], ["zoom-reset", 0], ["zoom-in", 25]]) {
  $(id).addEventListener("click", () => {
    state.zoom = delta ? clamp(state.zoom + delta, 50, 200) : 100;
    render();
  });
}
for (const button of modeButtons) {
  const mode = button.dataset.mode;
  button.disabled = !datasets.some(data => Boolean(data.tile) === (mode === "tv"));
  button.addEventListener("click", () => setMode(mode));
}
$("export").addEventListener("click", exportSvg);
window.addEventListener("resize", render);
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && state.selection) {
    state.selection = null;
    render();
  }
});
setMode(state.mode);
