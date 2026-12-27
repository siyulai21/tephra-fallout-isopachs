"use strict";

const byId = id => document.getElementById(id);
const repo = "https://github.com/siyulai21/tephra-fallout-isopachs";
const model = "steered-phase-shapes";
const symbols = {measurement: "●", lower_limit: "▲", upper_limit: "▼", interval: "◆"};

function bandLabel({lower_cm: lower, upper_cm: upper}) {
  if (lower === null) return upper === null ? "All thicknesses" : "<" + upper;
  return upper === null ? "≥" + lower : lower + "–<" + upper;
}

function swatch(color) {
  const chip = element("span", "", "band-swatch");
  chip.style.backgroundColor = color;
  chip.setAttribute("aria-hidden", true);
  return chip;
}

function formatVolume(km3) {
  if (!Number.isFinite(km3)) return "Unavailable";
  const digits = km3 >= 1000 ? {maximumFractionDigits: 0} : {maximumSignificantDigits: 3};
  return km3.toLocaleString(undefined, digits) + "\u00a0km³";
}

function element(tag, text, style) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (style) node.className = style;
  return node;
}

// Keep sites and contour fragments on the world copy closest to the vent.
function latLng([lon, lat], reference) {
  return [lat, lon + 360 * Math.round((reference - lon) / 360)];
}

function joinLayers(atlas, contours) {
  // Do not overlay cached isopachs on a different grid edition.
  const vents = atlas.features.filter(f => f.geometry.type === "Point");
  if (vents.length !== Object.keys(contours.grids).length ||
      vents.some(({properties: p}) => contours.grids[p.slug] !== p.median_grid_sha256)) {
    throw new Error("Atlas layers differ. Reload the page.");
  }
  return {...atlas, features: atlas.features.concat(contours.features)};
}

function decode(atlas) {
  const cases = new Map();
  for (const {geometry: g, properties: p} of atlas.features) {
    if (g.type === "Point") {
      if (p.model !== model) throw new Error("The atlas and model editions differ. Reload the page.");
      cases.set(p.slug, {...p, vent: g.coordinates, lines: []});
    }
  }
  for (const {geometry: g, properties: p} of atlas.features) {
    const event = cases.get(p.slug);
    if (g.type === "MultiLineString") {
      event.lines.push({cm: p.cm, paths: g.coordinates});
    } else if (g.type === "MultiPoint") {
      event.rows = p.sites.map(([suffix, ...fields], i) => {
        const id = (p.id_prefix ?? "") + suffix;
        const name = typeof fields[0] === "number" ? null : fields.shift();
        const [kind, value, doi = 0, number] = fields;
        const [lon, lat] = g.coordinates[i];
        const interval = Array.isArray(value);
        return {eruption_slug: p.slug, site_id: id, lat, lon, thickness_cm: interval ? "" : value,
                qualifier: atlas.qualifiers[kind], source_doi: p.dois[doi],
                lower_cm: interval ? value[0] : "", upper_cm: interval ? value[1] : "",
                site_name: name ?? (p.name_prefix + id), source_row: number ?? (i + 2)};
      });
    }
  }
  for (const event of cases.values()) {
    for (const row of event.rows) {
      const cm = Number(row.qualifier === "interval" ? row.lower_cm : row.thickness_cm);
      row.band = event.observation_bands.find(band => band.upper_cm === null || cm < band.upper_cm);
    }
  }
  return cases;
}

function download(link, columns, rows, filename) {
  const quote = value => '"' + String(value).replaceAll('"', '""') + '"';
  const csv = [columns.join(","), ...rows.map(row => columns.map(c => quote(row[c])).join(","))];
  if (link.href.startsWith("blob:")) URL.revokeObjectURL(link.href);
  link.href = URL.createObjectURL(new Blob([csv.join("\r\n") + "\r\n"], {type: "text/csv;charset=utf-8"}));
  link.download = filename;
}

function siteInfo(row) {
  const box = element("div", "");
  const value = {measurement: row.thickness_cm, lower_limit: "≥ " + row.thickness_cm,
    upper_limit: "≤ " + row.thickness_cm, interval: row.lower_cm + "–" + row.upper_cm};
  const reading = element("span", value[row.qualifier] + " cm · " + row.qualifier.replace("_", " "));
  reading.prepend(swatch(row.band.color), " ");
  box.append(element("b", row.site_name || row.site_id), document.createElement("br"), reading,
             document.createElement("br"), element("small", row.site_id + " · row " + row.source_row));
  if (row.source_doi) {
    const link = element("a", "Source DOI");
    link.href = "https://doi.org/" + row.source_doi;
    box.append(" · ", link);
  }
  return box;
}

function start(atlas) {
  const cases = decode(atlas);
  const all = [...cases.values()];
  const observations = all.flatMap(e => e.rows);
  byId("totals").textContent = all.length + " eruptions  ·  " + observations.length.toLocaleString() + " observations";
  download(byId("master"), atlas.columns, observations, "all-observations.csv");

  const map = L.map("map", {zoomControl: false, minZoom: 0, zoomSnap: 0.25, maxZoom: 18});
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
  }).addTo(map);
  L.control.zoom({position: "topright"}).addTo(map);
  L.control.scale({imperial: false}).addTo(map);
  const overlay = L.layerGroup().addTo(map);
  const stations = L.layerGroup();
  const frames = [...byId("scales").querySelectorAll("button")];
  let active;
  const position = coords => latLng(coords, active ? active.vent[0] : coords[0]);
  const go = event => { location.hash = event.slug; };

  function vent(event) {
    const size = active ? 19 : 15;
    const icon = L.divIcon({html: '<span class="vent"></span>', iconSize: [size, size],
                            className: active ? "selected" : "eruption"});
    const marker = L.marker(position(event.vent), {icon, title: event.title,
                            zIndexOffset: 1000}).addTo(overlay);
    marker.bindTooltip(element("b", event.title));
    marker.on("click", () => {
      if (active) return marker.openTooltip();
      // Co-located vents and close neighbours must all remain selectable.
      const here = map.latLngToLayerPoint(marker.getLatLng());
      const nearby = all.filter(e => map.latLngToLayerPoint(position(e.vent)).distanceTo(here) < 16);
      if (nearby.length === 1) return go(event);
      const options = element("div", "");
      for (const other of nearby) {
        const button = element("button", other.title + " · " + other.age);
        button.onclick = () => go(other);
        options.append(button, document.createElement("br"));
      }
      map.openPopup(options, marker.getLatLng());
    });
  }

  function list() {
    const normalize = s => s.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();
    const query = normalize(byId("filter").value.trim());
    const matches = all.filter(e => normalize([e.title, e.slug, e.age, e.unit].join(" ")).includes(query));
    const result = byId("list");
    result.replaceChildren();
    for (const event of matches.sort((a, b) => a.title.localeCompare(b.title))) {
      const button = element("button", "", "row");
      const name = element("span", "");
      name.append(element("b", event.title), element("small", event.age + " · " + event.sites + " sites"));
      button.append(name, element("span", "→", "arrow"));
      button.onclick = () => go(event);
      result.append(button);
    }
    if (!matches.length) result.append(element("p", "No match. Try another name, unit or year."));
  }

  function displaySites() {
    if (byId("show-sites").checked) stations.addTo(map);
    else stations.remove();
  }

  function frame(name) {
    const coords = name === "sites" ? [active.vent, ...active.rows.map(r => [r.lon, r.lat])] : active.views[name];
    map.fitBounds(coords.map(position), {padding: [22, 50], animate: false});
    frames.forEach(b => b.setAttribute("aria-pressed", b.dataset.frame === name));
  }
  for (const button of frames) button.onclick = () => frame(button.dataset.frame);
  map.on("dragstart zoomstart", () => frames.forEach(b => b.setAttribute("aria-pressed", false)));

  function showCase() {
    byId("age").textContent = active.age;
    byId("name").textContent = active.title;
    byId("unit").textContent = active.unit;
    byId("caution").hidden = !active.provisional;
    byId("geology").open = true;
    byId("review").textContent = active.review;
    byId("warning").textContent = active.caution;
    byId("warning").hidden = !active.caution;
    const bends = byId("bends").querySelector("tbody");
    bends.replaceChildren();
    for (const [label, g] of [["Map", active.bends.geometry], ["Thin", active.bends.thin_geometry]]) {
      const row = bends.insertRow();
      const heading = element("th", label + " " + g.resolved + "/" + g.levels);
      heading.scope = "row";
      row.append(heading);
      for (const n of [g.loops, g.inward, g.outward]) row.insertCell().textContent = n;
    }
    byId("volume-terminal").textContent = formatVolume(active.principal_volume_km3);
    byId("volume-direct").textContent = formatVolume(active.median_map_km3);
    byId("volume-exponential").textContent = formatVolume(active.multi_segment_exponential_km3);
    byId("volume-power").textContent = formatVolume(active.power_law_km3);
    byId("volume-weibull").textContent = formatVolume(active.weibull_km3);
    const volumeNote = byId("volume-note");
    volumeNote.textContent = active.terminal_cm
      ? "Beyond " + active.terminal_cm.toPrecision(3) + " cm, the exponential tail contributes " +
        (100 * active.tail_km3 / active.principal_volume_km3).toFixed(1) + "% of the estimate. " +
        "Support screen · " + active.contour_screen + "."
      : "Too few bracketed contours for a terminal estimate.";
    byId("count").textContent = active.sites + " observations";
    byId("gap").textContent = "The widest gap between sampled bearings spans " + active.gap_deg +
      "°. It contains " + (100 * active.gap_fraction).toFixed(1) + "% of the direct median integral.";
    const minimaOnly = Number.isFinite(active.geographic_minimum_nll);
    byId("scores").caption.textContent = minimaOnly ? "Withheld minima" : "Withheld measured beds";
    byId("scores-note").textContent = minimaOnly
      ? "Loss tests the probability of exceeding each minimum. No measured totals are available for coverage."
      : "Lower log loss is better. Coverage measures how often a bed falls within its 95% prediction interval.";
    for (const design of ["geographic", "distal"]) {
      const loss = active[design + (minimaOnly ? "_minimum_nll" : "_measured_negative_log_score")];
      const rate = active[design + "_measured_coverage95"];
      const absolute = active[design + "_measured_absolute_log_error"];
      byId(design + "-absolute").textContent = Number.isFinite(absolute) ? absolute.toFixed(3) : "—";
      byId(design + "-loss").textContent = Number.isFinite(loss) ? loss.toFixed(3) : "—";
      const cell = byId(design + "-coverage");
      cell.textContent = Number.isFinite(rate) ? (100 * rate).toFixed(1) + "%" : "—";
      cell.classList.toggle("below", Number.isFinite(rate) && rate < 0.95);
    }
    const home = repo + "/tree/main/eruptions/" + active.slug;
    byId("case").href = home;
    byId("packet").href = home + "/results/" + active.model;
    byId("observations").href = home + "/observations";
    byId("reported").href = repo + "/blob/main/data/" + active.reported;
    const phases = byId("phases");
    phases.hidden = !active.phases_file;
    if (active.phases_file) phases.href = repo + "/blob/main/data/" + active.phases_file;
    else phases.removeAttribute("href");
    download(byId("download"), atlas.columns, active.rows, active.slug + "-observations.csv");
    const bands = active.observation_bands;
    byId("thickness-bands").replaceChildren(...bands.map(band => {
      const item = element("li", bandLabel(band));
      item.prepend(swatch(band.color));
      return item;
    }));
    byId("levels").replaceChildren();
    active.lines.forEach(({cm, paths}, i) => {
      const color = bands[i + 1].color;
      const line = L.polyline(paths.map(path => path.map(position)),
        {color, weight: 2.5, smoothFactor: 0}).addTo(overlay);
      line.bindTooltip(cm + " cm", {sticky: true});
      const button = element("button", cm);
      button.style.setProperty("--stroke", color);
      button.setAttribute("aria-pressed", true);
      button.onclick = () => {
        if (overlay.hasLayer(line)) overlay.removeLayer(line);
        else overlay.addLayer(line);
        button.setAttribute("aria-pressed", overlay.hasLayer(line));
      };
      byId("levels").append(button);
    });
    const groups = new Map();
    for (const row of active.rows) {
      const key = [row.lon, row.lat].join(",");
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(row);
    }
    for (const rows of groups.values()) {
      const site = rows[0];
      const sameBand = rows.every(row => row.band === site.band);
      const mixed = !sameBand || rows.some(row => row.qualifier !== site.qualifier);
      const glyph = element("span", mixed ? "✚" : symbols[site.qualifier]);
      if (sameBand) glyph.style.color = site.band.color;
      const icon = L.divIcon({html: glyph, className: "station", iconSize: [16, 16]});
      const description = sameBand ? bandLabel(site.band) + " cm" : "multiple thickness bands";
      const marker = L.marker(position([site.lon, site.lat]), {
        icon, keyboard: false, title: site.site_id + " · " + description
      });
      marker.bindPopup(() => {
        const info = element("div", "");
        rows.forEach(row => info.append(siteInfo(row)));
        return info;
      }).addTo(stations);
    }
    displaySites();
    vent(active);
    frame("full");
    byId("name").focus({preventScroll: true});
  }

  function render() {
    const slug = location.hash.slice(1);
    active = cases.get(slug);
    document.querySelector("aside").scrollTop = 0;
    map.closePopup();
    overlay.clearLayers();
    stations.clearLayers();
    byId("overview").hidden = !!active;
    byId("detail").hidden = byId("scales").hidden = !active;
    document.title = active ? active.title + " · Tephra atlas" : "Tephra atlas · Fallout thickness and isopachs";
    if (active) return showCase();
    map.fitBounds(all.map(e => position(e.vent)), {padding: [22, 30], animate: false});
    all.forEach(vent);
    list();
  }

  byId("show-sites").onchange = displaySites;
  byId("filter").oninput = list;
  window.addEventListener("hashchange", render);
  window.addEventListener("resize", () => {
    map.invalidateSize();
    const current = frames.find(b => b.getAttribute("aria-pressed") === "true");
    if (!active) render();
    else if (current) frame(current.dataset.frame);
  });
  render();
  byId("status").hidden = true;
}

async function loadLayer(path) {
  const response = await fetch(path, {cache: "no-cache"});
  if (!response.ok) throw new Error("Catalogue request failed for " + path);
  return response.json();
}

Promise.all([loadLayer("catalogue.geojson"), loadLayer("isopachs.geojson")])
  .then(([atlas, contours]) => start(joinLayers(atlas, contours)))
  .catch(error => {
    byId("status").textContent = "Could not load the atlas. Reload the page or use the catalogue and CSV links.";
    console.error(error);
  });
