"use strict";

// Use source beds for inspection, even when a section supplied a bound on a sum.
// A residual is a conditional difference at initialization, never a measured bed.
function phaseLabel(key, data) {
  return data.menu[key];
}

function preparePhases(data, event) {
  if (data.slug !== event.slug || data.sha256 !== event.joint.sha256 ||
      data.method !== "anchored segmented exponential") throw Error("Different phase edition");
  const records = data.readings.map(row => Object.fromEntries(data.columns.map((col, i) => [col, row[i]])));
  const logs = new Map();
  for (const row of records) {
    const key = row.SectionID.trim();
    if (!logs.has(key)) logs.set(key, []);
    logs.get(key).push(row);
  }
  if (data.components.Unassigned) {
    const complete = [...logs].filter(([, rows]) => rows[0].SectionCompleteness === "complete");
    if (data.reach?.sections !== complete.length ||
        complete.some(([id]) => !Object.hasOwn(data.section_fit || {}, id))) {
      throw Error("Missing complete-section fits");
    }
  }
  const keys = Object.keys(event.menu);
  if (keys.length !== Object.keys(data.layers).length || keys.some(k => !Object.hasOwn(data.layers, k)))
    throw Error("Different phase menu edition");
  return {...data, records, logs, keys, menu: event.menu};
}

function sourceValue(r) {
  if (r.Kind === "interval") return r.Lower_cm + "–" + r.Upper_cm;
  if (r.Kind === "measurement") return r.Thickness;
  return (r.Kind === "upper_limit" ? "≤ " : "≥ ") + r.Limit_cm;
}

function logPopup(site) {
  const box = element("div", "");
  box.append(element("b", site.site_name + " · " + site.site_id));
  const fmt = v => Number(v).toLocaleString(undefined, {maximumSignificantDigits: 5});
  const text = thickness(site);
  box.append(element("div", site.origin + " · " + text + " cm"));
  if (site.inferred) box.append(element("div", "Observed whole section · " + site.observed + " cm"));
  box.append(element("div", site.inferred ? "Derived from the reported section and initial phase fit" : eventNames[site.qualifier]),
             coordinates(site.log[0].Lat, site.log[0].Lon));
  const role = modelRole();
  if (site.fit) {
    const [named, excess] = site.fit;
    role.append(element("div", "Fitted • " + fmt(named) + " named + " + fmt(excess) +
      " unassigned = " + fmt(named + excess) + " cm"));
    const initial = site.seed ? "Initial positive difference • " +
      site.seed.map(fmt).filter((v, i, a) => !i || v !== a[0]).join("–") + " cm"
      : "This section constrained the fit without supplying a positive difference.";
    role.append(element("small", initial));
  }
  if (site.components) {
    role.append(element("div", "Modelled at this section (cm)"));
    for (const [name, value] of site.components)
      role.append(element("small", name + " " + fmt(value) + " cm"), document.createElement("br"));
  }
  for (const r of site.log) {
    const part = element("article", "");
    const lit = site.selected.includes(r);
    const phase = r.Phases === "ALL" ? "Whole sequence" : r.Phases;
    part.append(element(lit ? "strong" : "b", phase + " · " + sourceValue(r) + " cm"));
    part.append(element("div", r.PhaseAttribution + " attribution · " + r.SectionCompleteness + " section"));
    const op = {package: "Named constraint", mixture: "Alternatives", floor: "Floor on",
                cap: "Ceiling on", section: "Section only"}[r.operator];
    role.append(element("div", [phase, op, r.mapped, r.section_use].filter(Boolean).join(" · ")));
    const link = element("a", r.EvidenceID + " · row " + r.source_row);
    link.href = byId("phases").href + "#L" + r.source_row;
    link.target = "_blank";
    link.rel = "noopener";
    const source = element("small", "");
    const doi = r.Reference.match(/10\.\d{4,9}\/[^\s,;]+/i)?.[0].replace(/\.$/, "");
    source.append(link, " · ", doiLink(doi), document.createElement("br"), r.Reference);
    part.append(source);
    box.append(part);
  }
  box.append(role);
  return box;
}

function phaseRows(data, key, all, constraints = false) {
  const comp = data.components[key];
  const owner = comp ? comp.owner : key;
  const sum = key === "Subtotal" || key === "Joint";
  const rows = [];
  function ends(r) {
    if (r.Kind === "interval") return [+r.Lower_cm, +r.Upper_cm];
    if (r.Kind === "lower_limit") return [+r.Limit_cm, Infinity];
    if (r.Kind === "upper_limit") return [0, +r.Limit_cm];
    return [+r.Thickness, +r.Thickness];
  }
  const parts = label => label.split("+").sort().join("+");
  for (const [id, log] of data.logs) {
    const first = log[0];
    const add = (lo, hi, origin, selected) => {
      if (lo === 0 && !Number.isFinite(hi)) return;
      const kind = lo === hi ? "measurement" : lo === 0 ? "upper_limit"
        : Number.isFinite(hi) ? "interval" : "lower_limit";
      rows.push({lon: +first.Lon, lat: +first.Lat, site_name: first.Site, site_id: id,
        log, origin, selected,
        components: data.fitted[id] && data.component_order.map((name, i) => [name, data.fitted[id][i]]),
        fit: data.section_fit?.[id], seed: data.residual[id], qualifier: kind, thickness_cm: lo || hi, lower_cm: lo, upper_cm: hi});
    };
    if (all) {
      for (const r of log) add(...ends(r), r.Phases, [r]);
    } else if (key === "Unassigned" && !constraints) {
      // Only positive initial differences define the excess footprint.
      // The complete-section fit and CSV also include zero-difference sites.
      if (!data.residual[id]) continue;
      add(...data.residual[id], "Inferred initial excess", []);
      const row = rows.at(-1);
      row.inferred = true;
      const totals = log.map(ends);
      const lower = cleanCm(totals.reduce((sum, pair) => sum + pair[0], 0));
      const upper = cleanCm(totals.reduce((sum, pair) => sum + pair[1], 0));
      row.observed = lower === upper ? lower : !lower ? "≤" + upper :
        Number.isFinite(upper) ? lower + "–" + upper : "≥" + lower;
    } else if (sum || key === "Unassigned") {
      if (key === "Unassigned" && first.SectionCompleteness !== "complete") continue;
      const totals = log.map(ends);
      const lo = totals.reduce((v, r) => v + r[0], 0);
      const hi = first.SectionCompleteness === "partial" ? Infinity : totals.reduce((v, r) => v + r[1], 0);
      add(lo, hi, "Reported section", log);
    } else {
      for (const r of log) {
        if (r.operator === "package" && parts(r.Phases) === parts(owner)) {
          add(...ends(r), owner === key ? "Reported " + owner : "Pooled " + owner, [r]);
        }
      }
    }
  }
  return rows;
}

function describePhase(data, key, all) {
  const field = data.layers[key];
  const c = data.components[key];
  const sum = ["Joint", "Subtotal"].includes(key);
  let info;
  if (sum) {
    info = key === "Joint" && data.components.Unassigned
      ? "The named fields and conditional excess add at every location."
      : "This sum covers the named packages only. Other fallout may be missing.";
  } else if (key === "Unassigned") {
    const outcome = {
      updated: "Complete sections adjusted the initial reach.",
      stationary: "The starting shape needed no adjustment.",
      retained: "Changing the footprint did not improve the fit.",
      "lost anchor": "Changing the footprint removed a contour supported by observations."
    }[data.reach.status];
    info = "The fit used " + data.reach.sections + " complete sections. " +
      Object.keys(data.residual).length + " had more ash than the named phases initially predicted. " + outcome;
  } else if ((c && c.owner !== key) || field.members.length > 1) {
    info = "Markers show the combined bed thickness. Individual contributions are inferred.";
  } else {
    info = "Markers show directly attributed readings for this package. Section totals constrain phase amounts and reach through their sum. Choose section totals to inspect them.";
  }
  byId("row-note").textContent = all ? "Colours refer to individual beds. Select a site for the source log."
    : key === "Unassigned" ? "Squares show inferred positive excess used to build the initial footprint. Choose section totals for all complete constraints."
    : sum ? "Markers give field section totals and bounds for context. A partial stack gives a minimum. Select a site for its beds."
    : "Select a marker to inspect its section, assignment and source.";
  const warnings = [];
  const total = data.layers.Joint.km3;
  if (field.members.some(k => data.components[k].screen === "one-sided scenario"))
    warnings.push("A component lacks a resolved thin-side band. Its volume depends on the assumed missing fraction and model slope.");
  if (c && c.screen === "model-slope") warnings.push("Only one interval between contours supports the outer estimate.");
  if (field.members.some(k => data.components[k].screen === "model-slope") && !c)
    warnings.push("For at least one phase, only one interval between contours supports the outer estimate.");
  if (field.members.some(k => data.components[k].screen === "extended-perimeter"))
    warnings.push("Some outer contours rely on limited station coverage.");
  if (data.reference_km3) {
    const x = data.reference_km3, factor = data.prior_factor;
    const source = data.reference_source === "catalogue" ? "published single field" : "single field from the phase register";
    info += " The expected range for the sum is " + Number((x/factor).toPrecision(4)) + "–" +
      Number((x*factor).toPrecision(4)) + " km³ (" + source + " · " + Number(x.toPrecision(4)) + " km³).";
    if (total > factor*x || total < x/factor)
      warnings.push("The combined volume falls outside the expected range. Check extrapolation.");
  } else {
    warnings.push("No single-field reference. The sum has no volume penalty.");
  }
  const action = {geometry: "adjusted phase reach and amounts", amount: "adjusted amounts only",
                  retained: "retained the initial fields"}[data.update.status] || "retained the initial fields";
  byId("phase-info").textContent = info + " The joint section fit " + action + ".";
  if (field.enclosed < .9*field.stations) warnings.push("The outer contour encloses " +
    field.enclosed + " of " + field.stations + (key === "Unassigned" ? " initial positive records." : " supporting records."));
  if (!field.lines.length) warnings.push("No supported contour at the display levels.");
  const errors = data.scores.filter(r => r.scope === "section" && r.kind === "measured");
  const messages = ["Exploratory fit. Errors compare the joint total with the whole deposit model on matched measured sections. Individual components lack independent validation."];
  for (const d of ["block", "distal"]) {
    const s = errors.find(r => r.design === d);
    const label = d === "block" ? "Spatial blocks" : "Outer quarter";
    messages.push(label + (s?.available ? " · " + s.joint.toFixed(3) + " vs " + s.survey.toFixed(3) +
      " mean absolute log error (" + s.available + "/" + s.eligible + " scored)." : " · No matched measured sections."));
  }
  byId("joint-error").textContent = messages.join(" ");
  return warnings.join(" ");
}

function sectionPopup(row, beds) {
  const box = element("article", "");
  box.append(element("b", row.site_id + " · " + row.site_name),
    element("div", eventNames[row.qualifier] + " · " + thickness(row) + " cm"),
    element("div", row.completeness + " section"), coordinates(row.lat, row.lon));
  const evidence = row.evidence.split(" | ");
  row.source_rows.split(" | ").forEach((n, i) => {
    const [phase, citation] = beds[Number(n) - 2];
    box.append(element("div", phase === "ALL" ? "Whole sequence" : "Phase " + phase));
    const link = element("a", "Source · " + evidence[i] + " · row " + n);
    link.href = byId("phases").href + "#L" + n;
    link.target = "_blank";
    link.rel = "noopener";
    const doi = citation.match(/10\.\d{4,9}\/[^\s,;]+/i)?.[0].replace(/\.$/, "");
    box.append(link, " · ", doiLink(doi), document.createElement("br"), element("small", citation));
  });
  return box;
}

function describeSingle(data) {
  const minima = data.rows.filter(r => r.qualifier === "lower_limit").length;
  const kind = ["measured", "range", "minimum", "upper"].find(k => data.scores.some(s => s.kind === k && s.available)) || "measured";
  const labels = {minimum: "minima", measured: "measurements", range: "intervals", upper: "upper limits"};
  const score = ["Whole deposit · held-out " + labels[kind]];
  for (const design of ["block", "distal"]) {
    const row = data.scores.find(s => s.design === design && s.kind === kind);
    score.push((design === "block" ? "Spatial blocks" : "Outer quarter") + (row?.available
      ? " · " + row.single.toFixed(3) + " mean absolute log error (" + row.available + "/" + row.eligible + ")."
      : " · No matched predictions."));
  }
  byId("joint-error").textContent = score.join(" ");
  byId("single-info").textContent = "Each section combines distinct reported beds. Partial sections give minima. " +
    minima + " of " + data.rows.length + " constraints are lower bounds." +
    (data.unbounded.length ? " " + data.unbounded.length + " sections have no usable bound." : "");
  const warnings = [];
  if (data.screen === "one-sided scenario") warnings.push("There is no resolved thin-side band. The join depends on the modeled footprint.");
  if (minima === data.rows.length) warnings.push("Only lower limits are available. The volume depends on assumptions about missing thickness.");
  else if (minima && data.rows.filter(r => ["measurement", "interval"].includes(r.qualifier)).length < 8)
    warnings.push("Few sections constrain both ends of the thickness range. Recovery assumptions can strongly affect volume.");
  if (!data.lines.length) warnings.push("No supported contour at the display levels.");
  if (data.enclosed < .9 * data.stations) warnings.push("The outer contour encloses " +
    data.enclosed + " of " + data.stations + " section constraints.");
  if (data.screen === "extended-perimeter") warnings.push("Outer support relies on limited station coverage.");
  return warnings.join(" ");
}
