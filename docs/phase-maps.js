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
  const sparse = data.update.sparse;
  if (!sparse || sparse.kind !== event.joint.scope ||
      (data.components.Unassigned && data.components["Pooled known"]))
    throw Error("Inconsistent sparse phase accounting");
  const budget = new Map(sparse.local_budgets.map(row => [row.section, row]));
  const known = new Set(sparse.known);
  const mixed = new Set(sparse.mixed_evidence);
  const logs = new Map();
  for (const row of records) {
    const key = row.SectionID.trim();
    const direct = row.PhaseAttribution === "certain" &&
      ["single_phase", "phase_subset"].includes(row.SequenceScope) &&
      row.Phases.trim().split("+").every(name => known.has(name));
    row.sparse_use = mixed.has(row.EvidenceID.trim())
      ? (data.components.Unassigned ? "Combined lower bound on mapped phases plus excess" : "Mixed package")
      : direct && budget.has(key) ? ({
        conditional_pool: "Conditional pool of sparse phases",
        shared_excess: "Sparse bed within unassigned excess",
        local_only: "Local constraint only, no mapped contribution"
      })[sparse.kind] : "";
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
  return {...data, records, logs, keys, budget, menu: event.menu,
          columns: [...data.columns, "sparse_use"]};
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
  if (site.qualifier === "packages") {
    box.append(element("div", "Individual bed constraints · see readings below"), coordinates(site.lat, site.lon));
  } else if (site.qualifier === "bed_only") {
    box.append(element("div", "Only individual beds have upper limits. The total is unknown."),
      coordinates(site.lat, site.lon));
    if (site.budget?.carrier === "Pooled known")
      box.append(element("div", "The sparse-phase pool uses these bed limits."));
  } else {
    const text = thickness(site);
    box.append(element("div", site.origin + " · " + text + " cm"));
    if (site.inferred) box.append(element("div", "Observed whole section · " + site.observed + " cm"));
    box.append(element("div", site.inferred ? "Derived from the reported section and initial phase fit" : eventNames[site.qualifier]),
               coordinates(site.log[0].Lat, site.log[0].Lon));
  }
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
  if (site.budget) {
    const b = site.budget;
    if (b.carrier) role.append(element("div", b.carrier + " at this location · " + fmt(b.carrier_cm) + " cm"));
    if (b.deficit_cm > 1e-8) role.append(element("small", "Sparse bed shortfall · " +
      fmt(b.deficit_cm) + " cm. This local difference adds no separate volume."));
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
    const mapped = r.sparse_use && op === "Section only" ? "" : op;
    role.append(element("div", [phase, mapped, r.mapped, r.sparse_use, r.section_use].filter(Boolean).join(" · ")));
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
      if (lo === 0 && !Number.isFinite(hi)) {
        // Partial, upper-only beds still have locations and phase evidence.
        rows.push({lon: +first.Lon, lat: +first.Lat, site_name: first.Site, site_id: id,
          log, selected, budget: data.budget.get(id), qualifier: "bed_only"});
        return;
      }
      const kind = lo === hi ? "measurement" : lo === 0 ? "upper_limit"
        : Number.isFinite(hi) ? "interval" : "lower_limit";
      rows.push({lon: +first.Lon, lat: +first.Lat, site_name: first.Site, site_id: id,
        log, origin, selected, budget: data.budget.get(id),
        components: data.fitted[id] && data.component_order.map((name, i) => [name, data.fitted[id][i]]),
        fit: data.section_fit?.[id], seed: data.residual[id], qualifier: kind, thickness_cm: lo || hi, lower_cm: lo, upper_cm: hi});
    };
    if (all) {
      for (const r of log) add(...ends(r), r.Phases, [r]);
    } else if (key === "Pooled known" && !constraints) {
      const b = data.budget.get(id);
      if (!b) continue;
      add(b.lower_cm, b.upper_cm ?? Infinity, "Sparse bed constraint",
          log.filter(r => r.sparse_use === "Conditional pool of sparse phases"));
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

// The publication records which package operators and reduced section
// constraints entered the joint objective. A shared constraint is not a
// measurement of an individual component.
function constraintRows(data, key) {
  const members = data.layers[key].members;
  const pool = members.includes("Pooled known");
  const excess = members.includes("Unassigned");
  const sum = key === "Joint" || key === "Subtotal";
  const direct = new Map(phaseRows(data, key, false).map(row => [row.site_id, row]));
  const result = [];
  for (const section of phaseRows(data, "Joint", false)) {
    const {site_id: id, log, budget} = section;
    const route = log[0].section_use;
    const ceiling = route === "subtotal ceiling" || route === "named sum and overall ceiling";
    const total = route.startsWith("total ") || ceiling;
    // The conditional pool is appended after the named fit. Only finite
    // section ceilings and its own sparse constraints steer this field.
    const shared = key === "Pooled known"
      ? log[0].SectionCompleteness === "complete" && !log.some(r => r.Kind === "lower_limit")
      : total || (excess && !!data.section_fit?.[id]);
    const relevant = log.filter(r => {
      const mapped = r.mapped.split("|").some(group =>
        members.some(name => ("+" + group + "+").includes("+" + name + "+")));
      if (mapped) return true;
      if (pool && r.sparse_use === "Conditional pool of sparse phases") return true;
      if (excess && r.sparse_use === "Sparse bed within unassigned excess" &&
          budget.lower_cm > 0 && r.Kind !== "upper_limit") return true;
      if (r.sparse_use === "Combined lower bound on mapped phases plus excess" &&
          (excess || members.some(name => data.components[name].owner.split("+")
            .some(atom => r.Phases.split("+").includes(atom))))) return true;
      return shared && !(route === "total floor" && r.Kind === "upper_limit");
    });
    if (!relevant.length) continue;
    const own = direct.get(id);
    const row = !sum && own ? own : section;
    row.log = relevant;
    row.selected = row.selected.filter(r => relevant.includes(r));
    if (!own || sum) {
      // Never label a set of package limits as a bound on an entire stack.
      if (!shared && row.qualifier !== "bed_only") {
        row.qualifier = "packages";
        row.origin = "Individual bed constraints";
      } else if (shared && (route === "subtotal ceiling" || key === "Pooled known" ||
                 (key === "Unassigned" && route === "named sum and overall ceiling"))) {
        row.qualifier = "upper_limit";
        row.thickness_cm = row.upper_cm;
        row.origin = "Section ceiling";
      }
      row.shared = !sum || !shared;
    }
    result.push(row);
  }
  return result;
}

function describePhase(data, key) {
  const field = data.layers[key];
  const c = data.components[key];
  const sum = ["Joint", "Subtotal"].includes(key);
  let info;
  const sparse = data.update.sparse;
  const pool = key === "Pooled known";
  if (pool) {
    info = "The pooled beds have a common footprint. Their individual areas and volumes are unresolved.";
  } else if (key === "Joint" && sparse.kind === "conditional_pool") {
    info = "The named maps and conditional pool add at every location.";
  } else if (key === "Joint" && sparse.kind === "local_only") {
    info = "The mapped phases form a subtotal. The omitted beds still constrain local thickness.";
  } else if (sum) {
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
    info = "Direct readings constrain this package. Section totals also constrain phase amounts and reach through their sum.";
  }
  byId("row-note").textContent = sum
    ? "Markers show constraints on this sum. Open a site for the contributing beds and bounds."
    : "Grey rings mark shared constraints. Their values apply to the section or bed group.";
  const warnings = [];
  const total = data.layers.Joint.km3;
  if (field.members.includes("Pooled known"))
    warnings.push("Conditional pool. No independent thin-side bracket. Both reach and volume depend on assumed dispersal.");
  if (sparse.kind === "local_only" && key === "Joint")
    warnings.push("This subtotal excludes unmapped beds (" + sparse.known.join(", ") + ").");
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
  const messages = ["Primary joint SPS. Held-out errors compare the joint sum with the single field on the same measured sections. Individual components lack independent validation."];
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
  box.append(element("b", row.site_id + " · " + row.site_name));
  box.append(element("div", eventNames[row.qualifier] + " · " + thickness(row) + " cm"),
    element("div", row.completeness + " section"), coordinates(row.lat, row.lon));
  const evidence = row.evidence.split(" | ");
  for (const [i, n] of row.source_rows.split(" | ").entries()) {
    const id = evidence[i];
    const [phase, citation] = beds[Number(n) - 2];
    box.append(element("div", phase === "ALL" ? "Whole sequence" : "Phase " + phase));
    const link = element("a", "Source · " + id + " · row " + n);
    link.href = byId("phases").href + "#L" + n;
    link.target = "_blank";
    link.rel = "noopener";
    const doi = citation.match(/10\.\d{4,9}\/[^\s,;]+/i)?.[0].replace(/\.$/, "");
    box.append(link, " · ", doiLink(doi), document.createElement("br"), element("small", citation));
  }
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
