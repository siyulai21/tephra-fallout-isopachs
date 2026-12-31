"use strict";

// The bundled Mercator sheet is one global XYZ tile. MapLibre reprojects
// raster tiles and contour geometry onto the same globe at low zoom.
async function createGlobe(repo) {
  const ml = maplibregl;
  const map = new ml.Map({
    container: "map", center: [140, 22], zoom: 0, minZoom: -2, maxZoom: 17,
    dragRotate: false, pitchWithRotate: false, attributionControl: false,
    style: {
      version: 8, projection: {type: "globe"},
      sources: {
        world: {type: "raster", tiles: [new URL("terrain/world.webp", document.baseURI).href],
          tileSize: 512, maxzoom: 0, attribution: '<a href="' + repo +
            '/blob/main/THIRD_PARTY_NOTICES.md">NOAA · Copernicus · GSHHG</a>'}
      },
      layers: [{id: "world", type: "raster", source: "world", paint: {"raster-fade-duration": 0}}]
    }
  });
  map.scrollZoom.setWheelZoomRate(1 / 260);
  map.scrollZoom.setZoomRate(1 / 65);
  map.touchZoomRotate.disableRotation();
  map.addControl(new ml.NavigationControl({showCompass: false}));
  map.addControl(new ml.ScaleControl({unit: "metric", maxWidth: 82}));
  map.addControl(new ml.AttributionControl());
  await map.once("load");

  const base = document.getElementById("base");
  const osm = '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>';
  const service = "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer";
  const remote = {
    labels: {type: "raster", tiles: [service + "/tile/{z}/{y}/{x}"], tileSize: 256,
      attribution: '<a href="' + service + '">Esri, HERE, Garmin, GIS community</a> · ' + osm},
    street: {type: "raster", tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256, maxzoom: 19, attribution: osm},
    water: {type: "vector", url: "https://tiles.openfreemap.org/planet",
      attribution: '<a href="https://openfreemap.org/">OpenFreeMap</a> · OpenMapTiles · ' + osm},
    elevation: {type: "raster-dem", encoding: "terrarium", tileSize: 256, minzoom: 4, maxzoom: 15,
      tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
      attribution: '<a href="https://github.com/tilezen/joerd/blob/master/docs/attribution.md">Terrain Tiles · Mapzen</a>'}
  };
  const failed = new Set();
  let event;
  function toggle(id, visible, source, type, before, paint = {}) {
    if (!visible) {
      if (map.getLayer(id)) map.removeLayer(id);
      if (map.getSource(id)) map.removeSource(id);
    } else if (!map.getLayer(id)) {
      map.addSource(id, source);
      const layer = {id, source: id, type, paint};
      if (type === "fill") layer["source-layer"] = "water";
      map.addLayer(layer, before);
    }
  }
  const empty = {type: "FeatureCollection", features: []};
  map.addSource("contours", {type: "geojson", data: empty, tolerance: 0});
  map.addLayer({id: "contours", type: "line", source: "contours",
    layout: {"line-join": "round"}, paint: {"line-color": ["get", "color"], "line-width": 1.5}});
  // Mute the basemap only while viewing an eruption. Keep labels crisp.
  const muted = {"raster-saturation": -0.68, "raster-brightness-min": 0.22};
  function terrain() {
    const z = map.getZoom();
    const online = navigator.onLine;
    const street = base.value === "street" && online && !failed.has("street");
    toggle("street", street, remote.street, "raster", "contours", event ? muted : {});
    toggle("labels", base.value === "labels" && online && !failed.has("labels"),
      remote.labels, "raster", "contours");
    const above = map.getLayer("labels") ? "labels" : "contours";
    const water = online && !street && !failed.has("water");
    toggle("water", water, remote.water, "fill", above, {
      "fill-color": "#409ccd", "fill-opacity": 0.34
    });
    const before = water ? "water" : above;
    // Do not create a DEM source until the camera reaches regional scale.
    const fine = online && !street && z >= 4 && !failed.has("elevation");
    toggle("elevation", fine, remote.elevation, "hillshade", before, {
      "hillshade-exaggeration": 0.65, "hillshade-shadow-color": "#243e4d",
      "hillshade-highlight-color": "#fffbed", "hillshade-accent-color": "#63868a"
    });
    const under = fine ? "elevation" : before;
    for (const [i, tile] of (event?.terrain || []).entries()) {
      const [[s,w],[n,e]] = tile.bounds;
      toggle(tile.name, !street && z >= [3,6,9][i], {
        type: "image", url: "terrain/" + tile.name + ".webp",
        coordinates: [[w,n],[e,n],[e,s],[w,s]]
      }, "raster", under, muted);
    }
  }
  map.on("error", e => {
    const id = e.sourceId;
    if (!Object.hasOwn(remote, id)) return console.error(e.error);
    failed.add(id);
    if (id === base.value) base.value = "relief";
    requestAnimationFrame(terrain);
  });
  base.onchange = () => { failed.clear(); terrain(); };
  window.addEventListener("online", base.onchange);
  window.addEventListener("offline", terrain);
  map.on("moveend", terrain);
  terrain();
  return {map, setTerrain(next) {
    if (next === event) return;
    for (const tile of event?.terrain || []) toggle(tile.name, false);
    event = next;
    for (const id of ["world", "street"]) {
      if (!map.getLayer(id)) continue;
      for (const [property, value] of Object.entries(muted))
        map.setPaintProperty(id, property, event ? value : 0);
    }
    terrain();
  }};
}
