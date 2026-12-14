# Near-vent shorelines

These packs contain land, lake, lake-island, pond and Antarctic ice-front polygons from GSHHG 2.3.7 by Paul Wessel and Walter H. F. Smith. A local panel uses full-resolution geography at up to 0.3 km per displayed pixel, high resolution at up to 1.5 km per pixel and intermediate resolution above that. All tiers cover the globe. [Source and resolution descriptions](https://www.soest.hawaii.edu/wessel/gshhg/) · [Archived dataset](https://doi.org/10.5281/zenodo.7007502) · [License](LICENSE.TXT)

The build clips the original split WGS84 polygons to ten-degree tiles and stores coordinates at one microdegree. It preserves the four land–water nesting levels and uses the Antarctic ice front. The index identifies the upstream ZIP and the SHA-256 of every pack. [Build script](../../../../benchmarks/build_local_shorelines.py) · [Pack inventory](index.json)

## Regional water masks

The GSHHG comparison remains available to check changes in the land mask. These layers affect the displayed relief, outline and water fill together. Neither alters the station list or limits model integration.

* **La Palma.** [The 2026 island outline](la-palma-ign-2026.geojson.gz) is the union of the Spanish IGN municipal polygons, including islets, inside 18.10–17.65° W and 28.35–28.95° N. BDLJE CC-BY 4.0 ign.es. The [source collection](../../../../data/sources/tajogaite-2021/README.md#terrain-and-placement) provides the original responses, licence, date and procedure. The packaged copy matches the checked GeoJSON byte for byte.
* **Calbuco.** [The 2021 water grid](calbuco-2021-water.bin.gz) replaces the mask in the rectangle 73.10–72° W and 40.90–41.36° S. The [inspection and build procedure](../../../../data/audits/calbuco-2015/WATER.md) gives the native resolution, crop and point controls. Gzip wraps a row-major class 80 bitmap, northwest first and high bit first in each byte. [Zanaga et al.](https://doi.org/10.5281/zenodo.7254221), CC BY 4.0. © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium
