#!/usr/bin/env bash
# Downloads the map layers the figures draw (into basemap/, git-ignored) and
# records where each came from, when, and its sha256 in basemap/PROVENANCE.tsv.
#   Natural Earth 10m (public domain): land, coastline, country borders, lakes
#   GEM Global Active Faults, harmonized (CC BY-SA 4.0; Styron & Pagani 2020)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p basemap
NE=https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson
GEM=https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/master/geojson
printf 'file\turl\tsha256\tdownloaded_utc\n' > basemap/PROVENANCE.tsv
for u in "$NE/ne_10m_land.geojson" "$NE/ne_10m_coastline.geojson" \
         "$NE/ne_10m_admin_0_boundary_lines_land.geojson" "$NE/ne_10m_lakes.geojson" \
         "$GEM/gem_active_faults_harmonized.geojson"; do
  f=basemap/$(basename "$u")
  curl -fsSL --retry 3 -o "$f.part" "$u" && mv "$f.part" "$f"
  printf '%s\t%s\t%s\t%s\n' "$(basename "$f")" "$u" "$(sha256sum "$f" | cut -d' ' -f1)" \
    "$(date -u +%FT%TZ)" >> basemap/PROVENANCE.tsv
done
command ls -la basemap
