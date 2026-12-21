# First-hop example from actual grid geometry

![Actual grid and alternative paths](figures/first_hop_geometry.png)

Origin Grid 0 = raster (row 0, column 9), LatticeID 9. Distant target Grid 10 = (row 2, column 10), LatticeID 42. GridID is a compact valid-cell identifier; use the lookup, never arithmetic on GridID. Rows increase south, columns east. These are 3-km square grid cells; diagonal edges are 3*sqrt(2) km. The 16x16 raster has 142 valid and 114 unused cells, with 958 directed neighbour links.

Origin's valid immediate neighbours are Grid 1 (E), Grid 4 (SE), and Grid 3 (S). STAY remains the zero-distance physical action. N, NE and NW lie outside the raster here; W and SW point to unused cells. A distant target cannot be executed directly as an immediate move.

Two valid two-edge paths to the illustrated target are:
- Grid 0 -> Grid 4 -> Grid 10: SE then S; 7.242641 km along grid centres.
- Grid 0 -> Grid 3 -> Grid 10: S then SE; 7.242641 km along grid centres.

Both have the same edge count and physical length. Direct centre distance to the target is 6.708204 km; it is not the path distance. No path is selected. Arrows enumerate geometric alternatives, not actual trajectories, utility-optimal routes or approved new tie priority. Historical code would order paths lexicographically in active action order; carrying this rule into a new geometry needs explicit D5 confirmation. No price values are supplied for this illustration: geographic feasibility does not establish causal price support. Runtime utility evaluation must separately require target and executed first-hop price support under the approved support contract.

Source: `data/processed/spatial_3km_jan_mar_2026/grid_lookup.parquet`, `grid_raster_mapping.parquet`, `neighbour_map.parquet`, and `grid_metadata.json`; their exact hashes are in [provenance](provenance.json). No grid, path policy or teacher label was generated or changed. This is a static diagram of existing spatial metadata.
