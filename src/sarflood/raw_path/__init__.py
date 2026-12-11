"""The Raw path: one Sentinel-1 GRD Product -> one Scene (sigma0 dB, VV/VH, EPSG:4326, 10 m).

Numpy-only modules (radiometry, grid, orbit, window, dem tiles) run anywhere; `chain` needs the
Roihu container (xarray-sentinel, sarsen).
"""
