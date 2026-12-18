# Ledger

The last full ledger, run m1 (2026-11-23), as `.venv/bin/python bench/summarize.py m1` prints it: dasrust's median and its ratio to dascore's in the same run. Raw runs are not tracked; `bench/run.py LABEL` writes them to `bench/results/`.

The separate-index change preserves real-file benchmarks by building each library's index before timing. `chunk50k`, `upd30k`, `walk200k`, and scaling's synthetic/varied modes are unavailable until the scale pass gives their synthetic fixtures independent indexes. Those modes report an explicit error; the historical measurements below remain unchanged.

| row | dascore | m1 | earlier engine |
|---|---|---|---|
| get_example_patch | 2.63 ms | 2.72 ms (1.03x, 16t) |  |
| get_coord(data=1e6 float64 grid) | 8.75 ms | 4.97 ms (0.57x, 16t) |  |
| get_coord(data=1e6 labels) | 50 ms | 7.83 ms (0.16x, 16t) |  |
| get_coord(data=1e6 float32 labels) | 32.4 ms | 16.7 ms (0.52x, 16t) |  |
| select on a 1e6 grid | 60.1 us | 6.1 us (0.10x, 16t) |  |
| select on 1e6 unordered floats | 6.08 ms | 4.19 ms (0.69x, 16t) |  |
| get_coord(snap=True) on 1e6 jittered labels | 76 ms | 43.1 ms (0.57x, 16t) |  |
| align_to of two 1e7 exact grids | 11.7 s | 4.26 us (0.00x, 16t) |  |
| 1e6 grid values | 9.85 ms | 1.06 ms (0.11x, 16t) |  |
| CoordManager.update(time=...) on the example coords | 323 us | 67.4 us (0.21x, 16t) |  |
| CoordManager.to_summary_dict() on the example coords | 44.7 us | 34.7 us (0.78x, 16t) |  |
| 1000 coord_map['time'] accesses | 55 us | 74.7 us (1.36x, 16t) |  |
| 1000 get_array('time') calls | 4.17 ms | 393 us (0.09x, 16t) |  |
| Patch(data, coords={3 arrays}, dims) | 435 us | 136 us (0.31x, 16t) |  |
| Patch(data, coords=manager) | 28.6 us | 28.8 us (1.00x, 16t) |  |
| select(time=...) on the example patch | 361 us | 205 us (0.57x, 16t) |  |
| transpose() on the example patch | 120 us | 115 us (0.95x, 16t) |  |
| pass_filter on the example patch | 8.61 ms | 8.64 ms (1.00x, 16t) |  |
| decimate on the example patch | 10.6 ms | 10.3 ms (0.97x, 16t) |  |
| resample on the example patch | 5.09 ms | 4.68 ms (0.92x, 16t) |  |
| interpolate on the example patch | 2.23 ms | 3.98 ms (1.79x, 16t) |  |
| detrend on the example patch | 7.98 ms | 8.22 ms (1.03x, 16t) |  |
| demean on the example patch | 1.17 ms | 1.14 ms (0.97x, 16t) |  |
| taper on the example patch | 805 us | 545 us (0.68x, 16t) |  |
| normalize on the example patch | 2.54 ms | 3.05 ms (1.20x, 16t) |  |
| standardize on the example patch | 4.86 ms | 4.02 ms (0.83x, 16t) |  |
| dft on the example patch | 4.89 ms | 4.75 ms (0.97x, 16t) |  |
| idft on the example patch | 9.25 ms | 11 ms (1.18x, 16t) |  |
| hilbert on the example patch | 7.13 ms | 7.2 ms (1.01x, 16t) |  |
| envelope on the example patch | 7.93 ms | 7.99 ms (1.01x, 16t) |  |
| differentiate on the example patch | 2.02 ms | 2.37 ms (1.18x, 16t) |  |
| integrate on the example patch | 3.79 ms | 3.92 ms (1.03x, 16t) |  |
| mean on the example patch | 1.16 ms | 856 us (0.74x, 16t) |  |
| sum on the example patch | 940 us | 668 us (0.71x, 16t) |  |
| max on the example patch | 599 us | 316 us (0.53x, 16t) |  |
| min on the example patch | 607 us | 324 us (0.53x, 16t) |  |
| std on the example patch | 2.02 ms | 1.8 ms (0.89x, 16t) |  |
| rolling on the example patch | 10.5 ms | 9.98 ms (0.95x, 16t) |  |
| roll on the example patch | 348 us | 351 us (1.01x, 16t) |  |
| pad on the example patch | 570 us | 447 us (0.78x, 16t) |  |
| fillna on the example patch | 152 us | 156 us (1.03x, 16t) |  |
| dropna on the example patch | 163 us | 167 us (1.03x, 16t) |  |
| where on the example patch | 1 ms | 1.02 ms (1.01x, 16t) |  |
| dft then idft on the example patch | 9.39 ms | 11.1 ms (1.18x, 16t) |  |
| dft then idft with six coordinates | 15 ms | 11.9 ms (0.79x, 16t) |  |
| lazy fill of 1 memory members | 5.08 ms | 4.72 ms (0.93x, 16t) |  |
| lazy fill of 10 memory members | 5.13 ms | 4.43 ms (0.86x, 16t) |  |
| lazy fill of 100 memory members | 5.15 ms | 4.71 ms (0.91x, 16t) |  |
| lazy fill of 1 file members | 12.9 ms | 9.07 ms (0.70x, 16t) |  |
| lazy fill of 10 file members | 13.7 ms | 5.8 ms (0.42x, 16t) |  |
| lazy fill of 100 file members | 48 ms | 18.9 ms (0.39x, 16t) |  |
| lazy .data then 100 selects of one file | 258 ms | 9.08 ms (0.04x, 16t) |  |
| lazy patch select(time=...), dascore's read patch | 426 us | 265 us (0.62x, 16t) |  |
| lazy patch select(time=...), dascore's lazy patch | 434 us | 260 us (0.60x, 16t) |  |
| lazy patch transpose(), dascore's read patch | 148 us | 139 us (0.94x, 16t) |  |
| lazy patch .data then 100 selects, dascore's lazy patch loaded | 35.4 ms | 20.5 ms (0.58x, 16t) |  |
| lazy patch pass_filter read, dascore's lazy patch loaded | 12.3 ms | 10.8 ms (0.88x, 16t) |  |
| q20k open and get_contents | 591 ms | 89.1 ms (0.15x, 16t) | 40.9 ms |
| q20k select station+hour | 30.2 ms | 2.61 ms (0.09x, 16t) | 7.75 ms |
| q20k spool[i] | 3.18 ms | 344 us (0.11x, 16t) |  |
| q20k union | 193 ms | 4.7 ms (0.02x, 16t) | 80 ms |
| chunk50k chunk all 10 min | 925 ms | 187 ms (0.20x, 16t) | 397 ms |
| chunk50k chunk time=None | 372 ms | 145 ms (0.39x, 16t) | 270 ms |
| chunk50k get_gaps | 154 ms | 61.4 ms (0.40x, 16t) | 75 ms |
| chunk50k get_coverage | 158 ms | 60.5 ms (0.38x, 16t) | 81 ms |
| memory 5k spool and get_contents | 557 ms | 46.9 ms (0.08x, 16t) | 132 ms |
| memory 5k select | 27.2 ms | 1.15 ms (0.04x, 16t) | 9 ms |
| memory 5k chunk | 152 ms | 16.3 ms (0.11x, 16t) | 85 ms |
| update at 30k, no change | 764 ms | 31.7 ms (0.04x, 16t) | 22.9 ms |
| update at 30k, a small change | 1.01 s | 193 ms (0.19x, 16t) | 293 ms |
| update at 30k, a folder renamed | 2.61 s | 133 ms (0.05x, 16t) | 204 ms |
| walk 200k: no-op update | 5.65 s | 227 ms (0.04x, 16t) | 143 ms |
| dir 3k fresh scan | 10.1 s | 678 ms (0.07x, 16t) | 1.35 s |
| DASDAE get_format per file | 445 us | 33.5 us (0.08x, 16t) |  |
| DASDAE scan per file | 3.31 ms | 678 us (0.20x, 16t) | 312 us |
| DASDAE read per file | 3.61 ms | 947 us (0.26x, 16t) | 1.31 ms |
| DASDAE spool fill | 1.46 s | 348 ms (0.24x, 16t) |  |
| DASDAE 400-file merged read | 539 ms | 290 ms (0.54x, 16t) | 312 ms |
| DASDAE spool[i].select(...).data | 3.79 ms | 866 us (0.23x, 16t) |  |
| DASDAE spool[i].data then 100 selects | 37.6 ms | 22.3 ms (0.59x, 16t) |  |
| PRODML get_format per file | 977 us | 126 us (0.13x, 16t) |  |
| PRODML scan per file | 5.54 ms | 1.08 ms (0.19x, 16t) |  |
| PRODML read per file | 7.58 ms | 2.7 ms (0.36x, 16t) |  |
| PRODML spool fill | 78.5 ms | 15.3 ms (0.19x, 16t) |  |
| PRODML gzip get_format per file | 966 us | 133 us (0.14x, 16t) |  |
| PRODML gzip scan per file | 4.23 ms | 1.09 ms (0.26x, 16t) |  |
| PRODML gzip read per file | 308 ms | 172 ms (0.56x, 16t) |  |
| PRODML gzip spool fill | 308 ms | 174 ms (0.56x, 16t) |  |
| Febus get_format per file | 992 us | 117 us (0.12x, 16t) |  |
| Febus scan per file | 3.64 ms | 824 us (0.23x, 16t) |  |
| Febus read per file | 5.35 ms | 2.52 ms (0.47x, 16t) |  |
| Febus spool fill | 32.8 ms | 14 ms (0.43x, 16t) |  |
| Terra15 get_format per file | 1.44 ms | 364 us (0.25x, 16t) |  |
| Terra15 scan per file | 3.6 ms | 964 us (0.27x, 16t) |  |
| Terra15 read per file | 7.22 ms | 2.83 ms (0.39x, 16t) |  |
| Terra15 spool fill | 24.4 ms | 10.9 ms (0.45x, 16t) |  |
| OptoDAS get_format per file | 2.45 ms | 252 us (0.10x, 16t) |  |
| OptoDAS scan per file | 5.31 ms | 949 us (0.18x, 16t) |  |
| OptoDAS read per file | 11.9 ms | 6.9 ms (0.58x, 16t) |  |
| OptoDAS spool fill | 29.8 ms | 18.8 ms (0.63x, 16t) |  |
| Silixa get_format per file | 1.28 ms | 196 us (0.15x, 16t) |  |
| Silixa scan per file | 3.45 ms | 766 us (0.22x, 16t) |  |
| Silixa read per file | 3.75 ms | 1.32 ms (0.35x, 16t) |  |
| Silixa spool fill | 7.91 ms | 2.54 ms (0.32x, 16t) |  |
| TDMS get_format per file | 47.7 us | 11.6 us (0.24x, 16t) |  |
| TDMS scan per file | 1.03 ms | 473 us (0.46x, 16t) |  |
| TDMS read per file | 1.12 ms | 864 us (0.77x, 16t) |  |
| TDMS spool fill | 2.65 ms | 839 us (0.32x, 16t) |  |
| SEG-Y get_format per file | 50.5 us | 11.2 us (0.22x, 16t) |  |
| SEG-Y scan per file | 3.92 ms | 676 us (0.17x, 16t) |  |
| SEG-Y read per file | 6.7 ms | 3.18 ms (0.47x, 16t) |  |
| SEG-Y spool fill | 13.6 ms | 5.9 ms (0.43x, 16t) |  |
| AP Sensing get_format per file | 354 us | 42.4 us (0.12x, 16t) |  |
| AP Sensing scan per file | 3.13 ms | 917 us (0.29x, 16t) |  |
| AP Sensing read per file | 3.41 ms | 1.5 ms (0.44x, 16t) |  |
| AP Sensing spool fill | 3.35 ms | 1.09 ms (0.33x, 16t) |  |
| Neubrex DAS get_format per file | 780 us | 119 us (0.15x, 16t) |  |
| Neubrex DAS scan per file | 3.87 ms | 689 us (0.18x, 16t) |  |
| Neubrex DAS read per file | 4.33 ms | 1.38 ms (0.32x, 16t) |  |
| Neubrex DAS spool fill | 3.67 ms | 847 us (0.23x, 16t) |  |
| Neubrex RFS get_format per file | 882 us | 69.6 us (0.08x, 16t) |  |
| Neubrex RFS scan per file | 3.52 ms | 1.21 ms (0.34x, 16t) |  |
| Neubrex RFS read per file | 21.1 ms | 9.56 ms (0.45x, 16t) |  |
| Neubrex RFS spool fill | 41.1 ms | 17.6 ms (0.43x, 16t) |  |
| GDR get_format per file | 1.14 ms | 180 us (0.16x, 16t) |  |
| GDR scan per file | 3.17 ms | 742 us (0.23x, 16t) |  |
| GDR read per file | 3.46 ms | 1.12 ms (0.32x, 16t) |  |
| GDR spool fill | 2.48 ms | 607 us (0.24x, 16t) |  |
| ODH4 get_format per file | 856 us | 51 us (0.06x, 16t) |  |
| ODH4 scan per file | 2.7 ms | 574 us (0.21x, 16t) |  |
| ODH4 read per file | 2.88 ms | 792 us (0.28x, 16t) |  |
| ODH4 spool fill | 2.25 ms | 389 us (0.17x, 16t) |  |
| Nokia H5 get_format per file | 847 us | 80.6 us (0.10x, 16t) |  |
| Nokia H5 scan per file | 2.8 ms | 570 us (0.20x, 16t) |  |
| Nokia H5 read per file | 4.25 ms | 906 us (0.21x, 16t) |  |
| Nokia H5 spool fill | 3.57 ms | 514 us (0.14x, 16t) |  |
| H5Simple get_format per file | 719 us | 47.9 us (0.07x, 16t) |  |
| H5Simple scan per file | 2.43 ms | 512 us (0.21x, 16t) |  |
| H5Simple read per file | 2.56 ms | 641 us (0.25x, 16t) |  |
| H5Simple spool fill | 4.07 ms | 552 us (0.14x, 16t) |  |
| DASHDF5 get_format per file | 507 us | 124 us (0.25x, 16t) |  |
| DASHDF5 scan per file | 4.41 ms | 1.91 ms (0.43x, 16t) |  |
| DASHDF5 read per file | 19.7 ms | 14.5 ms (0.73x, 16t) |  |
| DASHDF5 spool fill | 19.8 ms | 13.5 ms (0.68x, 16t) |  |
| SAC get_format per file | 60.1 us | 10.8 us (0.18x, 16t) |  |
| SAC scan per file | 1.22 ms | 606 us (0.50x, 16t) |  |
| SAC read per file | 1.09 ms | 640 us (0.59x, 16t) |  |
| SAC spool fill | 70 ms | 13.1 ms (0.19x, 16t) |  |
| mixed-format directory fresh index | 394 ms | 97.6 ms (0.25x, 16t) |  |
