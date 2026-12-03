"""Interferometric elevation calibration (pointing collimation offsets).

Replaces the manual chain ``control_pointing.py slew_over`` -> dsacalib MS
-> CASA bandpass/split -> ``interferometric_elevation-and-sefd.ipynb`` ->
``update_antenna_cal.py`` -> ``ant_cal_to_etcd.py``.

All non-reference dishes are stepped in elevation across a bright
calibrator around its transit while two reference dishes stay put. The
amplitude of each (reference, dish) baseline traces the dish's voltage
beam against its *reported* elevation; the beam peak sits at the source's
actual (of-date) transit elevation, so

    delta = reported elevation at the peak - actual transit elevation

and the LabJack's collimation term (``cal_table[3]``, ``collim`` in
``/mon/ant``) becomes ``collim + delta`` (antenna-control.lua 3.006:
``el = acos((V - vOff)/vScale) - (aOff + collim)``).

Modules: :mod:`geometry` (source/array geometry), :mod:`data` (UVH5 ->
reference baselines), :mod:`reduce` (phase, bandpass, flag, average),
:mod:`fit` (forward-modelled beam fits + QC), :mod:`offsets` (new cal
tables), :mod:`plots`, :mod:`telemetry`, :mod:`calibrators`,
:mod:`service` (orchestrator).
"""
