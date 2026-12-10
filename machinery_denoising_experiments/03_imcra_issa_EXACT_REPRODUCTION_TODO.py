"""
Experiment 3: exact IMCRA-ISSA reproduction from Liu et al. (Measurement, 2025).

INTENTIONALLY NOT IMPLEMENTED YET.

IMCRA-ISSA is not ordinary IMCRA. The paper combines:
  1. improved MCRA noise-power estimation, and
  2. an adaptive improved spectral-subtraction operator.

We did not find an official author repository containing the exact method.
Calling an approximate MCRA implementation 'IMCRA-ISSA' would make the
baseline scientifically misleading.

Next step: insert the exact equations/parameter rules from the full Methods
section and expose a denoise(y) function, then use common.evaluate_waveform_method.
"""
raise SystemExit('Exact IMCRA-ISSA requires the full paper equations/parameters before implementation.')
