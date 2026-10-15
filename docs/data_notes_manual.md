# Data notes (hand-written; not overwritten by scripts)

> For screening and education only. Not a medical device.

## Licence and citation (read on the PhysioNet mitdb page)
- MIT-BIH Arrhythmia Database v1.0.0: Open Data Commons Attribution License v1.0. The file list has no LICENSE.txt.
- Cite: Moody G, Mark R. MIT-BIH Arrhythmia Database v1.0.0. PhysioNet, 2005. doi:10.13026/C2F305
  and Moody GB, Mark RG. IEEE Eng Med Biol Mag 20(3):45-50, 2001.
- nstdb licence: still to check on its PhysioNet page.

## Known caveat: records 201 and 202
PhysioNet states that 201 and 202 come from the same subject. The de Chazal split in the project spec puts 201 in DS1
and 202 in DS2, so the split is not strictly subject-independent for this subject. Kept for comparability; state in the report.

## Mapping check (M0 run)
All beat symbols present map to N/S/V/F/Q. Unmapped symbols are annotation markers only: + ~ ! " x | [ ]

## nstdb (checked on the PhysioNet nstdb page)
- Licence: Open Data Commons Attribution License v1.0. Cite Moody GB, Muldrow WE, Mark RG, Computers in Cardiology 1984;11:381-384, plus the standard PhysioNet citation.
- Sample records 118eXX / 119eXX: suffix = SNR in dB (24, 18, 12, 6, 0, -6 written as e24, e18, e12, e06, e00, e_6). Only `em` noise was used for these.
- Pure noise records: bw (baseline wander), em (electrode motion), ma (muscle artifact); very-low-frequency drift (<0.05 Hz) removed.
