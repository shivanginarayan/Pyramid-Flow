"""
Experiment 7: Pyramidal Flow vs full-resolution Flow Matching.

NEEDS THE EXACT CURRENT PF TRAINING ENTRY POINT.
A scientifically controlled ablation must change only the pyramid resolution
schedule while keeping data, representation, pretrained weights, optimizer,
updates, objective, solver, and evaluation fixed.

PF: stages [1,2,4]
Full-flow candidate: the Pyramid-Flow codebase's supported equivalent that
keeps every flow segment at fine resolution. Do NOT blindly use [4,4,4]
unless the current code confirms that it means full-resolution flow.

Report:
  test normalized log-mel MSE
  MSE by -6/0/+6 dB
  runtime/sample
  peak GPU memory
  NFE
"""
raise SystemExit('Adapt this after inserting the exact PF training entry point.')
