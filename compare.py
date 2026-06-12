"""
AUTHENTIC.ME - Compare two signatures
======================================

Confronta due signature gia' salvate (senza ri-acquisire da webcam).
Utile per:
  - testare se due enrollment dello stesso utente sono consistenti
  - testare se la firma di un'altra persona viene effettivamente respinta
  - debugging delle feature individuali

Uso:
    python compare.py signatures/enrico.signature.json signatures/marco.signature.json
    python compare.py a.json b.json --top 20
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from features import load_signature, signature_to_vector, FEATURE_NAMES
from verify import (
    SIGMA_REF,
    weighted_mahalanobis,
    distance_to_score,
    per_feature_z,
)


def parse_args():
    p = argparse.ArgumentParser(description="Compare two signatures.")
    p.add_argument("sig_a", help="Prima signature .json")
    p.add_argument("sig_b", help="Seconda signature .json")
    p.add_argument("--top", type=int, default=15,
                   help="Quante feature mostrare nel breakdown (default 15)")
    return p.parse_args()


def main():
    args = parse_args()

    sa = load_signature(args.sig_a)
    sb = load_signature(args.sig_b)
    va = signature_to_vector(sa)
    vb = signature_to_vector(sb)

    d = weighted_mahalanobis(va, vb, SIGMA_REF)
    score = distance_to_score(d, dim=len(va))
    z = per_feature_z(va, vb, SIGMA_REF)

    verdict = ("MATCH"     if score >= 70 else
               "SOSPETTO"  if score >= 40 else
               "MISMATCH")

    print("=" * 70)
    print(f"  COMPARE   {args.sig_a}")
    print(f"  VS        {args.sig_b}")
    print("=" * 70)
    print(f"  Durata A : {sa['duration_sec']:.1f}s   "
          f"frame validi: {sa['n_frames_valid']}")
    print(f"  Durata B : {sb['duration_sec']:.1f}s   "
          f"frame validi: {sb['n_frames_valid']}")
    print()
    print(f"  Distanza         : {d:.2f}")
    print(f"  Score similarita': {score:6.1f} / 100")
    print(f"  Verdetto         : {verdict}")
    print()

    # breakdown
    order = np.argsort(-np.abs(z))
    print(f"  Top {args.top} feature contribuenti:")
    print(f"  {'Feature':<28} {'z':>7}   {'A':>10}   {'B':>10}")
    print("  " + "-" * 65)
    for i in order[:args.top]:
        print(f"  {FEATURE_NAMES[i]:<28} {z[i]:+7.2f}   "
              f"{va[i]:10.3f}   {vb[i]:10.3f}")

    print()
    print(f"  Suggerimento: se A e B sono la STESSA persona "
          f"dovresti vedere score >70 e |z|<1.5 quasi ovunque.")
    print(f"  Se sono DIVERSE persone dovresti vedere score <40 "
          f"con varie feature a |z|>2.")


if __name__ == "__main__":
    main()
