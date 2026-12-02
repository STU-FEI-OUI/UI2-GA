"""Načítanie sekvencií LP1 alebo LP4 z datasetu Robot Execution Failures."""

from pathlib import Path

import numpy as np


def nacitaj_robot_data(cesta):
    """Vráti signály tvaru (N, 15, 6) a N označení tried."""
    riadky = [riadok.strip() for riadok in Path(cesta).read_text().splitlines()
              if riadok.strip()]
    signaly, triedy = [], []
    pozicia = 0

    while pozicia < len(riadky):
        triedy.append(riadky[pozicia])
        pozicia += 1
        sekvencia = []
        for _ in range(15):
            if pozicia >= len(riadky):
                raise ValueError("Neúplná sekvencia v súbore.")
            hodnoty = [float(x) for x in riadky[pozicia].split()]
            if len(hodnoty) != 6:
                raise ValueError("Každá vzorka musí obsahovať šesť hodnôt.")
            sekvencia.append(hodnoty)
            pozicia += 1
        signaly.append(sekvencia)

    return np.asarray(signaly, dtype=float), np.asarray(triedy)
