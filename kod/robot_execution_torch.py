"""Python a PyTorch verzia MATLAB ukážky robot_execution.m pre LP1."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "Data"
if (DATA_DIR / "lp1.data").exists():
    sys.path.insert(0, str(HERE))
else:
    DATA_DIR = HERE.parents[1] / "Zadania" / "podklady" / "zad11"
    sys.path.insert(0, str(DATA_DIR))
from nacitaj_robot_data import nacitaj_robot_data


def vypocitaj_priznaky(signaly):
    """Päť štatistík pre šesť signálov, spolu 30 príznakov."""
    return np.concatenate(
        [
            signaly.mean(axis=1),
            signaly.std(axis=1, ddof=0),
            np.sqrt(np.mean(signaly ** 2, axis=1)),
            np.max(np.abs(signaly), axis=1),
            np.sum(signaly ** 2, axis=1),
        ],
        axis=1,
    )


def vyhodnot(y_test, predikcia, triedy):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predikcia, labels=triedy, zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_test, predikcia),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matica": confusion_matrix(y_test, predikcia, labels=triedy),
    }


def vykresli(vysledky, triedy):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    for nazov, vysledok in vysledky.items():
        ConfusionMatrixDisplay(
            confusion_matrix=vysledok["matica"], display_labels=triedy
        ).plot(cmap="Blues", xticks_rotation=30)
        plt.title(f"{nazov}: kontingenčná matica")
        plt.tight_layout()

    plt.figure()
    plt.bar(list(vysledky), [v["accuracy"] * 100 for v in vysledky.values()])
    plt.ylim(0, 100)
    plt.ylabel("Úspešnosť klasifikácie [%]")
    plt.title("Porovnanie SVM a MLP")
    plt.tight_layout()
    plt.show()


def main(zobraz_grafy=True):
    torch.manual_seed(42)
    torch.set_num_threads(1)

    signaly, y = nacitaj_robot_data(DATA_DIR / "lp1.data")
    x = vypocitaj_priznaky(signaly)
    triedy, pocty = np.unique(y, return_counts=True)
    print(f"Sekvencie: {len(y)}, príznaky: {x.shape[1]}")
    print("Počty tried:", dict(zip(triedy, pocty)))

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_test = scaler.transform(x_test)

    zaciatok = perf_counter()
    svm = SVC(kernel="rbf", C=1, gamma="scale")
    svm.fit(x_train, y_train)
    cas_treningu_svm = perf_counter() - zaciatok
    zaciatok = perf_counter()
    pred_svm = svm.predict(x_test)
    cas_testu_svm = perf_counter() - zaciatok

    vstup = torch.tensor(x_train, dtype=torch.float32)
    ciel = torch.tensor(np.searchsorted(triedy, y_train), dtype=torch.long)
    test = torch.tensor(x_test, dtype=torch.float32)
    mlp = nn.Sequential(nn.Linear(30, 32), nn.ReLU(), nn.Linear(32, len(triedy)))
    kriterium = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=0.01)

    zaciatok = perf_counter()
    mlp.train()
    for _ in range(500):
        optimizer.zero_grad()
        strata = kriterium(mlp(vstup), ciel)
        strata.backward()
        optimizer.step()
    cas_treningu_mlp = perf_counter() - zaciatok
    zaciatok = perf_counter()
    mlp.eval()
    with torch.no_grad():
        pred_mlp = triedy[mlp(test).argmax(dim=1).numpy()]
    cas_testu_mlp = perf_counter() - zaciatok

    vysledky = {
        "SVM RBF": vyhodnot(y_test, pred_svm, triedy),
        "MLP 32": vyhodnot(y_test, pred_mlp, triedy),
    }
    casy = {
        "SVM RBF": (cas_treningu_svm, cas_testu_svm),
        "MLP 32": (cas_treningu_mlp, cas_testu_mlp),
    }
    for nazov, v in vysledky.items():
        trening, testovanie = casy[nazov]
        print(f"\n{nazov}: accuracy={100 * v['accuracy']:.2f} %, "
              f"macro F1={v['f1'].mean():.3f}, "
              f"tréning={trening:.3f} s, test={testovanie:.3f} s")
        for trieda, p, r, f1 in zip(triedy, v["precision"], v["recall"], v["f1"]):
            print(f"  {trieda}: precision={p:.3f}, recall={r:.3f}, F1={f1:.3f}")
        print("Kontingenčná matica:\n", v["matica"])

    if zobraz_grafy:
        vykresli(vysledky, triedy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bez-grafov", action="store_true")
    args = parser.parse_args()
    main(zobraz_grafy=not args.bez_grafov)
