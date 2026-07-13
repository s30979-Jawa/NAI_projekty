import math

EPSILON = 1e-9

def load_data(filename):
    data = []
    with open(filename, 'r') as file:
        for line in file:
            if line.strip() == "":
                continue

            #usuwanie spacji i dzielenie
            parts = line.strip().split()

            #usuwamy ewentualne przecinki
            cleaned = []
            for p in parts:
                p = p.replace(',', '.')
                cleaned.append(p)
            features = []
            for i in range(len(cleaned) - 1):
                features.append(float(cleaned[i]))

            label = cleaned[-1]
            data.append((features, label))

    return data

#Zwraca posortowaną listę unikalnych klas (np. ['Iris-setosa', ...]).
def get_classes(data):
    classes = []
    for _, label in data:
        if label not in classes:
            classes.append(label)
    return sorted(classes)

#Grupowanie
def group_by_class(data, classes):
    #Grupuje dane według klasy.
    #Zwraca słownik: { 'Iris-setosa': [[f1,f2,f3,f4], ...], ... }
    grouped = {}
    for cls in classes:
        grouped[cls] = []

    for features, label in data:
        grouped[label].append(features)

    return grouped

#prawdopodobienstwa a priori
def compute_priors(grouped, total):
    #P(klasa) = liczba_próbek_klasy / wszystkie_próbki
    #Zwraca słownik: { 'Iris-setosa': 0.333, ... }
    priors = {}
    for cls, samples in grouped.items():
        priors[cls] = len(samples) / total
    return priors

def mean(values):
    #Średnia arytmetyczna listy liczb.
    s = 0.0
    for v in values:
        s += v
    return s / len(values)

def std_dev(values, avg):
    #Odchylenie standardowe (populacyjne, bez korekty Bessela).
    #σ = sqrt( Σ(xi - μ)² / N )
    s = 0.0
    for v in values:
        s += (v - avg) ** 2
    return math.sqrt(s / len(values))

def compute_stats(grouped, n_features):
    #Dla każdej klasy i każdego atrybutu oblicza (średnią, odchylenie).
    #Zwraca słownik: { 'Iris-setosa': [(μ1,σ1), (μ2,σ2), ...], ... }
    stats = {}
    for cls, samples in grouped.items():
        stats[cls] = []
        for attr_idx in range(n_features):
            #Zbieramy wartości atrybutu attr_idx ze wszystkich próbek klasy cls
            col = []
            for sample in samples:
                col.append(sample[attr_idx])
            avg = mean(col)
            sd  = std_dev(col, avg)
            stats[cls].append((avg, sd))
    return stats


def print_stats(stats, classes, priors):
    attr_names = ["a", "b", "c", "d."]
    for cls in classes:
        print(f"\n  Klasa: {cls}  [P(klasa) = {priors[cls]:.4f}]")
        for i, (mu, sigma) in enumerate(stats[cls]):
            name = attr_names[i] if i < len(attr_names) else f"attr{i+1}"
            print(f"    Atrybut {i+1} ({name}): mu={mu:.4f}, sigma={sigma:.4f}")

def gauss(x, mu, sigma):
    #Gęstość prawdopodobieństwa rozkładu normalnego:
    #f(x) = 1/(sqrt(2π)*σ) * exp(-(x-μ)²/(2σ²))

    exponent = -((x - mu) ** 2) / (2 * sigma ** 2)
    return (1.0 / (math.sqrt(2 * math.pi) * sigma)) * math.exp(exponent)

#wygładzanie
def smoothing(stats, classes, n_features):
    #Sprawdza, czy gdziekolwiek σ = 0 (co uniemożliwia obliczenie Gaussa).
    #Jeśli tak → wygładza te miejsca (dodaje EPSILON do σ).
    #Jeśli nigdzie σ ≠ 0 → sztucznie wygładza 1. atrybut dla każdej klasy

    smoothing_applied = False

    #Sprawdzamy, czy w ogóle jest potrzeba wygładzania
    for cls in classes:
        for attr_idx in range(n_features):
            avg, sd = stats[cls][attr_idx]
            if sd == 0.0:
                print(f"\n  sigma=0 wykryto: klasa={cls}, atrybut={attr_idx+1}")
                print(f"  Przed wygładzaniem: mu={avg:.4f}, sigma={sd:.4f}")
                #Wygładzanie: zastępujemy σ=0 małą wartością, epsilone
                stats[cls][attr_idx] = (avg, EPSILON)
                avg2, sd2 = stats[cls][attr_idx]
                print(f"  Po  wygładzaniu:    mu={avg2:.4f}, sigma={sd2:.6f}")
                smoothing_applied = True

    #Jeśli nie było σ=0 → sztucznie wygładzamy atrybut nr 1
    if not smoothing_applied:
        print("\n  Brak przesłanek do wygładzania (żadna sigma nie wynosiła 0).")
        print("  Stosujemy wygładzanie dla ATRYBUTU 1.\n")

        for cls in classes:
            avg, sd = stats[cls][0]#atrybut nr 1 (indeks 0)

            #Gęstość Gaussa dla przykładowej wartości (np. średniej) PRZED
            g_before = gauss(avg, avg, sd)
            print(f"  Klasa={cls}, atrybut=1:")
            print(f"    PRZED: μ={avg:.4f}, σ={sd:.4f}, "
                  f"Gauss(μ|μ,σ)={g_before:.6f}")

            #Wygładzamy: dodajemy EPSILON do σ
            sd_new = sd + EPSILON
            stats[cls][0] = (avg, sd_new)

            g_after = gauss(avg, avg, sd_new)
            print(f"    PO:    μ={avg:.4f}, σ={sd_new:.6f}, "
                  f"Gauss(μ|μ,σ)={g_after:.6f}")

    print("="*60)
    return stats

def predict(features, classes, priors, stats):
    #Dla wektora atrybutów oblicza wynik dla każdej klasy:
    #score(k) = log P(k) + Σ log P(xi | k)
    #(używamy logarytmów, żeby uniknąć underflow przy mnożeniu małych liczb)
    best_class = None
    best_score = float('-inf')

    for cls in classes:
        #Zaczynamy od log-prawdopodobieństwa a priori
        score = math.log(priors[cls])

        #Dodajemy log-prawdopodobieństwo warunkowe każdego atrybutu
        for attr_idx, x in enumerate(features):
            mu, sigma = stats[cls][attr_idx]
            pdf = gauss(x, mu, sigma)

            #Zabezpieczenie przed log(0) – nie powinno się zdarzyć po wygładzaniu
            if pdf <= 0:
                pdf = 1e-300

            score += math.log(pdf)

        if score > best_score:
            best_score = score
            best_class = cls

    return best_class

def evaluate(test_data, classes, priors, stats):
    #Inicjalizacja macierzy omyłek zerami
    confusion = {}
    for real in classes:
        confusion[real] = {}
        for pred in classes:
            confusion[real][pred] = 0

    correct = 0
    total = len(test_data)

    for features, true_label in test_data:
        predicted = predict(features, classes, priors, stats)

        confusion[true_label][predicted] += 1

        if predicted == true_label:
            correct += 1

    accuracy = (correct / total) * 100
    return accuracy, confusion

def print_confusion_matrix(confusion, classes):
    #Wyświetla macierz omyłek w czytelnej formie tabelki
    print("\nMACIERZ OMYŁEK:")
    print("(wiersze = klasa rzeczywista, kolumny = klasa przewidziana)\n")

    #skrócone nazwy dla czytelności
    short = {cls: cls.replace("Iris-", "")[:10] for cls in classes}
    col_w = 12

    header = " " * 14
    for cls in classes:
        header += short[cls].center(col_w)
    print(header)
    print("-" * (14 + col_w * len(classes)))

    #Wiersze
    for real in classes:
        row = short[real].ljust(14)
        for pred in classes:
            row += str(confusion[real][pred]).center(col_w)
        print(row)

def manual_mode(classes, priors, stats, n_features):

    print("TRYB RĘCZNY – wpisz wektor atrybutów (lub 'q' aby wyjść)")
    print(f"Format: {n_features} liczby oddzielone spacją, np.: 5.1 3.5 1.4 0.2")

    while True:
        user_input = input("\nWektor > ").strip()

        if user_input.lower() in ('q', 'quit', 'exit'):
            print("Koniec trybu ręcznego.")
            break

        try:
            #Akceptujemy zarówno kropkę jak i przecinek
            user_input = user_input.replace(',', '.')
            parts = user_input.split()

            if len(parts) != n_features:
                print(f"  Błąd: podaj dokładnie {n_features} wartości!")
                continue

            features = [float(p) for p in parts]

        except ValueError:
            print("  Błąd: nieprawidłowy format liczb!")
            continue

        predicted = predict(features, classes, priors, stats)

        #Wypisujemy szczegółowe wyniki dla każdej klasy
        print(f"\n  Wynik klasyfikacji: >>> {predicted} <<<")
        print("\n  Szczegółowe log-prawdopodobieństwa:")
        scores = {}
        for cls in classes:
            score = math.log(priors[cls])
            for attr_idx, x in enumerate(features):
                mu, sigma = stats[cls][attr_idx]
                pdf = gauss(x, mu, sigma)
                if pdf <= 0:
                    pdf = 1e-300
                score += math.log(pdf)
            scores[cls] = score
            print(f"    {cls}: {score:.4f}")

def main():
    train_file = "iris_training.txt"
    test_file = "iris_test.txt"

    train_data = load_data(train_file)
    test_data = load_data(test_file)

    n_inputs = len(train_data[0][0])

    #Wyznaczenie klas
    classes = get_classes(train_data)
    print(f"\nKlasy: {classes}")

    #grupowanie wdg klasy
    grouped = group_by_class(train_data, classes)

    #Obliczenie prawdopodobieństw a priori
    priors = compute_priors(grouped, len(train_data))

    #Obliczenie μ (mu) i σ (sigma) dla każdego atrybutu i klasy
    stats = compute_stats(grouped, n_inputs)

    #Wydruk statystyk przed wygładzaniem
    print_stats(stats, classes, priors)

    #Wygładzanie
    stats = smoothing(stats, classes, n_inputs)

    #Testowanie na zbiorze testowym
    accuracy, confusion = evaluate(test_data, classes, priors, stats)

    print(f"\nDOKŁADNOŚĆ: {accuracy:.2f}%")
    print(f"({sum(confusion[r][r] for r in classes)}/{len(test_data)} poprawnych)")
    print_confusion_matrix(confusion, classes)

    #Tryb ręczny
    manual_mode(classes, priors, stats, n_inputs)
    

main()