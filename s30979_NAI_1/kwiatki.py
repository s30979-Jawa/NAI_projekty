import math


def main():
    train_file = "iris_training.txt"
    test_file = "iris_test.txt"

    train_data = load_data(train_file)
    test_data = load_data(test_file)

    k = int(input("Podaj K: "))

    if k <= 0:
        print("K musi być > 0")
        return

    if k > len(train_data):
        print("K za duże, ustawione jest na", len(train_data))
        k = len(train_data)

    correct, accuracy = test_knn(train_data, test_data, k)

    print("\nWyniki:")
    print("Poprawne:", correct, "/", len(test_data))
    print("Dokładność: {:.2f}%".format(accuracy))

    manual_mode(train_data, k)

#odległóść euklidesowa
def euclidean_distance(a, b):
    sum_sq = 0.0
    for i in range(len(a)):
        sum_sq += (a[i] - b[i]) ** 2
    return math.sqrt(sum_sq)

#faktyczne użycie knn
def test_knn(train_data, test_data, k):
    correct = 0

    for features, true_label in test_data:
        predicted = knn_classify(train_data, features, k)

        if predicted == true_label:
            correct += 1

    accuracy = (correct / len(test_data)) * 100
    return correct, accuracy

#algorytm k Nearest Neighbour
def knn_classify(train_data, test_vector, k):
    distances = []

    for features, label in train_data:
        dist = euclidean_distance(features, test_vector)
        distances.append((dist, label))

    #sortowanie po odległości
    distances.sort(key=lambda x: x[0])

    #bierzemy k najbliższych
    neighbors = distances[:k]

    #głosowanie
    votes = {}
    for _, label in neighbors:
        if label in votes:
            votes[label] += 1
        else:
            votes[label] = 1

    #wybór klasy z największą liczbą głosów
    best_label = None
    best_count = -1

    for label, count in votes.items():
        if count > best_count:
            best_count = count
            best_label = label

    return best_label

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

            #ostatni element = klasa
            features = list(map(float, cleaned[:-1]))
            label = cleaned[-1]

            data.append((features, label))

    return data

def manual_mode(train_data, k):
    print("\nTryb ręczny (q aby wyjść)")

    while True:
        user_input = input("Podaj wektor (np. 5.1 3.5 1.4 0.2): ")

        if user_input.lower() == 'q':
            print("Wychodzimy")
            break

        try:
            vector = list(map(float, user_input.strip().split()))
            result = knn_classify(train_data, vector, k)
            print("Klasyfikacja:", result)
        except:
            print("Błąd danych!")

main()