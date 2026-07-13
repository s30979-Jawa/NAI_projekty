import math


def main():
    train_file = "iris_training.txt"
    test_file = "iris_test.txt"

    train_data = load_data(train_file)
    test_data = load_data(test_file)

    n_inputs = len(train_data[0][0])

    p = Perceptron(n_inputs)

    train(p, train_data)

    correct, accuracy = test_perceptron(p, test_data)

    print("\nWyniki:")
    print("Poprawne:", correct, "/", len(test_data))
    print("Dokładność: {:.2f}%".format(accuracy))

    manual_mode(p)

#test perceptronu
def test_perceptron(perceptron, test_data):
    correct = 0

    for features, label in test_data:
        pred = perceptron.compute(features)
        if pred == label:
            correct += 1

    accuracy = (correct / len(test_data)) * 100
    return correct, accuracy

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

            features = list(map(float, cleaned[:-1]))
            label = 1 if cleaned[-1] == "Iris-setosa" else 0
            data.append((features, label))

    return data

def manual_mode(perceptron):
    print("\nTryb ręczny (q aby wyjść)")

    expected_len = len(perceptron.weights)

    while True:
        user_input = input("Podaj wektor: ")

        if user_input.lower() == 'q':
            break

        try:
            vector = list(map(float, user_input.strip().split()))

            if len(vector) != expected_len:
                print(f"Błąd: podaj {expected_len} wartości!")
                continue

            result = perceptron.compute(vector)
            print("Setosa" if result == 1 else "Inna klasa")

        except:
            print("Błąd danych!")

#weights - wagi
#threshold - próg, theta
class Perceptron:
    def __init__(self, n_inputs):
        self.weights = [0.0] * n_inputs
        self.threshold = 0.0

    def compute(self, inputs):
        s = 0.0
        for i in range(len(inputs)):
            s += inputs[i] * self.weights[i]
        return 1 if s >= self.threshold else 0

#reguła delty
#W′ = W + (d − y) * lr * X
def train(perceptron, train_data, lr=0.1, kroki=10):
    for _ in range(kroki):
        for features, label in train_data:
            output = perceptron.compute(features)
            error = label - output

            #aktualizacja wag
            for i in range(len(perceptron.weights)):
                perceptron.weights[i] += error * lr * features[i]

            #aktualizacja progu
            perceptron.threshold -= lr * error

main()