import torch
import random
from gui import SudokuVisualization

random.seed(0xdeadbeef)
visu = SudokuVisualization()

# input_path_test = f"./data/sudoku/sudoku_39_50_test.pt"
# input_path_train = f"./data/sudoku/sudoku_39_50_train.pt"
# input_path_test_2 = f"./data/sudoku/sudoku_47_64_test.pt"
labels_path_train = f"./data/sudoku/labels_39_50_train.pt"
labels_path_test = f"./data/sudoku/labels_39_50_test.pt"
labels_path_test_2 = f"./data/sudoku/labels_47_64_test.pt"

# with open(input_path_test, 'rb') as f:
#     x_in_test: torch.Tensor = torch.load(f, weights_only=True).to(torch.float32)
# with open(input_path_train, 'rb') as f:
#     x_in_train: torch.Tensor = torch.load(f, weights_only=True).to(torch.float32)
# with open(input_path_test_2, 'rb') as f:
#     x_in_test_2: torch.Tensor = torch.load(f, weights_only=True).to(torch.float32)
with open(labels_path_train, 'rb') as f:
    y_in_train: torch.Tensor = torch.load(f, weights_only=True).to(torch.float32)
with open(labels_path_test, 'rb') as f:
    y_in_test: torch.Tensor = torch.load(f, weights_only=True).to(torch.float32)
with open(labels_path_test_2, 'rb') as f:
    y_in_test_2: torch.Tensor = torch.load(f, weights_only=True).to(torch.float32)


def generate_synthetic_problems(y, nb_missing):
    x = torch.clone(y)
    for i,ex in enumerate(x):
        for _ in range(nb_missing):
            idx_1 = random.randint(0, 8)
            idx_2 = random.randint(0, 8)
            ex[idx_1][idx_2] = torch.zeros(9)
            # print("'''", idx_1, idx_2)
        # print(torch.count_nonzero(torch.argmax(y[i], dim=2)) - torch.count_nonzero(torch.argmax(x[i], dim=2)))
    return x

# default is 65_80 (removing 1 up to 16 values)
MISSING_VALS = 16
# MISSING_VALS = 5

synthetic_x_in_train = generate_synthetic_problems(y_in_train, MISSING_VALS)
synthetic_x_in_test = generate_synthetic_problems(y_in_test, MISSING_VALS)
synthetic_x_in_test_2 = generate_synthetic_problems(y_in_test_2, MISSING_VALS)

# print(torch.argmax(y_in_train[0], dim=2))
# print(torch.argmax(synthetic_x_in_train[0], dim=2))

data_range = f"{81-MISSING_VALS}_80"
torch.save(synthetic_x_in_train, labels_path_train.replace("data/sudoku", "data/easy_sudoku").replace("labels", "sudoku").replace("39_50", data_range))
torch.save(synthetic_x_in_test, labels_path_test.replace("data/sudoku", "data/easy_sudoku").replace("labels", "sudoku").replace("39_50", data_range))
torch.save(synthetic_x_in_test_2, labels_path_test_2.replace("data/sudoku", "data/easy_sudoku").replace("labels", "sudoku").replace("47_64", f"{data_range}_OOD"))
torch.save(y_in_train, labels_path_train.replace("data/sudoku", "data/easy_sudoku").replace("39_50", data_range))
torch.save(y_in_test, labels_path_test.replace("data/sudoku", "data/easy_sudoku").replace("39_50", data_range))
torch.save(y_in_test_2, labels_path_test_2.replace("data/sudoku", "data/easy_sudoku").replace("47_64", f"{data_range}_OOD"))

visu.sudoku((torch.argmax(synthetic_x_in_train[0], dim=-1)+1).flatten().tolist())
visu.sudoku((torch.argmax(y_in_train[0], dim=-1)+1).flatten().tolist())

print("Done.")
