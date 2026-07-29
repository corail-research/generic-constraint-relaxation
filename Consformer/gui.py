# Run tkinter code in another thread

import torch
import torch
import tkinter as tk
import tkinter.font as TkFont
import threading
import copy
import time

class SudokuVisualization(threading.Thread):
    tot_W = 500
    last_nums = []

    def __init__(self):
        threading.Thread.__init__(self)
        self.start()
        # self.root.title("Sudoku visualisation")

    def callback(self):
        self.root.quit()

    def grid(self, x, y, w, thickness=1):
        self.canvas.create_line(x-w//2, y-w//6, x+w//2, y-w//6, width=thickness)
        self.canvas.create_line(x-w//2, y+w//6, x+w//2, y+w//6, width=thickness)
        self.canvas.create_line(x-w//6, y-w//2, x-w//6, y+w//2, width=thickness)
        self.canvas.create_line(x+w//6, y-w//2, x+w//6, y+w//2, width=thickness)

    def init_sudoku(self):
        self.canvas.pack()

        self.grid(self.tot_W//2, self.tot_W//2, self.tot_W, 5)
        for i in range(3):
            for j in range(3):
                self.grid((i*self.tot_W//3)+self.tot_W//6, (j*self.tot_W//3)+self.tot_W//6, self.tot_W//3)
        
    def sudoku(self, nums: list):
        time.sleep(0.05)
        self.canvas.delete('nums')
        for k,n in enumerate(nums):
            i, j = k%9, k//9
            wei = ("bold" if len(self.last_nums) <= k or n != self.last_nums[k] else "normal")
            col = ("darkred" if len(self.last_nums) <= k or n != self.last_nums[k] else "black")
            self.canvas.create_text(i*self.tot_W//9 + self.tot_W//18, j*self.tot_W//9 + self.tot_W//18, text=n, tags="nums", font=TkFont.Font(family="Helvetica",size=self.tot_W//20, weight=wei), fill=col)
        self.last_nums = copy.deepcopy(nums)

    def sudoku_onehot(self, prediction: torch.Tensor, cols_first=True):
        nums = torch.argmax(prediction, dim=-1, keepdim=True)+1
        if cols_first:
            self.sudoku(nums.reshape((9,9)).swapdims(0, 1).flatten().tolist())
        else:
            self.sudoku(nums.flatten().tolist())


    def run(self):
        self.root = tk.Tk()
        self.root.protocol("WM_DELETE_WINDOW", self.callback)

        label = tk.Label(self.root, text="Sudoku Visualizer")
        label.pack()

        self.canvas = tk.Canvas(self.root, width=self.tot_W, height=self.tot_W)
        self.init_sudoku()

        self.root.mainloop()

if __name__ == "__main__":
    # import os
    # print(os.getcwd())
    input_path_train = f"./data/easy_sudoku/sudoku_65_80_test.pt"
    labels_path_train = f"./data/easy_sudoku/labels_65_80_test.pt"
    with open(input_path_train, 'rb') as f:
        x_in_train: torch.Tensor = torch.load(f, weights_only=True).to(torch.float32)
    with open(labels_path_train, 'rb') as f:
        y_in_train: torch.Tensor = torch.load(f, weights_only=True).to(torch.float32)

    visu = SudokuVisualization()
    time.sleep(0.3)
    visu.sudoku_onehot(x_in_train[0])
    time.sleep(0.3)
    visu.sudoku_onehot(y_in_train[0])
