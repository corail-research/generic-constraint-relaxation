# Run tkinter code in another thread

import torch
import torch
import tkinter as tk
import tkinter.font as TkFont
import threading
import copy
import time
import math
import seaborn as sns
import matplotlib.pyplot as plt

class SudokuVisualization(threading.Thread):
    tot_W = 500
    last_nums = []

    def __init__(self):
        threading.Thread.__init__(self)
        self.initialized = False
        self.start()
        # self.root.title("Sudoku visualisation")

    def callback(self):
        self.root.quit()

    def grid(self, x, y, w, thickness=1, side=3):
        for i in range(side-1):
            self.canvas.create_line(x-w//2, y-w//2+(i+1)*w//(side), x+w//2, y-w//2+(i+1)*w//(side), width=thickness)
            # # self.canvas.create_line(x-w//2, y+w//6, x+w//2, y+w//6, width=thickness)
            self.canvas.create_line(x-w//2+(i+1)*w//(side), y-w//2, x-w//2+(i+1)*w//(side), y+w//2, width=thickness)
            # # self.canvas.create_line(x+w//6, y-w//2, x+w//6, y+w//2, width=thickness)

    def init_sudoku(self, dim=9):
        side = math.floor(math.sqrt(dim))
        self.grid(self.tot_W//2, self.tot_W//2, self.tot_W, 4, side=side)
        for i in range(side):
            for j in range(side):
                self.grid((i*self.tot_W//side)+self.tot_W//(2*side), (j*self.tot_W//side)+self.tot_W//(2*side), self.tot_W//side, side=side)
        time.sleep(1)
        
    def sudoku(self, nums: list, dim=9):
        time.sleep(0.05)
        self.canvas.delete('nums')
        for k,n in enumerate(nums):
            i, j = k%(dim), k//(dim)
            wei = ("bold" if len(self.last_nums) <= k or n != self.last_nums[k] else "normal")
            col = ("darkred" if len(self.last_nums) <= k or n != self.last_nums[k] else "black")
            self.canvas.create_text(i*self.tot_W//(dim) + self.tot_W//(2*dim), j*self.tot_W//(dim) + self.tot_W//(2*dim), text=n, tags="nums", font=TkFont.Font(family="Helvetica",size=self.tot_W//(2*dim+2), weight=wei), fill=col)
        self.last_nums = copy.deepcopy(nums)

    def visualize_onehot(self, prediction: torch.Tensor, cols_first=True):
        nums = torch.argmax(prediction, dim=-1, keepdim=True)+1
        dim = nums.shape[0]
        rounded_dim = math.ceil(math.pow(dim, 1/4)) ** 4
        if rounded_dim != dim:
            nums = torch.cat([nums, nums.new_zeros((rounded_dim - dim, *nums.shape[1:]))], dim=0)
        dim = math.floor(math.sqrt(rounded_dim))
        if not self.initialized:
            self.init_sudoku(dim)
        if cols_first:
            self.sudoku(nums.reshape((dim,dim)).swapdims(0, 1).flatten().tolist(), dim=dim)
        else:
            self.sudoku(nums.flatten().tolist())

    def visualize_attn(self, attn: torch.Tensor):
        sns.heatmap(attn.detach().numpy(), cmap="YlGnBu", annot=False)
        plt.show()

    def run(self):
        self.root = tk.Tk()
        self.root.protocol("WM_DELETE_WINDOW", self.callback)

        label = tk.Label(self.root, text="Sudoku Visualizer")
        label.pack()

        self.canvas = tk.Canvas(self.root, width=self.tot_W, height=self.tot_W)
        self.canvas.pack()

        self.root.mainloop()

class GCOLVisualization(threading.Thread):
    tot_W = 500
    last_nums = []

    def __init__(self):
        threading.Thread.__init__(self)
        self.initialized = False
        self.start()
        # self.root.title("GCOL visualisation")

    def callback(self):
        self.root.quit()

    def init_gcol(self):
        pass

    def visualize_onehot(self, prediction: torch.Tensor):
        nums = torch.argmax(prediction, dim=-1, keepdim=True)+1
        dim = prediction.shape[-1]
        if not self.initialized:
            self.init_gcol()
        # if cols_first:
        #     self.gcol(nums.reshape((dim,dim)).swapdims(0, 1).flatten().tolist(), dim=dim)
        # else:
        #     self.gcol(nums.flatten().tolist())

    def visualize_attn(self, attn: torch.Tensor):
        sns.heatmap(attn.detach().numpy(), cmap="YlGnBu", annot=False)
        plt.show()


    def run(self):
        self.root = tk.Tk()
        self.root.protocol("WM_DELETE_WINDOW", self.callback)

        label = tk.Label(self.root, text="GCOL Visualizer")
        label.pack()

        self.canvas = tk.Canvas(self.root, width=self.tot_W, height=self.tot_W)
        self.canvas.pack()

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
    visu.visualize_onehot(x_in_train[0])
    time.sleep(0.3)
    visu.visualize_onehot(y_in_train[0])
