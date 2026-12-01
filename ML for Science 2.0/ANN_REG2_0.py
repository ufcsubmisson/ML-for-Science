#!/usr/bin/env python
# coding: utf-8

import tkinter as tk
from tkinter import Label, ttk, filedialog
from PIL import Image, ImageTk
import customtkinter
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import metrics
from matplotlib import pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold

l = []

customtkinter.set_appearance_mode("System")
customtkinter.set_default_color_theme("blue")

def show_text(self, num, gs, test_acc, ARD_train, RMSE_train, MAX_train, MIN_train, y_exp_train, ARD_test, RMSE_test, MAX_test, MIN_test, y_exp_test):

    self.canvas.create_text(20, num+760, text="Acc Validação: " + str(gs.best_score_) + " | Acc Teste: " + str(test_acc), fill= "black" , anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+780, text="Parâmetros do melhor modelo para o fold atual(externo): " + str(gs.best_params_), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+800, text="Dados do treino" , anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+820, text="Average relative deviation(desvio relativo médio) ARD% = " + str(ARD_train), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+840, text="Root mean square error(raiz do erro2 médio) RMSE = " + str(RMSE_train), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+860, text="Maximum absolute relative error(erro máximo) (%) = " + str(MAX_train), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+880, text="Minimum absolute relative error(erro mínimo) (%) = " + str(MIN_train), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+900, text="Number of data samples(nº de amostras) = " + str(len(y_exp_train)), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+920, text="Dados do teste", anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+940, text="Average relative deviation(desvio relativo médio) ARD% = " + str(ARD_test), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+960, text="Root mean square error(raiz do erro2 médio) RMSE = " + str(RMSE_test), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+980, text="Maximum absolute relative error(erro máximo) (%) = " + str(MAX_test), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+1000, text="Minimum absolute relative error(erro mínimo) (%) = " + str(MIN_test), anchor='nw', font=("Ariel", 10))
    self.canvas.create_text(20, num+1020, text="Number of data samples(nº de amostras) = " + str(len(y_exp_test)), anchor='nw', font=("Ariel", 10))


def get_params(self, filename, list1, list2, x3, x4):
    global file
    file = filename
    root = tk.Tk()
    root.title("Interface.py")
    root.geometry(f"{230}x{340}")

    root.entry1 = customtkinter.CTkEntry(root, placeholder_text="Neurônios (camada oculta)")
    root.entry1.grid(row=0, column=0, columnspan=2, padx=(20, 0), pady=(20, 20), sticky="nsew")

    root.entry2 = customtkinter.CTkEntry(root, placeholder_text="Alpha")
    root.entry2.grid(row=1, column=0, columnspan=2, padx=(20, 0), pady=(20, 20), sticky="nsew")

    root.entry3 = customtkinter.CTkEntry(root, placeholder_text="Máximo de iterações")
    root.entry3.grid(row=2, column=0, columnspan=2, padx=(20, 0), pady=(20, 20), sticky="nsew")

    root.entry4 = customtkinter.CTkEntry(root, placeholder_text="Ativação (relu, tanh, logistic)")
    root.entry4.grid(row=3, column=0, columnspan=2, padx=(20, 0), pady=(20, 20), sticky="nsew")

    def process_params():
        p1 = root.entry1.get()
        p2 = root.entry2.get()
        p3 = root.entry3.get()
        p4 = root.entry4.get()

        l1 = p1.split(',')
        l1 = [(int(i),) for i in l1]

        l2 = p2.split(',')
        l2 = list(map(float, l2))

        l3 = p3.split(',')
        l3 = list(map(int, l3))

        l4 = p4.split(',')
        l4 = list(map(str.strip, l4))

        process_ann(self, l1, l2, l3, l4, list1, list2, x3, x4)

    root.main_button = customtkinter.CTkButton(master=root, fg_color="transparent", border_width=2, text_color=("gray10", "#DCE4EE"), command=process_params)
    root.main_button.grid(row=4, column=0, padx=(20, 20), pady=(20, 20), sticky="nsew")

    root.main_button.configure(text="Confirmar")

    root.mainloop()

def process_ann(self, l1, l2, l3, l4, list1, list2, x3, x4):

    doc = pd.read_excel(file)

    start = 0.1
    end = 0.9
    width = end - start
    doc_norm = (doc-doc.min())/(doc.max()-doc.min())*width + start

    X = doc_norm.iloc[:, list1]
    y = doc_norm.iloc[:, list2]

    n_folds = x4
    k_folds = x3

    cv_outer = KFold(n_folds, shuffle=True)
    test = list()

    n = 1
    nx = 0
    for train_i, test_i in cv_outer.split(X):

        X_train, y_train = X.iloc[list(train_i),:], y.iloc[list(train_i)]
        X_test, y_test = X.iloc[list(test_i),:], y.iloc[list(test_i)]

        modelo = MLPRegressor()

        params = {'hidden_layer_sizes': l1, 'alpha': l2, 'max_iter': l3, 'activation': l4}

        gs = GridSearchCV(modelo, params, cv = k_folds, scoring='r2')
        gs.fit(X_train, np.ravel(y_train))

        melhor_modelo = gs.best_params_
        y_pred = gs.predict(X_test)

        test_acc = r2_score(np.array(y_test), y_pred)
        test.append(test_acc)

        erro_train = (y_train - (gs.predict(X_train)).reshape(-1, 1))*100/y_train
        erro_test = (y_test - (gs.predict(X_test)).reshape(-1, 1))*100/y_test

        y_exp_train = y_train
        y_calc_train = gs.predict(X_train)
        y_exp_test = y_test
        y_calc_test = gs.predict(X_test)

        yt = np.array(y_exp_train).ravel()
        ARD_train = sum((yt - y_calc_train) / yt)*100/len(yt)
        AARD_train = sum(abs((yt - y_calc_train) / yt))*100/len(yt)
        RMSE_train = (sum((yt - y_calc_train)**2) / len(yt))**(0.5)
        MAX_train = max(abs((yt - y_calc_train) / yt))*100
        MIN_train = min(abs((yt - y_calc_train) / yt))*100

        ys = np.array(y_exp_test).ravel()
        ARD_test = sum((ys - y_calc_test) / ys)*100/len(ys)
        AARD_test = sum(abs((ys - y_calc_test) / ys))*100/len(ys)
        RMSE_test = (sum((ys - y_calc_test)**2) / len(ys))**(0.5)
        MAX_test = max(abs((ys - y_calc_test) / ys))*100
        MIN_test = min(abs((ys - y_calc_test) / ys))*100

        fig, ax = plt.subplots()
        fig.set_size_inches(8.,6., forward=True)
        ax.scatter(y_train, gs.predict(X_train), c='blue', label='Training set - R²:%0.3f'%float(gs.best_score_), alpha=0.5)
        ax.scatter(y_test, y_pred, c='red', label='Test set - R²:%0.3f'%float(test_acc), alpha=0.7)
        ax.plot([0,1], [0,1], c='black')
        plt.xlim(0,1)
        plt.ylim(0,1)
        plt.xlabel('Experimental data', fontsize = 12)
        plt.ylabel('Model prediction', fontsize = 12)
        plt.title('ANN', fontsize = 14)
        plt.legend(framealpha=1, frameon=True, loc='lower right', fontsize = 12)

        fname = '%s-%s.jpeg'%(u'ANN (abs.)',n)
        fig.savefig(fname,dpi=300)

        img = (Image.open(fname))
        resized_image= img.resize((500,375), Image.LANCZOS)
        new_image= ImageTk.PhotoImage(resized_image)
        l.append(new_image)
        self.canvas.create_image(10,nx, anchor='nw', image=new_image)

        fig, ax = plt.subplots()
        fig.set_size_inches(8.,6., forward=True)
        ax.scatter(y_train, erro_train, c='blue', label='Training set', alpha=0.5)
        ax.scatter(y_test, erro_test, c='red', label='Test set', alpha=0.5)
        ax.plot([0,1],[0,0], c='black')
        plt.xlabel('Experimental data', fontsize = 12)
        plt.ylabel('Relative Error (%)', fontsize = 12)
        plt.xlim(0,1)
        plt.ylim(-100,100)
        plt.legend(framealpha=1, frameon=True, loc='lower right', fontsize = 12)

        fname = '%s-%s.jpeg'%(u'Erro ANN (abs.)',n)
        fig.savefig(fname,dpi=300)

        img = (Image.open(fname))
        resized_image= img.resize((500,375), Image.LANCZOS)
        new_image= ImageTk.PhotoImage(resized_image)
        l.append(new_image)
        self.canvas.create_image(10,nx+375, anchor='nw', image=new_image)

        n = n+1

        show_text(self, nx, gs, test_acc, ARD_train, RMSE_train, MAX_train, MIN_train, y_exp_train, ARD_test, RMSE_test, MAX_test, MIN_test, y_exp_test)
        nx += 1040
