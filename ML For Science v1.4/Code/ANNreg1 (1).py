#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Bibliotecas
import tkinter as tk
from tkinter import Label, ttk, filedialog
from PIL import Image, ImageTk
import customtkinter
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras import Sequential
from scipy.optimize import curve_fit
from matplotlib import pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn import metrics
from sklearn.pipeline import make_pipeline
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, GridSearchCV, KFold
from sklearn.feature_selection import RFE
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.wrappers.scikit_learn import KerasRegressor

l = []

global list1
global list2
global x3
global x4

customtkinter.set_appearance_mode("System")  # Modes: "System" (standard), "Dark", "Light"
customtkinter.set_default_color_theme("blue")  # Themes: "blue" (standard), "green", "dark-blue"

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
    root.geometry(f"{355}x{415}")
    
    params = {'n_estimators': [50, 100, 150, 200], 'min_samples_split': [3,5,7,9], 'max_features': ['sqrt', 'log2']}
    
    # create main entry and button
    root.entry1 = customtkinter.CTkEntry(root, placeholder_text="Número de Estimators")
    root.entry1.grid(row=0, column=0, columnspan=2, padx=(20, 0), pady=(20, 20), sticky="nsew")
    
    check_var1 = tk.StringVar(value="off")
    check_var2 = tk.StringVar(value="off")
    check_var3 = tk.StringVar(value="off")
    check_var4 = tk.StringVar(value="off")
    check_var5 = tk.StringVar(value="off")
    check_var6 = tk.StringVar(value="off")
    check_var7 = tk.StringVar(value="off")
    check_var8 = tk.StringVar(value="off")
    check_var9 = tk.StringVar(value="off")
    check_var10 = tk.StringVar(value="off")
    root.varList = []

    checkbox1 = customtkinter.CTkCheckBox(master=root, text="SGD",
                                     variable=check_var1, onvalue="sgd", offvalue="off")
    checkbox1.grid(row=1, column=0, padx=20, pady=10)
    root.varList.append(check_var1)

    checkbox2 = customtkinter.CTkCheckBox(master=root, text="RMSprop",
                                     variable=check_var2, onvalue="rmsprop", offvalue="off")
    checkbox2.grid(row=1, column=1, padx=20, pady=10)
    root.varList.append(check_var2)

    checkbox3 = customtkinter.CTkCheckBox(master=root, text="Adam",
                                     variable=check_var3, onvalue="adam", offvalue="off")
    checkbox3.grid(row=2, column=0, padx=20, pady=10)
    root.varList.append(check_var3)
    
    checkbox4 = customtkinter.CTkCheckBox(master=root, text="AdamW",
                                     variable=check_var1, onvalue="adamw", offvalue="off")
    checkbox4.grid(row=2, column=1, padx=20, pady=10)
    root.varList.append(check_var4)

    checkbox5 = customtkinter.CTkCheckBox(master=root, text="Adadelta",
                                     variable=check_var2, onvalue="adadelta", offvalue="off")
    checkbox5.grid(row=3, column=0, padx=20, pady=10)
    root.varList.append(check_var5)

    checkbox6 = customtkinter.CTkCheckBox(master=root, text="Adagrad",
                                     variable=check_var3, onvalue="adagrad", offvalue="off")
    checkbox6.grid(row=3, column=1, padx=20, pady=10)
    root.varList.append(check_var6)
    
    checkbox7 = customtkinter.CTkCheckBox(master=root, text="Adamax",
                                     variable=check_var1, onvalue="adamax", offvalue="off")
    checkbox7.grid(row=4, column=0, padx=20, pady=10)
    root.varList.append(check_var7)

    checkbox8 = customtkinter.CTkCheckBox(master=root, text="Adafactor",
                                     variable=check_var2, onvalue="adafactor", offvalue="off")
    checkbox8.grid(row=4, column=1, padx=20, pady=10)
    root.varList.append(check_var8)

    checkbox9 = customtkinter.CTkCheckBox(master=root, text="Nadam",
                                     variable=check_var3, onvalue="nadam", offvalue="off")
    checkbox9.grid(row=5, column=0, padx=20, pady=10)
    root.varList.append(check_var9)
    
    checkbox10 = customtkinter.CTkCheckBox(master=root, text="Ftrl",
                                     variable=check_var1, onvalue="ftrl", offvalue="off")
    checkbox10.grid(row=5, column=1, padx=20, pady=10)
    root.varList.append(check_var10)

    def checkbox_event():
        global l3
        l3 = []
        for variable in root.varList:  
            name = variable.get()
            if name != 'off':
                l3.append(name)

    root.submitButton1 = customtkinter.CTkButton(master=root, fg_color="transparent", border_width=2, text_color=("gray10", "#DCE4EE"), command=checkbox_event)
    root.submitButton1.grid(row=6, column=0, padx=(20, 20), pady=(20, 20), sticky="nsew")               
    
    def process_params():
        p1 = root.entry1.get()
        
        l1 = p1.split(',')
        l1 = list(map(int, l1))
        
        process_ann(self, list1, list2, x3, x4, l1)

    root.main_button = customtkinter.CTkButton(master=root, fg_color="transparent", border_width=2, text_color=("gray10", "#DCE4EE"), command=process_params)
    root.main_button.grid(row=7, column=0, padx=(20, 20), pady=(20, 20), sticky="nsew")
    
    root.main_button.configure(text="Confirmar")
    root.submitButton1.configure(text="Confirmar")
    
    root.mainloop()

def process_ann(self, list1, list2, x3, x4, l1):

    #Importação da planilha
    doc = pd.read_excel(file)

    #Normalizando entre 0.1 e 0.9
    start = 0.1
    end = 0.9
    width = end - start
    doc_norm = (doc-doc.min())/(doc.max()-doc.min())*width + start

    #Separação das variáveis
    X = doc_norm.iloc[:, list1]
    y = doc_norm.iloc[:, list2]
    
    #Número do K-fold
    n_folds = x4 # cv folds externos
    k_folds = x3 # cv folds internos

    #Cross externo
    cv_outer = KFold(n_folds, shuffle=True)
    test = list()
    
    def camadas(optimizer):
        an = tf.keras.models.Sequential()
        an.add(tf.keras.layers.Dense(units=8, activation='relu'))
        an.add(tf.keras.layers.Dense(units=15, activation='relu'))
        an.add(tf.keras.layers.Dense(units=15, activation='relu'))
        an.add(tf.keras.layers.Dense(units=1, activation='sigmoid'))
        an.compile(optimizer = optimizer, loss = 'mean_squared_error', metrics = ['accuracy'])
        return an
    
    n = 1
    nx = 0
    for train_i, test_i in cv_outer.split(X):
        
        X_train, y_train = X.iloc[list(train_i),:], y.iloc[list(train_i)]
        X_test, y_test = X.iloc[list(test_i),:], y.iloc[list(test_i)]

        modelo = KerasRegressor(build_fn = camadas)

        params={'epochs': l1, 'optimizer': l3}
    
        gs = GridSearchCV(modelo, params, cv = k_folds, scoring='r2')
        gs.fit(X_train, y_train)
    
        melhor_modelo = gs.best_params_
        y_pred = gs.predict(X_test)

        #Avaliação e armazenamento
        test_acc = r2_score(np.array(y_test), y_pred)
        test.append(test_acc)
    
        #Erros das 2 seções
        erro_train = (y_train - (gs.predict(X_train)).reshape(-1, 1))*100/y_train
        erro_test = (y_test - (gs.predict(X_test)).reshape(-1, 1))*100/y_test

        #Resultados obtidos e esperados
        y_exp_train = y_train
        y_calc_train = gs.predict(X_train)
        y_exp_test = y_test
        y_calc_test = gs.predict(X_test)

        #Estatísticas do treino
        ARD_train = sum((len(y_exp_train) - y_calc_train) / len(y_exp_train))*100/len(y_exp_train)
        AARD_train = sum(abs((len(y_exp_train) - y_calc_train) / len(y_exp_train)))*100/len(y_exp_train)
        RMSE_train = (sum((len(y_exp_train) - y_calc_train)**2) / len(y_exp_train))**(0.5)
        MAX_train = max(abs((len(y_exp_train) - y_calc_train) / len(y_exp_train)))*100
        MIN_train = min(abs((len(y_exp_train) - y_calc_train) / len(y_exp_train)))*100
        
        

        #Estatísticas do teste
        ARD_test = sum((len(y_exp_test) - y_calc_test) / len(y_exp_test))*100/len(y_exp_test)
        AARD_test = sum(abs((len(y_exp_test) - y_calc_test) / len(y_exp_test)))*100/len(y_exp_test)
        RMSE_test = (sum((len(y_exp_test) - y_calc_test)**2) / len(y_exp_test))**(0.5)
        MAX_test = max(abs((len(y_exp_test) - y_calc_test) / len(y_exp_test)))*100
        MIN_test = min(abs((len(y_exp_test) - y_calc_test) / len(y_exp_test)))*100

        
        #Plotagem dos gráficos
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
    
        #fig = plt.Figure(figsize=(8, 6), dpi=100)
        #ax = figure1.add_subplot(111)
        #bar = FigureCanvasTkAgg(fig, root)
        #bar.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH)
        #ax.set_xlabel('Experimental data', fontsize = 12)
        #ax.set_ylabel('Model prediction', fontsize = 12)
        #ax1.set_title('Polynomial Regression', fontsize = 14)
    
        fname = '%s-%s.jpeg'%(u'ANN (abs.)',n)
        fig.savefig(fname,dpi=300)

        img = (Image.open(fname))
        resized_image= img.resize((500,375), Image.ANTIALIAS)
        new_image= ImageTk.PhotoImage(resized_image)
        l.append(new_image)
        self.canvas.create_image(10,nx, anchor='nw', image=new_image)
        
        fig, ax = plt.subplots()
        fig.set_size_inches(8.,6., forward=True)
        ax.scatter(y_train, erro_train, c='blue', label='Training set', alpha=0.5)
        ax.scatter(y_test, erro_test, c='red', label='Training set', alpha=0.5)
        ax.plot([0,1],[0,0], c='black')
        plt.xlabel('Experimental data', fontsize = 12)
        plt.ylabel('Relative Error (%)', fontsize = 12)
        plt.xlim(0,1)
        plt.ylim(-100,100)
        plt.legend(framealpha=1, frameon=True, loc='lower right', fontsize = 12)
    
        #bar = FigureCanvasTkAgg(fig, root)
        #bar.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH)
    
        fname = '%s-%s.jpeg'%(u'Erro ANN (abs.)',n)
        fig.savefig(fname,dpi=300)
        
        img = (Image.open(fname))
        resized_image= img.resize((500,375), Image.ANTIALIAS)
        new_image= ImageTk.PhotoImage(resized_image)
        l.append(new_image)
        self.canvas.create_image(10,nx+375, anchor='nw', image=new_image)
       
        n = n+1
        
        show_text(self, nx, gs, test_acc, ARD_train, RMSE_train, MAX_train, MIN_train, y_exp_train, ARD_test, RMSE_test, MAX_test, MIN_test, y_exp_test)
        nx += 1040

