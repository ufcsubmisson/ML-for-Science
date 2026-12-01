#!/usr/bin/env python
# coding: utf-8

# In[1]:


import tkinter
from tkinter import *
import tkinter.messagebox
import customtkinter
from tkinter import ttk, messagebox, filedialog
from tkinter import font, Frame, Canvas, Scrollbar
import numpy
import pandas as pd
import XGBoostRegression
import PolynomialRegression31
import LassoReg
from PIL import Image, ImageTk

customtkinter.set_appearance_mode("Light")  
customtkinter.set_default_color_theme("blue")  

class App(customtkinter.CTk):
    def __init__(self):
        super().__init__()

        self.title("Interface.py")
        self.geometry(f"{1100}x{580}")

        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure((2, 3), weight=0)
        self.grid_rowconfigure((0, 1, 2), weight=1)  
        
        self.sidebar_frame = customtkinter.CTkFrame(self, width=140, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, rowspan=4, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(4, weight=1)
        self.sidebar_button_1 = customtkinter.CTkButton(self.sidebar_frame, command=self.Load_excel_data)
        self.sidebar_button_1.grid(row=5, column=0, padx=20, pady=10)
        self.sidebar_button_2 = customtkinter.CTkButton(self.sidebar_frame, command=self.choose_target)
        self.sidebar_button_2.grid(row=5, column=1, padx=20, pady=10)
        self.parameters_optionemenu = customtkinter.CTkOptionMenu(self.sidebar_frame, values=["Escolha o modelo", "Regressão Polinomial", "XGBoost", "Lasso"],
                                                                       command=self.choose_model_event)
        self.parameters_optionemenu.grid(row=5, column=2, padx=20, pady=(10, 10))
        
        frame1 = tkinter.LabelFrame(self, text="Planilha")
        frame1.place(height=530, width=530)
        
        global tv1
        tv1 = ttk.Treeview(frame1)
        tv1.place(relheight=1, relwidth=1) 
        
        global file_frame
        
        global label_file

        treescrolly = tkinter.Scrollbar(frame1, orient="vertical", command=tv1.yview) 
        treescrollx = tkinter.Scrollbar(frame1, orient="horizontal", command=tv1.xview) 
        tv1.configure(xscrollcommand=treescrollx.set, yscrollcommand=treescrolly.set) 
        treescrollx.pack(side="bottom", fill="x") 
        treescrolly.pack(side="right", fill="y") 

        self.sidebar_button_1.configure(text="Abrir Planilha")
        self.sidebar_button_2.configure(text="Escolher Target")
        
        global canvas
        self.canvas = Canvas(bg='white', highlightthickness=0)
        self.canvas.grid(row=0, column=1, rowspan=3, sticky="news")

        frame = Frame(self.canvas, bg='red')
        
        S2 = Scrollbar(self, orient="vertical", command=self.canvas.yview)
        S2.grid(row=0, column=3, rowspan=3, sticky="ns")

        self.canvas.configure(yscrollcommand=S2.set)
        self.canvas.create_window((0, 0), anchor='nw', window=frame)
        
        self.canvas.configure(scrollregion=(0,0,4500,4500))

    def choose_target(self):
        root = tkinter.Toplevel()
        root.title("Interface.py")
        root.geometry(f"{460}x{530}")
    
        tkinter.Label(root, text="Selecione as colunas de descriptors.").grid(row=0, column=0, padx=(20, 20), pady=(20, 20))
    
        doc = pd.read_excel(filename)
        global my_list
        my_list = doc.columns.values.tolist()
        
        root.varList = []
        rows1=0
        for i in range(len(my_list)):
        
            rows1 += 1
            root.x = tkinter.StringVar()
            y = tkinter.Checkbutton(root, text=my_list[i],variable=root.x,
                                onvalue=my_list[i], offvalue="Off")
            y.grid(row=rows1, column=0)

            root.varList.append(root.x)

        def checkbuttons_descriptors(root):
            global list1
            list1 = []
            for variable in root.varList:
                name = variable.get()
                if name != 'Off':
                    try:
                        list1.append(my_list.index(name))
                    except ValueError:
                        pass
                
                    variable.set('Off')
                
        def checkbuttons_descriptorsx():
            checkbuttons_descriptors(root)
    
        rows1 += 1
        root.submitButton1 = customtkinter.CTkButton(master=root, fg_color="transparent", border_width=2, text_color=("gray10", "#DCE4EE"), command=checkbuttons_descriptorsx)
        root.submitButton1.grid(row=rows1, column=0, padx=(20, 20), pady=(20, 20), sticky="nsew")

        tkinter.Label(root, text="Selecione a coluna de target.").grid(row=0, column=1, padx=(20, 20), pady=(20, 20))
    
        root.varList2 = []
        rows2=0
        for i in range(len(my_list)):
        
            rows2 += 1
            root.x2 = tkinter.StringVar()
            y2 = tkinter.Checkbutton(root, text=my_list[i],variable=root.x2,
                                onvalue=my_list[i], offvalue="Off")
            y2.grid(row=rows2, column=1)

            root.varList2.append(root.x2)
    
        def checkbuttons_target(root):
            global list2
            list2 = []
            for variable in root.varList2:
                name = variable.get()
                if name != 'Off':
                    try:
                        list2.append(my_list.index(name))
                    except ValueError:
                        pass
                    variable.set('Off')
    
        def checkbuttons_targetx():
            checkbuttons_target(root)
    
        rows2 += 1
        root.submitButton2 = customtkinter.CTkButton(master=root, fg_color="transparent", border_width=2, text_color=("gray10", "#DCE4EE"), command=checkbuttons_targetx)
        root.submitButton2.grid(row=rows2, column=1, padx=(20, 20), pady=(20, 20), sticky="nsew")
    
        rows1 += 1
        root.entry3 = customtkinter.CTkEntry(root, placeholder_text="Número de folds internos")
        root.entry3.grid(row=rows1, column=0, padx=(20, 0), pady=(20, 20), sticky="nsew")
    
        rows2 += 1
        root.entry4 = customtkinter.CTkEntry(root, placeholder_text="Número de folds externos")
        root.entry4.grid(row=rows2, column=1, padx=(20, 0), pady=(20, 20), sticky="nsew")
    
        def process_target():
            global x3
            global x4
            x3 = root.entry3.get()
            x4 = root.entry4.get()
            x3 = int(x3)
            x4 = int(x4)

        rows1 += 1
        root.main_button = customtkinter.CTkButton(master=root, fg_color="transparent", border_width=2, text_color=("gray10", "#DCE4EE"), command=process_target)
        root.main_button.grid(row=rows1, column=0, padx=(20, 20), pady=(20, 20), sticky="nsew")
    
        root.main_button.configure(text="Confirmar")
        root.submitButton1.configure(text="Confirmar")
        root.submitButton2.configure(text="Confirmar")
    
        root.mainloop()

    def Load_excel_data(self):
        """If the file selected is valid this will load the file into the Treeview"""
        global filename
        filename = filedialog.askopenfilename(initialdir="/",
                                          title="Selecione uma planilha",
                                          filetype=(("xlsx files", "*.xlsx"),("All Files", "*.*")))
        
        file_path = filename
        try:
            excel_filename = r"{}".format(file_path)
            df = pd.read_excel(excel_filename)

        except ValueError:
            return None
        except FileNotFoundError:
            return None

        tv1["column"] = list(df.columns)
        tv1["show"] = "headings"
        for column in tv1["columns"]:
            tv1.heading(column, text=column) 

        df_rows = df.to_numpy().tolist() 
        for row in df_rows:
            tv1.insert("", "end", values=row) 
        return None
    
    def choose_model_event(self, new_model: str):
        self.canvas.delete("all")

        if new_model == "Regressão Polinomial" :
            PolynomialRegression31.get_params(self, filename, list1, list2, x3, x4)
        elif new_model == "XGBoost" :
            XGBoostRegression.get_params(self, filename, list1, list2, x3, x4)
        elif new_model == "Lasso" :
            LassoReg.get_params(self, filename, list1, list2, x3, x4)
        else :
            messagebox.showinfo( 
                message=f"Esta oção não está disponível",
                title="Selection"
        )


if __name__ == "__main__":
    app = App()
    app.mainloop()


# In[ ]:




