import os
import tkinter as tk
root=tk.Tk()
root.withdraw()
root.update()
print("WSLg Tk initialized", os.environ.get("DISPLAY"), root.winfo_screenwidth(), root.winfo_screenheight())
root.destroy()

