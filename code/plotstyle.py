"""Figure style of the paper: open frame, small type, bold panel letters outside the axes."""
import matplotlib.pyplot as plt
def apply_figure_style(sizes=(9,8.5,8)):
    b,s,t=sizes; plt.rcParams.update({"font.family":"DejaVu Sans","font.size":b,"axes.titlesize":b,"axes.labelsize":b,"legend.fontsize":s,"xtick.labelsize":t,"ytick.labelsize":t,"axes.titlelocation":"left","axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"savefig.dpi":400,"savefig.bbox":"tight","pdf.fonttype":42})
def panel_letter(ax,letter,dx=-.18,dy=1.02): ax.text(dx,dy,letter,transform=ax.transAxes,fontsize=plt.rcParams["font.size"]+1,fontweight="bold",va="bottom",ha="left")
